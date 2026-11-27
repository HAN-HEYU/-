"""Run the pinned MEGC 2022 CAS detector on the supplied Part A JPEGs."""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
UPSTREAM = HERE / "third_party" / "MEGC2022"
REVISION = "b03fe41fad509ff1d6ae810797a2fff10457bf14"
DEFAULT_ZIP = ROOT / "CASME3_Part_A.zip"
DEFAULT_OUTPUT = HERE / "outputs" / "megc2022_casme3"
PREFIX = "CASME3_Part_A/"
ROI_NAMES = (
    "left_brow_inner", "left_brow_middle", "left_brow_outer",
    "right_brow_inner", "right_brow_middle", "right_brow_outer",
    "mouth_left", "mouth_right", "mouth_upper", "mouth_lower", "mouth_inner",
    "nose_left", "nose_right",
)


def label_rows(archive, name):
    with io.TextIOWrapper(archive.open(PREFIX + f"labels/{name}.csv"), encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_jobs(path):
    with ZipFile(path) as archive:
        sequences = {row["sequence_id"]: row for row in label_rows(archive, "long_sequences")}
        frames = {key: [] for key in sequences}
        for row in label_rows(archive, "long_frame_index"):
            frames[row["sequence_id"]].append(
                (int(row["video_frame_index0"]), int(row["source_jpg"]), PREFIX + row["rgb_path"])
            )
        for key, sequence in sequences.items():
            rows = sorted(frames[key])
            indices, numbers, members = zip(*rows, strict=True)
            if (len(rows) != int(sequence["n_rgb_frames"]) or indices != tuple(range(len(rows)))
                    or any(b <= a for a, b in zip(numbers, numbers[1:]))
                    or int(sequence["first_jpg"]) != numbers[0]
                    or int(sequence["last_jpg"]) != numbers[-1]):
                raise ValueError(f"{key}: invalid archive frame mapping")
            for number, member in zip(numbers, members, strict=True):
                if Path(member).name != f"{number}.jpg":
                    raise ValueError(f"{key}: unexpected frame member {member}")
                archive.getinfo(member)
            frames[key] = (numbers, members)
    return sequences, frames


@lru_cache(maxsize=1)
def upstream():
    spec = importlib.util.spec_from_file_location("megc2022_cas", UPSTREAM / "cas_util.py")
    module = importlib.util.module_from_spec(spec)
    original = Path.cwd()
    try:
        os.chdir(UPSTREAM)
        spec.loader.exec_module(module)
    finally:
        os.chdir(original)
    return module


def motion_average(flow, fraction):
    """Equivalent largest-magnitude fraction mean, without the Python pixel loop."""
    if not flow.size:
        return 0.0, 0.0
    x, y = flow[:, :, 0], flow[:, :, 1]
    magnitude = cv2.cartToPolar(x, y, angleInDegrees=True)[0].ravel()
    split = int(len(magnitude) * (1 - fraction))
    selected = np.argsort(magnitude)[split:]
    return x.ravel()[selected].mean(dtype=np.float64), y.ravel()[selected].mean(dtype=np.float64)


def archived_landmarks(video):
    member = f"spotting/{video}/frames.jsonl"
    for path in sorted(ROOT.glob("part4-roi-long-*.zip")):
        with ZipFile(path) as tracks:
            if member in tracks.namelist():
                with tracks.open(member) as stream:
                    return {row["jpg_name"]: row["landmarks_xy"] for row in map(json.loads, stream)
                            if row.get("valid") and row.get("landmarks_xy") is not None}
    return {}


def run_source(cas, archive, video, members):
    filenames = [f"{i:08d}.jpg" for i in range(len(members))]
    paths = {f"/archive/{name}": member for name, member in zip(filenames, members, strict=True)}
    windows = {}
    diagnostics = dict(empty_roi=0, fallback_face_search=0, archived_face_fallback=0,
                       persistent_head_shift=0)
    original_process = cas.process
    original_detector = cas.detector
    original_crop = cas.crop_picture
    last_path = None
    track = None

    @lru_cache(maxsize=120)
    def read_frame(path):
        data = np.frombuffer(archive.read(paths[path]), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {paths[path]}")
        return image

    def process(flow, small_threshold, large_threshold, name, channel, end, trim, candidates):
        entry = windows.setdefault((end - len(flow), end), [])
        entry.append(np.asarray(flow, dtype=np.float32))
        return original_process(flow, small_threshold, large_threshold, name, channel, end, trim, candidates)

    def detect(image, upsample):
        faces = original_detector(image, upsample)
        if not len(faces):
            diagnostics["fallback_face_search"] += 1
            faces = original_detector(image, 1)
        return faces

    def crop(image, size):
        nonlocal track
        try:
            return original_crop(image.copy(), size)
        except UnboundLocalError:
            if track is None:
                track = archived_landmarks(video)
            jpg = Path(paths[last_path]).name
            if jpg not in track:
                raise ValueError(f"No reference face available at {video}/{jpg}") from None
            points = np.rint(track[jpg]).astype(int)
            left, right = points[[39, 42]]
            half = int((right[0] - left[0]) / 2)
            center_x, center_y = (left + right) // 2
            top, bottom = max(0, center_y - 3 * half), center_y + 5 * half
            left, right = max(0, center_x - 4 * half), center_x + 4 * half
            image = image.copy()
            cv2.rectangle(image, (center_x - int(4.5 * half), center_y - int(3.5 * half)),
                          (center_x + int(4.5 * half), center_y + int(5.5 * half)), (0, 0, 255), 2)
            diagnostics["archived_face_fallback"] += 1
            return np.asmatrix(points), cv2.resize(image[top:bottom, left:right], (size, size)), top, bottom, left, right

    def region(flow, fraction):
        if not flow.size:
            diagnostics["empty_roi"] += 1
        return motion_average(flow, fraction)

    def diagnostic(message):
        if message == "ppp":
            diagnostics["persistent_head_shift"] += 1

    def from_archive(path):
        nonlocal last_path
        last_path = path
        return read_frame(path)

    class OpenCV:
        imread = staticmethod(from_archive)
        imwrite = staticmethod(lambda *_args: True)

        def __getattr__(self, name):
            return getattr(cv2, name)

    original = {name: getattr(cas, name) for name in ("cv2", "os", "detector", "get_roi", "process", "crop_picture")}
    cas.cv2 = OpenCV()
    cas.os = SimpleNamespace(listdir=lambda _path: filenames)
    cas.detector = detect
    cas.crop_picture = crop
    cas.get_roi = region
    cas.process = process
    cas.print = diagnostic
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            predictions = np.asarray(cas.draw_roiline19("/", "archive", 0, -4, 1)).reshape(-1, 2)
    finally:
        for name, value in original.items():
            setattr(cas, name, value)
        del cas.print
    starts = []
    ends = []
    packed = np.full((len(windows), len(ROI_NAMES), 200, 2), np.nan, dtype=np.float32)
    for i, ((start, end), flows) in enumerate(windows.items()):
        if len(flows) != len(ROI_NAMES) or end - start > 200:
            raise ValueError(f"Incomplete upstream window [{start}, {end})")
        packed[i, :, :end - start] = flows
        starts.append(start)
        ends.append(end)
    if not starts:
        raise ValueError("The upstream detector produced no complete windows")
    if np.any(predictions < 0) or np.any(predictions >= len(members)):
        raise ValueError("Upstream output lies outside the decoded frame axis")
    return dict(starts=starts, ends=ends, flow=packed, predictions=predictions,
                diagnostic_names=list(diagnostics), diagnostic_counts=list(diagnostics.values()))


def extract_one(path, video, frames, output, fingerprint):
    numbers, members = frames
    target = output / "window_cache" / (video + ".npz")
    if target.exists():
        with np.load(target, allow_pickle=False) as existing:
            if existing["fingerprint"].item() == fingerprint and np.array_equal(existing["jpg"], numbers):
                return video, "cached", len(existing["starts"]), len(existing["predictions"])
    cv2.setNumThreads(1)
    with ZipFile(path) as archive:
        result = run_source(upstream(), archive, video, members)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **result, jpg=numbers, fingerprint=fingerprint)
    temporary.replace(target)
    return video, "processed", len(result["starts"]), len(result["predictions"])


def cache_fingerprint(path):
    source = hashlib.sha256((UPSTREAM / "cas_util.py").read_bytes()).hexdigest()
    info = path.stat()
    return f"{source}:cas-window-v1:{cv2.__version__}:{info.st_size}:{info.st_mtime_ns}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample", action="append")
    args = parser.parse_args()
    sequences, frames = load_jobs(args.zip)
    chosen = args.sample or list(sequences)
    if args.workers < 1 or set(chosen) - sequences.keys():
        parser.error("Specify positive workers and existing sequence IDs")
    fingerprint = cache_fingerprint(args.zip)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        submitted = {
            pool.submit(extract_one, args.zip.resolve(), key, frames[key], args.out.resolve(), fingerprint): key
            for key in dict.fromkeys(chosen)
        }
        failures = []
        for future in as_completed(submitted):
            try:
                print(*future.result(), flush=True)
            except Exception as exc:
                failures.append(submitted[future])
                print(submitted[future], repr(exc), flush=True)
        if failures:
            raise SystemExit("Failed sequences: " + ", ".join(failures))


if __name__ == "__main__":
    main()
