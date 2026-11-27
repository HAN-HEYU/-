"""Evaluate the original detector and calibrate its motion peaks by subject."""

import argparse
import hashlib
import json
import os
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import find_peaks, peak_widths

from evaluation import Interval, match_intervals, write_csv
from megc2022_extract import DEFAULT_OUTPUT, DEFAULT_ZIP, REVISION, ROI_NAMES, label_rows, load_jobs, upstream


PREDICTION_FIELDS = (
    "sequence_id", "subject_id", "event_type", "onset_jpg", "apex_jpg", "offset_jpg",
    "video_onset_index0", "video_apex_index0", "video_offset_index0", "score", "roi",
)
METRIC_IOUS = (0.3, 0.5, 0.7)
FILTER_HZ = (2.0, 3.5, 5.0)


def read_truth(archive, sequences, frames):
    truth = {key: [] for key in sequences}
    with ZipFile(archive) as source:
        for row in label_rows(source, "long_events"):
            if row["event_type"] != "micro":
                continue
            key = row["sequence_id"]
            start, peak, end = (int(row[f"{part}_jpg"]) for part in ("onset", "apex", "offset"))
            if not (row["subject_id"] == sequences[key]["subject_id"]
                    and frames[key][0][0] <= start <= peak <= end <= frames[key][0][-1]):
                raise ValueError(f"{key}: invalid annotation in row {row['source_row']}")
            truth[key].append(Interval(row["source_row"], start, peak, end))
    for key, sequence in sequences.items():
        if len(truth[key]) != int(sequence["micro_count"]):
            raise ValueError(f"{key}: inconsistent micro-expression count")
    return truth


def official_predictions(cached, fps):
    numbers = cached["jpg"]
    found = []
    for start, end in cached["predictions"]:
        kind = "macro" if (end - start) / fps > 0.5 else "micro"
        found.append((int(numbers[start]), None, int(numbers[end]), None, "", kind))
    return found


def window_peaks(cas, axis, signal, rate, cutoff):
    """Re-use the upstream Fourier filter and EMD, then score local excursions."""
    filtered = cas.temporal_ideal_filter(signal, 1, cutoff, rate)
    if np.ptp(filtered) < 0.12:
        return
    _, early_imfs = cas.do_emd(signal, filtered, "", "", 1)
    peaked, properties = find_peaks(filtered, prominence=0.10, distance=3, wlen=29)
    if not len(peaked):
        return
    _, _, left, right = peak_widths(
        filtered, peaked, rel_height=0.67,
        prominence_data=tuple(properties[k] for k in ("prominences", "left_bases", "right_bases")),
    )
    noise = max(0.10, float(np.quantile(np.abs(np.diff(filtered)), 0.65)) * 2.5)
    for i, peak in enumerate(peaked):
        if peak < 5 or peak >= len(signal) - 5:
            continue
        onset = int(np.floor(left[i]))
        offset = int(np.ceil(right[i]))
        prominence = properties["prominences"][i]
        fast_motion = max(0, early_imfs[peak] - max(early_imfs[onset], early_imfs[offset]))
        context = np.r_[filtered[max(0, onset - 13):onset], filtered[offset + 1:offset + 14]]
        background = np.quantile(context, 0.70) if len(context) else max(filtered[onset], filtered[offset])
        compactness = prominence / (prominence + max(0, background - filtered[peak] + prominence) + 0.15)
        yield (
            int(axis[onset]), int(axis[peak]), int(axis[offset]), float(prominence),
            float(prominence / noise), float(fast_motion), float(compactness),
        )


def collect_peaks(path, fps):
    candidates = {cutoff: [] for cutoff in FILTER_HZ}
    cache_path = path.parent.parent / "peak_cache" / path.name
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    version = f"{version}:{path.stat().st_mtime_ns}:{fps}"
    with np.load(path, allow_pickle=False) as cached:
        baseline = official_predictions(cached, fps)
        diagnostics = dict(empty_roi=0, fallback_face_search=0, archived_face_fallback=0,
                           persistent_head_shift=0)
        diagnostics.update(zip(cached["diagnostic_names"].tolist(), cached["diagnostic_counts"].tolist()))
        jpg = cached["jpg"]
        starts = cached["starts"]
        ends = cached["ends"]
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as peaks:
                if peaks["version"].item() == version:
                    candidates = {hz: peaks[f"hz_{hz}"] for hz in FILTER_HZ}
                    return baseline, candidates, dict(windows=len(starts), **diagnostics)
        cas = upstream()
        for start, end, vectors in zip(starts, ends, cached["flow"], strict=True):
            numbers = jpg[start + 1:end - 1]
            splits = np.r_[0, np.flatnonzero(np.diff(numbers) > 3) + 1, len(numbers)]
            for first, last in zip(splits[:-1], splits[1:]):
                actual = numbers[first:last]
                if len(actual) < 18:
                    continue
                axis = np.arange(actual[0], actual[-1] + 1)
                for roi, points in enumerate(vectors):
                    observed = np.linalg.norm(points[first + 1:last + 1], axis=1)
                    signal = np.interp(axis, actual, observed)
                    for cutoff in FILTER_HZ:
                        candidates[cutoff].extend(
                            (*peak, roi) for peak in window_peaks(cas, axis, signal, fps, cutoff)
                        )
        windows = len(starts)
    candidates = {hz: np.asarray(rows, dtype=np.float64).reshape(-1, 8) for hz, rows in candidates.items()}
    cache_path.parent.mkdir(exist_ok=True)
    temp = cache_path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, version=version, **{f"hz_{hz}": rows for hz, rows in candidates.items()})
    temp.replace(cache_path)
    return baseline, candidates, dict(windows=windows, **diagnostics)


def snap_frame(jpg, number):
    i = bisect_left(jpg, number)
    if i == 0:
        return jpg[0]
    if i == len(jpg) or number - jpg[i - 1] <= jpg[i] - number:
        return jpg[i - 1]
    return jpg[i]


def rank_candidates(peaks, jpg, shape, score_type):
    scored = []
    for onset, apex, offset, prominence, contrast, fast, compact, roi in peaks:
        if shape == "valley":
            if not 5 <= offset - onset + 1 <= 28:
                continue
        else:
            half = 5 if shape == "11_frames" else 8
            onset, offset = apex - half, apex + half
        onset, apex, offset = (snap_frame(jpg, x) for x in (onset, apex, offset))
        if not 4 <= offset - onset <= 27:
            continue
        if score_type == "amplitude":
            score = prominence * compact
        elif score_type == "contrast":
            score = np.sqrt(prominence * contrast) * compact
        else:
            score = np.sqrt(prominence * (fast + 0.05)) * compact
        scored.append((onset, apex, offset, float(score), ROI_NAMES[int(roi)], "micro"))
    return sorted(scored, key=lambda item: (-item[3], item[:3], item[4]))


def suppress(predictions, min_score=0.0):
    """Keep the strongest response when two regions propose overlapping events."""
    covered = defaultdict(list)
    kept = []
    for onset, apex, offset, score, roi, kind in predictions:
        if score < min_score:
            break
        blocks = range(onset // 20, offset // 20 + 1)
        duration = offset - onset + 1
        nearby = set().union(*(covered[block] for block in blocks))
        for start, end in nearby:
            common = min(offset, end) - max(onset, start) + 1
            if common > 0.40 * min(duration, end - start + 1):
                break
        else:
            kept.append((onset, apex, offset, score, roi, kind))
            for block in blocks:
                covered[block].append((onset, offset))
    return kept


def counts(predictions, truth, selected, threshold):
    tp = fp = fn = 0
    errors = []
    for key in selected:
        intervals = [Interval(str(i), a, p, b) for i, (a, p, b, *_) in enumerate(predictions[key])]
        matches = match_intervals(intervals, truth[key], threshold)
        tp += len(matches)
        fp += len(intervals) - len(matches)
        fn += len(truth[key]) - len(matches)
        errors.extend((key, i, truth[key][j], tiou) for i, j, tiou in matches)
    return tp, fp, fn, errors


def metrics(predictions, truth, selected, threshold):
    tp, fp, fn, matches = counts(predictions, truth, selected, threshold)
    start = [abs(predictions[key][i][0] - ref.onset) for key, i, ref, _ in matches]
    end = [abs(predictions[key][i][2] - ref.offset) for key, i, ref, _ in matches]
    return dict(tiou=threshold, videos=len(selected), tp=tp, fp=fp, fn=fn,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fp + fn),
                onset_mae=float(np.mean(start)) if start else None,
                offset_mae=float(np.mean(end)) if end else None)


def calibrate(extracted, frames, groups, truth):
    """Select the filter, boundary heuristic, and score threshold using the other subject."""
    best = {}
    development = []
    for cutoff, shape, score_type in product(
            FILTER_HZ, ("valley", "11_frames", "17_frames"), ("amplitude", "contrast", "emd")):
        ranked = {key: suppress(rank_candidates(data[1][cutoff], frames[key][0], shape, score_type))
                  for key, data in extracted.items()}
        for subject, test_videos in groups.items():
            train = [key for key in truth if key not in test_videos]
            scores = [prediction[3] for key in train for prediction in ranked[key]]
            if not scores:
                continue
            for quantile in (0.50, 0.70, 0.80, 0.88, 0.93, 0.96, 0.98, 0.99):
                threshold = float(np.quantile(scores, quantile))
                train_pred = {key: [p for p in ranked[key] if p[3] >= threshold] for key in train}
                tp, fp, fn, _ = counts(train_pred, truth, train, 0.5)
                f1 = 2 * tp / max(1, 2 * tp + fp + fn)
                row = dict(test_subject=subject, train_subjects=sorted(set(groups) - {subject}),
                           low_pass_hz=cutoff, boundaries=shape, scoring=score_type,
                           train_score_quantile=quantile, score_threshold=threshold,
                           development_f1=f1, development_tp=tp, development_fp=fp, development_fn=fn)
                development.append(row)
                criterion = (f1, tp, -fp)
                if subject not in best or criterion > best[subject][0]:
                    selected = {key: [p for p in ranked[key] if p[3] >= threshold] for key in test_videos}
                    best[subject] = (criterion, row, selected)
    return ({key: value for _, _, subset in best.values() for key, value in subset.items()},
            [row for _, row, _ in best.values()], development)


def export(output, name, predictions, truth, sequences, frames, groups):
    rows = []
    sorted_predictions = {key: sorted(events, key=lambda item: item[:1] + item[2:3])
                          for key, events in predictions.items()}
    write_predictions(output / f"{name}_predictions.csv", sorted_predictions, sequences, frames)
    micro = {key: [p for p in events if p[-1] == "micro"] for key, events in sorted_predictions.items()}
    report = [dict(method=name, subject=subject, **metrics(micro, truth, keys, threshold))
              for subject, keys in {"all": list(sequences), **groups}.items()
              for threshold in METRIC_IOUS]
    _, _, _, matches = counts(micro, truth, list(sequences), 0.5)
    matched_pred = {(key, i) for key, i, _, _ in matches}
    matched_ref = {(key, ref.id) for key, _, ref, _ in matches}
    details = []
    for key, i, ref, tiou in matches:
        start, _, end, *_ = micro[key][i]
        details.append(dict(sequence_id=key, status="TP", annotation_row=ref.id, tiou=tiou,
                            onset_jpg=start, offset_jpg=end, reference_onset=ref.onset, reference_offset=ref.offset,
                            onset_error=start - ref.onset, offset_error=end - ref.offset))
    for key, events in micro.items():
        for i, (start, _, end, *_) in enumerate(events):
            if (key, i) not in matched_pred:
                details.append(dict(sequence_id=key, status="FP", onset_jpg=start, offset_jpg=end))
        for ref in truth[key]:
            if (key, ref.id) not in matched_ref:
                details.append(dict(sequence_id=key, status="FN", annotation_row=ref.id,
                                    reference_onset=ref.onset, reference_offset=ref.offset))
    write_csv(output / f"{name}_events_at_0.5.csv", details)
    return report


def write_predictions(path, predictions, sequences, frames):
    rows = []
    for key, events in predictions.items():
        indices = {jpg: i for i, jpg in enumerate(frames[key][0])}
        for start, peak, end, score, roi, kind in events:
            rows.append(dict(sequence_id=key, subject_id=sequences[key]["subject_id"], event_type=kind,
                             onset_jpg=start, apex_jpg=peak, offset_jpg=end, video_onset_index0=indices[start],
                             video_apex_index0=indices.get(peak), video_offset_index0=indices[end], score=score, roi=roi))
    write_csv(path, rows, PREDICTION_FIELDS)


def predictions_from_settings(extracted, frames, groups, settings, threshold_scale=1.0):
    predictions = {}
    for row in settings:
        subject = row["test_subject"]
        for key in groups[subject]:
            ranked = rank_candidates(extracted[key][1][row["low_pass_hz"]], frames[key][0],
                                     row["boundaries"], row["scoring"])
            predictions[key] = suppress(ranked, row["score_threshold"] * threshold_scale)
    if predictions.keys() != frames.keys():
        raise ValueError("Frozen settings must cover all supplied subjects")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, default=DEFAULT_ZIP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parameters", type=Path, help="Use frozen summary.json settings without reading labels")
    parser.add_argument("--context-rescore", action="store_true", help="Evaluate an additional context classifier")
    args = parser.parse_args()
    sequences, frames = load_jobs(args.zip)
    cache = {key: args.out / "window_cache" / f"{key}.npz" for key in sequences}
    for key, path in cache.items():
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["jpg"], frames[key][0]):
                raise ValueError(f"{path}: cached frame mapping does not match the ZIP")
    groups = defaultdict(list)
    for key, sequence in sequences.items():
        groups[sequence["subject_id"]].append(key)
    if len(groups) < 2:
        raise ValueError("Subject holdout requires at least two subjects")
    rates = [float(sequence["clip_fps"]) for sequence in sequences.values()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        extracted = dict(zip(sequences, pool.map(collect_peaks, cache.values(), rates), strict=True))
    print("Collected Fourier/EMD candidates", flush=True)
    if args.parameters:
        settings = json.loads(args.parameters.read_text(encoding="utf-8"))["calibrated_parameters"]
        predictions = predictions_from_settings(extracted, frames, groups, settings)
        ordered = {key: sorted(events, key=lambda p: (p[0], p[2])) for key, events in predictions.items()}
        write_predictions(args.out / "frozen_predictions.csv", ordered, sequences, frames)
        return
    truth = read_truth(args.zip, sequences, frames)
    baseline = {key: data[0] for key, data in extracted.items()}
    improved, selected, search = calibrate(extracted, frames, groups, truth)
    report = export(args.out, "repository", baseline, truth, sequences, frames, groups)
    report += export(args.out, "calibrated_loso", improved, truth, sequences, frames, groups)
    context_settings = []
    if args.context_rescore:
        from megc2022_rescore import rescore

        refined, context_settings = rescore(extracted, frames, cache, groups, truth, selected)
        report += export(args.out, "context_loso", refined, truth, sequences, frames, groups)
    write_csv(args.out / "metrics.csv", report)
    write_csv(args.out / "calibration_grid.csv", search)
    write_csv(args.out / "video_summary.csv", [
        dict(sequence_id=key, subject_id=sequences[key]["subject_id"], frames=len(frames[key][0]),
             micro_reference=len(truth[key]), repository_micro=Counter(p[-1] for p in baseline[key])["micro"],
             repository_macro=Counter(p[-1] for p in baseline[key])["macro"],
             calibrated_micro=len(improved[key]), **extracted[key][2]) for key in sequences
    ])
    summary = dict(upstream_revision=REVISION, frame_axis="source_jpg_number", calibrated_parameters=selected,
                   context_experiment=context_settings,
                   results=[row for row in report if row["tiou"] == 0.5])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
