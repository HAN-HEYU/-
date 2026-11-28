"""Evaluate a two-scale long-motion penalty for the locked micro-expression detector."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter1d


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from evaluation import Interval, write_csv
from megc2022_extract import DEFAULT_OUTPUT, DEFAULT_ZIP, ROI_NAMES, label_rows, load_jobs
from megc2022_spot import (
    collect_peaks, counts, metrics, official_predictions, rank_candidates, read_truth, suppress, write_predictions,
)
from synchrony_hard_filter import SUPPORT_SCORE_RATIO, index_peaks, supporting_peaks


PENALTY_WEIGHTS = (0.0, 0.15, 0.30, 0.45, 0.60)
THRESHOLD_SCALES = (1.0, 1.05, 1.10, 1.20, 1.35, 1.50)
CONTEXT_RADII_SECONDS = (0.90, 1.50)
METHOD_VERSION = 'long-context-v2'


@dataclass(frozen=True)
class Evidence:
    strength: float = 0.0
    start: int | None = None
    end: int | None = None
    context_seconds: float | None = None


def long_envelope(trace, fps, apex, onset, offset):
    """Find a sustained excursion away from poses on both sides of the local peak."""
    margin = max(2, round(0.07 * fps))
    flank = max(5, round(0.20 * fps))
    slow = gaussian_filter1d(trace, sigma=0.10 * fps, axis=0, mode='nearest')
    before = np.median(slow[:flank], axis=0)
    after = np.median(slow[-flank:], axis=0)
    excursion = np.minimum(np.linalg.norm(slow - before, axis=1), np.linalg.norm(slow - after, axis=1))
    floor = np.quantile(np.r_[excursion[:flank], excursion[-flank:]], 0.8)
    level = max(0.16, 2 * floor, 0.35 * excursion[apex])
    active = binary_closing(excursion >= level, structure=np.ones(3, dtype=bool))
    if not active[apex]:
        return None
    left = apex
    while left > flank and active[left - 1]:
        left -= 1
    right = apex
    while right < len(trace) - flank - 1 and active[right + 1]:
        right += 1
    if left <= flank or right >= len(trace) - flank - 1:
        return None
    extension = min(onset - left, right - offset)
    seconds = (right - left) / fps
    if extension < margin or seconds < 0.60:
        return None
    strength = min(1.0, extension / (0.18 * fps)) * min(1.0, seconds / 0.90)

    # A sharp motion in a different direction can be superimposed on a slower excursion.
    axis = slow[apex] - (before + after) / 2
    axis_length = np.linalg.norm(axis)
    if axis_length > 0.16:
        unit = axis / axis_length
        fast = np.median(trace[apex - 1:apex + 2], axis=0) - slow[apex]
        lateral = np.linalg.norm(fast - float(fast @ unit) * unit)
        if lateral >= max(0.20, 0.35 * axis_length):
            strength *= 0.50
    return strength, left, right


def score_context(candidate, fps, jpg, starts, ends, flow):
    start_jpg, apex, end_jpg, _, roi, _ = candidate
    roi_index = ROI_NAMES.index(roi)
    best = Evidence()
    for scale in CONTEXT_RADII_SECONDS:
        radius = round(scale * fps)
        left, right = apex - radius, apex + radius
        begin = int(np.searchsorted(jpg, left))
        end = int(np.searchsorted(jpg, right, side='right'))
        observed = jpg[begin:end]
        if len(observed) < 3 or observed[0] - left > 2 or right - observed[-1] > 2 or np.any(np.diff(observed) > 3):
            continue
        windows = np.flatnonzero((starts <= begin) & (end <= ends))
        if not len(windows):
            continue
        distances = np.minimum(begin - starts[windows], ends[windows] - end)
        window = windows[np.argmax(distances)]
        first = int(starts[window])
        vector = flow[window, roi_index, begin - first:end - first]
        if not np.isfinite(vector).all():
            continue
        axis = np.arange(int(observed[0]), int(observed[-1]) + 1)
        trace = np.column_stack([np.interp(axis, observed, component) for component in vector.T])
        envelope = long_envelope(trace, fps, apex - axis[0], start_jpg - axis[0], end_jpg - axis[0])
        if envelope and envelope[0] > best.strength:
            strength, a, b = envelope
            best = Evidence(strength, int(axis[a]), int(axis[b]), scale)
    return best


def frozen_candidates(peaks, jpg, fps, config):
    threshold = config['score_threshold']
    ranked = rank_candidates(peaks[config['low_pass_hz']], jpg, config['boundaries'], config['scoring'])
    index = index_peaks(ranked, threshold * SUPPORT_SCORE_RATIO)
    synced = [p for p in suppress(ranked, threshold) if supporting_peaks(p[1], p[4], index)]
    frame_indices = {number: i for i, number in enumerate(jpg)}
    intervals = [(frame_indices[p[0]], frame_indices[p[2]]) for p in synced]
    typed = official_predictions({'jpg': jpg, 'predictions': intervals}, fps)
    return [p for p, label in zip(synced, typed, strict=True) if label[-1] == 'micro']


def video_evidence(path, jpg, fps, configs):
    _, peaks, _ = collect_peaks(path, fps)
    with np.load(path, allow_pickle=False) as archive:
        if not np.array_equal(archive['jpg'], jpg):
            raise ValueError(f'{path}: frame mapping mismatch')
        starts, ends, flow = (archive[k] for k in ('starts', 'ends', 'flow'))
    reports = {}
    for subject, config in configs.items():
        candidates = frozen_candidates(peaks, jpg, fps, config)
        reports[subject] = [(p, score_context(p, fps, np.asarray(jpg), starts, ends, flow)) for p in candidates]
    return reports


def select(rows, threshold, weight, scale):
    return [p for p, context in rows if p[3] * (1 - weight * context.strength) >= threshold * scale]


def tune(evidence, development, truth, threshold, grid):
    base = {key: [p for p, _ in evidence[key]] for key in development}
    base_tp, _, _, _ = counts(base, truth, development, 0.5)
    best = None
    for weight, scale in grid:
        kept = {key: select(evidence[key], threshold, weight, scale) for key in development}
        tp, fp, fn, _ = counts(kept, truth, development, 0.5)
        if tp < base_tp:
            continue
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        order = (f1, -fp, -weight, -scale)
        if best is None or order > best[0]:
            best = order, dict(weight=weight, threshold_scale=scale, dev_baseline_candidates=sum(map(len, base.values())),
                               dev_baseline_tp=base_tp,
                               dev_tp=tp, dev_fp=fp, dev_fn=fn)
    return best[1]


def matching_summary(predictions, micro, macro, keys):
    row = metrics(predictions, micro, keys, 0.5)
    _, _, _, matched = counts(predictions, micro, keys, 0.5)
    hits = {(k, i) for k, i, _, _ in matched}
    overlap_fps = sum(any(2 * (min(b, ref.offset) - max(a, ref.onset) + 1) >= b - a + 1 for ref in macro[key])
                      for key in keys for i, (a, _, b, *_) in enumerate(predictions[key]) if (key, i) not in hits)
    return dict(candidates=row['tp'] + row['fp'], macro_overlap_fp=overlap_fps, **row), hits


def save_predictions(output, predictions, sequences, frames):
    ordered = {key: sorted(predictions[key], key=lambda p: (p[0], p[2])) for key in sequences}
    write_predictions(output / 'predictions.csv', ordered, sequences, frames)


def load_locked_settings(path, subjects):
    stored = json.loads(path.read_text(encoding='utf-8'))
    if stored['method_version'] != METHOD_VERSION:
        raise ValueError(f'{path}: expected settings for {METHOD_VERSION}')
    rows = [row for row in stored['settings'] if row['method'] == 'long_context']
    settings = {row['test_subject']: row for row in rows}
    if len(rows) != len(settings) or settings.keys() != subjects:
        raise ValueError(f'{path}: locked settings must cover each input subject exactly once')
    if any(row['weight'] not in PENALTY_WEIGHTS or row['threshold_scale'] != 1.0 for row in rows):
        raise ValueError(f'{path}: unsupported locked penalty parameters')
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=DEFAULT_ZIP)
    parser.add_argument('--cache', type=Path, default=DEFAULT_OUTPUT / 'window_cache')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT / METHOD_VERSION)
    parser.add_argument('--parameters', type=Path, default=ROOT / 'results' / 'summary.json',
                        help='Locked main-detector settings')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--settings', type=Path, help='Apply locked long-context settings without reading labels')
    mode.add_argument('--evaluate', action='store_true', help='Recalibrate on development subjects and evaluate')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    sequences, frames = load_jobs(args.zip)
    main_settings = json.loads(args.parameters.read_text(encoding='utf-8'))['calibrated_parameters']
    config = {row['test_subject']: row for row in main_settings}
    groups = defaultdict(list)
    for key, row in sequences.items():
        groups[row['subject_id']].append(key)
    if len(main_settings) != len(config) or config.keys() != groups.keys():
        parser.error('Main-detector settings must cover each input subject exactly once')
    if args.evaluate and len(groups) < 2:
        parser.error('Subject holdout requires at least two subjects')
    locked_settings = load_locked_settings(args.settings, groups.keys()) if args.settings else None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {}
        for key, row in sequences.items():
            subject = row['subject_id']
            configs = config if args.evaluate else {subject: config[subject]}
            jobs[key] = pool.submit(video_evidence, args.cache / f'{key}.npz', frames[key][0],
                                    float(row['clip_fps']), configs)
        per_video = {key: task.result() for key, task in jobs.items()}
    print(f'Generated two-scale evidence for {len(per_video)} videos', flush=True)
    if locked_settings is not None:
        predictions = {}
        for subject, keys in groups.items():
            params = locked_settings[subject]
            threshold = config[subject]['score_threshold']
            for key in keys:
                predictions[key] = select(per_video[key][subject], threshold, params['weight'], params['threshold_scale'])
        save_predictions(args.out, predictions, sequences, frames)
        print(f'Wrote {sum(map(len, predictions.values()))} predictions to {args.out / "predictions.csv"}')
        return

    micro = read_truth(args.zip, sequences, frames)
    macro = {key: [] for key in sequences}
    with ZipFile(args.zip) as archive:
        for row in label_rows(archive, 'long_events'):
            if row['event_type'] == 'macro':
                a, p, b = (int(row[f'{part}_jpg']) for part in ('onset', 'apex', 'offset'))
                macro[row['sequence_id']].append(Interval(row['source_row'], a, p, b))
    methods = {'baseline': {}, 'threshold_only': {}, 'long_context': {}}
    audit, settings = [], []
    for subject, held_out in groups.items():
        development = [key for key in sequences if key not in held_out]
        evidence = {key: folds[subject] for key, folds in per_video.items()}
        threshold = config[subject]['score_threshold']
        grids = {'threshold_only': [(0.0, s) for s in THRESHOLD_SCALES],
                 'long_context': [(w, 1.0) for w in PENALTY_WEIGHTS]}
        locked = {method: tune(evidence, development, micro, threshold, grid) for method, grid in grids.items()}
        settings.extend(dict(test_subject=subject, method=method, **selected) for method, selected in locked.items())
        for key in held_out:
            methods['baseline'][key] = [p for p, _ in evidence[key]]
            for method, params in locked.items():
                methods[method][key] = select(evidence[key], threshold, params['weight'], params['threshold_scale'])
            weight = locked['long_context']['weight']
            for i, ((a, apex, b, score, roi, _), context) in enumerate(evidence[key]):
                adjusted = score * (1 - weight * context.strength)
                audit.append(dict(sequence_id=key, subject_id=subject, candidate_index0=i, onset_jpg=a,
                                  apex_jpg=apex, offset_jpg=b, roi=roi, score=score, penalty_strength=context.strength,
                                  long_onset_jpg=context.start, long_offset_jpg=context.end,
                                  context_radius_seconds=context.context_seconds, adjusted_score=adjusted,
                                  base_threshold=threshold, kept=int(adjusted >= threshold)))
    rows = []
    for method, predictions in methods.items():
        for subject, keys in {'all': list(sequences), **groups}.items():
            row, _ = matching_summary(predictions, micro, macro, keys)
            rows.append(dict(method=method, subject=subject, **row))
    _, hits = matching_summary(methods['baseline'], micro, macro, list(sequences))
    for row in audit:
        key, i = row['sequence_id'], row['candidate_index0']
        a, b = row['onset_jpg'], row['offset_jpg']
        match = (key, i) in hits
        overlaps_macro = any(2 * (min(b, r.offset) - max(a, r.onset) + 1) >= b - a + 1 for r in macro[key])
        row.update(baseline_status='TP' if match else 'FP', macro_overlap=int(overlaps_macro))
    output = args.out
    save_predictions(output, methods['long_context'], sequences, frames)
    write_csv(output / 'metrics.csv', rows)
    write_csv(output / 'candidate_audit.csv', audit)
    locked_settings = dict(method_version=METHOD_VERSION, settings=settings)
    (output / 'settings.json').write_text(json.dumps(locked_settings, indent=2) + '\n', encoding='utf-8')
    print(json.dumps([row for row in rows if row['subject'] == 'all'], indent=2))


if __name__ == '__main__':
    main()
