"""Filter completed micro-expression predictions using independent ROI-group peaks."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from evaluation import write_csv
from megc2022_spot import (
    DEFAULT_OUTPUT, DEFAULT_ZIP, METRIC_IOUS, PREDICTION_FIELDS, ROI_NAMES,
    collect_peaks, load_jobs, metrics, rank_candidates, read_truth,
)


GROUP_NAMES = ('left_brow', 'right_brow', 'mouth', 'nose_side')
ROI_GROUPS = dict(zip(ROI_NAMES, (0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3), strict=True))
MAX_LAG = 3
SUPPORT_SCORE_RATIO = 0.50
METHOD = 'synchrony_hard_filter'
AUDIT_FIELDS = (*PREDICTION_FIELDS, 'kept', 'support_score_threshold', 'support_group_count',
                'support_groups', 'strongest_support_roi', 'strongest_support_apex_jpg',
                'strongest_support_lag_jpg', 'strongest_support_score')


@dataclass(frozen=True)
class Peak:
    frame: int
    score: float
    roi: str


def index_peaks(ranked, score_threshold):
    """Index qualifying peaks before the full prediction threshold and suppression."""
    index = defaultdict(dict)
    for _, apex, _, score, roi, _ in ranked:
        if score < score_threshold:
            continue
        group = ROI_GROUPS[roi]
        prior = index[apex].get(group)
        if prior is None or (-score, roi) < (-prior.score, prior.roi):
            index[apex][group] = Peak(apex, score, roi)
    return index


def supporting_peaks(apex, roi, index):
    """Return the strongest eligible peak in each group other than the anchor's."""
    anchor_group = ROI_GROUPS[roi]
    best = {}
    for frame in range(apex - MAX_LAG, apex + MAX_LAG + 1):
        for group, peak in index.get(frame, {}).items():
            if group == anchor_group:
                continue
            priority = (-peak.score, abs(frame - apex), frame, peak.roi)
            if group not in best or priority < best[group][0]:
                best[group] = (priority, peak)
    return {group: value[1] for group, value in sorted(best.items(), key=lambda pair: pair[1][0])}


def read_predictions(path, sequences, frames):
    frame_indices = {key: {frame: i for i, frame in enumerate(data[0])} for key, data in frames.items()}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(PREDICTION_FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError(f'{path}: expected the calibrated prediction CSV schema')
        for row in reader:
            try:
                key = row['sequence_id']
                jpg = [int(row[f'{which}_jpg']) for which in ('onset', 'apex', 'offset')]
                indices = [int(row[f'video_{which}_index0']) for which in ('onset', 'apex', 'offset')]
                if (indices != [frame_indices[key][frame] for frame in jpg] or jpg != sorted(jpg)
                        or row['subject_id'] != sequences[key]['subject_id'] or row['roi'] not in ROI_GROUPS
                        or row['event_type'] != 'micro' or not isfinite(float(row['score']))):
                    raise ValueError('inconsistent prediction')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{reader.line_num}: invalid micro-expression prediction') from exc
            yield {field: row[field] for field in PREDICTION_FIELDS}


def candidate_index(cache, frame_numbers, fps, config):
    with np.load(cache, allow_pickle=False) as data:
        if not np.array_equal(data['jpg'], frame_numbers):
            raise ValueError(f'{cache}: cached frame mapping does not match the ZIP')
    _, peaks, _ = collect_peaks(cache, fps)
    ranked = rank_candidates(peaks[config['low_pass_hz']], frame_numbers, config['boundaries'], config['scoring'])
    return index_peaks(ranked, config['score_threshold'] * SUPPORT_SCORE_RATIO)


def filter_predictions(rows, indices, config):
    kept = []
    audit = []
    for row in rows:
        apex = int(row['apex_jpg'])
        support = supporting_peaks(apex, row['roi'], indices[row['sequence_id']])
        strongest = next(iter(support.values()), None)
        record = dict(row, kept=int(bool(support)), support_group_count=len(support),
                      support_score_threshold=config[row['subject_id']]['score_threshold'] * SUPPORT_SCORE_RATIO,
                      support_groups='|'.join(GROUP_NAMES[group] for group in sorted(support)))
        if strongest:
            record.update(strongest_support_roi=strongest.roi, strongest_support_apex_jpg=strongest.frame,
                          strongest_support_lag_jpg=strongest.frame - apex, strongest_support_score=strongest.score)
            kept.append(row)
        audit.append(record)
    return kept, audit


def evaluate(original, kept, dataset, sequences, frames):
    truth = read_truth(dataset, sequences, frames)
    groups = defaultdict(list)
    for key, row in sequences.items():
        groups[row['subject_id']].append(key)
    result = []
    for method, rows in (('calibrated_loso', original), (METHOD, kept)):
        predictions = {key: [] for key in sequences}
        for row in rows:
            interval = tuple(int(row[f'{part}_jpg']) for part in ('onset', 'apex', 'offset'))
            predictions[row['sequence_id']].append(interval)
        result.extend(dict(method=method, subject=subject, **metrics(predictions, truth, keys, threshold))
                      for subject, keys in {'all': list(sequences), **groups}.items()
                      for threshold in METRIC_IOUS)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=DEFAULT_ZIP)
    parser.add_argument('--cache', type=Path, default=DEFAULT_OUTPUT / 'window_cache')
    parser.add_argument('--out', type=Path, default=DEFAULT_OUTPUT / METHOD)
    parser.add_argument('--parameters', type=Path, required=True, help='Locked main-detector summary.json')
    parser.add_argument('--predictions', type=Path, required=True, help='CSV from the locked main detector')
    parser.add_argument('--evaluate', action='store_true', help='Also read labels and compute temporal IoU metrics')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    predictions_path = args.out / f'{METHOD}_predictions.csv'
    audit_path = args.out / 'support_audit.csv'
    metrics_path = args.out / 'metrics.csv'
    if args.predictions.resolve() in {path.resolve() for path in (predictions_path, audit_path, metrics_path)}:
        parser.error('Choose an output directory that does not overwrite the input predictions')

    sequences, frames = load_jobs(args.zip)
    settings = json.loads(args.parameters.read_text(encoding='utf-8'))['calibrated_parameters']
    config = {row['test_subject']: row for row in settings}
    if len(config) != len(settings) or {row['subject_id'] for row in sequences.values()} != config.keys():
        parser.error('Locked settings must cover each subject exactly once')
    original = list(read_predictions(args.predictions, sequences, frames))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {key: pool.submit(candidate_index, args.cache / f'{key}.npz', frames[key][0],
                                 float(sequences[key]['clip_fps']), config[sequences[key]['subject_id']])
                for key in dict.fromkeys(row['sequence_id'] for row in original)}
        indices = {key: task.result() for key, task in jobs.items()}
    kept, audit = filter_predictions(original, indices, config)
    write_csv(predictions_path, kept, PREDICTION_FIELDS)
    write_csv(audit_path, audit, AUDIT_FIELDS)
    print(f'Kept {len(kept)}/{len(original)} predictions')
    if args.evaluate:
        result = evaluate(original, kept, args.zip, sequences, frames)
        write_csv(metrics_path, result)
        print(json.dumps([row for row in result if row['subject'] == 'all' and row['tiou'] == 0.5], indent=2))


if __name__ == '__main__':
    main()
