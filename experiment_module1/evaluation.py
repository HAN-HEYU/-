"""Shared frame-interval matching and CSV output for the handoff detector."""

import csv
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Interval:
    id: str
    onset: int
    apex: int | None
    offset: int


def interval_iou(candidate, annotation):
    intersection = min(candidate.offset, annotation.offset) - max(candidate.onset, annotation.onset) + 1
    if intersection <= 0:
        return 0.0
    union = max(candidate.offset, annotation.offset) - min(candidate.onset, annotation.onset) + 1
    return intersection / union


def match_intervals(candidates, annotations, threshold):
    if not candidates or not annotations:
        return []
    iou = np.array([[interval_iou(c, a) for a in annotations] for c in candidates])
    qualifies = iou >= threshold
    # A new qualifying match outweighs any possible change in summed IoU.
    weights = np.where(qualifies, min(iou.shape) + 1 + iou, 0.0)
    candidate_ids, annotation_ids = linear_sum_assignment(weights, maximize=True)
    return [
        (i, j, float(iou[i, j]))
        for i, j in zip(candidate_ids, annotation_ids, strict=True) if qualifies[i, j]
    ]


def write_csv(path, rows, fields=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(fields or [key for row in rows for key in row]))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
