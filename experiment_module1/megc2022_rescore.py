"""Test a contextual verifier on the MEGC 2022 candidates."""

from bisect import bisect_left
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from megc2022_spot import ROI_NAMES, counts, rank_candidates, suppress


def candidate_features(candidates, cache, threshold):
    with np.load(cache, allow_pickle=False) as data:
        jpg, starts, ends, flow = (data[key] for key in ("jpg", "starts", "ends", "flow"))
    rows = []
    for first, peak, last, score, roi, _ in candidates:
        onset, center, offset = (bisect_left(jpg, number) for number in (first, peak, last))
        cover = np.flatnonzero((starts <= center) & (ends > center))
        distance = np.minimum(center - starts[cover], ends[cover] - center - 1)
        window = cover[np.argmax(distance)]
        start, end = starts[window], ends[window]
        vectors = flow[window, :, :end - start].astype(np.float64)
        radius = 12
        left = slice(max(0, onset - start - radius), max(1, onset - start + 1))
        right = slice(min(end - start - 1, offset - start), min(end - start, offset - start + radius + 1))
        before = np.median(vectors[:, left], axis=1)
        after = np.median(vectors[:, right], axis=1)
        apex = np.median(vectors[:, max(0, center - start - 1):center - start + 2], axis=1)
        relative = np.minimum(np.linalg.norm(apex - before, axis=1), np.linalg.norm(apex - after, axis=1))
        shift = np.linalg.norm(after - before, axis=1)
        brow_left = float(np.max(relative[:3]))
        brow_right = float(np.max(relative[3:6]))
        mouth = float(np.max(relative[6:11]))
        nose = float(np.max(relative[11:]))
        activated = relative[ROI_NAMES.index(roi)]
        groups = np.array([brow_left, brow_right, mouth, nose])
        regional_ratio = groups / (np.max(groups) + 0.1)
        persistence = shift / (relative + 0.2)
        synchrony = min(brow_left, brow_right) / (max(brow_left, brow_right) + 0.1)
        rows.append(np.r_[
            np.log(score / threshold), np.log1p(activated), regional_ratio, synchrony,
            np.median(persistence[:6]), np.median(persistence[6:11]), np.median(persistence[11:]),
            np.mean(relative >= 0.5 * np.max(relative)), last - first + 1,
            float(roi.startswith(("left_brow", "right_brow"))), float(roi.startswith("nose")),
        ])
    return np.asarray(rows).reshape(-1, 14)


def targets(candidates, reference):
    labels = []
    for start, _, end, *_ in candidates:
        overlaps = [max(0, min(end, ref.offset) - max(start, ref.onset) + 1)
                    / (max(end, ref.offset) - min(start, ref.onset) + 1) for ref in reference]
        labels.append(max(overlaps, default=0.0) >= 0.5)
    return labels


def filtered(candidates, scores, threshold):
    return [(*p[:3], float(score), *p[4:]) for p, score in zip(candidates, scores, strict=True)
            if score >= threshold]


def rescore(extracted, frames, caches, groups, truth, settings):
    predictions = {}
    parameters = []
    for row in settings:
        subject = row["test_subject"]
        test = groups[subject]
        train = [key for key in frames if key not in test]
        baseline_threshold = row["score_threshold"]
        candidates = {
            key: suppress(rank_candidates(
                extracted[key][1][row["low_pass_hz"]], frames[key][0],
                row["boundaries"], row["scoring"]), 0.50 * baseline_threshold)
            for key in frames
        }
        features = {key: candidate_features(candidates[key], caches[key], baseline_threshold) for key in frames}
        fitted = make_pipeline(StandardScaler(), LogisticRegression(C=0.08, class_weight="balanced"))
        x = np.concatenate([features[key] for key in train])
        y = np.concatenate([targets(candidates[key], truth[key]) for key in train]).astype(int)
        fold_group = np.repeat(train, [len(candidates[key]) for key in train])
        splitter = GroupKFold(n_splits=3)
        splits = list(splitter.split(x, y, fold_group))
        if all(np.unique(y[training]).size == 2 for training, _ in splits):
            with threadpool_limits(limits=1):
                validation = cross_val_predict(fitted, x, y, cv=splits, method="decision_function")
                fitted.fit(x, y)
            balances = (0.0, 0.25, 0.5, 1.0)
        else:
            validation = np.zeros(len(x))
            balances = (0.0,)
        stops = np.cumsum([len(candidates[key]) for key in train])[:-1]
        deviations = dict(zip(train, np.split(validation, stops), strict=True))
        best = ((-1.0, 0, 0), 0.0, 0.0)
        for weight, cutoff in product(balances, (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8)):
            validation_preds = {
                key: filtered(candidates[key], features[key][:, 0] + weight * deviations[key], cutoff)
                for key in train
            }
            tp, fp, fn, _ = counts(validation_preds, truth, train, 0.5)
            rank = (2 * tp / max(1, 2 * tp + fp + fn), tp, -fp)
            if rank > best[0]:
                best = rank, weight, cutoff
        dev, weight, cutoff = best
        predictions.update({
            key: filtered(candidates[key],
                          features[key][:, 0] + weight * fitted.decision_function(features[key])
                          if weight and len(features[key]) else features[key][:, 0],
                          cutoff)
            for key in test
        })
        parameters.append(dict(test_subject=subject, weight=weight, cutoff=cutoff, development_f1=dev[0]))
    return predictions, parameters
