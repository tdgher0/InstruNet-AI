"""Validate and score the bass and drums model on original and omission windows."""

import torch
from torch.utils.data import DataLoader

from ..network import TARGETS


def scores(model, data):
    model.eval()
    with torch.inference_mode():
        batches = [(model(features).sigmoid().masked_fill(quiet[:, None], 0), labels)
                   for features, labels, quiet, _ in DataLoader(data, batch_size=32)]
    return tuple(torch.cat(block) for block in zip(*batches))


def calibrate(probabilities, labels):
    cutoffs = []
    candidates = torch.arange(1, 100, dtype=torch.float32) / 100
    for column, instrument in enumerate(TARGETS):
        actual = labels[:, column]
        if not actual.any() or actual.all():
            raise ValueError(f"Validation needs active and inactive {instrument} clips.")
        predicted = probabilities[:, column, None] >= candidates
        quality = predicted[actual].float().mean(0) + (~predicted[~actual]).float().mean(0)
        cutoffs.append(float(candidates[quality.argmax()]))
    return cutoffs


def test_counts(probabilities, truth, quiet, cutoffs):
    predicted = probabilities >= torch.tensor(cutoffs)
    metrics = {}
    for column, instrument in enumerate(TARGETS):
        p, t = predicted[:, column], truth[:, column]
        counts = {"tp": p & t, "fn": ~p & t, "fp": p & ~t, "tn": ~p & ~t}
        metrics[instrument] = {
            "threshold": cutoffs[column],
            **{key: int(mask.sum()) for key, mask in counts.items()},
            "non_quiet": {key: int((mask & ~quiet).sum()) for key, mask in counts.items()},
        }
    return metrics


def test_sets(model, data, cutoffs):
    probabilities, truth = scores(model, data)
    return summarize_sets(probabilities, truth, data, cutoffs)


def summarize_sets(probabilities, truth, data, cutoffs):
    _, _, quiet, variant = data.tensors
    return {
        name: {"windows": int(mask.sum()), "counts": test_counts(
            probabilities[mask], truth[mask], quiet[mask], cutoffs,
        )}
        for name, mask in {"original": variant == 0, "stem_omission": variant != 0}.items()
        if mask.any()
    }


def select_validation_cutoffs(probabilities, truth, quiet, variants):
    candidates = torch.arange(1, 100, dtype=torch.float32) / 100
    cutoffs, objectives = [], []
    for column, instrument in enumerate(TARGETS):
        actual = truth[:, column]
        prediction = probabilities[:, column, None] >= candidates
        positives = actual & ~quiet & (variants == 0)
        negatives = ~actual & ~quiet & (variants != 0)
        if not positives.any() or not negatives.any():
            raise ValueError(f"Validation needs original positives and audible omission negatives for {instrument}.")
        recall = prediction[positives].float().mean(0)
        specificity = (~prediction[negatives]).float().mean(0)
        objective = torch.minimum(recall, specificity)
        best = max(range(len(candidates)), key=lambda i: (
            float(objective[i]), float(recall[i] + specificity[i]), -abs(i - 49),
        ))
        cutoffs.append(float(candidates[best]))
        objectives.append(float(objective[best]))
    return cutoffs, (min(objectives), sum(objectives) / len(objectives))


def promotion_result(metrics):
    reasons = []
    original = metrics["original"]["counts"]
    for target in TARGETS:
        item = original[target]["non_quiet"]
        if not item["tp"] + item["fn"] or not item["tn"] + item["fp"]:
            reasons.append(f"{target}: original mixes lack audible positive or negative support")
    reasons.append("No independent, listening-verified track-level evaluation")
    return {"eligible": False, "reasons": reasons}
