"""Clip scoring and song-aware threshold selection."""

from collections import defaultdict

import torch

from ..network import LABELS


def clip_predictions(model, batches, objective):
    model.eval()
    loss = 0.0
    scores, targets = [], []
    with torch.inference_mode():
        for features, labels, quiet in batches:
            logits = model(features)
            loss += objective(logits, labels).item() * len(labels)
            scores.append(logits.sigmoid().masked_fill(quiet[:, None], 0.0))
            targets.append(labels.bool())
    return loss / len(batches.dataset), torch.cat(scores), torch.cat(targets)


def source_rows(rows):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row.source].append(index)
    return groups


class OperatingPointUnavailable(ValueError):
    """The supplied validation targets cannot be met by any candidate cutoff."""


def fit_operating_points(scores, targets, rows, min_specificity: float = 0.0, labels=LABELS,
                         min_recall: float = 0.0):
    # Prefer cutoffs near 50% when validation balanced accuracy is tied.
    candidates = torch.tensor(
        sorted(range(1, 101), key=lambda value: abs(value - 50)), dtype=torch.float64
    ) / 100
    groups = source_rows(rows)
    points = {}
    for label in labels:
        column = LABELS.index(label)
        actual = targets[:, column]
        predicted = scores[:, column, None] >= candidates
        recalls, specificities = [], []
        for indices in groups.values():
            song_targets, decisions = actual[indices], predicted[indices]
            if song_targets.any():
                recalls.append(decisions[song_targets].float().mean(dim=0))
            if (~song_targets).any():
                specificities.append((~decisions[~song_targets]).float().mean(dim=0))
        if not recalls or not specificities:
            raise ValueError(f"Calibration needs both positive and negative clips for {label}.")
        recall = torch.stack(recalls).mean(dim=0)
        specificity = torch.stack(specificities).mean(dim=0)
        eligible = (specificity >= min_specificity) & (recall >= min_recall)
        if not eligible.any():
            raise OperatingPointUnavailable(
                f"No cutoff meets the validation recall and specificity targets for {label}."
            )
        best = (recall + specificity).masked_fill(~eligible, -1).argmax()
        points[label] = (round(candidates[best].item(), 2), recall[best].item(), specificity[best].item())
    return points


def fit_thresholds(scores, targets, rows, min_specificity: float = 0.0, labels=LABELS):
    points = fit_operating_points(scores, targets, rows, min_specificity, labels)
    return {label: point[0] for label, point in points.items()}


def print_scores(scores, targets, thresholds, labels=LABELS):
    for label in labels:
        column = LABELS.index(label)
        actual = targets[:, column]
        predicted = scores[:, column].double() >= thresholds[label]
        tp = int((predicted & actual).sum())
        fp = int((predicted & ~actual).sum())
        fn = int((~predicted & actual).sum())
        tn = int((~predicted & ~actual).sum())
        precision = f"{tp / (tp + fp):.3f}" if tp + fp else "undefined"
        recall = f"{tp / (tp + fn):.3f}" if tp + fn else "undefined"
        specificity = f"{tn / (tn + fp):.3f}" if tn + fp else "undefined"
        print(
            f"  {label} @ {thresholds[label]:.0%}: precision {precision}, recall {recall}, "
            f"specificity {specificity} | TP {tp}, FP {fp}, FN {fn}, TN {tn}"
        )
