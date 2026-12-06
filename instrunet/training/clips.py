"""Train, recalibrate, or evaluate a classifier from clip manifests."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ..network import LABELS, MODEL_VERSION, THRESHOLD, classifier, load_classifier
from .clip_metrics import clip_predictions, fit_operating_points, fit_thresholds, print_scores, source_rows
from .manifest import Clips, read_manifest


def train(
    manifest: Path, checkpoint: Path, epochs: int, batch_size: int,
    min_specificity: float = 0.0, calibration_manifest: Path | None = None,
    selection: str = "loss",
) -> None:
    if min(epochs, batch_size) < 1:
        raise ValueError("Epochs and batch size must both be positive.")
    if checkpoint.exists():
        raise ValueError("Choose a new checkpoint path.")
    if not 0 <= min_specificity <= 1:
        raise ValueError("Minimum validation specificity must be between 0 and 1.")
    splits = read_manifest(manifest)
    calibration_rows = splits["validation"]
    if calibration_manifest is not None:
        calibration_rows = read_manifest(calibration_manifest, ("validation",))["validation"]
        allowed = {row.path: row for row in splits["validation"]}
        if any(allowed.get(row.path) != row for row in calibration_rows):
            raise ValueError("Calibration rows must match a subset of the training manifest's validation rows.")
    torch.manual_seed(42)
    training = DataLoader(Clips(splits["train"]), batch_size=batch_size, shuffle=True)
    validation = DataLoader(Clips(splits["validation"]), batch_size=batch_size)
    model = classifier()
    optimizer = torch.optim.AdamW(model.parameters())
    objective = nn.BCEWithLogitsLoss()
    calibration = validation if calibration_manifest is None else DataLoader(
        Clips(calibration_rows), batch_size=batch_size,
        generator=torch.Generator().manual_seed(42),
    )
    best_rank = None
    best_epoch = None
    best_state = None
    default_thresholds = dict.fromkeys(LABELS, THRESHOLD)
    for epoch in range(epochs):
        model.train()
        for features, targets, _ in training:
            optimizer.zero_grad()
            loss = objective(model(features), targets)
            loss.backward()
            optimizer.step()
        validation_loss, scores, targets = clip_predictions(model, validation, objective)
        print(f"Epoch {epoch + 1}/{epochs} | validation loss {validation_loss:.4f}")
        print_scores(scores, targets, default_thresholds)
        if not np.isfinite(validation_loss):
            continue
        rank = (-validation_loss,)
        if selection == "balanced":
            if calibration is not validation:
                _, scores, targets = clip_predictions(model, calibration, objective)
            points = fit_operating_points(scores, targets, calibration_rows, min_specificity)
            balanced = [(recall + specificity) / 2 for _, recall, specificity in points.values()]
            rank = (min(balanced), sum(balanced) / len(balanced), -validation_loss)
            for label, (threshold, recall, specificity) in points.items():
                print(f"  {label} @ {threshold:.0%} | song-average recall {recall:.3f}, specificity {specificity:.3f}")
            print(f"  Weakest balanced accuracy {rank[0]:.3f} | mean {rank[1]:.3f}")
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_epoch = epoch + 1
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
    if best_state is None:
        raise ValueError("Training failed to produce a finite validation loss.")
    model.load_state_dict(best_state)
    _, scores, targets = clip_predictions(model, calibration, objective)
    thresholds = fit_thresholds(scores, targets, calibration_rows, min_specificity)
    print(f"Selected epoch {best_epoch} by {selection} | validation results at fitted thresholds")
    print_scores(scores, targets, thresholds)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("xb") as stream:
        torch.save({
            "version": MODEL_VERSION, "weights": best_state, "thresholds": thresholds,
            "selection": {"criterion": selection, "epoch": best_epoch},
        }, stream)


def recalibrate(manifest, checkpoint, output, labels, min_specificity):
    if not 0 <= min_specificity <= 1:
        raise ValueError("Minimum validation specificity must be between 0 and 1.")
    if output.exists():
        raise ValueError("Choose a new checkpoint path.")
    rows = read_manifest(manifest, ("validation",), required_labels=labels)["validation"]
    model, _, previous, version = load_classifier(checkpoint)
    batches = DataLoader(Clips(rows), batch_size=16)
    _, scores, targets = clip_predictions(model, batches, nn.BCEWithLogitsLoss())
    thresholds = previous | fit_thresholds(scores, targets, rows, min_specificity, labels)
    print(
        f"Calibration on {len(rows)} clips from {len(source_rows(rows))} songs "
        f"| song-averaged specificity target {min_specificity:.0%}"
    )
    print("Pooled validation metrics")
    print_scores(scores, targets, thresholds)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        torch.save({"version": version, "weights": model.state_dict(), "thresholds": thresholds}, stream)


def evaluate(manifest: Path, checkpoint: Path, by_song: bool = False, labels=LABELS) -> None:
    clips = Clips(read_manifest(manifest, ("test",))["test"])
    batches = DataLoader(clips, batch_size=16)
    model, checkpoint_id, thresholds, _ = load_classifier(checkpoint)
    columns = [LABELS.index(label) for label in labels]
    objective = nn.BCEWithLogitsLoss()
    loss, scores, targets = clip_predictions(
        model, batches, lambda logits, actual: objective(logits[:, columns], actual[:, columns]),
    )
    groups = source_rows(clips.rows)
    print(f"Test model loss {loss:.4f} | {len(clips)} clips from {len(groups)} songs | checkpoint {checkpoint_id}")
    print_scores(scores, targets, thresholds, labels)
    if by_song:
        for source, indices in groups.items():
            print(f"Song {source} | {len(indices)} clips")
            print_scores(scores[indices], targets[indices], thresholds, labels)
