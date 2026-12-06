"""Apply explicit release criteria to clip and full-track predictions."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .inference import analyze_track
from .network import LABELS, TARGETS, load_classifier, load_portfolio_model
from .training.clip_metrics import clip_predictions
from .training.manifest import Clips, read_manifest


def check_release(
    clip_manifest: Path, track_manifest: Path, checkpoint: Path,
    min_recall: float, min_specificity: float, min_tracks_per_class: int,
    bass_drums: bool = False,
) -> bool:
    if not all(0 <= rate <= 1 for rate in (min_recall, min_specificity)):
        raise ValueError("Recall and specificity targets must be between 0 and 1.")
    if min_tracks_per_class < 1:
        raise ValueError("At least one track per positive and negative class is required.")
    clips = read_manifest(clip_manifest, ("test",))["test"]
    tracks = read_manifest(track_manifest, ("test",))["test"]
    track_sources = {row.source for row in tracks}
    if len(track_sources) != len(tracks):
        raise ValueError("Provide one full track per source in the track manifest.")
    if track_sources != {row.source for row in clips}:
        raise ValueError("The clip and track manifests must cover the same sources.")
    if {row.path for row in clips} & {row.path for row in tracks}:
        raise ValueError("The track manifest must point to original audio, separate from the prepared clips.")
    track_labels = {row.source: row.labels for row in tracks}
    if any(not row.labels <= track_labels[row.source] for row in clips):
        raise ValueError("A clip has labels missing from its full track.")

    labels = TARGETS if bass_drums else LABELS
    if any(not row.labels <= set(labels) for row in clips + tracks):
        raise ValueError("Manifest contains labels outside this model's scope.")
    loader = load_portfolio_model if bass_drums else load_classifier
    model, checkpoint_id, thresholds, version = loader(checkpoint)
    batches = DataLoader(Clips(clips), batch_size=16)
    columns = [LABELS.index(label) for label in labels]
    objective = nn.BCEWithLogitsLoss()
    _, clip_scores, clip_targets = clip_predictions(
        model, batches, lambda logits, actual: objective(logits, actual[:, columns]),
    )
    clip_targets = clip_targets[:, columns]
    clip_decisions = clip_scores.double() >= torch.tensor(
        [thresholds[label] for label in labels], dtype=torch.float64
    )
    track_decisions, track_targets = [], []
    for track in tracks:
        report = analyze_track(track.path, model, checkpoint_id, thresholds, version, labels=labels)
        track_decisions.append([report["instruments"][label]["present"] for label in labels])
        track_targets.append([label in track.labels for label in labels])

    print(f"Checkpoint {checkpoint_id} | {len(clips)} clips | {len(tracks)} full tracks")
    print(f"Targets: recall {min_recall:.0%}, specificity {min_specificity:.0%}, "
          f"{min_tracks_per_class} positive and negative tracks per instrument")
    passed = True
    for name, decisions, targets, minimum in (
        ("Clip", clip_decisions, clip_targets, 1),
        ("Track", torch.tensor(track_decisions), torch.tensor(track_targets), min_tracks_per_class),
    ):
        print(f"{name} level")
        for column, label in enumerate(labels):
            actual = targets[:, column]
            predicted = decisions[:, column]
            positives = int(actual.sum())
            negatives = len(actual) - positives
            tp = int((actual & predicted).sum())
            tn = int((~actual & ~predicted).sum())
            recall = tp / positives if positives else None
            specificity = tn / negatives if negatives else None
            enough = min(positives, negatives) >= minimum
            meets_rates = (recall is not None and recall >= min_recall
                           and specificity is not None and specificity >= min_specificity)
            status = "INSUFFICIENT" if not enough else "PASS" if meets_rates else "FAIL"
            passed &= status == "PASS"
            print(f"  {label}: {status} | detected {tp}/{positives} active, "
                  f"rejected {tn}/{negatives} inactive")
    print("Release gate: PASS" if passed else "Release gate: NOT PASSED")
    return passed
