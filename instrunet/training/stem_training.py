"""Train and save a bass and drums candidate with its evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from torch import nn
from torch.utils.data import DataLoader

from ..network import TARGETS, load_portfolio_model, portfolio_model
from .provenance import checkpoint_sha256, load_bound_evaluation
from .stem_metrics import calibrate, promotion_result, scores, select_validation_cutoffs, test_sets
from .stem_splits import fingerprint_tracks, recorded_splits, split_songs
from .stems import BASS_GAINS, STEM_TO_MIX_RMS, collect, inventory


def prototype(archive_path, output, song_limit, maximum, epochs, include_controls=False, baseline=None,
              reserved_full_tracks=None, train_windows=None, augment_quiet_bass=False, splits_from=None):
    if output.exists():
        raise ValueError("Choose a new output directory.")
    if min(maximum, epochs) < 1 or song_limit is not None and song_limit < 6:
        raise ValueError("Use at least six songs and positive window and epoch counts.")
    if baseline is not None and not include_controls:
        raise ValueError("Baseline comparison requires --stem-omission.")
    if reserved_full_tracks is not None and (baseline is None or song_limit is not None):
        raise ValueError("--reserve-full-tracks requires --baseline and uses the full archive.")
    if train_windows is not None and train_windows < 1:
        raise ValueError("--train-windows must be positive.")
    if splits_from is not None and any(option is not None for option in (song_limit, baseline, reserved_full_tracks)):
        raise ValueError("--splits-from cannot be combined with --songs, --baseline, or --reserve-full-tracks.")
    recorded = json.loads(splits_from.read_text(encoding="utf-8")) if splits_from is not None else None
    provenance = None
    reference_id = None
    if baseline is not None:
        reference_model, reference_id, reference_cutoffs, _ = load_portfolio_model(baseline)
        provenance = load_bound_evaluation(baseline, reference_id)
    with ZipFile(archive_path) as archive:
        tracks = inventory(archive)
        fingerprint = fingerprint_tracks(tracks)
        if recorded is not None:
            splits = recorded_splits(tracks, fingerprint, recorded, maximum)
        else:
            splits, reserved_ids = split_songs(
                tracks, song_limit, fingerprint, provenance, maximum, reserved_full_tracks, reference_id,
            )
        datasets = {}
        for split, songs in splits.items():
            print(f"Preparing {split}: {len(songs)} songs.", flush=True)
            cap = train_windows if split == "train" and train_windows is not None else maximum
            datasets[split] = collect(archive, tracks, songs, cap, include_controls,
                                      augment_quiet_bass=augment_quiet_bass and split == "train")

    training = datasets["train"]
    model, cutoffs, best_epoch = fit_model(training, datasets["validation"], epochs, include_controls)
    metrics = test_sets(model, datasets["test"], cutoffs)
    comparison = None
    if provenance is not None:
        comparison = test_sets(reference_model, datasets["test"], list(reference_cutoffs.values()))
    result = {"archive_member_fingerprint": fingerprint, "splits": splits,
              "windows_per_song_cap": maximum, "epochs": epochs, "selected_epoch": best_epoch, "seed": 42,
              "stem_to_mix_rms_floor": STEM_TO_MIX_RMS, "test_metrics": metrics,
              "baseline_test_metrics": comparison, "promotion": promotion_result(metrics)}
    if provenance is not None:
        result["baseline_checkpoint_sha256"] = reference_id
        result["baseline_splits"] = provenance["splits"]
    if recorded is not None and "baseline_splits" in recorded:
        result["baseline_splits"] = recorded["baseline_splits"]
    if reserved_full_tracks is not None:
        result["reserved_full_track_songs"] = sorted(reserved_ids)
    if train_windows is not None:
        result["training_windows_per_song_cap"] = train_windows
    if augment_quiet_bass:
        result["quiet_bass_augmentation"] = {
            "tested_gains": BASS_GAINS,
            "training_windows": int((training.tensors[3] == len(TARGETS) + 1).sum()),
        }
    write_candidate(output, model, cutoffs, result)
    print(json.dumps({"candidate": metrics, "baseline": comparison}, indent=2))


def write_candidate(output, model, cutoffs, result):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "candidate"
        staging.mkdir()
        checkpoint = staging / "model.pt"
        torch.save({"weights": model.state_dict(), "labels": TARGETS, "thresholds": cutoffs,
                    "model_version": 1}, checkpoint)
        report = {**result, "checkpoint_sha256": checkpoint_sha256(checkpoint)}
        (staging / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        staging.rename(output)


def fit_model(training, validation_data, epochs, include_controls):
    torch.manual_seed(42)
    model = portfolio_model()
    labels = training.tensors[1]
    if any(not column.any() or column.all() for column in labels.T):
        raise ValueError("Training needs active and inactive examples of both instruments.")
    objective = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    best_state, best_rank, best_epoch = None, None, None
    loader = DataLoader(training, batch_size=32 if include_controls else 16, shuffle=True)
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for features, labels, _, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(features), labels.float())
            if not torch.isfinite(loss):
                raise ValueError("Training produced a non-finite loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running += loss.item() * len(labels)
        schedule.step()
        print(f"Epoch {epoch + 1}/{epochs} | training loss {running / len(training):.4f}", flush=True)
        if include_controls:
            validation, truth = scores(model, validation_data)
            _, _, quiet, variants = validation_data.tensors
            cutoffs, rank = select_validation_cutoffs(validation, truth, quiet, variants)
            print(f"  weakest validation recall/specificity {rank[0]:.3f}", flush=True)
            if best_rank is None or rank > best_rank:
                best_rank, best_epoch = rank, epoch + 1
                best_state = ({key: value.clone() for key, value in model.state_dict().items()}, cutoffs)
    if best_state is None:
        validation, truth = scores(model, validation_data)
        cutoffs = calibrate(validation, truth)
        best_epoch = epochs
    else:
        weights, cutoffs = best_state
        model.load_state_dict(weights)
        print(f"Selected epoch {best_epoch} on validation.", flush=True)
    return model, cutoffs, best_epoch
