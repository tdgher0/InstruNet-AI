"""Compare portfolio checkpoints at a shared validation false-alarm budget."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from .network import TARGETS, load_portfolio_model
from .training.provenance import load_bound_evaluation
from .training.stem_metrics import scores, summarize_sets
from .training.stem_splits import fingerprint_tracks
from .training.stems import collect, inventory


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fit_cutoffs(probabilities, truth, quiet, variants, max_false_alarm_rate):
    grid = torch.arange(1, 1001, dtype=probabilities.dtype) / 1000
    cutoffs, summary = [], {}
    for column, target in enumerate(TARGETS):
        positive = truth[:, column] & ~quiet & (variants == 0)
        negative = ~truth[:, column] & ~quiet & (variants != 0)
        positives, negatives = int(positive.sum()), int(negative.sum())
        if not positives or not negatives:
            raise ValueError(f"Validation needs original positives and omission negatives for {target}.")
        predictions = probabilities[:, column, None] >= grid
        hits = predictions[positive].sum(dim=0)
        false_alarms = predictions[negative].sum(dim=0)
        eligible = torch.where(false_alarms <= max_false_alarm_rate * negatives)[0].tolist()
        if not eligible:
            raise ValueError(f"No threshold satisfies the validation budget for {target}.")
        best = max(eligible, key=lambda i: (int(hits[i]), -int(false_alarms[i]), i))
        cutoff = float(grid[best])
        cutoffs.append(cutoff)
        summary[target] = {
            "threshold": cutoff, "original_hits": int(hits[best]), "original_positives": positives,
            "omission_false_alarms": int(false_alarms[best]), "omission_negatives": negatives,
        }
    return cutoffs, summary


def compare(archive_path, baseline, candidate, full_track_report, false_alarm_budget):
    checkpoints = (baseline, candidate)
    loaded = [load_portfolio_model(path) for path in checkpoints]
    histories = [load_bound_evaluation(path, model[1]) for path, model in zip(checkpoints, loaded)]
    reference, contender = histories
    test_ids = reference["splits"]["test"]
    cap = reference["windows_per_song_cap"]
    if (test_ids != contender["splits"]["test"] or cap != contender["windows_per_song_cap"]
            or reference["archive_member_fingerprint"] != contender["archive_member_fingerprint"]):
        raise ValueError("The checkpoints must share the archive, clip-test split, and test window cap.")

    validation_report = read_json(full_track_report)
    if loaded[0][1] != validation_report["checkpoint_sha256"]:
        raise ValueError("The full-track calibration split must come from the baseline's report.")
    validation_ids = list(validation_report["song_results"]["validation"])
    exposed_songs = {song for history in histories for songs in history["splits"].values() for song in songs}
    if not validation_ids or exposed_songs.intersection(validation_ids):
        raise ValueError("Calibration songs must be outside both checkpoints' recorded clip splits.")
    with ZipFile(archive_path) as archive:
        tracks = inventory(archive)
        if fingerprint_tracks(tracks) != reference["archive_member_fingerprint"]:
            raise ValueError("The supplied dataset archive does not match the checkpoints' recorded archive.")
        validation = collect(archive, tracks, validation_ids, cap, include_controls=True)
        test = collect(archive, tracks, test_ids, cap, include_controls=True)
    _, _, quiet, variants = validation.tensors
    comparison = {}
    for name, (model, digest, saved_cutoffs, _), history in zip(("baseline", "candidate"), loaded, histories):
        test_probabilities, test_truth = scores(model, test)
        saved_results = summarize_sets(test_probabilities, test_truth, test, list(saved_cutoffs.values()))
        if saved_results != history["test_metrics"]:
            raise ValueError(f"The supplied archive and checkpoint do not reproduce {name} test metrics.")
        probabilities, truth = scores(model, validation)
        cutoffs, metrics = fit_cutoffs(probabilities, truth, quiet, variants, false_alarm_budget)
        comparison[name] = {
            "checkpoint_sha256": digest, "validation": metrics,
            "test": summarize_sets(test_probabilities, test_truth, test, cutoffs),
        }
    return {
        "validation_omission_false_alarm_budget": false_alarm_budget,
        "windows_per_song_cap": cap, "validation_songs": validation_ids, "test_songs": test_ids,
        "models": comparison,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("full_track_report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--false-alarm-budget", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 <= args.false_alarm_budget <= 1:
        parser.error("--false-alarm-budget must be between 0 and 1.")
    if args.output.exists():
        parser.error("Choose a new report path.")
    try:
        report = compare(args.archive, args.baseline, args.candidate, args.full_track_report,
                         args.false_alarm_budget)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
