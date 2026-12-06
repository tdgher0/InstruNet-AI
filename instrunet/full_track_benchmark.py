"""Compare track-level rules on fresh SDXDB23_Bleeding songs."""

import argparse
import json
from pathlib import Path
import random
from zipfile import ZipFile

import numpy as np

from .audio import QUIET_RMS, is_quiet, windows
from .inference import score_windows
from .network import TARGETS, load_portfolio_model
from .training.provenance import load_bound_evaluation
from .training.stem_splits import fingerprint_tracks
from .training.stems import STEM_TO_MIX_RMS, inventory, reconstructed_audio


def longest_run(flags, max_gap=0):
    longest = current = 0
    previous = None
    for index, flag in enumerate(flags):
        if flag:
            if previous is None or index - previous > max_gap + 1:
                current = 0
            current += 1
            longest = max(longest, current)
            previous = index
    return longest


def score_track(audio, model):
    values = [scores for _, _, _, scores in score_windows(audio, model, TARGETS)]
    return np.asarray(values, dtype=np.float32)


def score_song(archive, stems, model, thresholds):
    mixture, targets = reconstructed_audio(archive, stems)
    originals = score_track(mixture, model)
    floors = np.asarray([
        max(QUIET_RMS, STEM_TO_MIX_RMS * float(np.sqrt(np.mean(clip ** 2))))
        for _, _, clip in windows(mixture)
    ])
    audible = np.asarray([not is_quiet(clip) for _, _, clip in windows(mixture)])
    results = {}
    for column, (name, stem) in enumerate(zip(TARGETS, targets)):
        stem_rms = np.asarray([np.sqrt(np.mean(clip ** 2)) for _, _, clip in windows(stem)])
        omitted = mixture - stem
        omission_scores = score_track(omitted, model)[:, column]
        original_flags = originals[:, column] >= thresholds[name]
        omission_flags = omission_scores >= thresholds[name]
        results[name] = {
            "positive": bool(np.any(audible & (stem_rms >= floors))),
            "original_run": longest_run(original_flags),
            "omission_run": longest_run(omission_flags),
            "gap_runs": {
                str(gap): {"original": longest_run(original_flags, gap),
                           "omission": longest_run(omission_flags, gap)}
                for gap in (1, 2)
            },
        }
    return results


def counts(songs, target, run, gap=0):
    rows = [song[target] for song in songs]
    positives = [row for row in rows if row["positive"]]
    negatives = [row for row in rows if not row["positive"]]

    def detected(row, kind):
        length = row["gap_runs"][str(gap)][kind] if gap else row[f"{kind}_run"]
        return length >= run

    return {
        "original_hits": sum(detected(row, "original") for row in positives),
        "original_positives": len(positives),
        "original_false_alarms": sum(detected(row, "original") for row in negatives),
        "original_negatives": len(negatives),
        "omission_false_alarms": sum(detected(row, "omission") for row in rows),
        "omissions": len(rows),
    }


def validation_rank(metrics, run):
    recall = metrics["original_hits"] / metrics["original_positives"]
    specificity = 1 - metrics["omission_false_alarms"] / metrics["omissions"]
    return min(recall, specificity), recall + specificity, -run


def benchmark(archive_path, checkpoint, output, songs_per_split):
    model, digest, thresholds, _ = load_portfolio_model(checkpoint)
    provenance = load_bound_evaluation(checkpoint, digest)
    used = {song for key in ("splits", "baseline_splits")
            for ids in provenance.get(key, {}).values() for song in ids}
    with ZipFile(archive_path) as archive:
        tracks = inventory(archive)
        if fingerprint_tracks(tracks) != provenance["archive_member_fingerprint"]:
            raise ValueError("The supplied dataset archive does not match the checkpoint's recorded archive.")
        fresh = sorted(set(tracks) - used)
        random.Random(2026).shuffle(fresh)
        if songs_per_split < 1 or len(fresh) < 2 * songs_per_split:
            raise ValueError("Choose a positive split size with enough fresh songs.")
        splits = {"validation": fresh[:songs_per_split], "test": fresh[songs_per_split:2*songs_per_split]}
        records = {}
        for split, song_ids in splits.items():
            records[split] = {}
            for index, song in enumerate(song_ids, 1):
                print(f"{split}: scoring track {index}/{songs_per_split}", flush=True)
                records[split][song] = score_song(archive, tracks[song], model, thresholds)
    metrics = {}
    for target in TARGETS:
        validation_songs = records["validation"].values()
        test_songs = records["test"].values()
        validation = {run: counts(validation_songs, target, run)
                      for run in (2, 3, 5, 8, 12)}
        if not validation[2]["original_positives"]:
            raise ValueError(f"Validation has no labeled positive original songs for {target}.")
        selected = max(validation, key=lambda run: validation_rank(validation[run], run))
        gap_validation = {(gap, run): counts(validation_songs, target, run, gap)
                          for gap in (1, 2) for run in (3, 5, 8, 12, 16, 20)}
        gap, gap_run = max(gap_validation, key=lambda option: (
            validation_rank(gap_validation[option], option[1]), -option[0],
        ))
        metrics[target] = {
            "validation": {1: counts(validation_songs, target, 1), **validation},
            "selected_consecutive_windows": selected,
            "test_any_window": counts(test_songs, target, 1),
            "test_consecutive_windows": counts(test_songs, target, selected),
            "gap_validation": [
                {"max_gap": width, "minimum_hits": run, **result}
                for (width, run), result in gap_validation.items()
            ],
            "selected_gap_rule": {"max_gap": gap, "minimum_hits": gap_run},
            "test_gap_rule": counts(test_songs, target, gap_run, gap),
        }
    report = {"checkpoint_sha256": digest, "thresholds": thresholds, "song_results": records, "metrics": metrics}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--songs-per-split", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path.")
    try:
        benchmark(args.archive, args.checkpoint, args.output, args.songs_per_split)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
