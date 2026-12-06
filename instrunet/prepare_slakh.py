"""Prepare labeled two-second clips from an extracted BabySlakh archive."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import yaml

from .network import LABELS
from .training.manifest import read_manifest


def read_chunk(audio, start: int, length: int) -> np.ndarray:
    audio.seek(start)
    return audio.read(length, dtype="float32", always_2d=True).mean(axis=1)


def track_clips(track, source, split, destination, max_windows, include_controls=True,
                piano_guitar_variants=False):
    metadata = yaml.safe_load(track.read_text(encoding="utf-8"))
    with ExitStack() as opened:
        mix = opened.enter_context(sf.SoundFile(track.parent / "mix.wav"))
        length = 2 * mix.samplerate
        window_count = mix.frames // length
        stems = {label: [] for label in LABELS}
        for name, stem in metadata["stems"].items():
            label = "drums" if stem.get("is_drum") else stem["inst_class"].lower()
            if label in stems:
                path = track.parent / "stems" / f"{name}.wav"
                if not path.is_file():
                    continue
                audio = opened.enter_context(sf.SoundFile(path))
                if (audio.samplerate, audio.frames) != (mix.samplerate, mix.frames):
                    raise ValueError(f"Stem does not match the mix: {path}")
                stems[label].append(audio)
        if not any(stems.values()):
            raise ValueError(f"No target stems found in {track.parent.name}.")
        if window_count == 0:
            return
        selected_count = window_count if max_windows is None else min(max_windows, window_count)
        selected = np.linspace(0, window_count - 1, selected_count, dtype=int)
        for position, index in enumerate(selected):
            start = int(index) * length
            original = read_chunk(mix, start, length)
            signals = {}
            for label, parts in stems.items():
                signal = sum((read_chunk(part, start, length) for part in parts), np.zeros_like(original))
                if np.sqrt(np.mean(signal ** 2)) >= 0.001:
                    signals[label] = signal
            if np.sqrt(np.mean(original ** 2)) < 0.001:
                continue
            variants = [("mix", original, tuple(signals))]
            if include_controls and split != "test" and len(signals) >= 2:
                active = tuple(signals)
                kept = active[position % len(active)]
                removed = sum(signal for label, signal in signals.items() if label != kept)
                submix = np.clip(original - removed, -1, 1)
                variants.append((f"keep-{kept}", submix, (kept,)))
            if include_controls and len(signals) >= 2:
                for label, signal in signals.items():
                    submix = np.clip(original - signal, -1, 1)
                    remaining = tuple(key for key in signals if key != label)
                    variants.append((f"without-{label}", submix, remaining))
            if piano_guitar_variants and split == "train" and {"piano", "guitar"} <= signals.keys():
                background = original - signals["piano"] - signals["guitar"]
                if np.sqrt(np.mean(background ** 2)) >= 0.001:
                    other_labels = tuple(label for label in signals if label not in {"piano", "guitar"})
                    gain = (0.5, 0.75, 1.25)[position % 3]
                    variants.extend([
                        ("contrast-neither", background, other_labels),
                        ("contrast-piano", background + gain * signals["piano"], (*other_labels, "piano")),
                        ("contrast-guitar", background + gain * signals["guitar"], (*other_labels, "guitar")),
                    ])
            for variant, samples, labels in variants:
                relative = f"clips/{track.parent.name}-{index:04d}-{variant}.wav"
                sf.write(destination / relative, np.clip(samples, -1, 1), mix.samplerate)
                yield relative, source, split, "|".join(labels)


def manifest_sources(manifests):
    sources = set()
    for manifest in manifests:
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if "source_id" not in (reader.fieldnames or []):
                raise ValueError(f"Missing source_id column: {manifest}")
            for row in reader:
                source = (row["source_id"] or "").strip()
                if not source:
                    raise ValueError(f"Missing source_id on row {reader.line_num}: {manifest}")
                sources.add(source)
    return sources


def prepare(
    root: Path, output: Path, max_windows: int, exclude_test_manifests=(),
    holdout_songs: int | None = None, all_original_test: bool = False,
    exclude_source_manifests=(), piano_guitar_variants: bool = False,
) -> None:
    if not 1 <= max_windows <= 500:
        raise ValueError("Choose between 1 and 500 windows per track.")
    if output.exists():
        raise ValueError("Choose a new output directory.")
    excluded_sources = manifest_sources(exclude_source_manifests)
    groups = {}
    for path in sorted(root.rglob("metadata.yaml")):
        if (path.parent / "mix.wav").is_file():
            source = yaml.safe_load(path.read_text(encoding="utf-8"))["UUID"]
            if source not in excluded_sources:
                groups.setdefault(source, []).append(path)
    if len(groups) < 3:
        raise ValueError("At least three unique songs are needed for three disjoint splits.")

    sources = sorted(groups)
    random.Random(42).shuffle(sources)
    holdout = max(1, len(sources) // 5) if holdout_songs is None else holdout_songs
    if holdout < 1 or 2 * holdout >= len(sources):
        raise ValueError("The holdout count must leave at least one song for training.")
    excluded = manifest_sources(exclude_test_manifests)
    test_candidates = [source for source in sources if source not in excluded]
    test_sources = set(test_candidates[:holdout])
    if len(test_sources) < holdout:
        raise ValueError(f"Need at least {holdout} new songs for the test split.")
    validation_candidates = [source for source in sources if source not in test_sources]
    validation_sources = set(validation_candidates[:holdout])
    rows = {"train": [], "validation": [], "test": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        (staging / "clips").mkdir(parents=True)
        for source in sources:
            split = "train"
            if source in test_sources:
                split = "test"
            elif source in validation_sources:
                split = "validation"
            for track in groups[source]:
                rows[split].extend(track_clips(
                    track, source, split, staging, max_windows, piano_guitar_variants=piano_guitar_variants,
                ))
        manifests = [
            ("clips.csv", rows["train"] + rows["validation"]),
            ("validation-original.csv", [row for row in rows["validation"] if row[0].endswith("-mix.wav")]),
            ("test.csv", [row for row in rows["test"] if row[0].endswith("-mix.wav")]),
            ("test-controlled.csv", rows["test"]),
        ]
        if all_original_test:
            all_originals = [
                row
                for source in sources if source in test_sources
                for track in groups[source]
                for row in track_clips(track, source, "test", staging, None, include_controls=False)
            ]
            manifests.append(("test-all-original.csv", all_originals))
        for name, subset in manifests:
            with (staging / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["path", "source_id", "split", "labels"])
                writer.writerows(subset)
        read_manifest(staging / "clips.csv")
        staging.rename(output)
    for split, clips in rows.items():
        print(f"{split}: {len(clips)} clips from {len({row[1] for row in clips})} songs")
    print(f"Saved {', '.join(name for name, _ in manifests)} in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Path to the extracted BabySlakh archive")
    parser.add_argument("output", type=Path, help="New directory for prepared clips")
    parser.add_argument("--max-windows", type=int, default=20)
    parser.add_argument("--exclude-test-manifest", action="append", type=Path, default=[],
                        help="Keep every song in this earlier manifest out of the new test split")
    parser.add_argument("--holdout-songs", type=int,
                        help="Number of songs in each of the validation and test splits")
    parser.add_argument("--all-original-test", action="store_true",
                        help="Also save all usable two-second original test windows to a separate manifest")
    parser.add_argument("--exclude-source-manifest", action="append", type=Path, default=[],
                        help="Keep songs in this manifest out of every split")
    parser.add_argument("--piano-guitar-variants", action="store_true",
                        help="Add training submixes with matched backing tracks and varied piano/guitar presence")
    args = parser.parse_args()
    try:
        prepare(args.root, args.output, args.max_windows, args.exclude_test_manifest,
                args.holdout_songs, args.all_original_test,
                args.exclude_source_manifest, args.piano_guitar_variants)
    except (OSError, ValueError, KeyError, yaml.YAMLError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
