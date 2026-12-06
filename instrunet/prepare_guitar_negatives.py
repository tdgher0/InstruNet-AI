"""Extend guitar-only fitting data with verified guitar-free recordings."""

import argparse
import csv
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from .training.manifest import read_manifest
from .prepare_medleydb import RMS_FLOOR, level
from .prepare_onair import write_manifest


def recording_windows(path, maximum):
    with sf.SoundFile(path) as audio:
        size = 2 * audio.samplerate
        usable = []
        for index in range(audio.frames // size):
            samples = audio.read(size, dtype="float32", always_2d=True)
            if level(samples.mean(axis=1)) >= RMS_FLOOR:
                usable.append(index)
        if not usable:
            raise ValueError(f"No usable audio windows: {path}")
        selected = np.linspace(0, len(usable) - 1, min(maximum, len(usable)), dtype=int)
        for selection in selected:
            index = usable[selection]
            audio.seek(index * size)
            yield index, audio.read(size, dtype="float32", always_2d=True), audio.samplerate


def prepare(base_manifest, recordings, output):
    if output.exists():
        raise ValueError("Choose a new output directory.")
    splits = read_manifest(base_manifest, required_labels=("guitar",))
    base = [(relpath(row.path, output.resolve()), row.source, split, "|".join(sorted(row.labels)))
            for split, rows in splits.items() for row in rows]
    sources = {row[1] for row in base}
    paths = set()
    negatives = {"train": [], "validation": [], "test": []}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        (staging / "clips").mkdir(parents=True)
        with recordings.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"path", "source_id", "split", "max_clips"}
            if not required <= set(reader.fieldnames or ()):
                raise ValueError("Recording CSV needs path, source_id, split, and max_clips.")
            for row in reader:
                if any(row[name] is None for name in required):
                    raise ValueError(f"Incomplete recording row {reader.line_num}.")
                source = row["source_id"].strip()
                split = row["split"].strip()
                path = (recordings.parent / row["path"].strip()).resolve()
                maximum = int(row["max_clips"])
                if not source or split not in negatives or not 1 <= maximum <= 500:
                    raise ValueError(f"Invalid recording row {reader.line_num}.")
                if source in sources or path in paths:
                    raise ValueError(f"Duplicate recording or source on row {reader.line_num}.")
                sources.add(source)
                paths.add(path)
                count = 0
                for index, samples, rate in recording_windows(path, maximum):
                    relative = f"clips/recording-{reader.line_num:03d}-{index:04d}.wav"
                    sf.write(staging / relative, samples, rate)
                    negatives[split].append((relative, source, split, ""))
                    count += 1
                print(f"{split} | {source} | {count} verified guitar-free clips")
        if not all(negatives.values()):
            raise ValueError("Provide guitar-free recordings for training, validation, and test.")
        write_manifest(staging / "clips.csv", base + negatives["train"] + negatives["validation"])
        write_manifest(staging / "test-negative.csv", negatives["test"])
        staging.rename(output)
    read_manifest(output / "clips.csv", required_labels=("guitar",))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_manifest", type=Path)
    parser.add_argument("recordings", type=Path, help="CSV listing recordings verified to contain no guitar")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        prepare(args.base_manifest, args.recordings, args.output)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
