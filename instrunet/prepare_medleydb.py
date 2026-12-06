"""Prepare an independent test manifest from an extracted MedleyDB sample."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import yaml

from .network import LABELS
from .training.manifest import read_manifest

RMS_FLOOR = 0.001
INSTRUMENTS = {
    "piano": {"piano", "acoustic piano", "grand piano", "tack piano", "electric piano", "electronic piano"},
    "guitar": {"guitar", "acoustic guitar", "clean electric guitar", "distorted electric guitar",
               "electric guitar", "classical guitar", "steel-string acoustic guitar", "nylon-string acoustic guitar"},
    "bass": {"bass", "bass guitar", "electric bass", "double bass", "upright bass", "synth bass"},
    "drums": {"drums", "drum set", "drum kit", "drum machine"},
}


def level(samples):
    return float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0


def labeled_windows(mix, stems, include_quiet=False):
    size = 2 * mix.samplerate
    for index in range(mix.frames // size):
        samples = mix.read(size, dtype="float32", always_2d=True)
        active = []
        for label in LABELS:
            stem_levels = [level(audio.read(size, dtype="float32", always_2d=True)) for audio in stems[label]]
            if any(value >= RMS_FLOOR for value in stem_levels):
                active.append(label)
        if include_quiet or level(samples) >= RMS_FLOOR:
            yield index, samples, active


def test_clips(metadata_path, staging):
    meta = yaml.safe_load(metadata_path.read_text(encoding="utf-8-sig"))
    folder = metadata_path.parent
    track = folder.name
    with ExitStack() as stack:
        mix = stack.enter_context(sf.SoundFile(folder / Path(meta["mix_filename"]).name))
        stems = {label: [] for label in LABELS}
        for item in meta["stems"].values():
            instrument = item["instrument"].strip().casefold()
            for label, instruments in INSTRUMENTS.items():
                if instrument not in instruments:
                    continue
                path = folder / Path(meta["stem_dir"]).name / Path(item["filename"]).name
                audio = stack.enter_context(sf.SoundFile(path))
                if audio.samplerate != mix.samplerate or abs(audio.frames - mix.frames) > mix.samplerate:
                    raise ValueError(f"Stem timing differs from the mix: {path}")
                stems[label].append(audio)
        print(f"{track} | labeled stems: {', '.join(label for label in LABELS if stems[label]) or 'none'}"
              f" | bleed: {meta.get('has_bleed', 'unknown')}")
        for index, samples, active in labeled_windows(mix, stems):
            relative = f"clips/{track}-{index:04d}.wav"
            sf.write(staging / relative, samples, mix.samplerate)
            yield relative, f"medleydb:{track}", "test", "|".join(active)


def prepare(root: Path, output: Path):
    if output.exists():
        raise ValueError("Choose a new output directory.")
    metadata = sorted(path for path in root.rglob("*_METADATA.yaml") if not path.name.startswith("."))
    if not metadata:
        raise ValueError("No MedleyDB song metadata found.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "clips").mkdir(parents=True)
        manifest = staging / "test.csv"
        with manifest.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["path", "source_id", "split", "labels"])
            for path in metadata:
                writer.writerows(test_clips(path, staging))
        clips = read_manifest(manifest, ("test",))["test"]
        staging.rename(output)
    print(f"Saved {len(clips)} original-mix test clips in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted MedleyDB directory")
    parser.add_argument("output", type=Path, help="New output directory for the test clips")
    args = parser.parse_args()
    try:
        prepare(args.root, args.output)
    except (OSError, ValueError, KeyError, sf.LibsndfileError, yaml.YAMLError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
