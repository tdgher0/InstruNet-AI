"""Import the single-song OnAir pilot as clip and original-track manifests."""

import argparse
from contextlib import ExitStack
import csv
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import soundfile as sf

from .training.manifest import read_manifest
from .prepare_medleydb import labeled_windows

TRACK = "Under My Skin - OnAir Music"
STEM_FILES = {
    "piano": ("Piano.wav",),
    "guitar": ("Guitar.wav",),
    "bass": ("Bass.wav",),
    "drums": ("Break Drums.wav", "Build Drums.wav", "Kick.wav", "Snare.wav"),
}


def write_manifest(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path", "source_id", "split", "labels"])
        writer.writerows(rows)


def prepare(root: Path, output: Path, include_quiet: bool = False):
    mixes = list(root.rglob(f"{TRACK}.wav")) + [
        path for path in root.rglob("Mix.wav") if path.parent.name == TRACK
    ]
    if len(mixes) != 1:
        raise ValueError(f"Expected exactly one original mix for {TRACK}.")
    if output.exists():
        raise ValueError("Choose a new output directory.")
    original = mixes[0]
    source = "onair:under-my-skin"
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary, ExitStack() as opened:
        staging = Path(temporary) / "dataset"
        (staging / "clips").mkdir(parents=True)
        mix = opened.enter_context(sf.SoundFile(original))
        stems = {}
        for label, names in STEM_FILES.items():
            stems[label] = [
                opened.enter_context(sf.SoundFile(original.parent / name)) for name in names
            ]
        for audio in (audio for category in stems.values() for audio in category):
            if (audio.samplerate, audio.frames) != (mix.samplerate, mix.frames):
                raise ValueError(f"Stem length or sample rate differs from the mix: {audio.name}")
        rows = []
        for index, samples, labels in labeled_windows(mix, stems, include_quiet):
            relative = f"clips/under-my-skin-{index:04d}.wav"
            sf.write(staging / relative, samples, mix.samplerate)
            rows.append((relative, source, "test", "|".join(labels)))
        relative_mix = "under-my-skin.wav"
        shutil.copyfile(original, staging / relative_mix)
        write_manifest(staging / "clips.csv", rows)
        write_manifest(staging / "tracks.csv", [(relative_mix, source, "test", "|".join(STEM_FILES))])
        read_manifest(staging / "clips.csv", ("test",))
        staging.rename(output)
    print(f"Imported {len(rows)} original-mix clips and one full song in {output}")
    for label in STEM_FILES:
        active = sum(label in row[3].split("|") for row in rows)
        print(f"  {label}: {active} active clips, {len(rows) - active} inactive clips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the extracted song and stems")
    parser.add_argument("output", type=Path, help="New directory for audio and CSV manifests")
    parser.add_argument("--include-quiet", action="store_true", help="Keep quiet windows for evaluation")
    args = parser.parse_args()
    try:
        prepare(args.root, args.output, args.include_quiet)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
