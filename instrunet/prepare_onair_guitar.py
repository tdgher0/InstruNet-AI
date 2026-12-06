"""Prepare a guitar-only experiment using recorded OnAir stems."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import correlate, correlation_lags, resample_poly

from .training.manifest import read_manifest
from .prepare_medleydb import RMS_FLOOR, level
from .prepare_onair import write_manifest


def track_examples(mix_path, split, staging, original_only=False):
    source = f"onair:{mix_path.stem.removesuffix(' - OnAir Music').lower().replace(' ', '-')}"
    paths = sorted(path for path in mix_path.parent.glob("*.wav")
                   if path != mix_path and not path.name.startswith("."))
    with ExitStack() as opened:
        mix = opened.enter_context(sf.SoundFile(mix_path))
        guitar, backing = [], []
        for path in paths:
            named_guitar = any(word in path.stem.casefold() for word in ("guitar", "gtr"))
            audio = opened.enter_context(sf.SoundFile(path))
            if audio.samplerate != mix.samplerate:
                raise ValueError(f"Stem sample rate differs from {mix_path.stem}: {path.name}")
            (guitar if named_guitar else backing).append(audio)
        if not guitar or (not original_only and not backing):
            raise ValueError(f"Expected named guitar and backing stems for {mix_path.stem}.")

        frames = 2 * mix.samplerate
        offset = mix_offset(mix, guitar + backing)
        mix_start, stem_start = max(offset, 0), max(-offset, 0)
        used_stems = guitar if original_only else guitar + backing
        mix.seek(mix_start)
        for audio in used_stems:
            audio.seek(stem_start)
        usable = min(mix.frames - mix_start, *(audio.frames - stem_start for audio in used_stems))
        print(f"{mix_path.stem} | mix-to-stem alignment offset {offset / mix.samplerate:+.3f} seconds")
        zero = np.zeros(frames, dtype=np.float32)
        for index in range(usable // frames):
            original = read_mono(mix, frames)
            guitar_audio = sum((read_mono(stem, frames) for stem in guitar), zero)
            active = level(guitar_audio) >= RMS_FLOOR
            if level(original) >= RMS_FLOOR:
                yield save_clip(staging, mix_path, index, "original", original, mix.samplerate, source, split, active)
            if original_only:
                continue
            backing_audio = sum((read_mono(stem, frames) for stem in backing), zero)
            if active and level(backing_audio) >= RMS_FLOOR:
                positive = backing_audio + guitar_audio * (0.65, 1.0, 1.25)[index % 3]
                peak = max(float(np.max(np.abs(positive))), float(np.max(np.abs(backing_audio))), 1.0)
                rate = mix.samplerate
                yield save_clip(staging, mix_path, index, "remix-guitar", positive / peak, rate, source, split, True)
                yield save_clip(staging, mix_path, index, "remix-backing", backing_audio / peak, rate, source, split, False)


def read_mono(audio, frames):
    return audio.read(frames, dtype="float32", always_2d=True).mean(axis=1)


def mix_offset(mix, stems):
    rate = mix.samplerate
    common = min(mix.frames, *(stem.frames for stem in stems))
    length = min(20 * rate, common)
    downsample = max(1, rate // 2200)
    offsets = []
    for start in {0, (common - length) // 2}:
        mix.seek(start)
        original = resample_poly(read_mono(mix, length), 1, downsample)
        for stem in stems:
            stem.seek(start)
        combined = sum(read_mono(stem, length) for stem in stems)
        reference = resample_poly(combined, 1, downsample)
        norm = np.linalg.norm(original) * np.linalg.norm(reference)
        lags = correlation_lags(len(original), len(reference)) * downsample
        allowed = np.abs(lags) < rate
        correlations = correlate(original, reference)[allowed]
        best = int(np.argmax(correlations))
        if norm == 0 or correlations[best] / norm < 0.5:
            raise ValueError(f"Could not verify the alignment between mix and stems: {mix.name}")
        offsets.append(int(lags[allowed][best]))
    if max(offsets) - min(offsets) > round(rate * 0.02):
        raise ValueError(f"The mix and stem alignment drifts over time: {mix.name}")
    return int(np.median(offsets))


def save_clip(staging, mix_path, index, variant, audio, rate, source, split, active):
    relative = f"clips/{mix_path.stem}-{index:04d}-{variant}.wav"
    sf.write(staging / relative, audio, rate)
    return relative, source, split, "guitar" if active else ""


def prepare(root, output, assignments, original_only=()):
    if output.exists():
        raise ValueError("Choose a new output directory.")
    names = [name.casefold() for songs in assignments.values() for name in songs]
    if len(names) != len(set(names)):
        raise ValueError("Each song can appear in only one split.")
    if not set(original_only) <= set(assignments["train"]):
        raise ValueError("Original-only mode applies to training songs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staging = Path(temporary) / "prepared"
        (staging / "clips").mkdir(parents=True)
        rows = {}
        for split, songs in assignments.items():
            rows[split] = []
            for song in songs:
                matches = [path for path in root.rglob(f"{song} - OnAir Music.wav")
                           if not path.name.startswith(".")]
                if len(matches) != 1:
                    raise ValueError(f"Expected one mix for {song}.")
                clips = list(track_examples(matches[0], split, staging, original_only=song in original_only))
                rows[split].extend(clips)
                print(f"{split} | {song} | {len(clips)} clips")
        write_manifest(staging / "clips.csv", rows["train"] + rows["validation"])
        write_manifest(staging / "test-original.csv", [row for row in rows["test"] if row[0].endswith("-original.wav")])
        write_manifest(staging / "test-remix.csv", [row for row in rows["test"] if not row[0].endswith("-original.wav")])
        read_manifest(staging / "clips.csv", required_labels=("guitar",))
        read_manifest(staging / "test-original.csv", ("test",))
        read_manifest(staging / "test-remix.csv", ("test",))
        staging.rename(output)
    print(f"Saved guitar-only manifests in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    for split in ("train", "validation", "test"):
        parser.add_argument(f"--{split}", action="append", required=True)
    parser.add_argument("--original-only", action="append", default=[],
                        help="Use only the mix and aligned guitar stems for this training song")
    args = parser.parse_args()
    try:
        prepare(args.root, args.output, {name: getattr(args, name) for name in ("train", "validation", "test")},
                args.original_only)
    except (OSError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
