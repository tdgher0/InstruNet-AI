"""Prepare artist-disjoint InstruNet AI data from an extracted MoisesDB release."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from math import gcd
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .audio import MAX_SECONDS, QUIET_RMS, SAMPLE_RATE, WINDOW
from .network import LABELS
from .training.manifest import read_manifest
from .prepare_medleydb import level
from .prepare_onair import write_manifest


@dataclass(frozen=True)
class Song:
    id: str
    artist: str
    sources: tuple[tuple[str, Path], ...]

    @property
    def labels(self):
        return {label for label, _ in self.sources if label in LABELS}


def inventory(root):
    ids = set()
    for metadata in sorted(root.rglob("data.json")):
        folder = metadata.parent
        content = json.loads(metadata.read_text(encoding="utf-8-sig"))
        artist = " ".join(str(content.get("artist") or "").casefold().split())
        if not artist or folder.name in ids:
            raise ValueError(f"Missing artist or duplicate song ID: {metadata}")
        ids.add(folder.name)
        sources = []
        for stem in content["stems"]:
            name = stem["stemName"]
            for track in stem["tracks"]:
                filename = f"{track['id']}.{track['extension']}"
                if name in {"", ".", ".."} or Path(name).name != name or Path(filename).name != filename:
                    raise ValueError(f"Invalid source path in {metadata}")
                path = folder / name / filename
                if not path.is_file():
                    raise ValueError(f"Missing MoisesDB source: {path}")
                sources.append((name.casefold(), path))
        if not sources:
            raise ValueError(f"No audio sources listed in {metadata}")
        yield Song(folder.name, artist, tuple(sources))


def assign_splits(songs):
    by_artist = defaultdict(list)
    for song in songs:
        by_artist[song.artist].append(song)
    artists = sorted(by_artist)
    if len(artists) < 3:
        raise ValueError("At least three distinct artists are needed for artist-disjoint splits.")
    holdout = max(1, round(len(artists) * 0.15))
    rng = random.Random(42)
    for _ in range(512):
        rng.shuffle(artists)
        cuts = (artists[2 * holdout:], artists[:holdout], artists[holdout:2 * holdout])
        splits = {name: [song for artist in group for song in by_artist[artist]]
                  for name, group in zip(("train", "validation", "test"), cuts)}
        if all({label in song.labels for song in tracks} == {False, True}
               for tracks in splits.values() for label in LABELS):
            return splits
    raise ValueError("Could not split by artist with positive and negative songs for every label.")


def add_source(totals, key, samples):
    current = totals.get(key)
    if current is None:
        totals[key] = samples.copy()
        return
    if len(current) < len(samples):
        current = np.pad(current, (0, len(samples) - len(current)))
        totals[key] = current
    current[:len(samples)] += samples


def render_song(song):
    totals = {}
    for label, path in song.sources:
        with sf.SoundFile(path) as audio:
            if not 0 < audio.frames <= MAX_SECONDS * audio.samplerate:
                raise ValueError(f"Source duration is outside the analyzer's supported range: {path}")
            rate = audio.samplerate
            mono = audio.read(dtype="float32", always_2d=True).mean(axis=1)
        if not np.isfinite(mono).all():
            raise ValueError(f"Non-finite source samples: {path}")
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor)
        add_source(totals, "mix", mono)
        if label in LABELS:
            add_source(totals, label, mono)
    mix = totals.pop("mix")
    gain = 1.0 / max(1.0, float(np.max(np.abs(mix))))
    mix *= gain
    for stem in totals.values():
        stem *= gain
    return mix, totals


def song_rows(song, split, staging, max_windows):
    mix, stems = render_song(song)
    starts = range(0, len(mix), WINDOW)
    windows = []
    track_labels = set()
    for start in starts:
        labels = tuple(label for label in LABELS if label in stems and level(stems[label][start:start+WINDOW]) >= QUIET_RMS)
        track_labels.update(labels)
        if split == "test" or level(mix[start:start+WINDOW]) >= QUIET_RMS:
            windows.append((start, labels))
    if not windows:
        raise ValueError(f"No usable windows for {song.id}.")
    if split != "test" and len(windows) > max_windows:
        indices = np.linspace(0, len(windows) - 1, max_windows, dtype=int)
        windows = [windows[index] for index in indices]
    rows = []
    for start, labels in windows:
        relative = f"clips/{song.id}-{start // WINDOW:04d}.wav"
        sf.write(staging / relative, mix[start:start+WINDOW], SAMPLE_RATE, subtype="FLOAT")
        rows.append((relative, song.id, split, "|".join(labels)))
    track = None
    if split == "test":
        relative = f"tracks/{song.id}.wav"
        sf.write(staging / relative, mix, SAMPLE_RATE, subtype="FLOAT")
        track = (relative, song.id, split, "|".join(label for label in LABELS if label in track_labels))
    return rows, track


def prepare(root: Path, output: Path, max_windows: int):
    if not 1 <= max_windows <= 500:
        raise ValueError("Choose between 1 and 500 windows per fitting song.")
    if output.exists():
        raise ValueError("Choose a new output directory.")
    splits = assign_splits(list(inventory(root)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "prepared"
        (staging / "clips").mkdir(parents=True)
        (staging / "tracks").mkdir()
        rows, tracks, split_index = defaultdict(list), [], []
        for split, songs in splits.items():
            print(f"{split}: {len(songs)} songs from {len({song.artist for song in songs})} artists", flush=True)
            for song in songs:
                prepared, track = song_rows(song, split, staging, max_windows)
                rows[split].extend(prepared)
                split_index.append({"source_id": song.id, "artist": song.artist, "split": split})
                if track is not None:
                    tracks.append(track)
        write_manifest(staging / "clips.csv", rows["train"] + rows["validation"])
        write_manifest(staging / "test.csv", rows["test"])
        write_manifest(staging / "tracks.csv", tracks)
        read_manifest(staging / "clips.csv")
        for name, subset in [("test.csv", rows["test"]), ("tracks.csv", tracks)]:
            read_manifest(staging / name, ("test",))
            for label in LABELS:
                if {label in row[3].split("|") for row in subset} != {False, True}:
                    raise ValueError(f"{name} needs active and inactive examples for {label}.")
        (staging / "splits.json").write_text(json.dumps(split_index, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.rename(output)
    print(f"Saved {len(rows['train'])} training, {len(rows['validation'])} validation, "
          f"and {len(rows['test'])} test clips in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted MoisesDB audio and data.json files")
    parser.add_argument("output", type=Path, help="New directory for prepared audio and manifests")
    parser.add_argument("--max-windows", type=int, default=60)
    args = parser.parse_args()
    try:
        prepare(args.root, args.output, args.max_windows)
    except (OSError, KeyError, TypeError, ValueError, sf.LibsndfileError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
