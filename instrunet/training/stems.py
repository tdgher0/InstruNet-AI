"""Read SDXDB23 stems and build original and remixed training windows."""

from io import BytesIO
from math import gcd
from pathlib import PurePosixPath

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import TensorDataset

from ..audio import QUIET_RMS, SAMPLE_RATE, WINDOW, is_quiet, log_mel
from ..network import TARGETS

STEMS = (*TARGETS, "vocals", "other")
STEM_TO_MIX_RMS = 0.10
BASS_GAINS = (0.25, 0.50, 0.75)


def inventory(archive):
    tracks = {}
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if len(path.parts) != 3 or path.suffix.lower() != ".wav":
            continue
        stems = tracks.setdefault(path.parts[1], {})
        if path.stem in stems:
            raise ValueError(f"Duplicate stem for song {path.parts[1]}.")
        stems[path.stem] = info
    if not tracks or any(set(stems) != set(STEMS) for stems in tracks.values()):
        raise ValueError("Expected all four SDXDB23_Bleeding stems for every song.")
    return tracks


def reconstructed_audio(archive, stems):
    audio = {}
    geometry = set()
    for stem in STEMS:
        # ZIP streams are not suitable for libsndfile's random-access callbacks.
        with sf.SoundFile(BytesIO(archive.read(stems[stem]))) as stream:
            geometry.add((stream.samplerate, stream.frames))
            audio[stem] = stream.read(dtype="float32", always_2d=True).mean(axis=1)
    if len(geometry) != 1:
        raise ValueError("Stems have different sample rates or frame counts.")
    rate, frames = geometry.pop()
    if not frames:
        raise ValueError("Encountered an empty song.")
    mix = sum(audio.values())
    gain = 1 / max(1.0, float(np.max(np.abs(mix))))
    divisor = gcd(rate, SAMPLE_RATE)
    mixture = resample_poly(mix * gain, SAMPLE_RATE // divisor, rate // divisor)
    targets = [resample_poly(audio[name] * gain, SAMPLE_RATE // divisor, rate // divisor)
               for name in TARGETS]
    return mixture, targets


def quiet_bass_remix(window, bass, stem_levels):
    """Choose the quietest tested bass gain that preserves both activity labels."""
    for gain in BASS_GAINS:
        remix = window - (1 - gain) * bass
        floor = max(QUIET_RMS, STEM_TO_MIX_RMS * float(np.sqrt(np.mean(remix ** 2))))
        if not is_quiet(remix) and min(gain * stem_levels[0], stem_levels[1]) >= floor:
            return remix
    return None


def clip_features(archive, stems, maximum, include_controls=False, on_controls=None,
                  augment_quiet_bass=False):
    mixture, targets = reconstructed_audio(archive, stems)
    starts = np.arange(0, len(mixture), WINDOW)
    indices = np.linspace(0, len(starts) - 1, min(maximum, len(starts)), dtype=int)
    features, labels, quiet, variants = [], [], [], []
    for start in starts[indices]:
        end = start + WINDOW
        window = mixture[start:end]
        floor = max(QUIET_RMS, STEM_TO_MIX_RMS * float(np.sqrt(np.mean(window ** 2))))
        stem_levels = [float(np.sqrt(np.mean(stem[start:end] ** 2))) for stem in targets]
        active = [level >= floor for level in stem_levels]
        labels.append(active)
        quiet.append(is_quiet(window))
        features.append(log_mel(window))
        variants.append(0)
        audible_pair = all(active) and not quiet[-1]
        if include_controls and audible_pair:
            controls = {}
            for omitted, stem in enumerate(targets):
                remix = window - stem[start:end]
                if is_quiet(remix):
                    continue
                # These labels identify the omitted stem. Residual bleed can remain.
                features.append(log_mel(remix))
                labels.append([column != omitted for column in range(len(TARGETS))])
                quiet.append(False)
                variants.append(omitted + 1)
                if on_controls is not None:
                    controls[TARGETS[omitted]] = remix
            if on_controls is not None and len(controls) == len(TARGETS):
                on_controls(int(start), window, controls)
        if augment_quiet_bass and audible_pair:
            remix = quiet_bass_remix(window, targets[0][start:end], stem_levels)
            if remix is not None:
                features.append(log_mel(remix))
                labels.append(active)
                quiet.append(False)
                variants.append(len(TARGETS) + 1)
    return np.stack(features), np.asarray(labels), np.asarray(quiet), np.asarray(variants)


def collect(archive, inventory_by_song, songs, maximum, include_controls=False, augment_quiet_bass=False):
    items = [clip_features(archive, inventory_by_song[song], maximum, include_controls,
                           augment_quiet_bass=augment_quiet_bass) for song in songs]
    features, labels, quiet, variants = [torch.from_numpy(np.concatenate(block)) for block in zip(*items)]
    return TensorDataset(features.unsqueeze(1), labels, quiet, variants)
