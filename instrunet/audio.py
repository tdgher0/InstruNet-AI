"""Decode and convert fixed-length audio windows to log-mel features."""

from functools import lru_cache
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 22050
WINDOW = 2 * SAMPLE_RATE
STEP = SAMPLE_RATE
FFT_SIZE = 1024
HANN_WINDOW = np.hanning(FFT_SIZE)
HOP = 256
MELS = 64
MAX_SECONDS = 600
QUIET_RMS = 0.001


def is_quiet(samples: np.ndarray) -> bool:
    """Check decoded mono samples before any feature normalization or padding."""
    return float(np.mean(np.square(samples, dtype=np.float64))) < QUIET_RMS ** 2


def load_audio(path: Path) -> np.ndarray:
    formats = {".wav": {"WAV", "WAVEX", "RF64"}, ".mp3": {"MP3", "MPEG"}}
    allowed = formats.get(path.suffix.lower())
    if allowed is None:
        raise ValueError("Choose a WAV or MP3 file.")
    with sf.SoundFile(path) as audio:
        if audio.format not in allowed:
            raise ValueError("The audio format must match the WAV or MP3 extension.")
        if not 0 < audio.frames <= MAX_SECONDS * audio.samplerate:
            raise ValueError(f"Audio duration must be between 0 and {MAX_SECONDS} seconds.")
        if not 1 <= audio.channels <= 8 or not 8000 <= audio.samplerate <= 192000:
            raise ValueError("Unsupported channel count or sample rate.")
        source_rate = audio.samplerate
        samples = np.empty(audio.frames, dtype=np.float32)
        offset = 0
        for block in audio.blocks(blocksize=65536, dtype="float32", always_2d=True):
            end = offset + len(block)
            samples[offset:end] = block[:, 0] if audio.channels == 1 else block.mean(axis=1)
            offset = end
        if offset != len(samples):
            raise ValueError("Audio ended before its declared duration.")
    if not np.isfinite(samples).all():
        raise ValueError("Audio contains non-finite samples.")
    if source_rate == SAMPLE_RATE:
        return samples
    divisor = gcd(SAMPLE_RATE, source_rate)
    return resample_poly(samples, SAMPLE_RATE // divisor, source_rate // divisor)


@lru_cache(maxsize=1)
def mel_filters() -> np.ndarray:
    mel_limit = 2595 * np.log10(1 + (SAMPLE_RATE / 2) / 700)
    edges = 700 * (10 ** (np.linspace(0, mel_limit, MELS + 2) / 2595) - 1)
    bins = np.fft.rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
    rising = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rising, falling)).astype(np.float32)


def log_mel(samples: np.ndarray) -> np.ndarray:
    if samples.ndim != 1 or not 0 < len(samples) <= WINDOW:
        raise ValueError("Expected a mono window of up to two seconds.")
    samples = np.pad(samples, (0, WINDOW - len(samples)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, FFT_SIZE)[::HOP]
    spectrum = np.fft.rfft(frames * HANN_WINDOW, axis=-1)
    power = np.abs(spectrum / FFT_SIZE) ** 2
    return np.log(np.maximum(mel_filters() @ power.T, 1e-10)).astype(np.float32)


def windows(samples: np.ndarray):
    start = 0
    while start < len(samples):
        end = min(start + WINDOW, len(samples))
        yield start / SAMPLE_RATE, end / SAMPLE_RATE, samples[start:end]
        if end == len(samples):
            break
        start += STEP
