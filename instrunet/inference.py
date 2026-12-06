"""Score audio windows and assemble a track analysis."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch

from .audio import FFT_SIZE, HOP, MELS, QUIET_RMS, SAMPLE_RATE, STEP, WINDOW, is_quiet, load_audio, log_mel, windows
from .network import LABELS, TARGETS, load_classifier, load_portfolio_model


def analyze(path: Path, checkpoint: Path) -> dict:
    model, checkpoint_id, thresholds, version = load_classifier(checkpoint)
    return analyze_track(path, model, checkpoint_id, thresholds, version)


def analyze_bass_drums(path, checkpoint):
    return analyze_track(path, *load_portfolio_model(checkpoint), labels=TARGETS)


def score_windows(samples, model, labels):
    pending = windows(samples)
    while batch := list(islice(pending, 16)):
        quiet_flags = [is_quiet(clip) for _, _, clip in batch]
        active_features = [log_mel(clip) for (_, _, clip), quiet in zip(batch, quiet_flags) if not quiet]
        scores = iter(())
        if active_features:
            with torch.inference_mode():
                features = torch.from_numpy(np.stack(active_features)).unsqueeze(1)
                scores = iter(model(features).sigmoid().tolist())
        for (start, end, _), quiet in zip(batch, quiet_flags):
            values = [0.0] * len(labels) if quiet else next(scores)
            yield start, end, quiet, values


def analyze_track(path, model, checkpoint_id, thresholds, version, labels=LABELS) -> dict:
    samples = load_audio(path)
    timeline = [
        {"start_seconds": start, "end_seconds": end, "quiet": quiet, "scores": dict(zip(labels, values))}
        for start, end, quiet, values in score_windows(samples, model, labels)
    ]
    peak = {label: max(window["scores"][label] for window in timeline) for label in labels}
    return {
        "track": path.name,
        "duration_seconds": len(samples) / SAMPLE_RATE,
        "model_version": version,
        "checkpoint_sha256": checkpoint_id,
        "analysis_settings": {
            "features": "log_mel",
            "sample_rate_hz": SAMPLE_RATE,
            "mel_bands": MELS,
            "fft_size_samples": FFT_SIZE,
            "spectrogram_hop_samples": HOP,
            "window_seconds": WINDOW / SAMPLE_RATE,
            "step_seconds": STEP / SAMPLE_RATE,
            "track_detection_rule": "any_window_at_or_above_threshold",
        },
        "quiet_window_rms_threshold": QUIET_RMS,
        "threshold": next(iter(thresholds.values())) if len(set(thresholds.values())) == 1 else None,
        "thresholds": thresholds,
        "instruments": {
            label: {"present": score >= thresholds[label], "peak_score": score}
            for label, score in peak.items()
        },
        "timeline": timeline,
    }
