"""Compatibility imports for the original classifier module."""

from .inference import analyze, analyze_track
from .network import LABELS, MODEL_VERSION, THRESHOLD, classifier, load_classifier
from .training.clip_metrics import (
    OperatingPointUnavailable, clip_predictions, fit_operating_points, fit_thresholds,
    print_scores, source_rows,
)
from .training.clips import evaluate, recalibrate, train
from .training.manifest import ClipRow, Clips, read_manifest
