"""CNN definitions and checkpoint loading."""

from hashlib import file_digest
from numbers import Real
from pathlib import Path
from pickle import UnpicklingError

import torch
from torch import nn

LABELS = ("piano", "guitar", "bass", "drums")
TARGETS = ("bass", "drums")
MODEL_VERSION = 2
THRESHOLD = 0.5


def classifier(version: int = MODEL_VERSION) -> nn.Sequential:
    normalization = [nn.InstanceNorm2d(1)] if version == 2 else []
    pooled_bands = 8 if version == 2 else 4
    return nn.Sequential(
        *normalization,
        nn.Conv2d(1, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((pooled_bands, 1)),
        nn.Flatten(),
        nn.Linear(64 * pooled_bands, len(LABELS)),
    )


def portfolio_model():
    model = classifier()
    model[-1] = nn.Linear(model[-1].in_features, len(TARGETS))
    return model


def read_checkpoint(checkpoint: Path):
    with checkpoint.open("rb") as stream:
        checkpoint_id = file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        try:
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        except (UnpicklingError, EOFError, RuntimeError, ValueError, IndexError) as error:
            raise ValueError("Could not read the checkpoint. Replace or rebuild it using the README.") from error
    if not isinstance(saved, dict):
        raise ValueError("The checkpoint must contain model weights and metadata.")
    return saved, checkpoint_id


def restore_weights(model, saved):
    try:
        model.load_state_dict(saved.get("weights"))
    except (RuntimeError, TypeError) as error:
        raise ValueError("The checkpoint weights are incompatible. Use the matching InstruNet AI model.") from error
    model.eval()


def valid_threshold(value):
    return isinstance(value, Real) and not isinstance(value, bool) and 0 < value <= 1


def load_classifier(checkpoint: Path):
    saved, checkpoint_id = read_checkpoint(checkpoint)
    version = saved.get("version")
    if version not in (1, MODEL_VERSION):
        raise ValueError("Checkpoint is incompatible with this model version.")
    model = classifier(version)
    thresholds = saved.get("thresholds", dict.fromkeys(LABELS, THRESHOLD))
    if not isinstance(thresholds, dict) or any(not valid_threshold(thresholds.get(label)) for label in LABELS):
        raise ValueError("Invalid four-instrument thresholds in the checkpoint.")
    restore_weights(model, saved)
    return model, checkpoint_id, thresholds, version


def load_portfolio_model(checkpoint: Path):
    saved, checkpoint_id = read_checkpoint(checkpoint)
    labels = saved.get("labels")
    if not isinstance(labels, (tuple, list)) or tuple(labels) != TARGETS:
        raise ValueError("Expected a bass-and-drums checkpoint.")
    values = saved.get("thresholds", ())
    if (not isinstance(values, (tuple, list)) or len(values) != len(TARGETS)
            or not all(valid_threshold(value) for value in values)):
        raise ValueError("Invalid bass-and-drums thresholds.")
    model = portfolio_model()
    restore_weights(model, saved)
    return model, checkpoint_id, dict(zip(TARGETS, values)), saved.get("model_version", 1)
