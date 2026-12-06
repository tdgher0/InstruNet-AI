"""Labeled clip manifests and their PyTorch dataset."""

import csv
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import Dataset

from ..audio import WINDOW, is_quiet, load_audio, log_mel
from ..network import LABELS


class ClipRow(NamedTuple):
    path: Path
    labels: set[str]
    source: str


class Clips(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, labels, _ = self.rows[index]
        samples = load_audio(path)
        if len(samples) > WINDOW:
            raise ValueError(f"Training and validation clips must be at most two seconds: {path}")
        features = torch.from_numpy(log_mel(samples)).unsqueeze(0)
        target = torch.tensor([label in labels for label in LABELS], dtype=torch.float32)
        return features, target, is_quiet(samples)


def read_manifest(manifest: Path, split_names=("train", "validation"), required_labels=LABELS) -> dict:
    splits = {name: [] for name in split_names}
    sources = {}
    paths = set()
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"path", "source_id", "split", "labels"}.issubset(reader.fieldnames or []):
            raise ValueError("Manifest needs path, source_id, split, and labels columns.")
        for line, row in enumerate(reader, 2):
            if any(row[key] is None for key in ("path", "source_id", "split", "labels")):
                raise ValueError(f"Incomplete manifest row {line}.")
            source, split = row["source_id"].strip(), row["split"].strip()
            labels = {label.strip().lower() for label in row["labels"].split("|")} - {""}
            path = (manifest.parent / row["path"].strip()).resolve()
            if not source or split not in splits or labels - set(LABELS):
                raise ValueError(f"Invalid source, split, or label on manifest row {line}.")
            if sources.setdefault(source, split) != split or path in paths:
                raise ValueError(f"Source crosses splits or clip is duplicated on row {line}.")
            if not path.is_file():
                raise ValueError(f"Missing clip on manifest row {line}: {path}")
            paths.add(path)
            splits[split].append(ClipRow(path, labels, source))
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"Manifest has no {split} clips.")
        if split == "test":
            continue
        for label in required_labels:
            if {label in row.labels for row in rows} != {False, True}:
                raise ValueError(f"{split} needs positive and negative clips for {label}.")
    return splits
