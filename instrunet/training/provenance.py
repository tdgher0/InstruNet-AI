"""Bind song-split provenance to the checkpoint bytes it describes."""

from hashlib import file_digest
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def checkpoint_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_report(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError("An evaluation report must be a JSON object.")
    return report


def load_bound_evaluation(checkpoint, digest):
    path = checkpoint.with_name("evaluation.json")
    report = read_report(path)
    expected = report.get("checkpoint_sha256")
    if expected is None:
        raise ValueError(
            "Evaluation report has no checkpoint SHA-256. Use instrunet.bind_evaluation "
            "with an independently recorded checksum, or retrain the model."
        )
    if expected != digest:
        raise ValueError("The checkpoint SHA-256 does not match its evaluation report.")
    return report


def bind_legacy_evaluation(checkpoint, expected_sha256):
    digest = checkpoint_sha256(checkpoint)
    if digest != expected_sha256.lower():
        raise ValueError("The supplied trusted SHA-256 does not match the checkpoint.")
    path = checkpoint.with_name("evaluation.json")
    report = read_report(path)
    if "checkpoint_sha256" in report:
        if report["checkpoint_sha256"] != digest:
            raise ValueError("The evaluation report is already bound to a different checkpoint.")
        return
    report["checkpoint_sha256"] = digest
    with TemporaryDirectory(dir=path.parent) as folder:
        staging = Path(folder) / path.name
        staging.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.replace(path)
