"""Validate uploaded audio and analyze it with the demo checkpoint."""

from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from .inference import analyze_track
from .network import TARGETS
from .reports import pdf_bytes

MAX_UPLOAD_MB = 50


def analyze_upload(name, audio, model):
    filename = PureWindowsPath(name).name
    extension = Path(filename).suffix.lower()
    if extension not in {".wav", ".mp3"}:
        raise ValueError("Choose a WAV or MP3 file.")
    if not 0 < len(audio) <= MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"Choose a non-empty file up to {MAX_UPLOAD_MB} MB.")

    with TemporaryDirectory(prefix="instrunet-") as folder:
        path = Path(folder) / f"upload{extension}"
        path.write_bytes(audio)
        result = analyze_track(path, *model, labels=TARGETS)
        result["track"] = filename
    return result, pdf_bytes(result)
