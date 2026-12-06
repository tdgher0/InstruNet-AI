"""Shared JSON and PDF report generation."""

from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from .pdf_layout import render_pdf


def analysis_json(result: dict) -> str:
    return json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)


def write_pdf(path: Path, result: dict) -> None:
    with path.open("xb") as stream:
        render_pdf(stream, result)


def pdf_bytes(result: dict) -> bytes:
    with BytesIO() as stream:
        render_pdf(stream, result)
        return stream.getvalue()


def write_reports(output: Path, result: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        reports = Path(temporary) / "reports"
        reports.mkdir()
        with (reports / "analysis.json").open("x", encoding="utf-8") as stream:
            stream.write(analysis_json(result))
        write_pdf(reports / "analysis.pdf", result)
        reports.rename(output)
