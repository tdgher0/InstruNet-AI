"""Print layout for the instrument analysis report."""

from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle

INK = colors.HexColor("#24201C")
ACCENT = colors.HexColor("#90430F")
GRID = colors.HexColor("#DBD3CA")
SERIES = ("#9A460F", "#58438F", "#27686A", "#364C76")


def score_figure(result):
    drawing = Drawing(480, 154)
    left, right, bottom, top = 34, 472, 39, 142
    duration = max(result["duration_seconds"], 0.001)
    for tick in (0, 0.5, 1):
        y = bottom + tick * (top - bottom)
        drawing.add(Line(left, y, right, y, strokeColor=GRID))
        drawing.add(String(left - 7, y - 3, f"{tick:.0%}", fontSize=8, textAnchor="end", fillColor=INK))
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        x = left + fraction * (right - left)
        drawing.add(String(x, 24, f"{duration * fraction:.1f}", fontSize=8, textAnchor="middle", fillColor=INK))
    drawing.add(String((left + right) / 2, 12, "Time (seconds)", fontSize=8, textAnchor="middle", fillColor=INK))
    for index, (label, threshold) in enumerate(result["thresholds"].items()):
        color = colors.HexColor(SERIES[index % len(SERIES)])
        threshold_y = bottom + threshold * (top - bottom)
        drawing.add(Line(left, threshold_y, right, threshold_y, strokeColor=color, strokeDashArray=[2, 4]))
        points = [
            (left + (right - left) * window["start_seconds"] / duration,
             bottom + (top - bottom) * window["scores"][label])
            for window in result["timeline"]
        ]
        if points:
            points.append((right, points[-1][1]))
            pattern = [7, 3] if index % 2 else None
            line = PolyLine(points, strokeColor=color, strokeWidth=1.4)
            if pattern:
                line.strokeDashArray = pattern
            drawing.add(line)
            legend_x = left + index * 106
            sample = Line(legend_x, 2, legend_x + 16, 2, strokeColor=color, strokeWidth=1.4)
            if pattern:
                sample.strokeDashArray = pattern
            drawing.add(sample)
            drawing.add(String(legend_x + 21, 0, label.title(), fontSize=8, fillColor=INK))
    return drawing


def page_footer(canvas, document):
    width, _ = letter
    canvas.setStrokeColor(GRID)
    canvas.line(54, 41, width - 54, 41)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(INK)
    canvas.drawString(54, 29, "InstruNet AI")
    canvas.drawRightString(width - 54, 29, f"Page {document.page}")


def render_pdf(stream, result):
    styles = getSampleStyleSheet()
    for name in ("Title", "Heading2", "BodyText"):
        styles[name].textColor = INK
    styles["Title"].alignment = 0
    styles["Title"].textColor = ACCENT

    findings = [["Instrument", "Track status", "Peak score", "Threshold"]]
    for label, item in result["instruments"].items():
        findings.append([
            label.title(), "Detected" if item["present"] else "Below threshold",
            f"{item['peak_score']:.1%}", f"{result['thresholds'][label]:.0%}",
        ])
    labels = tuple(result["instruments"])
    timeline = [["Window (s)", *(label.title() for label in labels), "Audio"]]
    for window in result["timeline"]:
        timeline.append([
            f"{window['start_seconds']:.2f}–{window['end_seconds']:.2f}",
            *(f"{window['scores'][label]:.1%}" for label in labels),
            "Quiet" if window["quiet"] else "",
        ])
    style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F1EA")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ])
    detail_style = TableStyle(style.getCommands() + [
        ("TOPPADDING", (0, 1), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
    ])
    body = styles["BodyText"]
    heading = styles["Heading2"]
    elements = [
        Paragraph("Instrument Analysis Report", styles["Title"]),
        Paragraph(escape(result["track"]), heading),
        Paragraph(f"{result['duration_seconds']:.2f} seconds · Model version {result['model_version']}", body),
        Spacer(1, 10),
        Paragraph("1. Instrument findings", heading),
        LongTable(findings, style=style, repeatRows=1, hAlign="LEFT", colWidths=[108, 144, 110, 110]),
        Paragraph("2. Detection timeline", heading),
        score_figure(result),
        Spacer(1, 8),
        Paragraph(
            f"Dotted lines show decision thresholds. Scores indicate model evidence. "
            f"Quiet windows below {result['quiet_window_rms_threshold']:.3f} RMS are scored zero.", body,
        ),
        Paragraph(f"Checkpoint SHA-256<br/>{result['checkpoint_sha256']}", body),
        Paragraph("3. Window details", heading),
        LongTable(
            timeline, style=detail_style, repeatRows=1, hAlign="LEFT",
            colWidths=[108, *([264 / len(labels)] * len(labels)), 100],
        ),
    ]
    report = SimpleDocTemplate(
        stream, title="InstruNet AI — Instrument Analysis Report", pagesize=letter,
        leftMargin=54, rightMargin=54, topMargin=46, bottomMargin=53,
    )
    report.build(elements, onFirstPage=page_footer, onLaterPages=page_footer)
