"""Build the interactive score timeline for the studio."""

import altair as alt

INSTRUMENTS = ["Bass", "Drums"]
COLORS = ["#FFB65C", "#D2B9FF"]


def overlapping_windows(timeline, view):
    start, end = view
    return [window for window in timeline if window["start_seconds"] < end and window["end_seconds"] > start]


def timeline_chart(windows, thresholds, view, labels):
    last = windows[-1]
    points = [(max(window["start_seconds"], view[0]), window) for window in windows]
    points.append((min(last["end_seconds"], view[1]), last))
    rows = [
        {
            "instrument": label.title(),
            "time": time,
            "start": window["start_seconds"],
            "end": window["end_seconds"],
            "score": window["scores"][label],
            "quiet": "Yes" if window["quiet"] else "No",
        }
        for time, window in points
        for label in labels
    ]
    palette = alt.Scale(domain=INSTRUMENTS, range=COLORS)
    line_pattern = alt.Scale(domain=INSTRUMENTS, range=[[1, 0], [7, 4]])
    scores = alt.Chart(alt.Data(values=rows)).mark_line(
        point=len(rows) <= 40 * len(labels), strokeWidth=2.5, clip=True,
    ).encode(
        x=alt.X("time:Q", title="Time (seconds)", scale=alt.Scale(domain=list(view), nice=False)),
        y=alt.Y("score:Q", title="Detection score", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        color=alt.Color("instrument:N", title="Instrument", scale=palette),
        strokeDash=alt.StrokeDash("instrument:N", title="Instrument", scale=line_pattern),
        tooltip=[
            alt.Tooltip("instrument:N", title="Instrument"),
            alt.Tooltip("start:Q", title="Start (s)", format=".2f"),
            alt.Tooltip("end:Q", title="End (s)", format=".2f"),
            alt.Tooltip("score:Q", title="Score", format=".1%"),
            alt.Tooltip("quiet:N", title="Quiet window"),
        ],
    )
    threshold_rows = [{"instrument": label.title(), "threshold": thresholds[label]} for label in labels]
    rules = alt.Chart(alt.Data(values=threshold_rows)).mark_rule(
        strokeDash=[2, 4], strokeWidth=1.4, opacity=0.8,
    ).encode(
        y=alt.Y("threshold:Q"),
        color=alt.Color("instrument:N", scale=palette, legend=None),
        tooltip=[
            alt.Tooltip("instrument:N", title="Instrument"),
            alt.Tooltip("threshold:Q", title="Detection threshold", format=".0%"),
        ],
    )
    return (scores + rules).resolve_scale(color="independent").properties(height=330)
