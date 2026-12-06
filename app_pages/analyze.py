"""Upload a track and explore bass and drum detection results."""

from math import ceil
from pathlib import Path

import streamlit as st
from soundfile import LibsndfileError

from instrunet.audio import MAX_SECONDS
from instrunet.network import load_portfolio_model
from instrunet.reports import analysis_json
from instrunet.studio_chart import overlapping_windows, timeline_chart
from instrunet.upload import MAX_UPLOAD_MB, analyze_upload

CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "bass-drums-benchmark-v2" / "model.pt"
RESULT_KEY = "studio_result"
RANGE_KEY = "studio_time_range"


@st.cache_resource(max_entries=1)
def demo_model(checkpoint: Path, modified_ns: int, size: int):
    return load_portfolio_model(checkpoint)


def reset_range():
    st.session_state.pop(RANGE_KEY, None)


def clear_result():
    st.session_state.pop(RESULT_KEY, None)
    reset_range()


def run_analysis(upload):
    clear_result()
    try:
        stat = CHECKPOINT.stat()
        model = demo_model(CHECKPOINT, stat.st_mtime_ns, stat.st_size)
        with st.spinner("Analyzing audio…"):
            st.session_state[RESULT_KEY] = analyze_upload(upload.name, upload.getbuffer(), model)
    except FileNotFoundError:
        st.error("The demo checkpoint is missing. Follow the setup instructions in the project README.")
    except LibsndfileError:
        st.error("This file could not be decoded. Choose a valid WAV or MP3.")
    except OSError:
        st.error("The app could not read or write a required file. Check permissions and available disk space.")
    except ValueError as error:
        st.error(str(error))


def show_results(result, pdf):
    st.header("Instrument detections")
    st.caption(f"{result['track']} · {result['duration_seconds']:.1f} seconds")
    for column, (label, item) in zip(st.columns(2), result["instruments"].items()):
        status = "Detected" if item["present"] else "Below threshold"
        with column.container(border=True):
            st.metric(f"{label.title()} peak score", f"{item['peak_score']:.1%}")
            st.caption(f"{status} · Threshold {result['thresholds'][label]:.0%}")
    if all(window["quiet"] for window in result["timeline"]):
        st.info("All windows were quiet. Detection scores were suppressed.")

    st.header("Detection timeline")
    instrument = st.radio("Show instruments", ("Both", "Bass", "Drums"), horizontal=True)
    labels = tuple(result["instruments"]) if instrument == "Both" else (instrument.lower(),)
    maximum = ceil(result["duration_seconds"] * 10) / 10
    st.button("Reset time range", icon=":material/restart_alt:", on_click=reset_range)
    view = st.slider("Time range (seconds)", 0.0, maximum, (0.0, maximum), step=0.1, key=RANGE_KEY)
    visible = overlapping_windows(result["timeline"], view) if view[0] < view[1] else []
    if view[0] == view[1]:
        st.info("Select a time range with a distinct start and end to show the timeline.")
    elif not visible:
        st.info("No analysis windows overlap this range.")
    else:
        st.altair_chart(
            timeline_chart(visible, result["thresholds"], view, labels), width="stretch",
            alt=f"{' and '.join(label.title() for label in labels)} detection scores and thresholds "
                "over the selected time range.",
        )
        st.caption("Dotted rules mark the detection thresholds. Use the chart menu to enter full screen.")
    with st.expander("View scores as a table"):
        rows = [
            {
                "Start (s)": round(window["start_seconds"], 2),
                "End (s)": round(window["end_seconds"], 2),
                **{f"{label.title()} score": f"{window['scores'][label]:.1%}" for label in labels},
                "Quiet": "Yes" if window["quiet"] else "No",
            }
            for window in visible
        ]
        if rows:
            st.dataframe(rows, hide_index=True, alt="Detection scores and quiet flags for each selected window.")
        else:
            st.info("No analysis windows overlap this range.")

    st.header("Download reports")
    pdf_button, json_button = st.columns(2)
    pdf_button.download_button(
        "Download PDF", pdf, "analysis.pdf", "application/pdf",
        icon=":material/picture_as_pdf:", type="primary", width="stretch", on_click="ignore",
    )
    json_button.download_button(
        "Download JSON", analysis_json(result), "analysis.json", "application/json",
        icon=":material/data_object:", width="stretch", on_click="ignore",
    )


st.title("Analyze a track")
st.write("Upload a WAV or MP3 to see where bass and drums cross their detection thresholds.")
with st.container(border=True):
    upload = st.file_uploader(
        "Audio file", type=["wav", "mp3"], max_upload_size=MAX_UPLOAD_MB,
        help=f"Up to {MAX_UPLOAD_MB} MB and {MAX_SECONDS // 60} minutes.",
        on_change=clear_result, key="studio_upload",
    )
    if st.button("Analyze audio", type="primary", icon=":material/play_arrow:", disabled=upload is None):
        run_analysis(upload)

if RESULT_KEY in st.session_state:
    show_results(*st.session_state[RESULT_KEY])
