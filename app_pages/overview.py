"""Present the project, system architecture, and benchmark evidence."""

from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

intro, visual = st.columns([1, 1.15], gap="large", vertical_alignment="center")
with intro:
    st.title("InstruNet AI")
    st.subheader("Find the bass and drums in a mix.")
    st.write(
        "Upload a song to see where the model detects bass and drums, "
        "inspect the detection timeline, and export an instrument analysis report."
    )
    st.page_link("app_pages/analyze.py", label="Analyze a track", icon=":material/graphic_eq:")
with visual:
    st.image(str(ROOT / "assets" / "studio-console.webp"), width="stretch", alt="")

st.divider()
st.header("System architecture")
offline, online = st.columns(2, gap="medium")
with offline.container(border=True):
    st.subheader("Offline training")
    st.markdown(
        "1. **Build labeled mixes.** Reconstruct songs from SDXDB23_Bleeding stems "
        "and derive bass and drum activity labels from stem levels.\n"
        "2. **Train the CNN.** Convert audio windows into log-mel features and train "
        "two independent instrument outputs.\n"
        "3. **Evaluate and save.** Split by song, select thresholds on validation, "
        "then save the checkpoint and measure performance on held-out songs."
    )
with online.container(border=True):
    st.subheader("Live track analysis")
    st.markdown(
        "1. **Decode.** Validate the upload, convert it to mono, and resample to 22.05 kHz.\n"
        "2. **Score.** Run the saved CNN on 64-band log-mel features from overlapping "
        "two-second windows. Quiet windows receive zero scores.\n"
        "3. **Review and export.** Compare the scores against each instrument’s threshold "
        "and export the timeline and findings as PDF or JSON."
    )
st.caption("The saved checkpoint and instrument thresholds connect the two workflows.")

st.header("Technology stack")
st.markdown(
    "- **Audio and features** · Python, SoundFile, NumPy, and SciPy\n"
    "- **Model** · PyTorch multi-label convolutional neural network\n"
    "- **Interface** · Streamlit and Altair\n"
    "- **Reports** · ReportLab PDF and structured JSON"
)

st.header("How we chose the demo model")
st.write(
    "The demo checkpoint was trained on 56 songs, tuned on 12, and tested on 12. "
    "On the original test mixes, it detected 161 of 273 bass-positive windows "
    "and 235 of 265 drum-positive windows."
)
bass, drums = st.columns(2)
bass.metric("Bass recall", "59.0%", border=True)
drums.metric("Drum recall", "88.7%", border=True)
st.write(
    "A larger CNN caught more bass, but it also triggered more often after the bass "
    "stem was removed. The quiet-bass augmentation experiment showed a similar "
    "tradeoff against the demo checkpoint under the shared validation budget. "
    "We kept the current checkpoint for the demo."
)
st.info(
    "The full-track test had no original songs labeled negative for bass or drums. "
    "Stem-omission remixes provide a proxy because bleed can remain.",
    title="Evaluation limit",
)
