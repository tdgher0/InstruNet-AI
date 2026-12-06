"""Music Studio navigation."""

import streamlit as st

st.set_page_config(page_title="InstruNet AI", layout="wide")

st.navigation(
    [
        st.Page("app_pages/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("app_pages/analyze.py", title="Analyze", icon=":material/graphic_eq:", url_path="analyze"),
    ],
    position="top",
).run()
