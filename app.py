"""
Smart Parking - read Indian number plates and keep a security log.

Pages (views/):
  Scan   find vehicles and read their plates in a photo or video
  Log    every logged event, filterable
  Ask    plain-English questions about the log (RAG)
  Stats  charts of the log
"""

import streamlit as st

from ui import ROOT, inject_css, boot_index

st.set_page_config(page_title="Smart Parking", page_icon=str(ROOT / "assets" / "icon.svg"), layout="wide")
st.logo(str(ROOT / "assets" / "logo.svg"), size="large", icon_image=str(ROOT / "assets" / "icon.svg"))
inject_css()

st.session_state.setdefault("zone", "Gate_A")
st.session_state.setdefault("model_name", "yolov8s.pt")
st.session_state.setdefault("engine", "auto")
boot_index()

pages = [
    st.Page("views/scan.py", title="Scan", icon=":material/photo_camera:", default=True),
    st.Page("views/log.py", title="Log", icon=":material/list_alt:"),
    st.Page("views/ask.py", title="Ask", icon=":material/forum:"),
    st.Page("views/stats.py", title="Stats", icon=":material/bar_chart:"),
]
st.navigation(pages, position="top").run()
