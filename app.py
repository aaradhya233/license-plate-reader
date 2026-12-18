"""
Smart Parking & Vehicle Threat Detection - Streamlit dashboard.

Tabs:
  1. Detect        - find vehicles and read their plates in an image or video
  2. Incident log  - filterable table of every logged event
  3. Ask the log   - RAG question answering over the incident history
  4. Analytics     - status, zone and timeline charts
"""

from __future__ import annotations

import hashlib
import html
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from yolo_module.detector import VehicleDetector, vote
from utils.incident_logger import log_incident, load_incidents, is_plate_flagged
from utils.anomaly_detector import analyse
from rag_module.rag_pipeline import ask
from rag_module.vector_store import ingest_incident, ensure_index, count as index_count

ROOT = Path(__file__).parent
SAMPLES = sorted((ROOT / "assets" / "samples").glob("*.jpg"))
ZONES = ["Gate_A", "Gate_B", "Gate_C", "VIP_LOT", "COMPACT_ONLY"]
STATUS_COLORS = {"normal": "#3DDC97", "flagged": "#FFB020", "unauthorized": "#FF5C6C", "anomaly": "#B57BFF"}
ENGINES = {"Auto (best of both)": "auto", "Plate OCR model (fast)": "fast", "EasyOCR": "easyocr"}

st.set_page_config(page_title="Smart Parking Security", page_icon="🅿️", layout="wide")

# ─── Styles ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hero {display:flex; justify-content:space-between; align-items:center; gap:1rem;
       padding:1.1rem 1.4rem; border-radius:16px; margin-bottom:1rem;
       background:linear-gradient(120deg,#151d2b 0%,#1b2433 60%,#2a2214 100%);
       border:1px solid #263042;}
.hero h1 {margin:0; font-size:1.7rem;}
.hero p {margin:.2rem 0 0; color:#9AA6B8; font-size:.95rem;}
.chips {display:flex; gap:.5rem; flex-wrap:wrap;}
.chip {padding:.3rem .7rem; border-radius:999px; font-size:.8rem; border:1px solid #2e3a4f;
       background:#101722; color:#C9D2E0; white-space:nowrap;}
.chip b {color:#FFB020;}
.card {background:#121926; border:1px solid #232d3e; border-radius:14px; padding:1rem 1.1rem; margin-bottom:.8rem;}
.card-head {display:flex; justify-content:space-between; align-items:center; margin-bottom:.6rem;}
.muted {color:#8B97AA; font-size:.85rem;}
.plate {display:inline-flex; align-items:stretch; border:3px solid #111; border-radius:8px; overflow:hidden;
        background:#FAFAF5; box-shadow:0 2px 10px rgba(0,0,0,.35);}
.plate .ind {background:#1F4FB8; color:#fff; font-size:.62rem; font-weight:700; padding:0 .35rem;
             display:flex; align-items:flex-end; padding-bottom:.25rem;}
.plate .txt {color:#111; font:700 1.55rem/1 "Arial Narrow","Roboto Condensed",Arial,sans-serif;
             letter-spacing:.06em; padding:.4rem .7rem; white-space:nowrap;}
.plate.none .txt {color:#888; font-size:1.1rem;}
.pill {padding:.2rem .6rem; border-radius:999px; font-size:.75rem; font-weight:700; text-transform:uppercase;
       letter-spacing:.04em;}
.bar {height:6px; border-radius:6px; background:#243044; overflow:hidden; margin-top:.25rem;}
.bar > div {height:100%; border-radius:6px;}
.kv {display:grid; grid-template-columns:auto 1fr; gap:.25rem .9rem; font-size:.88rem; margin-top:.7rem;}
.kv span:nth-child(odd) {color:#8B97AA;}
div[data-testid="stMetric"] {background:#121926; border:1px solid #232d3e; border-radius:14px; padding:.8rem 1rem;}
</style>
""", unsafe_allow_html=True)


# ─── Cached resources ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading YOLOv8 models…")
def get_detector(model_name: str) -> VehicleDetector:
    return VehicleDetector(model_name)


@st.cache_resource(show_spinner=False)
def boot_index() -> int:
    return ensure_index()


def plate_html(text: str) -> str:
    if not text:
        return '<div class="plate none"><span class="ind">IND</span><span class="txt">not readable</span></div>'
    return f'<div class="plate"><span class="ind">IND</span><span class="txt">{html.escape(text)}</span></div>'


def pill(status: str) -> str:
    c = STATUS_COLORS.get(status, "#8B97AA")
    return f'<span class="pill" style="background:{c}22;color:{c};border:1px solid {c}66">{status}</span>'


def bar(value: float) -> str:
    c = "#3DDC97" if value >= 0.8 else "#FFB020" if value >= 0.5 else "#FF5C6C"
    return f'<div class="bar"><div style="width:{value*100:.0f}%;background:{c}"></div></div>'


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🅿️ Smart Parking")
    st.caption("YOLOv8 detection · plate OCR · RAG incident search")
    zone = st.selectbox("Active zone", ZONES)
    model_name = st.selectbox("Vehicle model", ["yolov8s.pt", "yolov8n.pt", "yolov8m.pt"],
                              help="n = fastest, m = most accurate")
    engine = ENGINES[st.selectbox("OCR engine", list(ENGINES))]
    st.divider()
    if st.button("Load demo incidents", width="stretch"):
        from utils.seed_data import seed
        seed()
        boot_index.clear()
        st.success("Demo incidents added.")
    st.caption("Chat answers need an `HF_TOKEN` secret (free Hugging Face token).")

detector = get_detector(model_name)
boot_index()
incidents = load_incidents()

# ─── Header ───────────────────────────────────────────────────────────────────
n_alerts = int(incidents["status"].isin(["flagged", "unauthorized", "anomaly"]).sum()) if not incidents.empty else 0
st.markdown(f"""
<div class="hero">
  <div><h1>Smart Parking Security</h1>
  <p>Detect vehicles, read Indian number plates and search the incident history in plain English.</p></div>
  <div class="chips">
    <span class="chip">Zone <b>{zone}</b></span>
    <span class="chip">Model <b>{model_name.replace('.pt','')}</b></span>
    <span class="chip">Incidents <b>{len(incidents)}</b></span>
    <span class="chip">Alerts <b>{n_alerts}</b></span>
  </div>
</div>""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["📷 Detect", "📋 Incident log", "💬 Ask the log", "📊 Analytics"])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 - Detect
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    source = st.radio("Input", ["Sample photo", "Upload image", "Upload video"], horizontal=True,
                      label_visibility="collapsed")

    frame, key = None, None
    if source == "Sample photo":
        if SAMPLES:
            names = [p.stem.replace("_", " ") for p in SAMPLES]
            pick = st.selectbox("Sample", names, label_visibility="collapsed")
            path = SAMPLES[names.index(pick)]
            frame, key = cv2.imread(str(path)), f"sample:{path.name}"
        else:
            st.info("No sample photos found in assets/samples.")
    elif source == "Upload image":
        up = st.file_uploader("Drop a photo of a car or a number plate", type=["jpg", "jpeg", "png", "webp"])
        if up:
            data = up.getvalue()
            frame = cv2.cvtColor(np.array(Image.open(up).convert("RGB")), cv2.COLOR_RGB2BGR)
            key = hashlib.md5(data).hexdigest()

    if frame is not None:
        cache_key = (key, model_name, engine)
        if st.session_state.get("result_key") != cache_key:
            with st.spinner("Detecting vehicles and reading plates…"):
                st.session_state.result = detector.detect_frame(frame, engine=engine)
                st.session_state.result_key = cache_key
                st.session_state.logged = set()
        result = st.session_state.result

        col_img, col_info = st.columns([3, 2], gap="large")
        col_img.image(cv2.cvtColor(result["annotated_frame"], cv2.COLOR_BGR2RGB), width="stretch")

        found = [v for v in result["vehicles"] if v["plate_bbox"] is not None]
        no_plate = [v["class"] for v in result["vehicles"] if v["plate_bbox"] is None]
        n_read = sum(1 for v in found if v["plate"].valid)
        col_info.markdown(f"#### {len(found)} plate(s) found · {n_read} read")
        if no_plate:
            counts = pd.Series(no_plate).value_counts()
            col_info.caption("Also seen, no plate in view: " + ", ".join(f"{n} {c}" for c, n in counts.items()))
        if not result["vehicles"]:
            col_info.info("No vehicles or plates found. Try a closer or sharper photo.")

        for i, v in enumerate(found):
            p = v["plate"]
            status, notes = analyse(p.text, v["class"], zone)
            flagged = bool(p.text) and is_plate_flagged(p.text)
            if flagged and status == "normal":
                status, notes = "flagged", "Plate is on the watch list"
            with col_info.container():
                c1, c2 = st.columns([3, 2])
                c1.markdown(f"""<div class="card-head"><span class="muted">#{i+1} · {v['class']}
                    · {v['confidence']:.0%}</span>{pill(status)}</div>{plate_html(p.pretty)}""",
                            unsafe_allow_html=True)
                if v["plate_crop"] is not None:
                    c2.image(cv2.cvtColor(v["plate_crop"], cv2.COLOR_BGR2RGB), width="stretch")
                fmt = "✓ valid Indian layout" if p.valid else ("✗ unusual layout" if p.text else "—")
                c1.markdown(f"""<div class="kv">
                    <span>Read confidence</span><span>{p.confidence:.0%}{bar(p.confidence)}</span>
                    <span>Format</span><span>{fmt}</span>
                    <span>OCR raw</span><span><code>{html.escape(p.raw) or '—'}</code> · {p.engine or '—'}</span>
                    </div>""", unsafe_allow_html=True)
                if flagged:
                    st.error("⚠️ This plate is on the watch list.")
                if notes:
                    st.caption(notes)
                done = i in st.session_state.logged
                if st.button("Logged ✓" if done else "Log incident", key=f"log{i}", disabled=done):
                    row = log_incident(p.text, v["class"], zone, status, notes)
                    ingest_incident(row)
                    st.session_state.logged.add(i)
                    st.toast(f"Logged {p.pretty or 'UNKNOWN'} as {row['id']}")
                    st.rerun()
                st.divider()

    if source == "Upload video":
        upv = st.file_uploader("Drop a video", type=["mp4", "avi", "mov", "mkv"])
        c1, c2 = st.columns(2)
        every_n = c1.slider("Analyse every n-th frame", 1, 30, 6)
        max_frames = c2.slider("Stop after frame", 60, 3000, 600, step=60)
        if upv and st.button("Process video", type="primary"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upv.name).suffix) as tmp:
                tmp.write(upv.getvalue())
                tmp_path = tmp.name
            total = min(int(cv2.VideoCapture(tmp_path).get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames, max_frames)
            frame_ph, prog = st.empty(), st.progress(0.0)
            reads = []
            try:
                for idx, res in detector.detect_video(tmp_path, every_n, max_frames, engine):
                    frame_ph.image(cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB), width="stretch")
                    prog.progress(min(idx / max(total, 1), 1.0), text=f"Frame {idx}/{total}")
                    reads += [(v["plate"].pretty, v["class"]) for v in res["vehicles"] if v["plate"].valid]
            finally:
                os.unlink(tmp_path)
            prog.empty()
            votes = vote([r[0] for r in reads])
            st.session_state.video_plates = [
                {"plate": t, "frames": n, "vehicle": next(c for r, c in reads if r == t)} for t, n in votes]

        if st.session_state.get("video_plates"):
            st.markdown("#### Plates seen in the video")
            st.caption("Each plate is read in many frames; the most frequent reading is kept.")
            vp = pd.DataFrame(st.session_state.video_plates)
            st.dataframe(vp, width="stretch", hide_index=True)
            if st.button("Log all plates seen 2+ times"):
                for r in vp[vp["frames"] >= 2].itertuples():
                    status, notes = analyse(r.plate.replace(" ", ""), r.vehicle, zone)
                    ingest_incident(log_incident(r.plate.replace(" ", ""), r.vehicle, zone, status, notes))
                st.success("Logged.")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 - Incident log
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    df = load_incidents()
    if df.empty:
        st.info("No incidents yet. Log a detection, or click **Load demo incidents** in the sidebar.")
    else:
        f1, f2, f3 = st.columns([2, 2, 1.5])
        status_filter = f1.multiselect("Status", sorted(df["status"].unique()), default=sorted(df["status"].unique()))
        zone_filter = f2.multiselect("Zone", sorted(df["zone"].unique()), default=sorted(df["zone"].unique()))
        plate_search = f3.text_input("Search plate", placeholder="e.g. KA01")

        filt = df[df["status"].isin(status_filter) & df["zone"].isin(zone_filter)]
        if plate_search:
            filt = filt[filt["plate"].str.contains(plate_search.upper().replace(" ", ""), na=False)]

        styled = filt.style.map(
            lambda s: f"color:{STATUS_COLORS.get(s, '#E6EAF2')};font-weight:600", subset=["status"])
        st.dataframe(styled, width="stretch", hide_index=True, column_config={
            "timestamp": st.column_config.DatetimeColumn("Time", format="D MMM YYYY, HH:mm"),
            "plate": "Plate", "vehicle_class": "Vehicle", "zone": "Zone", "status": "Status", "notes": "Notes"})
        c1, c2 = st.columns([4, 1])
        c1.caption(f"Showing {len(filt)} of {len(df)} incidents")
        c2.download_button("Download CSV", filt.to_csv(index=False).encode(), "incidents_export.csv",
                           "text/csv", width="stretch")

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 - Ask the log (RAG)
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.caption(f"Questions are answered from the incident log ({index_count()} incidents indexed) "
               "with semantic search + Llama 3.1 8B.")
    if not os.getenv("HF_TOKEN"):
        st.warning("`HF_TOKEN` is not set, so the assistant can show matching incidents but not write an answer.")

    st.session_state.setdefault("chat", [])
    examples = ["Was plate KA01XY9999 flagged recently?", "Which zone had the most incidents?",
                "List the unauthorized vehicles", "Any trucks in the VIP lot?"]
    cols = st.columns(len(examples))
    clicked = next((q for c, q in zip(cols, examples) if c.button(q, width="stretch")), None)
    query = st.chat_input("Ask about the incident history…") or clicked

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m.get("retrieved"):
                with st.expander(f"{len(m['retrieved'])} matching incidents"):
                    st.dataframe(pd.DataFrame(m["retrieved"]), width="stretch", hide_index=True)

    if query:
        st.session_state.chat.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)
        with st.chat_message("assistant"):
            with st.spinner("Searching the incident log…"):
                out = ask(query)
            st.write(out["answer"])
            if out["retrieved_docs"]:
                with st.expander(f"{len(out['retrieved_docs'])} matching incidents"):
                    st.dataframe(pd.DataFrame(out["retrieved_docs"]), width="stretch", hide_index=True)
        st.session_state.chat.append({"role": "assistant", "content": out["answer"],
                                      "retrieved": out["retrieved_docs"]})

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 - Analytics
# ═══════════════════════════════════════════════════════════════════════════════
with tab4:
    df = load_incidents()
    if df.empty:
        st.info("No data yet.")
    else:
        m = st.columns(4)
        m[0].metric("Total incidents", len(df))
        m[1].metric("Flagged", int((df["status"] == "flagged").sum()))
        m[2].metric("Unauthorized", int((df["status"] == "unauthorized").sum()))
        m[3].metric("Anomalies", int((df["status"] == "anomaly").sum()))

        layout = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=50, b=10), font=dict(color="#C9D2E0"))
        a, b = st.columns(2)
        fig1 = px.pie(df, names="status", title="Incidents by status", hole=0.55,
                      color="status", color_discrete_map=STATUS_COLORS)
        fig1.update_layout(**layout)
        a.plotly_chart(fig1, width="stretch")

        by_zone = df.groupby(["zone", "status"]).size().reset_index(name="count")
        fig2 = px.bar(by_zone, x="zone", y="count", color="status", title="Incidents by zone",
                      color_discrete_map=STATUS_COLORS)
        fig2.update_layout(**layout, barmode="stack", xaxis_title=None, yaxis_title=None)
        b.plotly_chart(fig2, width="stretch")

        df["hour"] = df["timestamp"].dt.floor("h")
        tl = df.groupby(["hour", "status"]).size().reset_index(name="count")
        fig3 = px.bar(tl, x="hour", y="count", color="status", title="Timeline (per hour)",
                      color_discrete_map=STATUS_COLORS)
        fig3.update_layout(**layout, xaxis_title=None, yaxis_title=None)
        st.plotly_chart(fig3, width="stretch")
