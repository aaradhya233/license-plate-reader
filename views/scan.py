"""Scan: drop a photo or video, see every plate read, log what matters."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from ui import (thumb, SAMPLES, ZONES, VEHICLE_ICON, fix_html, get_detector, icon, legend, meter,
                plate_html, status_tag, india_map)
from utils import counter
from utils.share_card import make_card
from yolo_module.states import district_of, state_of
from utils.anomaly_detector import analyse
from utils.incident_logger import is_plate_flagged, log_incident
from rag_module.vector_store import ingest_incident
from yolo_module.detector import vote

ss = st.session_state
ss.setdefault("upload_key", 0)
ss.setdefault("src", None)          # {"kind": "image"|"video", "key": str, ...}
ss.setdefault("cam", False)
IMG_TYPES = ["jpg", "jpeg", "png", "webp"]
VID_TYPES = ["mp4", "mov", "avi", "mkv"]


def reset():
    ss.src, ss.result, ss.result_key, ss.video_plates = None, None, None, None
    ss.upload_key += 1
    ss.cam = False


def nice(name: str) -> str:
    return name.replace("_", " ").title().replace("Vip", "VIP")


# ─── Top bar: zone · new scan · settings ──────────────────────────────────────
c_zone, _, c_save, c_new, c_set = st.columns([2.2, 3.8, 1.2, 1.2, 0.6], vertical_alignment="bottom")
c_zone.selectbox(":material/location_on: Zone", ZONES, key="zone", format_func=nice)
if ss.src:
    c_new.button("New", icon=":material/add_a_photo:", on_click=reset, width="stretch")
with c_set.popover("", icon=":material/tune:", help="Settings"):
    st.selectbox("Detector", ["yolov8s.pt", "yolov8n.pt", "yolov8m.pt"], key="model_name",
                 format_func=lambda m: {"yolov8n.pt": "Fast", "yolov8s.pt": "Balanced",
                                        "yolov8m.pt": "Accurate"}[m])
    st.selectbox("Plate reader", ["auto", "fast", "easyocr"], key="engine",
                 format_func=lambda e: {"auto": "Best (both)", "fast": "Plate model",
                                        "easyocr": "EasyOCR"}[e])
    st.slider("Video: every n-th frame", 1, 30, 6, key="every_n")

detector = get_detector(ss.model_name)
zone = ss.zone

# ─── Empty state: drop zone + samples ─────────────────────────────────────────
if not ss.src:
    up = st.file_uploader("Drop a photo or video", type=IMG_TYPES + VID_TYPES,
                          key=f"up{ss.upload_key}", label_visibility="collapsed")
    if up:
        data = up.getvalue()
        kind = "video" if up.name.rsplit(".", 1)[-1].lower() in VID_TYPES else "image"
        ss.src = {"kind": kind, "key": hashlib.md5(data).hexdigest(), "data": data, "name": up.name}
        st.rerun()

    # Camera: take a photo with the phone or laptop camera
    _, cam_col, _ = st.columns([2, 1.2, 2])
    if not ss.cam:
        if cam_col.button("Camera", icon=":material/photo_camera:", width="stretch"):
            ss.cam = True
            st.rerun()
    else:
        shot = st.camera_input("Point at a number plate", key=f"cam{ss.upload_key}",
                               label_visibility="collapsed")
        if shot:
            data = shot.getvalue()
            ss.src = {"kind": "image", "key": hashlib.md5(data).hexdigest(), "data": data, "name": "camera.jpg"}
            st.rerun()

    st.markdown(f'<p class="muted" style="margin:.6rem 0 .3rem">{icon("touch_app")} or try one</p>',
                unsafe_allow_html=True)
    cols = st.columns(len(SAMPLES), gap="medium")
    for col, path in zip(cols, SAMPLES):
        with col:
            st.image(thumb(str(path)), width="stretch")
            if st.button(nice(path.stem.split("_")[0]) if "Close" not in path.stem else "Close-up",
                         icon=":material/play_arrow:", key=f"s_{path.name}", width="stretch"):
                ss.src = {"kind": "image", "key": f"sample:{path.name}", "path": str(path)}
                st.rerun()

    st.write("")
    st.markdown(f"""<div class="steps">
        <div>{icon("add_a_photo")}<span>Drop</span></div><span class="arrow">{icon("arrow_forward")}</span>
        <div>{icon("pin")}<span>Read</span></div><span class="arrow">{icon("arrow_forward")}</span>
        <div>{icon("bookmark_add")}<span>Log</span></div></div>""", unsafe_allow_html=True)
    st.write("")
    st.markdown(f'<div style="display:flex;justify-content:center">{legend()}</div>', unsafe_allow_html=True)
    n_read = counter.total()
    if n_read:
        st.markdown(f'<div class="counter">{icon("pin")} <b>{n_read:,}</b> plate{"s" if n_read != 1 else ""} read so far</div>',
                    unsafe_allow_html=True)
    st.stop()

src = ss.src

# ─── Photo ────────────────────────────────────────────────────────────────────
if src["kind"] == "image":
    if "path" in src:
        frame = cv2.imread(src["path"])
    else:
        frame = cv2.cvtColor(np.array(Image.open(__import__("io").BytesIO(src["data"])).convert("RGB")),
                             cv2.COLOR_RGB2BGR)

    key = (src["key"], ss.model_name, ss.engine, zone)
    if ss.get("result_key") != key:
        with st.spinner("Reading plates…"):
            res = detector.detect_frame(frame, engine=ss.engine)
        # Rules run once per scan (they keep a short history of sightings)
        for v in res["vehicles"]:
            if v["plate_bbox"] is None:
                continue
            p = v["plate"]
            v["status"], v["notes"] = analyse(p.text, v["class"], zone)
            if p.text and is_plate_flagged(p.text):
                v["status"], v["notes"] = "flagged", "On the watch list"
        ss.result, ss.result_key, ss.logged = res, key, set()
        counter.bump(sum(1 for v in res["vehicles"] if v.get("plate") and v["plate"].valid))
    res = ss.result

    found = [v for v in res["vehicles"] if v["plate_bbox"] is not None]
    no_plate = [v["class"] for v in res["vehicles"] if v["plate_bbox"] is None]
    states = {v["plate"].text: state_of(v["plate"].text) for v in found if v["plate"].valid}

    card = make_card(res["annotated_frame"], [
        {"pretty": v["plate"].pretty, "status": v["status"],
         "state": (states.get(v["plate"].text) or (None, ""))[1]} for v in found])
    c_save.download_button("Save", card, "plate-scan.png", "image/png", icon=":material/download:",
                           width="stretch", help="Download this result as an image")

    left, right = st.columns([7, 5], gap="large")
    left.image(cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB), width="stretch")

    with right:
        if not res["vehicles"]:
            st.markdown(f'<div class="big-empty">{icon("search_off")}Nothing found. '
                        f'Try a closer, sharper photo.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f"### {len(found)} plate{'s' if len(found) != 1 else ''}")
            if no_plate:
                counts = pd.Series(no_plate).value_counts()
                chips = " ".join(f'{icon(VEHICLE_ICON.get(c, "help"))} ×{n}' for c, n in counts.items())
                st.markdown(f'<p class="muted">{chips} &nbsp;no plate in view</p>', unsafe_allow_html=True)
            codes = {x[0] for x in states.values() if x}
            if codes:
                names = sorted({x[1] for x in states.values() if x})
                m1, m2 = st.columns([1, 1.3], vertical_alignment="center")
                m1.markdown(india_map(codes), unsafe_allow_html=True)
                m2.markdown("".join(f'<div class="where">{icon("location_on", "#C8372D", True)} {n}</div>'
                                    for n in names), unsafe_allow_html=True)

        for i, v in enumerate(found):
            p = v["plate"]
            with st.container(border=True, key=f"pcard{i}"):
                st.markdown(f"""<div class="vrow"><span>{icon(VEHICLE_ICON.get(v['class'], 'help'))}
                    {"Plate" if v['class'] == "plate only" else v['class'].title()}</span>{status_tag(v['status'])}</div>""", unsafe_allow_html=True)
                a, b = st.columns([3, 2], vertical_alignment="center")
                a.markdown(plate_html(p.pretty, logged=i in ss.logged), unsafe_allow_html=True)
                b.image(cv2.cvtColor(v["plate_crop"], cv2.COLOR_BGR2RGB), width="stretch")

                where = state_of(p.text) if p.valid else None
                rto = district_of(p.text) if p.valid else None
                extra = fix_html(p.raw, p.text)
                if where or extra:
                    w = (f'<span class="where">{icon("location_on")} {where[1]}'
                         f'{" · RTO " + rto if rto else ""}</span>') if where else ""
                    st.markdown(f'<div style="display:flex;justify-content:space-between;gap:.5rem;'
                                f'flex-wrap:wrap;margin:.35rem 0 .1rem">{w}{extra}</div>', unsafe_allow_html=True)
                fmt = (icon("verified", "#1E8E4E", True) if p.valid else
                       icon("help", "#C77700", True) if p.text else "")
                c1, c2, c3 = st.columns([3, 1.4, 0.8], vertical_alignment="center")
                c1.markdown(f'<span class="muted">{meter(p.confidence)}&nbsp; {p.confidence:.0%} &nbsp;{fmt}</span>',
                            unsafe_allow_html=True)
                done = i in ss.logged
                if c2.button("" if done else "Log", key=f"log{i}", disabled=done, width="stretch",
                             help="Logged" if done else "Add to the log",
                             icon=":material/check:" if done else ":material/bookmark_add:",
                             type="secondary" if done else "primary"):
                    row = log_incident(p.text, v["class"], zone, v["status"], v["notes"])
                    ingest_incident(row)
                    ss.logged.add(i)
                    st.toast(f"Logged {p.pretty or 'unknown plate'}", icon=":material/bookmark_added:")
                    st.rerun()
                with c3.popover("", icon=":material/info:"):
                    st.markdown(f"**Read** `{p.raw or '—'}` → `{p.text or '—'}`")
                    st.markdown(f"**Format** {'Indian plate ✓' if p.valid else 'not a known Indian layout'}")
                    st.markdown(f"**Engine** {p.engine or '—'}")
                    if v["notes"]:
                        st.markdown(f"**Note** {v['notes']}")

# ─── Video ────────────────────────────────────────────────────────────────────
else:
    left, right = st.columns([7, 5], gap="large")
    left.video(src["data"])
    with right:
        if not ss.get("video_plates"):
            st.markdown(f'<div class="big-empty">{icon("movie")}Every few frames are scanned; '
                        f'each plate keeps its most common reading.</div>', unsafe_allow_html=True)
            if st.button("Scan video", icon=":material/play_arrow:", type="primary", width="stretch"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(src["name"]).suffix) as tmp:
                    tmp.write(src["data"])
                    tmp_path = tmp.name
                n_total = int(cv2.VideoCapture(tmp_path).get(cv2.CAP_PROP_FRAME_COUNT)) or 600
                n_total = min(n_total, 3000)
                prog, live, reads = st.progress(0.0), left.empty(), []
                try:
                    for idx, r in detector.detect_video(tmp_path, ss.get("every_n", 6), n_total, ss.engine):
                        live.image(cv2.cvtColor(r["annotated_frame"], cv2.COLOR_BGR2RGB), width="stretch")
                        prog.progress(min(idx / n_total, 1.0))
                        reads += [(v["plate"].pretty, v["class"]) for v in r["vehicles"] if v["plate"].valid]
                finally:
                    os.unlink(tmp_path)
                ss.video_plates = [{"plate": t, "n": n, "vehicle": next(c for x, c in reads if x == t)}
                                   for t, n in vote([x for x, _ in reads])]
                counter.bump(len(ss.video_plates))
                ss.video_plates = ss.video_plates or [{"plate": "", "n": 0, "vehicle": ""}]
                st.rerun()
        else:
            plates = [p for p in ss.video_plates if p["plate"]]
            st.markdown(f"### {len(plates)} plate{'s' if len(plates) != 1 else ''}")
            if not plates:
                st.markdown(f'<div class="big-empty">{icon("search_off")}No readable plates.</div>',
                            unsafe_allow_html=True)
            for p in plates:
                a, b = st.columns([3, 1], vertical_alignment="center")
                where = state_of(p["plate"].replace(" ", ""))
                a.markdown(f'{plate_html(p["plate"], small=True)} &nbsp;'
                           f'{icon(VEHICLE_ICON.get(p["vehicle"], "help"))}'
                           f'{" &nbsp;<span class=muted>" + where[1] + "</span>" if where else ""}',
                           unsafe_allow_html=True)
                b.markdown(f'<span class="muted" title="frames">{icon("burst_mode")} ×{p["n"]}</span>',
                           unsafe_allow_html=True)
            sure = [p for p in plates if p["n"] >= 2]
            if sure and st.button(f"Log {len(sure)}", icon=":material/bookmark_add:", type="primary",
                                  help="Logs plates seen in 2 or more frames", width="stretch"):
                for p in sure:
                    t = p["plate"].replace(" ", "")
                    status, notes = analyse(t, p["vehicle"], zone)
                    ingest_incident(log_incident(t, p["vehicle"], zone, status, notes))
                st.toast(f"Logged {len(sure)} plates", icon=":material/bookmark_added:")
