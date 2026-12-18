"""Shared look and helpers for every page."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
SAMPLES = sorted((ROOT / "assets" / "samples").glob("*.jpg"))
ZONES = ["Gate_A", "Gate_B", "Gate_C", "VIP_LOT", "COMPACT_ONLY"]

# Status: symbol, short label, colour, Material icon
STATUS = {
    "normal":       ("✓", "Clear",   "#1E8E4E", "check_circle"),
    "flagged":      ("!", "Watch",   "#C77700", "visibility"),
    "unauthorized": ("✕", "Blocked", "#C8372D", "block"),
    "anomaly":      ("~", "Unusual", "#5B5BD6", "error"),
}
STATUS_COLORS = {k: v[2] for k, v in STATUS.items()}
VEHICLE_ICON = {"car": "directions_car", "motorcycle": "two_wheeler", "bus": "directions_bus",
                "truck": "local_shipping", "plate only": "pin"}

_GRAIN = ("<svg xmlns='http://www.w3.org/2000/svg' width='240' height='240'>"
         "<filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/>"
         "<feColorMatrix values='0 0 0 0 .42  0 0 0 0 .33  0 0 0 0 .2  0 0 0 .9 0'/></filter>"
         "<rect width='100%' height='100%' filter='url(#n)' opacity='.28'/></svg>")

CSS = """
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600&family=Material+Symbols+Rounded:opsz,wght,FILL@20..48,400..600,0..1&display=block">
<style>
/* sand background with a faint grain */
.stApp {background-color: #EADFCB;
  background-image: url("data:image/svg+xml,{GRAIN_SVG}"),
    radial-gradient(1200px 600px at 15% -10%, rgba(255,250,240,.75), transparent 60%),
    radial-gradient(900px 500px at 110% 110%, rgba(196,170,128,.35), transparent 60%);
  background-attachment: fixed;}
header[data-testid="stHeader"] {background: rgba(234,223,203,.82); backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(120,95,60,.12);}
/* white cards that lift off the sand */
section[data-testid="stFileUploaderDropzone"], div[data-testid="stMetric"], div[data-testid="stDataFrame"],
div[data-testid="stImage"] img {box-shadow: 0 1px 2px rgba(80,60,30,.06), 0 8px 24px rgba(80,60,30,.08);}
div[data-testid="stImage"] img {border-radius: 10px;}
.where {display: flex; align-items: center; gap: .35rem; color: #4A4E55; font-size: .9rem;}
/* what the AI saw -> what it means */
.fix {font: 500 .95rem/1.4 ui-monospace, 'Cascadia Mono', Consolas, monospace; color: #8A8E96;}
.fix .raw {text-decoration: line-through; text-decoration-color: rgba(200,55,45,.45);}
.fix b {color: #1E8E4E; background: rgba(30,142,78,.12); border-radius: 3px; padding: 0 1px; font-weight: 700;}
/* logged: a short pop + stamp */
@keyframes pop {0% {transform: scale(1);} 35% {transform: scale(1.08) rotate(-1deg);} 100% {transform: scale(1);}}
.plate.logged {animation: pop .45s ease-out; position: relative;}
.plate.logged::after {content: "check"; font-family: 'Material Symbols Rounded'; font-feature-settings: 'liga';
       position: absolute; right: -10px; top: -10px; width: 22px; height: 22px; border-radius: 50%;
       background: #1E8E4E; color: #fff; font-size: 15px; line-height: 22px; text-align: center;}
.counter {text-align: center; color: #6B6F76; font-size: .9rem; margin-top: .3rem;}
.counter b {font: 600 1.35rem/1 'Barlow Condensed', sans-serif; color: #16181D; letter-spacing: .02em;}
div[class*="st-key-pcard"] {background: #FFFFFF; border-color: #E5DAC4 !important; border-radius: 14px;
       box-shadow: 0 1px 2px rgba(80,60,30,.06), 0 10px 28px rgba(80,60,30,.09);}
.block-container {padding-top: 4.6rem; padding-bottom: 3rem; max-width: 1240px;}
.ms {font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1;
     font-size: 1.15em; vertical-align: -0.2em; letter-spacing: normal; text-transform: none;
     white-space: nowrap; direction: ltr; -webkit-font-smoothing: antialiased; font-feature-settings: 'liga';}
.ms.fill {font-variation-settings: 'FILL' 1;}

/* number plate */
.plate {display: inline-flex; align-items: stretch; border: 2.5px solid #16181D; border-radius: 7px;
        background: #fff; line-height: 1;}
.plate .ind {white-space: nowrap; border-radius: 4px 0 0 4px; background: #1F4FB8; color: #fff; font: 700 .55rem/1 'Public Sans', sans-serif;
             padding: 0 .3rem .3rem; display: flex; align-items: flex-end;}
.plate .txt {font: 600 1.9rem/1 'Barlow Condensed', 'Arial Narrow', sans-serif; color: #16181D;
             letter-spacing: .05em; padding: .38rem .7rem .32rem; white-space: nowrap;}
.plate.sm .txt {font-size: 1.35rem; padding: .25rem .5rem .2rem;}
.plate.none {border-style: dashed; border-color: #A3A6AD;}
.plate.none .ind {background: #C9CBD0;}
.plate.none .txt {color: #8A8E96;}

/* status tag */
.tag {display: inline-flex; align-items: center; gap: .3rem; font-weight: 600; font-size: .9rem;}
.legend {display: flex; gap: 1.2rem; flex-wrap: wrap; color: #4A4E55; font-size: .9rem;}

/* confidence meter: 5 segments */
.meter {display: inline-flex; gap: 3px; vertical-align: middle;}
.meter i {width: 14px; height: 6px; border-radius: 2px; background: #E6DCCB;}

.vrow {display: flex; align-items: center; justify-content: space-between; gap: .5rem;
       color: #4A4E55; font-size: .9rem; margin-bottom: .55rem;}
.steps {display: flex; gap: 2.2rem; justify-content: center; color: #4A4E55; margin: .4rem 0 0;}
.steps div {display: flex; flex-direction: column; align-items: center; gap: .35rem; font-size: .9rem;}
.steps .ms {font-size: 1.9rem; color: #16181D;}
.steps .arrow {color: #B5B7BC; font-size: 1.3rem; align-self: center; margin-top: -1.2rem;}
.muted {color: #6B6F76; font-size: .88rem;}
.big-empty {text-align: center; color: #6B6F76; padding: 2.5rem 0;}
.big-empty .ms {font-size: 2.6rem; color: #B5B7BC; display: block; margin-bottom: .4rem;}

section[data-testid="stFileUploaderDropzone"] {min-height: 210px; display: flex; flex-direction: column;
       justify-content: center; align-items: center; gap: .9rem; text-align: center;
       background: rgba(255,255,255,.92); border: 2px dashed #CDBB98; border-radius: 16px; cursor: pointer;
       transition: border-color .15s, background .15s;}
section[data-testid="stFileUploaderDropzone"] > div {order: 1;}
section[data-testid="stFileUploaderDropzone"] > span, section[data-testid="stFileUploaderDropzone"] > button {order: 2;}
section[data-testid="stFileUploaderDropzone"]:hover {border-color: #16181D; background: #fff;}
section[data-testid="stFileUploaderDropzone"]::before {content: "add_a_photo"; font-family: 'Material Symbols Rounded';
       font-size: 2.8rem; line-height: 1; color: #16181D; font-feature-settings: 'liga';}
div[data-testid="stFileUploaderDropzoneInstructions"] {display: flex; flex-direction: column; align-items: center;}
div[data-testid="stFileUploaderDropzoneInstructions"]::before {content: "Drop a photo or video";
       font-weight: 600; font-size: 1.1rem; color: #16181D; margin-bottom: .2rem;}
div[data-testid="stMetric"] {background: #fff; border: 1px solid #E5DAC4; border-radius: 10px; padding: .8rem 1rem;}
</style>
"""


def inject_css():
    from urllib.parse import quote
    css = CSS.replace("{GRAIN_SVG}", quote(_GRAIN, safe=""))
    # A blank line would end the HTML block in markdown, so drop them
    st.markdown("\n".join(l for l in css.splitlines() if l.strip()), unsafe_allow_html=True)


def icon(name: str, color: str | None = None, fill: bool = False) -> str:
    style = f' style="color:{color}"' if color else ""
    return f'<span class="ms{" fill" if fill else ""}"{style}>{name}</span>'


def plate_html(text: str, small: bool = False, logged: bool = False) -> str:
    cls = ("plate sm" if small else "plate") + (" logged" if logged else "")
    if not text:
        return f'<span class="{cls} none"><span class="ind">IND</span><span class="txt">? ? ?</span></span>'
    return f'<span class="{cls}"><span class="ind">IND</span><span class="txt">{html.escape(text)}</span></span>'


@st.cache_data(show_spinner=False)
def _india():
    import json
    return json.loads((ROOT / "assets" / "india_states.json").read_text())


def india_map(codes: set[str], width: int = 170) -> str:
    """Small map of India (state shapes) with the given plate states filled in."""
    m = _india()
    codes = {"DD" if c == "DN" else c for c in codes}   # merged UT since 2020
    paths, pins = [], []
    for code, v in m["states"].items():
        on = code in codes
        paths.append(f'<path d="{v["d"]}" fill="{"#16181D" if on else "#FFFBF3"}" '
                     f'stroke="{"#16181D" if on else "#CDBB98"}" stroke-width=".6"><title>{code}</title></path>')
        if on:
            x, y = v["c"]
            pins.append(f'<circle cx="{x}" cy="{y}" r="5.5" fill="#C8372D" stroke="#fff" stroke-width="2"/>')
    return (f'<svg viewBox="0 0 {m["w"]} {m["h"]}" width="{width}" role="img" aria-label="Map of India" '
            f'style="display:block;filter:drop-shadow(0 6px 14px rgba(80,60,30,.12))">'
            f'{"".join(paths)}{"".join(pins)}</svg>')


def fix_html(raw: str, text: str) -> str:
    """Raw OCR text -> corrected plate, with the changed characters highlighted. '' if nothing changed."""
    from yolo_module.plate_format import clean
    r = clean(raw)
    if r.startswith("IND") and len(r) - 3 == len(text):
        r = r[3:]
    if not text or r == text or len(r) != len(text):
        return ""
    out = "".join(f"<b>{t}</b>" if a != t else t for a, t in zip(r, text))
    return (f'<div class="fix" title="What the AI read, and the fix by Indian plate rules">'
            f'{icon("auto_fix_high")} <span class="raw">{html.escape(r)}</span> → {out}</div>')


def status_tag(status: str) -> str:
    _, label, color, ic = STATUS.get(status, ("?", status, "#6B6F76", "help"))
    return f'<span class="tag" style="color:{color}">{icon(ic, color, fill=True)}{label}</span>'


def meter(conf: float) -> str:
    n = max(0, min(5, round(conf * 5)))
    color = "#1E8E4E" if conf >= 0.8 else "#C77700" if conf >= 0.5 else "#C8372D"
    segs = "".join(f'<i style="background:{color}"></i>' if k < n else "<i></i>" for k in range(5))
    return f'<span class="meter" title="Read confidence {conf:.0%}">{segs}</span>'


def legend() -> str:
    return '<div class="legend">' + "".join(status_tag(s) for s in STATUS) + "</div>"


def status_label(status: str) -> str:
    sym, label, _, _ = STATUS.get(status, ("?", status, "", ""))
    return f"{sym} {label}"


@st.cache_data(show_spinner=False)
def thumb(path: str, w: int = 480, h: int = 330):
    """Same-size sample thumbnails: centre crop to one aspect ratio."""
    from PIL import Image, ImageOps
    im = Image.open(path).convert("RGB")
    if im.width / im.height > 2:   # very wide close-ups: show whole, on dark
        return ImageOps.pad(im, (w, h), Image.LANCZOS, color=(22, 24, 29))
    return ImageOps.fit(im, (w, h), Image.LANCZOS)


@st.cache_resource(show_spinner="Loading models…")
def get_detector(model_name: str):
    from yolo_module.detector import VehicleDetector
    return VehicleDetector(model_name)


@st.cache_resource(show_spinner=False)
def boot_index() -> int:
    from rag_module.vector_store import ensure_index
    return ensure_index()
