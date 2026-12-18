"""Shareable result image: the annotated photo with a strip of plate badges below."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT = ROOT / "assets" / "fonts" / "BarlowCondensed-SemiBold.ttf"
SAND, INK, BLUE, MUTED = (234, 223, 203), (22, 24, 29), (31, 79, 184), (107, 111, 118)
STATUS = {"normal": ("CLEAR", (30, 142, 78)), "flagged": ("WATCH", (199, 119, 0)),
          "unauthorized": ("BLOCKED", (200, 55, 45)), "anomaly": ("UNUSUAL", (91, 91, 214))}


def _font(size):
    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.load_default()


def make_card(annotated_bgr: np.ndarray, plates: list[dict], width: int = 1200) -> bytes:
    """plates: [{"pretty", "status", "state"}]. Returns PNG bytes."""
    photo = Image.fromarray(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
    photo = photo.resize((width, round(photo.height * width / photo.width)), Image.LANCZOS)

    pad, row_h = 40, 92
    rows = max(1, len(plates))
    card = Image.new("RGB", (width + 2 * pad, photo.height + 2 * pad + rows * row_h + 70), SAND)
    card.paste(photo, (pad, pad))
    d = ImageDraw.Draw(card)
    f_plate, f_small, f_tiny = _font(52), _font(30), _font(22)

    y = photo.height + pad + 26
    if not plates:
        d.text((pad, y + 20), "No plates read", font=f_small, fill=MUTED)
    for p in plates:
        text = p.get("pretty") or "? ? ?"
        tw = d.textlength(text, font=f_plate)
        x0, x1, y1 = pad, pad + 34 + tw + 36, y + 70
        d.rounded_rectangle((x0, y, x1, y1), radius=10, fill=(255, 255, 255), outline=INK, width=4)
        d.rounded_rectangle((x0 + 4, y + 4, x0 + 30, y1 - 4), radius=5, fill=BLUE)
        d.text((x0 + 9, y1 - 26), "IND", font=_font(13), fill=(255, 255, 255))
        d.text((x0 + 48, y + 7), text, font=f_plate, fill=INK)
        label, color = STATUS.get(p.get("status"), ("", MUTED))
        if label:
            d.ellipse((x1 + 24, y + 14, x1 + 42, y + 32), fill=color)
        d.text((x1 + 52, y + 6), label, font=f_small, fill=color)
        if p.get("state"):
            d.text((x1 + 52, y + 40), p["state"], font=f_tiny, fill=MUTED)
        y += row_h

    d.text((pad, card.height - 48), "SMART PARKING  ·  read with YOLOv8 + plate OCR", font=f_tiny, fill=MUTED)
    buf = io.BytesIO()
    card.save(buf, "PNG", optimize=True)
    return buf.getvalue()
