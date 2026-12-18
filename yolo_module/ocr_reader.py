"""
License plate OCR.

Pipeline for one plate crop:
  1. Prepare the crop: a thin border for the plate model; upscaling and
     contrast boost (CLAHE) for EasyOCR.
  2. Read it with a plate-specific OCR model (fast-plate-ocr, several
     variants that vote). EasyOCR is the
     fallback, with all text lines joined top-to-bottom so two-row plates
     (common on Indian bikes and trucks) are read in full.
  3. Snap the text to an Indian plate layout (plate_format.parse), which fixes
     look-alike mistakes such as O/0, I/1, B/8.

read_plate() returns a PlateRead with the corrected text, a confidence score
and whether the result matches a valid Indian layout.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from yolo_module.plate_format import parse, clean

FAST_MODEL = os.getenv("PLATE_OCR_MODEL", "cct-xs-v2-global-model")
ALLOW = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

_fast = None
_easy = None


@dataclass
class PlateRead:
    text: str = ""            # corrected plate, "" if nothing readable
    pretty: str = ""          # spaced for display
    raw: str = ""             # what the OCR engine returned
    confidence: float = 0.0   # 0-1
    valid: bool = False       # matches an Indian layout
    engine: str = ""
    candidates: list = field(default_factory=list)


# ─── Engines ──────────────────────────────────────────────────────────────────
def _get_fast():
    global _fast
    if _fast is None:
        try:
            from fast_plate_ocr import LicensePlateRecognizer
            _fast = LicensePlateRecognizer(FAST_MODEL, device="cpu")
        except Exception as e:  # missing package or model download failed
            print(f"[OCR] fast-plate-ocr unavailable ({e}); using EasyOCR")
            _fast = False
    return _fast


def _get_easy():
    global _easy
    if _easy is None:
        import easyocr
        _easy = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _easy


def _read_fast(img_bgr: np.ndarray) -> tuple[str, float] | None:
    model = _get_fast()
    if not model:
        return None
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pred = model.run(rgb, return_confidence=True)
    # API: list[PlatePrediction] in new versions, (texts, probs) in older ones
    if isinstance(pred, tuple):
        texts, probs = pred
        text, p = texts[0], np.asarray(probs[0])
    else:
        item = pred[0]
        text = getattr(item, "plate", item)
        p = np.asarray(getattr(item, "char_probs", [1.0]))
    text = text.replace("_", "")  # "_" is the padding symbol
    conf = float(np.mean(p[: max(len(text), 1)])) if p.size else 0.0
    return text, conf


def _read_easy(img_bgr: np.ndarray) -> tuple[str, float] | None:
    res = _get_easy().readtext(img_bgr, detail=1, paragraph=False, allowlist=ALLOW,
                               width_ths=1.0, text_threshold=0.5, low_text=0.3)
    res = [r for r in res if len(clean(r[1])) >= 1]
    if not res:
        return None
    # Join every text box in reading order: by row, then left to right.
    hs = [abs(r[0][2][1] - r[0][0][1]) for r in res]
    row_h = max(np.median(hs), 1)
    res.sort(key=lambda r: (round(r[0][0][1] / (row_h * 0.8)), r[0][0][0]))
    text = "".join(clean(r[1]) for r in res)
    conf = float(np.mean([r[2] for r in res]))
    return text, conf


# ─── Pre-processing ───────────────────────────────────────────────────────────
def _bgr(crop: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop


def _pad(img: np.ndarray, frac: float) -> np.ndarray:
    p = max(2, int(img.shape[0] * frac))
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)


def _variants_fast(crop):
    # The plate model resizes the crop itself: upscaling hurts, a thin border helps.
    return [_pad(crop, 0.06), crop, _pad(crop, 0.14)]


def _variants_easy(crop):
    h = crop.shape[0]
    scale = max(1.0, 64 / max(h, 1))           # bring tiny plates up to ~64 px tall
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(gray)
    return [crop, cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)]


# ─── Public API ───────────────────────────────────────────────────────────────
def read_plate(crop: np.ndarray | None, engine: str = "auto") -> PlateRead:
    """Read one plate crop (BGR). engine: 'auto', 'fast' or 'easyocr'."""
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < 6:
        return PlateRead()
    crop = _bgr(crop)

    readers = []
    if engine in ("auto", "fast") and _get_fast():
        readers.append(("fast-plate-ocr", _read_fast, _variants_fast))
    if engine in ("auto", "easyocr") or not readers:
        readers.append(("easyocr", _read_easy, _variants_easy))

    cands = []
    for name, fn, variants in readers:
        for img in variants(crop):
            out = fn(img)
            if out is None:
                continue
            raw, conf = out
            p = parse(raw)
            if not p.complete:
                conf *= 0.75   # Indian plates end in 4 digits; fewer usually means one was missed
            cands.append(PlateRead(p.text, p.pretty, raw, conf, p.valid, name))
        # EasyOCR is slow; skip it when the plate model already agrees with itself
        texts = [c.text for c in cands if c.valid]
        if name == "fast-plate-ocr" and texts and texts.count(max(set(texts), key=texts.count)) >= 2:
            break

    if not cands:
        return PlateRead()

    # Score: OCR confidence, bonus for a valid layout and for agreeing readings
    def score(c: PlateRead) -> float:
        agree = sum(o.text == c.text for o in cands) - 1
        return c.confidence + (0.35 if c.valid else 0) + 0.15 * agree

    cands.sort(key=score, reverse=True)
    best = cands[0]
    best.candidates = [(c.text, round(c.confidence, 2), c.engine) for c in cands]
    return best
