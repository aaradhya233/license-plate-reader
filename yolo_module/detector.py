"""
YOLOv8 vehicle and license plate detector.

What changed from v1:
  * The plate model runs on the whole frame, not only inside detected
    vehicles, so close-up photos of a plate (no full car in view) still work.
  * Inside each vehicle with no plate found yet, the plate model runs again on
    the vehicle crop, which catches small, distant plates.
  * Plate crops get a little padding so edge characters are not cut off.
  * Each detection can carry its OCR result, and the annotated frame shows the
    plate text on a label.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.serialization
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from yolo_module.ocr_reader import read_plate, PlateRead

# Allow YOLO models to load safely in PyTorch 2.6+
torch.serialization.add_safe_globals([DetectionModel])

VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLE_CONF = 0.40
PLATE_CONF = 0.35
MIN_PLATE_ASPECT = 1.3   # width / height; drops round lamps and badges
HF_REPO_ID = "aaradhya233/license-plate-model"
PLATE_WEIGHTS = "license_plate_detector.pt"

FONT_PATH = Path(__file__).resolve().parent.parent / "assets" / "fonts" / "BarlowCondensed-SemiBold.ttf"
PLATE_YELLOW = (242, 194, 0)   # RGB
INK = (22, 24, 29)
WHITE = (255, 255, 255)


def _load(filename: str) -> YOLO:
    """Weights come from the project's Hugging Face model repo."""
    try:
        return YOLO(hf_hub_download(repo_id=HF_REPO_ID, filename=filename))
    except Exception:
        return YOLO(filename)  # stock YOLOv8 names download from Ultralytics


def _pad(box, w, h, frac=0.12):
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * frac), int((y2 - y1) * frac)
    return max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)


class VehicleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", plate_model_path: str = PLATE_WEIGHTS):
        self.vehicle_model = _load(model_path)
        self.plate_model = _load(plate_model_path)
        self.model_name = model_path

    # ── detection ────────────────────────────────────────────────────────────
    def _plates(self, img, offset=(0, 0)):
        ox, oy = offset
        res = self.plate_model(img, conf=PLATE_CONF, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            if (x2 - x1) < MIN_PLATE_ASPECT * (y2 - y1):
                continue
            out.append(((x1 + ox, y1 + oy, x2 + ox, y2 + oy), float(b.conf[0])))
        return out

    def detect_frame(self, frame: np.ndarray, read: bool = True, engine: str = "auto") -> dict:
        """
        Run detection on one BGR frame.

        Returns {"annotated_frame", "vehicles"}; each vehicle dict has
        bbox, class, confidence, plate_bbox, plate_conf, plate_crop and,
        when read=True, plate (a PlateRead).
        """
        h, w = frame.shape[:2]
        res = self.vehicle_model(frame, conf=VEHICLE_CONF, verbose=False)[0]
        vehicles = []
        for b in res.boxes:
            cls_id = int(b.cls[0])
            if cls_id in VEHICLE_CLASSES:
                vehicles.append({"bbox": list(map(int, b.xyxy[0])), "class": VEHICLE_CLASSES[cls_id],
                                 "confidence": float(b.conf[0]), "plate_bbox": None, "plate_conf": 0.0})

        # 1) plates on the full frame, assigned to the vehicle that contains them
        loose = []
        for pbox, pconf in sorted(self._plates(frame), key=lambda p: -p[1]):
            cx, cy = (pbox[0] + pbox[2]) / 2, (pbox[1] + pbox[3]) / 2
            inside = [v for v in vehicles
                      if v["bbox"][0] <= cx <= v["bbox"][2] and v["bbox"][1] <= cy <= v["bbox"][3]]
            if not inside:
                loose.append((pbox, pconf))
                continue
            # one plate per vehicle: the most confident one (plates are sorted)
            owner = next((v for v in inside if v["plate_bbox"] is None), None)
            if owner:
                owner["plate_bbox"], owner["plate_conf"] = pbox, pconf

        # 2) second look inside vehicles that still have no plate (small plates)
        for v in vehicles:
            if v["plate_bbox"] is None:
                x1, y1, x2, y2 = v["bbox"]
                crop = frame[y1:y2, x1:x2]
                if crop.size:
                    found = self._plates(crop, offset=(x1, y1))
                    if found:
                        v["plate_bbox"], v["plate_conf"] = max(found, key=lambda p: p[1])

        # 3) plates with no vehicle around them (close-up photos)
        for pbox, pconf in loose:
            vehicles.append({"bbox": list(pbox), "class": "plate only", "confidence": pconf,
                             "plate_bbox": pbox, "plate_conf": pconf})

        for v in vehicles:
            v["plate_crop"] = None
            if v["plate_bbox"] is not None:
                x1, y1, x2, y2 = _pad(v["plate_bbox"], w, h)
                v["plate_crop"] = frame[y1:y2, x1:x2].copy()
            if read:
                v["plate"] = read_plate(v["plate_crop"], engine) if v["plate_crop"] is not None else PlateRead()

        return {"annotated_frame": self._draw(frame.copy(), vehicles), "vehicles": vehicles}

    def detect_video(self, source: str | int = 0, every_n: int = 5, max_frames: int = 600,
                     engine: str = "auto"):
        """Yield (frame_index, result) for every n-th frame of a video file or webcam."""
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise IOError(f"Cannot open: {source}")
        i = 0
        try:
            while i < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % every_n == 0:
                    yield i, self.detect_frame(frame, engine=engine)
                i += 1
        finally:
            cap.release()

    # ── drawing ──────────────────────────────────────────────────────────────
    @staticmethod
    def _draw(frame, vehicles):
        """Thin white outlines for vehicles; plates in plate-yellow with the reading on a tag."""
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        s = max(img.size) / 1000
        lw = max(2, round(2.2 * s))
        try:
            font = ImageFont.truetype(str(FONT_PATH), max(14, round(30 * s)))
            small = ImageFont.truetype(str(FONT_PATH), max(11, round(19 * s)))
        except OSError:
            font = small = ImageFont.load_default()

        def tag(x, y, text, f, fg, bg, above=True):
            l, t, r, b = d.textbbox((0, 0), text, font=f)
            pw, ph = round(8 * s) + 4, round(4 * s) + 3
            w, h = r - l + 2 * pw, b - t + 2 * ph
            y0 = y - h if above else y
            if y0 < 0:
                y0 = y if above else y - h
            x = min(max(0, x), img.width - w)
            d.rounded_rectangle((x, y0, x + w, y0 + h), radius=round(4 * s) + 2, fill=bg)
            d.text((x + pw - l, y0 + ph - t), text, font=f, fill=fg)

        for v in vehicles:
            if v["class"] != "plate only":
                x1, y1, x2, y2 = v["bbox"]
                d.rounded_rectangle((x1, y1, x2, y2), radius=round(8 * s), outline=INK, width=lw + 2)
                d.rounded_rectangle((x1, y1, x2, y2), radius=round(8 * s), outline=WHITE, width=lw)
                tag(x1 + lw, y1 + lw, v["class"].upper(), small, WHITE, INK, above=False)
        for v in vehicles:
            if v.get("plate_bbox"):
                x1, y1, x2, y2 = v["plate_bbox"]
                d.rectangle((x1, y1, x2, y2), outline=PLATE_YELLOW, width=lw + 1)
                p = v.get("plate")
                tag(x1, y1 - lw, p.pretty if p and p.text else "? ? ?", font, INK, PLATE_YELLOW)
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def vote(texts: list[str]) -> list[tuple[str, int]]:
    """Group plate reads across video frames: most frequent reading wins."""
    return Counter(t for t in texts if t).most_common()
