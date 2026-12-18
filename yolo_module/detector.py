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

import cv2
import numpy as np
import torch
import torch.serialization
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

GREEN = (90, 200, 120)
AMBER = (40, 190, 255)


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
        s = max(frame.shape[:2]) / 1000
        th, fs = max(2, int(2 * s)), max(0.5, 0.6 * s)
        for v in vehicles:
            if v["class"] != "plate only":
                x1, y1, x2, y2 = v["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, th)
                cv2.putText(frame, f"{v['class']} {v['confidence']:.0%}", (x1 + 4, y1 + int(22 * s) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, fs * 0.8, GREEN, th)
            if v.get("plate_bbox"):
                x1, y1, x2, y2 = v["plate_bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), AMBER, th)
                p = v.get("plate")
                label = p.pretty if p and p.text else "plate"
                (tw, tht), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, th)
                ty = y1 - 8 if y1 - tht - 16 > 0 else y2 + tht + 16
                cv2.rectangle(frame, (x1, ty - tht - 8), (x1 + tw + 12, ty + 6), AMBER, -1)
                cv2.putText(frame, label, (x1 + 6, ty), cv2.FONT_HERSHEY_DUPLEX, fs, (20, 20, 20), th)
        return frame


def vote(texts: list[str]) -> list[tuple[str, int]]:
    """Group plate reads across video frames: most frequent reading wins."""
    return Counter(t for t in texts if t).most_common()
