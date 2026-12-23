"""README figures, made by running the real detector and reader on the sample photos.

    python tools/make_figures.py

Writes
    docs/demo.jpg          sample photo with every vehicle and plate marked
    docs/pipeline.png      one photo, step by step
    docs/result_*.jpg      every photo in docs/examples, marked the same way
    docs/accuracy.png      from reports/ocr_benchmark.json (tools/benchmark_ocr.py)
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from yolo_module.detector import VehicleDetector  # noqa: E402
from yolo_module.plate_format import clean  # noqa: E402
from yolo_module.states import state_of  # noqa: E402

DOCS, SAMPLES = ROOT / "docs", ROOT / "assets" / "samples"
EXAMPLES = DOCS / "examples"
SAND, INK, MUTED, GREEN, RED, BLUE = "#EADFCB", "#16181D", "#6B6F76", "#1E8E4E", "#C8372D", "#1F4FB8"
font_manager.fontManager.addfont(str(ROOT / "assets" / "fonts" / "BarlowCondensed-SemiBold.ttf"))
PLATE_FONT = "Barlow Condensed"
rgb = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # noqa: E731


def frame_off(ax, color=None):
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(color is not None), s.set_color(color or INK), s.set_linewidth(2)


def plate(ax, x, y, text, size=30, ha="center"):
    ax.text(x, y, text or "? ? ?", family=PLATE_FONT, fontsize=size, color=INK, ha=ha, va="center",
            transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.18", fc="white", ec=INK, lw=2))


def pipeline(photo, res):
    v = max((v for v in res["vehicles"] if v["plate_bbox"] is not None),
            key=lambda v: v["plate_crop"].shape[0])
    p, state = v["plate"], state_of(v["plate"].text)
    fig = plt.figure(figsize=(13, 5.7), facecolor=SAND)
    # width of each photo panel follows the photo, so nothing is stretched
    pw = 0.455
    for i, (img, title) in enumerate([(photo, "1  Photo in"), (res["annotated_frame"], "2  Vehicles and plates found")]):
        ax = fig.add_axes([0.02 + i * (pw + 0.05), 0.33, pw, pw * 13 / 5.7 * img.shape[0] / img.shape[1] * 0.86])
        ax.imshow(rgb(img), aspect="auto"), frame_off(ax)
        ax.set_title(title, loc="left", color=INK, fontsize=14, fontweight="bold")
    crop = v["plate_crop"]
    ax = fig.add_axes([0.02, 0.05, 0.27, 0.19])
    ax.imshow(rgb(crop), aspect="auto"), frame_off(ax)
    ax.set_title("3  Plate cut out", loc="left", color=INK, fontsize=14, fontweight="bold")
    ax = fig.add_axes([0.34, 0.05, 0.27, 0.19]); ax.axis("off")
    ax.set_title("4  Read by the plate model", loc="left", color=INK, fontsize=14, fontweight="bold")
    ax.text(0, 0.5, clean(p.raw), family="monospace", fontsize=25, color=INK, va="center", transform=ax.transAxes)
    ax = fig.add_axes([0.66, 0.05, 0.32, 0.19]); ax.axis("off")
    ax.set_title("5  Checked against Indian plate rules", loc="left", color=INK, fontsize=14, fontweight="bold")
    plate(ax, 0.01, 0.5, p.pretty, 29, ha="left")
    ax.text(0.62, 0.5, f"valid layout\n{state[1] if state else ''}", color=GREEN if p.valid else RED, fontsize=13,
            va="center", transform=ax.transAxes)
    fig.savefig(DOCS / "pipeline.png", dpi=125, facecolor=SAND)
    plt.close(fig)


def results(det, photos):
    """One annotated copy of every photo in docs/examples."""
    for name in photos:
        res = det.detect_frame(cv2.imread(str(EXAMPLES / name)))
        print(name, [(v["class"], v["plate"].pretty, v["plate"].valid) for v in res["vehicles"]])
        out = res["annotated_frame"]
        cv2.imwrite(str(DOCS / f"result_{Path(name).stem}.jpg"),
                    cv2.resize(out, None, fx=min(1, 1200 / out.shape[1]), fy=min(1, 1200 / out.shape[1]),
                               interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])


def accuracy():
    f = ROOT / "reports" / "ocr_benchmark.json"
    if not f.exists():
        return print("no reports/ocr_benchmark.json: accuracy chart skipped")
    data = json.loads(f.read_text(encoding="utf-8"))
    rows = data["readers"][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), facecolor="white", sharey=True,
                             gridspec_kw=dict(wspace=0.08))
    for ax, key, title in zip(axes, ("exact", "characters"), ("Whole plate exactly right", "Characters right")):
        for i, r in enumerate(rows):
            best = r is rows[0]
            ax.barh(i, r[key] * 100, height=0.56, color=BLUE if best else "#B9BDC6")
            ax.text(r[key] * 100 + 1.5, i, f"{r[key]:.1%}", va="center", fontsize=12, color=INK,
                    fontweight="bold" if best else "normal")
        ax.set_xlim(0, 112), ax.set_xticks([])
        ax.set_yticks(range(len(rows)), [r["name"] for r in rows], fontsize=12)
        ax.tick_params(length=0), ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(MUTED)
    fig.savefig(DOCS / "accuracy.png", dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    accuracy()
    det = VehicleDetector("yolov8s.pt")
    photo = cv2.imread(str(SAMPLES / "Ambassador_and_truck_West_Bengal.jpg"))
    res = det.detect_frame(photo)
    cv2.imwrite(str(DOCS / "demo.jpg"), res["annotated_frame"], [cv2.IMWRITE_JPEG_QUALITY, 90])
    pipeline(photo, res)
    results(det, sorted(p.name for p in EXAMPLES.glob("*.jpg")))
