"""Benchmark plate OCR on labelled Indian plates.

Data: https://huggingface.co/datasets/zenitsu09/indian-number-plate (plate crops + text)
Download its parquet file, then from the project folder:
    python tools/benchmark_ocr.py . path/to/0000.parquet 300
The images are already plate crops, so only the OCR step is measured.
A full run (all four readers) also writes reports/ocr_benchmark.json, which make_figures.py plots.
"""
import io, json, re, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np, pandas as pd, cv2
from PIL import Image

from yolo_module import ocr_reader as new

N = int(sys.argv[3]) if len(sys.argv) > 3 else 150
df = pd.read_parquet(sys.argv[2]).drop_duplicates("plate_text")
rows = df.sample(n=min(N, len(df)), random_state=0)

def norm(s): return re.sub(r"[^A-Z0-9]", "", str(s).upper())

_easy = None
def baseline(crop):
    """v1 of this app: EasyOCR, highest-confidence text box only."""
    global _easy
    import easyocr
    if _easy is None: _easy = easyocr.Reader(["en"], gpu=False, verbose=False)
    r = _easy.readtext(crop, detail=1, paragraph=False)
    if not r: return ""
    return norm(max(r, key=lambda x: x[2])[1])

def crop_of(row):
    return np.array(Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB"))[:, :, ::-1].copy(), None
methods = {
    "v1 (EasyOCR, best box)": baseline,
    "new: easyocr + format": lambda c: new.read_plate(c, "easyocr").text,
    "new: fast-plate-ocr + format": lambda c: new.read_plate(c, "fast").text,
    "new: auto": lambda c: new.read_plate(c, "auto").text,
}
if len(sys.argv) > 4:
    methods = {k: v for k, v in methods.items() if any(s in k for s in sys.argv[4].split(","))}

res = {m: [0, 0.0, 0.0] for m in methods}  # exact, char-accuracy sum, seconds
fails = {m: [] for m in methods}

def char_acc(a, b):
    import difflib
    return difflib.SequenceMatcher(None, a, b).ratio()

for i, (_, row) in enumerate(rows.iterrows()):
    gt = norm(row["plate_text"])
    crop, _ = crop_of(row)
    for m, fn in methods.items():
        t = time.time(); out = fn(crop); res[m][2] += time.time() - t
        res[m][0] += out == gt; res[m][1] += char_acc(out, gt)
        if out != gt and len(fails[m]) < 12: fails[m].append((gt, out))

n = len(rows)
print(f"\n{n} plates")
for m, (ex, ca, sec) in res.items():
    print(f"{m:32} exact {ex/n:6.1%}   chars {ca/n:6.1%}   {1000*sec/n:5.0f} ms/plate")
for m, f in fails.items():
    print(f"\n{m} misses (truth -> read):", "; ".join(f"{a}->{b or '∅'}" for a, b in f))

if len(methods) == 4:
    names = ["EasyOCR alone", "EasyOCR + plate rules", "Plate model + plate rules", "Both engines (used here)"]
    out = Path(sys.argv[1]) / "reports" / "ocr_benchmark.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"plates": n, "dataset": "zenitsu09/indian-number-plate", "readers": [
        {"name": k, "exact": round(ex / n, 3), "characters": round(ca / n, 3), "ms_per_plate": round(1000 * sec / n)}
        for k, (ex, ca, sec) in zip(names, res.values())]}, indent=2) + "\n", encoding="utf-8")
    print("written ->", out)
