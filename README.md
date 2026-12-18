# Smart Parking & Vehicle Threat Detection

A parking-security dashboard that finds vehicles in photos and videos, reads their **Indian number plates**, checks them against simple security rules, and lets you search the incident history in plain English with **RAG** (retrieval-augmented generation).

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/aaradhya233/lisenseplatereader) · **Model weights:** [aaradhya233/license-plate-model](https://huggingface.co/aaradhya233/license-plate-model)

![Detected vehicles with their plates read](docs/demo.jpg)

## What it does

| Page | What you get |
| --- | --- |
| **Scan** | Drop a photo or video, or click a sample. Each plate appears as a plate badge with a status symbol and a 5-step confidence meter. One click logs it. |
| **Log** | Every logged event. Filter by status, search by plate, export CSV. |
| **Ask** | Questions such as *"Trucks in the VIP lot?"* are answered from the log: semantic search in ChromaDB, then Llama 3.1 8B writes the answer. |
| **Stats** | Counts per status, busiest zones, most-seen plates, activity over time. |

Status symbols: **✓ Clear**, **! Watch** (unreadable or on the watch list), **✕ Blocked** (heavy vehicle in a restricted zone), **~ Unusual** (same plate seen too often). Detector and reader settings sit behind the settings button at the top right of Scan.

Security rules (`utils/anomaly_detector.py`): heavy vehicles in restricted zones, the same plate seen too often in a short window, unreadable plates, and plates already on the watch list.

## How plates are read

```
photo ─► YOLOv8 (vehicles) ─┐
      └► YOLOv8 (plates) ───┴► match plates to vehicles ─► padded plate crop
                                                              │
         plate OCR model (3 crop variants that vote) ◄────────┘
         + EasyOCR fallback (joins both rows of two-line plates)
                                                              │
         Indian plate rules: fix O/0, I/1, B/8, S/5 by position ◄┘
                                                              │
                                     KA 05 MN 1234 ✓ valid layout
```

1. **Detection.** The plate model runs on the whole image, so close-up photos of a plate work even when no full vehicle is visible. Inside vehicles where no plate was found, it runs again on the vehicle crop to catch small, distant plates. Boxes that are too square to be a plate (lamps, badges) are dropped.
2. **OCR.** [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (`cct-xs-v2-global-model`, an ONNX model trained only on number plates) reads three slightly different crops, and the readings vote. EasyOCR is the fallback. In video, the most frequent reading of a plate across frames wins.
3. **Format rules** (`yolo_module/plate_format.py`). An Indian plate has a fixed layout: state code, district number, series letters, then a 4-digit number (or the newer `22 BH 1234 AA` Bharat series). The reader finds the layout that fits the OCR text with the fewest changes and fixes look-alike characters by position (an `O` where a digit belongs becomes `0`). A plate is marked valid only when its state code is real.

### Accuracy

Measured on 300 labelled Indian plate crops from [zenitsu09/indian-number-plate](https://huggingface.co/datasets/zenitsu09/indian-number-plate) (one image per plate, many of them small or blurry):

| Reader | Plates exactly right | Characters right | Time per plate (CPU) |
| --- | ---: | ---: | ---: |
| v1: EasyOCR, best text box | 10.7 % | 60.1 % | 181 ms |
| v2: EasyOCR + format rules | 25.7 % | 73.9 % | 331 ms |
| **v2: plate OCR model + format rules** | **62.3 %** | **89.6 %** | **14 ms** |
| v2: auto (both engines) | 63.3 % | 89.6 % | 102 ms |

Reproduce with `python tools/benchmark_ocr.py . <parquet file> 300`. Most remaining misses are plates only 10 to 20 pixels tall, or a character cut off at the plate edge.

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The YOLO weights download from the Hugging Face model repo on the first run, and the OCR models download automatically too. For written chat answers, set a free [Hugging Face token](https://huggingface.co/settings/tokens) first:

```bash
set HF_TOKEN=hf_...              # PowerShell: $env:HF_TOKEN="hf_..."
```

Without a token, the chat still shows the matching incidents. On an empty log, the Log page offers **Add demo data**.

Run the tests with `pytest`.

## Deploy as a Hugging Face Space

The `Dockerfile` runs the app on port 7860. Create a Docker Space, add `HF_TOKEN` as a secret, and push this repo. The Space's `README.md` needs this header at the top:

```yaml
---
title: License Plate Reader
emoji: 🚗
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
---
```

## Project layout

```
app.py                      entry point: theme, top navigation
ui.py                       shared style, icons, plate badge, status symbols
views/                      the four pages: scan, log, ask, stats
yolo_module/detector.py     vehicle + plate detection, crop matching, drawing, video
yolo_module/ocr_reader.py   plate OCR (fast-plate-ocr with EasyOCR fallback)
yolo_module/plate_format.py Indian plate layouts and look-alike correction
utils/                      incident log (CSV), security rules, demo data
rag_module/                 ChromaDB vector store + LLM answer
tools/benchmark_ocr.py      OCR accuracy benchmark
tests/                      unit tests for the plate format rules
assets/samples/             sample photos (Wikimedia Commons, see CREDITS.md)
assets/fonts/               Barlow Condensed for labels on photos (SIL Open Font License)
```

## Limitations

- Tuned for Indian plates. Other countries' plates are detected but often fail the format check.
- Military plates (`↑ 23 B 123456 E`) and plates in regional scripts are not supported.
- Plates under about 15 pixels tall are rarely read correctly. A closer or sharper photo helps most.
- The demo incident log is a CSV file. A real deployment would use a database.

## License

MIT, see [LICENSE](LICENSE). Sample photos keep their own Creative Commons licences ([credits](assets/samples/CREDITS.md)).
