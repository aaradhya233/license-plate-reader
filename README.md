# Smart Parking: reading Indian number plates

Drop in a photo or video. The app finds the vehicles, reads their number plates, works out which state each one is from, checks it against simple security rules and keeps a log you can question in plain English.

**[Try the live demo](https://huggingface.co/spaces/aaradhya233/license-plate-reader)** · [Model weights](https://huggingface.co/aaradhya233/license-plate-model)

![A West Bengal street photo with the bus, car and motorcycle marked and two plates read](docs/demo.jpg)

*Straight from the detector: three vehicles found, both visible plates read correctly.*

## Repository structure

```
├── app.py                        entry point: theme and top navigation
├── ui.py                         shared style, icons, plate badge, status symbols
├── views/                        the four pages: scan, log, ask, stats
│
├── yolo_module/                  finding and reading plates
│   ├── detector.py               vehicle and plate detection, plate crops, drawing, video
│   ├── ocr_reader.py             plate reading: fast-plate-ocr, with EasyOCR as fallback
│   ├── plate_format.py           Indian plate layouts, look-alike correction (O/0, I/1, B/8)
│   └── states.py                 state codes and names
├── rag_module/                   questions about the log
│   ├── log_answers.py            common questions, counted exactly from the whole log
│   ├── vector_store.py           semantic search (ChromaDB)
│   └── rag_pipeline.py           written answers (Llama 3.1 8B)
├── utils/                        incident log, security rules, demo data, result card, counter
│
├── tools/
│   ├── benchmark_ocr.py          reading accuracy on labelled plates
│   ├── make_figures.py           the pictures in this README
│   └── make_india_map.py         simplified state map
├── reports/ocr_benchmark.json    benchmark results
├── tests/                        plate format rules and log answers
│
├── docs/                         README pictures (examples/ holds the photos and credits)
├── assets/                       sample photos, map, font, logo
├── data/incidents.csv            the log, with demo entries
├── Dockerfile                    runs the app on port 7860
├── requirements.txt
└── LICENSE                       MIT
```

## Results

<table>
  <tr>
    <td width="50%"><img src="docs/result_Hyundai_Odisha.jpg" alt="White Hyundai with the plate read as OD 02 R 4665"></td>
    <td width="50%"><img src="docs/result_Alto_Karnataka.jpg" alt="Small car from behind with the plate read as KA 09 P 2764"></td>
  </tr>
  <tr>
    <td align="center"><b>OD 02 R 4665</b> · Odisha</td>
    <td align="center"><b>KA 09 P 2764</b> · Karnataka, from behind</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/result_Plate_Goa.jpg" alt="Close-up of a yellow plate read as GA 02 T 4691"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><b>GA 02 T 4691</b> · Goa, a close-up with no vehicle in view</td>
  </tr>
</table>

These are clear photos, chosen to show what the output looks like. The measured accuracy, on 300 labelled plates that are often small or blurry, is:

![Reading accuracy of four readers on 300 plates](docs/accuracy.png)

| Reader | Plates exactly right | Characters right | Time per plate (CPU) |
| --- | ---: | ---: | ---: |
| EasyOCR alone | 10.7% | 60.1% | 181 ms |
| EasyOCR + plate rules | 25.7% | 73.9% | 331 ms |
| Plate model + plate rules | 62.3% | 89.6% | **14 ms** |
| **Both engines (used here)** | **63.3%** | **89.6%** | 102 ms |

The test plates come from [zenitsu09/indian-number-plate](https://huggingface.co/datasets/zenitsu09/indian-number-plate), one image per plate. They are already cropped, so this measures reading, not finding. Most misses are plates only 10 to 20 pixels tall, or cut off at the edge.

## How a plate is read

![From photo to checked plate in five steps](docs/pipeline.png)

1. **Find.** YOLOv8 finds the vehicles, and a second YOLOv8 model finds plates in the whole photo, so close-ups work too. Vehicles with no plate yet get a second, closer look.
2. **Read.** [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), a model trained only on number plates, reads three slightly different crops and the readings vote. EasyOCR steps in when they do not agree.
3. **Check.** An Indian plate has a fixed layout: state, district, series, number (or the newer `22 BH 1234 AA`). The reader picks the layout that needs the fewest changes and fixes look-alikes by position. In the picture above, the model read a `D` where a digit belongs, and the rules turned it into `0`.
4. **Vote, for video.** The most frequent reading of a plate across frames wins.

## The app

![Scan page: the photo, the plates read, their state and status](docs/app_scan.jpg)

*Scan: each plate with its status, state, confidence, and what the model first read against the corrected plate.*

<table>
  <tr>
    <td width="50%"><img src="docs/app_log.jpg" alt="Log page with every event"></td>
    <td width="50%"><img src="docs/app_ask.jpg" alt="Ask page answering whether a plate was flagged"></td>
  </tr>
  <tr>
    <td align="center">Log: filter, search, export</td>
    <td align="center">Ask: answers counted from the log</td>
  </tr>
</table>

| Page | What it does |
| --- | --- |
| **Scan** | Photo, video, phone camera or a sample. One click logs a plate; **Save** downloads the result as an image. |
| **Log** | Every logged event. Filter by status, search by plate, export CSV. |
| **Ask** | Common questions (busiest zone, a plate's history, blocked vehicles) are counted exactly from the whole log, with no AI. Others use semantic search, and Llama 3.1 8B writes the answer. |
| **Stats** | Counts by status, busiest zones, most-seen plates, activity over time. |

| Status | Meaning |
| --- | --- |
| **✓ Clear** | nothing to report |
| **! Watch** | unreadable, or on the watch list |
| **✕ Blocked** | a heavy vehicle in a restricted zone |
| **~ Unusual** | the same plate seen too often in a short time |

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The model weights download on the first run. On an empty log, the Log page offers **Add demo data**. The camera needs HTTPS or `localhost`.

For AI-written answers, set a free [Hugging Face token](https://huggingface.co/settings/tokens) as `HF_TOKEN`. Without one, common questions still get exact answers and others show the closest log entries.

```bash
pytest                                                  # unit tests
python tools/benchmark_ocr.py . path/to/plates.parquet 300   # the accuracy table
python tools/make_figures.py                            # the pictures above (needs matplotlib)
```

<details>
<summary>Deploy as a Hugging Face Space</summary>

Create a Docker Space, add `HF_TOKEN` as a secret and push this repo. The Space's `README.md` needs this header at the top:

```yaml
---
title: License Plate Reader
emoji: 🟨
colorFrom: yellow
colorTo: gray
sdk: docker
pinned: false
---
```

</details>

## Limitations

- **Size matters most.** Plates under about 15 pixels tall are rarely read correctly. A closer or sharper photo helps more than any setting.
- **Similar letters can be confused** when the layout allows both, such as `H` and `N` in the series.
- **Indian plates only.** Other countries' plates are found but often fail the layout check. Military plates and regional scripts are not supported.
- **The log is a CSV file.** A real deployment would use a database.

## Credits

- Photos from Wikimedia Commons under Creative Commons licences or in the public domain: [README examples](docs/examples/CREDITS.md), [app samples](assets/samples/CREDITS.md)
- State boundaries: [DataMeet India community](https://github.com/datameet/maps/tree/master/States), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), following the official Survey of India outline
- Font on photos: Barlow Condensed (SIL Open Font License)

Code: MIT, see [LICENSE](LICENSE). Photos keep their own licences.

## Author

**Aaradhya Sahu** · [github.com/aaradhya233](https://github.com/aaradhya233)
