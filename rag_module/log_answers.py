"""
Exact answers to common questions, computed from the whole incident log.

Counting questions ("busiest zone?", "how many blocked?") need every row, not
the 5 closest matches a vector search returns, and they should not depend on
a paid AI model. answer() handles them with pandas; it returns None for
anything else, which then goes to the RAG + LLM path.
"""

from __future__ import annotations

import re

import pandas as pd

from yolo_module.plate_format import parse

STATUS_WORDS = {
    "unauthorized": ["blocked", "unauthori", "denied", "banned", "blacklist"],
    "flagged": ["flag", "watch", "stolen", "suspicious", "unreadable"],
    "anomaly": ["unusual", "anomal", "repeat", "too often"],
    "normal": ["clear", "normal", "allowed", "fine"],
}
STATUS_LABEL = {"normal": "Clear", "flagged": "Watch", "unauthorized": "Blocked", "anomaly": "Unusual"}
VEHICLE_WORDS = {"truck": ["truck", "lorry"], "bus": ["bus"], "car": ["car"],
                 "motorcycle": ["motorcycle", "bike", "scooter", "two wheeler", "two-wheeler"]}
ZONE_WORDS = {"Gate_A": ["gate a", "gate_a"], "Gate_B": ["gate b", "gate_b"], "Gate_C": ["gate c", "gate_c"],
              "VIP_LOT": ["vip"], "COMPACT_ONLY": ["compact"]}
PLATE_RE = re.compile(r"\b[A-Z]{2}\s?\d{1,2}\s?[A-Z]{0,3}\s?\d{3,4}\b|\b\d{2}\s?BH\s?\d{4}\s?[A-Z]{1,2}\b")


def _zone(z: str) -> str:
    return z.replace("_", " ").title().replace("Vip", "VIP")


def _rows(df: pd.DataFrame, n: int = 50) -> list[dict]:
    out = df.head(n).copy()
    out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    return out.fillna("").to_dict(orient="records")


def _has(q: str, words: list[str]) -> bool:
    return any(w in q for w in words)


def answer(query: str, df: pd.DataFrame) -> dict | None:
    if df.empty:
        return {"answer": "The log is empty. Scan a photo and log a plate, or add demo data on the Log page.",
                "retrieved_docs": []}
    q = query.lower()
    Q = query.upper()

    # 1. A specific plate: its full history
    m = PLATE_RE.search(Q)
    if m:
        plate = parse(m.group()).text
        hits = df[df["plate"].str.upper() == plate]
        if hits.empty:
            return {"answer": f"{plate} is not in the log.", "retrieved_docs": []}
        bad = hits[hits["status"].isin(["flagged", "unauthorized", "anomaly"])]
        last = hits.iloc[0]
        text = (f"{plate} was seen {len(hits)} time{'s' if len(hits) != 1 else ''}, last on "
                f"{last['timestamp']:%d %b %Y at %H:%M} at {_zone(last['zone'])}. ")
        text += (f"It was flagged {len(bad)} time{'s' if len(bad) != 1 else ''} "
                 f"({', '.join(sorted({STATUS_LABEL[s] for s in bad['status']}))})."
                 if len(bad) else "It was never flagged.")
        return {"answer": text, "retrieved_docs": _rows(hits)}

    status = next((s for s, w in STATUS_WORDS.items() if _has(q, w)), None)
    vehicle = next((v for v, w in VEHICLE_WORDS.items() if _has(q, w)), None)
    zone = next((z for z, w in ZONE_WORDS.items() if _has(q, w)), None)

    # 2a. Most-seen plates
    if "plate" in q and _has(q, ["most", "top", "often", "frequent", "repeat"]):
        counts = df["plate"].value_counts().head(5)
        text = "Most seen: " + ", ".join(f"{p} ({n}×)" for p, n in counts.items()) + "."
        return {"answer": text, "retrieved_docs": _rows(df[df["plate"] == counts.index[0]])}

    # 2b. Busiest zone
    if "busiest" in q or ("zone" in q and _has(q, ["most", "top", "which", "where"])):
        sub = df[df["status"] == status] if status else df
        counts = sub["zone"].value_counts()
        if counts.empty:
            return {"answer": "No matching entries.", "retrieved_docs": []}
        top = counts.index[0]
        rest = ", ".join(f"{_zone(z)} {n}" for z, n in counts.iloc[1:4].items())
        what = f"{STATUS_LABEL[status].lower()} entries" if status else "entries"
        text = f"{_zone(top)} is the busiest with {counts.iloc[0]} {what}" + (f" (then {rest})." if rest else ".")
        return {"answer": text, "retrieved_docs": _rows(sub[sub["zone"] == top])}

    # 3. Filters: status / vehicle / zone / today
    if status or vehicle or zone or _has(q, ["today", "how many", "count", "total"]):
        sub = df
        parts = []
        if status:
            sub = sub[sub["status"] == status]
            parts.append(STATUS_LABEL[status].lower())
        if vehicle:
            sub = sub[sub["vehicle_class"] == vehicle]
            parts.append(vehicle)
        if zone:
            sub = sub[sub["zone"] == zone]
        if "today" in q:
            today = pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)
            sub = sub[sub["timestamp"] >= today]
        n = len(sub)
        if vehicle and n != 1:
            parts[-1] += "es" if vehicle == "bus" else "s"
        what = " ".join(parts) if parts else ("entry" if n == 1 else "entries")
        where = f" in {_zone(zone)}" if zone else ""
        when = " today" if "today" in q else ""
        n = len(sub)
        if n == 0:
            return {"answer": f"No {what}{where}{when} in the log.", "retrieved_docs": []}
        plates = ", ".join(dict.fromkeys(sub["plate"].tolist()))
        text = f"{n} {what}{where}{when}: {plates}." if n <= 8 else f"{n} {what}{where}{when}."
        return {"answer": text, "retrieved_docs": _rows(sub)}

    return None
