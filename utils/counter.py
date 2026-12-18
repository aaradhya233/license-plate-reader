"""A tiny persistent counter of plates read (data/counter.json)."""

import json
from pathlib import Path

PATH = Path("data/counter.json")


def total() -> int:
    try:
        return int(json.loads(PATH.read_text())["plates_read"])
    except (OSError, ValueError, KeyError):
        return 0


def bump(n: int) -> int:
    t = total() + n
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps({"plates_read": t}))
    return t
