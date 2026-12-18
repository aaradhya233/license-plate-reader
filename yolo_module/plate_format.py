"""
Indian number-plate format rules.

OCR engines read characters one by one and often confuse look-alikes
(O/0, I/1, B/8, S/5, Z/2, G/6). A plate has a fixed layout, so once we know
which positions must be letters and which must be digits we can fix most of
those mistakes. This module finds the layout that fits the raw OCR text with
the fewest changes and returns the corrected plate.

Layouts covered:
  * Standard: SS DD LLL NNNN   e.g. KA05MN1234, DL4CAF0001, WB04C3337
              (state code, 1-2 digit district, 0-3 series letters, 1-4 digits)
  * Bharat (BH) series: YY BH NNNN LL   e.g. 22BH1234AA
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

STATE_CODES = {
    "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ",
    "HP", "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP",
    "MZ", "NL", "OD", "OR", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK",
    "UA", "UP", "WB", "CT",
}

# Look-alike swaps, with a cost for each (lower = more common OCR mistake).
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "T": "1",
            "J": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "A": "4", "E": "8"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "4": "A",
             "7": "T", "3": "B"}
CHEAP = set("O0I1S5B8Z2G6")  # swaps so common they cost half


@dataclass
class PlateParse:
    text: str          # corrected plate, e.g. "KA05MN1234"
    pretty: str        # spaced for display, e.g. "KA 05 MN 1234"
    valid: bool        # matches a known Indian layout
    changes: int       # characters that were corrected
    layout: str        # "standard", "bh" or "unknown"
    complete: bool = True  # False when the final number has under 4 digits (likely cut off)


def clean(raw: str) -> str:
    """Upper-case and keep only A-Z / 0-9."""
    return re.sub(r"[^A-Z0-9]", "", (raw or "").upper())


def _fix(ch: str, want: str) -> tuple[str, float] | None:
    """Return (char, cost) converting ch to the wanted kind ('L' or 'D')."""
    if want == "D":
        if ch.isdigit():
            return ch, 0.0
        if ch in TO_DIGIT:
            return TO_DIGIT[ch], 0.5 if ch in CHEAP else 1.0
        return None
    if ch.isalpha():
        return ch, 0.0
    if ch in TO_LETTER:
        return TO_LETTER[ch], 0.5 if ch in CHEAP else 1.0
    return None


def _apply(s: str, pattern: str) -> tuple[str, float] | None:
    out, cost = [], 0.0
    for ch, want in zip(s, pattern):
        r = _fix(ch, want)
        if r is None:
            return None
        out.append(r[0])
        cost += r[1]
    return "".join(out), cost


def _candidates(s: str):
    """Yield (layout, pattern, groups) for every layout of length len(s)."""
    n = len(s)
    # Standard layout
    for d, l, k in product((2, 1), (2, 1, 3, 0), (4, 3, 2, 1)):
        if 2 + d + l + k == n:
            yield "standard", "LL" + "D" * d + "L" * l + "D" * k, (2, d, l, k)
    # BH series
    for l in (2, 1):
        if 2 + 2 + 4 + l == n:
            yield "bh", "DDLL" + "DDDD" + "L" * l, (2, 2, 4, l)


def _split(text: str, groups) -> str:
    parts, i = [], 0
    for g in groups:
        if g:
            parts.append(text[i:i + g])
        i += g
    return " ".join(parts)


def parse(raw: str) -> PlateParse:
    """Correct raw OCR text into the most likely Indian plate."""
    s = clean(raw)
    # HSRP plates carry a small vertical "IND" on the left that OCR may pick up.
    variants = [s]
    if s.startswith("IND") and len(s) > 8:
        variants.append(s[3:])
    if s.endswith("IND") and len(s) > 8:
        variants.append(s[:-3])

    best = None
    for v in variants:
        for layout, pattern, groups in _candidates(v):
            fixed = _apply(v, pattern)
            if fixed is None:
                continue
            text, cost = fixed
            # Preferences between layouts that need the same number of fixes
            if layout == "standard":
                if text[:2] not in STATE_CODES:
                    cost += 2.0
                d, l, k = groups[1], groups[2], groups[3]
                cost += (0 if k == 4 else 0.4 * (4 - k)) + (0 if d == 2 else 0.3)
                if l == 0:
                    cost += 0.4
                if l == 3 and text[:2] != "DL":   # 3-letter series are mostly Delhi
                    cost += 0.25
            else:
                if text[2:4] != "BH":
                    continue
            cost += 0 if v is s else 0.2
            if best is None or cost < best[0]:
                best = (cost, text, layout, groups, v)

    if best is None:
        return PlateParse(s, s, False, 0, "unknown")

    cost, text, layout, groups, v = best
    changes = sum(a != b for a, b in zip(v, text))
    valid = layout == "bh" or text[:2] in STATE_CODES
    complete = layout == "bh" or groups[3] == 4
    return PlateParse(text, _split(text, groups), valid, changes, layout, complete)


if __name__ == "__main__":
    for t in ["KA05MN1234", "KAO5MNI234", "IND KA 05 MN 1234", "MH12A85678",
              "DL4CAF0OO1", "22BH1234AA", "WB04C3337", "TN09CD2222", "XYZ", "HR26DK8337"]:
        p = parse(t)
        print(f"{t:22} -> {p.pretty:16} valid={p.valid} changes={p.changes} {p.layout}")
