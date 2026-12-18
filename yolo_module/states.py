"""
Indian state / union territory codes on number plates.

TILES places each one on a small square-tile map (column, row). It is a
cartogram: one equal square per region, in roughly the right place, so it
shows *where* a car is from without drawing any borders.
"""

NAMES = {
    "AN": "Andaman & Nicobar", "AP": "Andhra Pradesh", "AR": "Arunachal Pradesh", "AS": "Assam",
    "BR": "Bihar", "CG": "Chhattisgarh", "CH": "Chandigarh", "DD": "Dadra, Nagar Haveli, Daman & Diu",
    "DN": "Dadra & Nagar Haveli", "DL": "Delhi", "GA": "Goa", "GJ": "Gujarat", "HP": "Himachal Pradesh",
    "HR": "Haryana", "JH": "Jharkhand", "JK": "Jammu & Kashmir", "KA": "Karnataka", "KL": "Kerala",
    "LA": "Ladakh", "LD": "Lakshadweep", "MH": "Maharashtra", "ML": "Meghalaya", "MN": "Manipur",
    "MP": "Madhya Pradesh", "MZ": "Mizoram", "NL": "Nagaland", "OD": "Odisha", "PB": "Punjab",
    "PY": "Puducherry", "RJ": "Rajasthan", "SK": "Sikkim", "TN": "Tamil Nadu", "TR": "Tripura",
    "TS": "Telangana", "UK": "Uttarakhand", "UP": "Uttar Pradesh", "WB": "West Bengal",
}
ALIASES = {"OR": "OD", "UA": "UK", "CT": "CG"}   # older codes still seen on plates

TILES = {
    "JK": (2, 0), "LA": (3, 0),
    "CH": (1, 1), "PB": (2, 1), "HP": (3, 1), "UK": (4, 1),
    "RJ": (1, 2), "HR": (2, 2), "DL": (3, 2), "UP": (4, 2), "BR": (5, 2), "SK": (6, 2), "AR": (8, 2),
    "GJ": (0, 3), "MP": (2, 3), "CG": (4, 3), "JH": (5, 3), "WB": (6, 3), "AS": (7, 3), "NL": (8, 3),
    "DD": (0, 4), "DN": (1, 4), "MH": (2, 4), "TS": (3, 4), "OD": (5, 4), "ML": (6, 4), "TR": (7, 4), "MN": (8, 4),
    "GA": (1, 5), "KA": (2, 5), "AP": (3, 5), "MZ": (7, 5),
    "LD": (0, 6), "KL": (2, 6), "TN": (3, 6), "PY": (4, 6), "AN": (7, 6),
}


def state_of(plate: str) -> tuple[str, str] | None:
    """(code, name) for a corrected plate such as 'KA05MN1234'; BH plates are national."""
    if not plate or len(plate) < 4:
        return None
    if plate[2:4] == "BH" and plate[:2].isdigit():
        return "BH", "Bharat series (any state)"
    code = ALIASES.get(plate[:2], plate[:2])
    return (code, NAMES[code]) if code in NAMES else None


def district_of(plate: str) -> str | None:
    """The RTO (district office) number, e.g. '05' in KA05MN1234."""
    if not plate or plate[2:4] == "BH":
        return None
    digits = ""
    for ch in plate[2:4]:
        if ch.isdigit():
            digits += ch
        else:
            break
    return digits or None
