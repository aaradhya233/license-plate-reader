"""
Indian state / union territory codes on number plates.

The map shapes are in assets/india_states.json (simplified from DataMeet's
state boundaries, CC BY 4.0; see tools/make_india_map.py).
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
