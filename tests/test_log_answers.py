import pandas as pd

from rag_module.log_answers import answer


def _log():
    rows = [
        ("1", "2026-03-17 23:55", "KA05MN1234", "car", "Gate_A", "normal", ""),
        ("2", "2026-03-17 23:55", "MH12AB5678", "truck", "VIP_LOT", "unauthorized", "Heavy vehicle"),
        ("3", "2026-03-17 23:55", "KA01XY9999", "car", "Gate_B", "flagged", "Stolen"),
        ("4", "2026-03-17 23:56", "KA01XY9999", "car", "Gate_A", "unauthorized", "Re-entry"),
        ("5", "2026-03-17 23:57", "GJ05BK7777", "car", "Gate_A", "normal", ""),
    ]
    df = pd.DataFrame(rows, columns=["id", "timestamp", "plate", "vehicle_class", "zone", "status", "notes"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp", ascending=False)


def test_busiest_zone():
    assert answer("Busiest zone?", _log())["answer"].startswith("Gate A is the busiest with 3")


def test_plate_history():
    a = answer("Was KA01XY9999 flagged?", _log())["answer"]
    assert "seen 2 times" in a and "flagged 2 times" in a


def test_blocked():
    a = answer("Blocked vehicles?", _log())
    assert a["answer"].startswith("2 blocked") and len(a["retrieved_docs"]) == 2


def test_trucks_in_vip():
    assert answer("Trucks in the VIP lot?", _log())["answer"].startswith("1 truck in VIP Lot")


def test_other_questions_go_to_ai():
    assert answer("Write a poem about parking", _log()) is None
