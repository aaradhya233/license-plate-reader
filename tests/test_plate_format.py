import pytest

from yolo_module.plate_format import parse


@pytest.mark.parametrize("raw, expected", [
    ("KA05MN1234", "KA05MN1234"),
    ("KAO5MNI234", "KA05MN1234"),      # O->0 and I->1 in digit positions
    ("IND KA 05 MN 1234", "KA05MN1234"),  # HSRP "IND" mark removed
    ("MH12A85678", "MH12AB5678"),      # 8->B in a letter position
    ("DL4CAF0OO1", "DL4CAF0001"),      # Delhi: 1-digit district, 3 letters
    ("WB04C3337", "WB04C3337"),
    ("22BH1234AA", "22BH1234AA"),      # Bharat series
])
def test_corrections(raw, expected):
    p = parse(raw)
    assert p.text == expected
    assert p.valid


def test_unknown_state_is_not_valid():
    assert not parse("YM0R811").valid


def test_garbage_is_not_valid():
    assert not parse("XYZ").valid
