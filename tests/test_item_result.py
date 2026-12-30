"""An ItemResult's status and values must agree."""

import pytest
from pydantic import ValidationError

from astra_nutrition import ItemResult

NUTRITION = {"kcal": 195, "protein_g": 4, "carbs_g": 42, "fat_g": 0.4}
FOUND = {"food_id": "rice"}
COUNTED = FOUND | {"grams": 150, "nutrition": NUTRITION}


def build(status: str, fields: dict) -> ItemResult:
    return ItemResult(name="Pilav", amount="1 tabak", status=status, **fields)


@pytest.mark.parametrize(
    ("status", "fields"),
    [
        ("ok", COUNTED),
        ("estimated", COUNTED),
        ("amount_unknown", FOUND),
        ("unmatched", {}),
    ],
)
def test_consistent_items_are_accepted(status, fields):
    assert build(status, fields).status == status


@pytest.mark.parametrize(
    ("status", "fields", "message"),
    [
        ("ok", FOUND | {"grams": 150}, "'ok' needs nutrition"),
        ("ok", FOUND | {"nutrition": NUTRITION}, "'ok' needs grams"),
        ("estimated", FOUND, "'estimated' needs grams"),
        ("amount_unknown", {}, "'amount_unknown' needs food_id"),
        ("amount_unknown", COUNTED, "'amount_unknown' must not have grams"),
        ("unmatched", FOUND, "'unmatched' must not have food_id"),
    ],
)
def test_contradicting_items_are_refused(status, fields, message):
    with pytest.raises(ValidationError, match=message):
        build(status, fields)


def test_zero_is_a_value_not_a_missing_one():
    water = {"kcal": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0}
    item = build("ok", {"food_id": "water", "grams": 0, "nutrition": water})
    assert item.nutrition.kcal == 0
