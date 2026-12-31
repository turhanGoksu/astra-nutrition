"""The names users may rely on: removing one is a breaking change."""

import astra_nutrition

PUBLIC_NAMES = {
    "SCHEMA_VERSION",
    "AmountStatus",
    "AnalysisResult",
    "Analyzer",
    "Food",
    "FoodTable",
    "FoodTableError",
    "ItemResult",
    "ItemStatus",
    "MatchMethod",
    "Nutrition",
    "ParseStatus",
    "RejectedItem",
    "Totals",
}


def test_public_names_are_exactly_the_promised_ones() -> None:
    assert set(astra_nutrition.__all__) == PUBLIC_NAMES


def test_every_public_name_can_be_imported() -> None:
    for name in astra_nutrition.__all__:
        assert hasattr(astra_nutrition, name), name


def test_every_type_in_a_result_is_public() -> None:
    schema = astra_nutrition.AnalysisResult.model_json_schema()
    assert set(schema["$defs"]) <= PUBLIC_NAMES
