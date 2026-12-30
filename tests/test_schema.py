"""The result format is a promise: it must not change by accident."""

import copy
import json

import pytest

from astra_nutrition import SCHEMA_VERSION, Analyzer
from scripts.export_schema import SCHEMA_PATH, current_schema, export


def test_recorded_schema_matches_the_code() -> None:
    recorded = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert recorded == current_schema(), (
        "The result schema changed. Raise SCHEMA_VERSION if the format did, "
        "then run: python -m scripts.export_schema"
    )


def test_every_result_carries_the_schema_version() -> None:
    result = json.loads(Analyzer().analyze_items([]).model_dump_json())
    assert result["schema_version"] == SCHEMA_VERSION


def test_a_changed_format_needs_a_new_version(tmp_path) -> None:
    path = tmp_path / "schema.json"
    export(path, current_schema(), SCHEMA_VERSION)
    changed = copy.deepcopy(current_schema())
    changed["$defs"]["ItemStatus"]["enum"].append("ambiguous")

    with pytest.raises(ValueError, match=f"still {SCHEMA_VERSION}"):
        export(path, changed, SCHEMA_VERSION)
    assert json.loads(path.read_text(encoding="utf-8")) == current_schema()

    export(path, changed, "next")
    assert json.loads(path.read_text(encoding="utf-8")) == changed


def test_a_reworded_description_needs_no_new_version(tmp_path) -> None:
    path = tmp_path / "schema.json"
    export(path, current_schema(), SCHEMA_VERSION)
    reworded = copy.deepcopy(current_schema())
    reworded["$defs"]["ItemResult"]["description"] = "Reworded."
    export(path, reworded, SCHEMA_VERSION)
