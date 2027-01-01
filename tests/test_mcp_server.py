"""MCP server tests: a real client and server in one process, a fake parser."""

import asyncio
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp.types import CallToolResult

from astra_nutrition import AnalysisResult, Analyzer
from astra_nutrition.mcp_server import create_server
from astra_nutrition.parser import MealParser
from tests.test_parser import FakeLlm

MEAL = (
    '{"items": [{"name": "Yumurta", "amount": "2"},'
    ' {"name": "Pilav", "amount": "biraz"},'
    ' {"name": "Peynir", "amount": "bir tutam"},'
    ' {"name": "Kokoreç", "amount": "1 porsiyon"},'
    ' {"name": "Elma", "amount": "1"}]}'
)
MEAL_TEXT = "2 yumurta, biraz pilav, bir tutam peynir ve 1 porsiyon kokoreç"


def call(tool: str, arguments: dict[str, Any], llm: FakeLlm | None = None):
    analyzer = Analyzer(parser=MealParser(llm or FakeLlm(MEAL)))
    return call_server(analyzer, tool, arguments)


def call_server(
    analyzer: Analyzer, tool: str, arguments: dict[str, Any]
) -> CallToolResult:
    async def run() -> CallToolResult:
        async with Client(create_server(analyzer)) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


def list_tools():
    async def run():
        async with Client(create_server(Analyzer())) as client:
            return (await client.list_tools()).tools

    return {tool.name: tool for tool in asyncio.run(run())}


def test_only_the_two_chosen_tools_are_offered() -> None:
    assert set(list_tools()) == {"analyze_meal", "analyze_items"}


def test_the_output_schema_is_the_recorded_result_format() -> None:
    for tool in list_tools().values():
        assert set(tool.output_schema["properties"]) == set(AnalysisResult.model_fields)


def test_statuses_rejected_items_and_flags_reach_the_client() -> None:
    result = call("analyze_meal", {"meal_text": MEAL_TEXT})
    assert result.is_error is False
    data = result.structured_content
    assert [item["status"] for item in data["items"]] == [
        "ok",
        "estimated",
        "amount_unknown",
        "unmatched",
    ]
    assert data["rejected_items"][0]["raw"]["name"] == "Elma"  # not in the text
    assert data["totals"]["kcal"] == 338.0
    assert data["totals"]["complete"] is False
    assert data["schema_version"] == "1.0"
    # Clients that only read text get the same data.
    assert AnalysisResult.model_validate_json(
        result.content[0].text
    ) == AnalysisResult.model_validate(data)


def test_known_items_skip_the_parser() -> None:
    llm = FakeLlm(error=AssertionError("the parser must not run"))
    items = [{"name": "Peynir", "amount": "30 gram"}, {"name": "Pilav"}]
    data = call("analyze_items", {"items": items}, llm).structured_content
    assert [(i["status"], i["grams"]) for i in data["items"]] == [
        ("ok", 30.0),
        ("estimated", 150.0),
    ]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("analyze_meal", {"meal_text": ""}),
        ("analyze_meal", {"meal_text": "   "}),
        ("analyze_meal", {"meal_text": "a" * 1001}),
        ("analyze_meal", {}),
        ("analyze_items", {"items": []}),
        ("analyze_items", {"items": [{"name": " ", "amount": "1"}]}),
    ],
)
def test_bad_arguments_are_errors_that_name_the_field(tool, arguments) -> None:
    result = call(tool, arguments)
    assert result.is_error is True
    assert ("meal_text" if tool == "analyze_meal" else "items") in result.content[
        0
    ].text


@pytest.mark.parametrize(
    "llm", [FakeLlm(error=RuntimeError("secret path")), FakeLlm("not json")]
)
def test_an_unread_meal_is_an_error_not_zero_kcal(llm: FakeLlm) -> None:
    result = call("analyze_meal", {"meal_text": "2 yumurta"}, llm)
    assert result.is_error is True
    assert "could not be read" in result.content[0].text
    assert "secret path" not in result.content[0].text


def test_a_meal_whose_items_were_all_rejected_still_reports_them() -> None:
    llm = FakeLlm('{"items": [{"name": "Elma", "amount": "1"}]}')
    result = call("analyze_meal", {"meal_text": "2 yumurta"}, llm)
    assert result.is_error is False
    assert len(result.structured_content["rejected_items"]) == 1
    assert result.structured_content["totals"]["complete"] is False


def test_a_missing_model_is_an_error_the_model_can_explain(tmp_path: Path) -> None:
    analyzer = Analyzer(model_path=tmp_path / "missing.gguf")
    result = call_server(analyzer, "analyze_meal", {"meal_text": "2 yumurta"})
    assert result.is_error is True
    assert "could not be loaded" in result.content[0].text
    assert str(tmp_path) not in result.content[0].text


def test_the_missing_extra_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "astra_nutrition.mcp_server")
    monkeypatch.setitem(sys.modules, "mcp.server", None)  # import fails
    with pytest.raises(ImportError, match=r"astra-nutrition\[mcp\]"):
        importlib.import_module("astra_nutrition.mcp_server")
