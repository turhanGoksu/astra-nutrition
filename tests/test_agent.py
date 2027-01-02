"""Agent loop tests: a scripted model, the real MCP server in memory."""

import asyncio
import json
from typing import Any

import pytest
from mcp import Client

from astra_nutrition import Analyzer
from astra_nutrition.mcp_server import create_server
from astra_nutrition.parser import MealParser
from examples.agent.agent import NO_RESULT, STEP_LIMIT, MealAgent, Reply
from examples.agent.guards import grams_only
from tests.test_parser import FakeLlm


class ScriptedModel:
    """Replays prepared messages; repeats the last one when they run out."""

    def __init__(self, *messages: dict[str, Any]) -> None:
        self.messages = list(messages)
        self.seen: list[list[dict[str, Any]]] = []

    async def chat(self, messages, tools) -> dict[str, Any]:
        self.seen.append([dict(m) for m in messages])
        return self.messages.pop(0) if len(self.messages) > 1 else self.messages[0]


def say(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def use(name: str, arguments: Any) -> dict[str, Any]:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return say("") | {
        "tool_calls": [{"id": "1", "function": {"name": name, "arguments": raw}}]
    }


def items(*pairs: tuple[str, str]) -> dict[str, Any]:
    return use("analyze_items", {"items": [{"name": n, "amount": a} for n, a in pairs]})


def run(
    model: ScriptedModel, *texts: str, analyzer: Analyzer | None = None
) -> list[Reply]:
    async def conversation() -> list[Reply]:
        async with Client(create_server(analyzer or Analyzer())) as client:
            agent = MealAgent(model, client)
            return [await agent.send(text) for text in texts]

    return asyncio.run(conversation())


def test_the_answer_comes_from_the_tool_not_from_the_model() -> None:
    model = ScriptedModel(
        items(("Yumurta", "2"), ("Peynir", "bir tutam")),
        say("That is 9999 kcal, cheese is estimated."),
    )
    [reply] = run(model, "2 yumurta ve bir tutam peynir")
    assert "Toplam: 143 kcal" in reply.text
    assert "Bu toplam eksik" in reply.text
    assert "Kaç gram yediğini yazar mısın: Peynir?" in reply.text
    assert "9999" not in reply.text
    assert reply.steps == 2


def test_numbers_without_a_tool_call_are_not_shown() -> None:
    [reply] = run(ScriptedModel(say("2 yumurta 150 kcal")), "2 yumurta")
    assert (reply.text, reply.result) == (NO_RESULT, None)


def test_the_loop_stops_at_the_step_limit() -> None:
    [reply] = run(ScriptedModel(items(("Peynir", "bir tutam"))), "bir tutam peynir")
    assert (reply.text, reply.steps) == (STEP_LIMIT, 6)


def test_wrong_tool_calls_come_back_as_errors_the_model_can_fix() -> None:
    model = ScriptedModel(
        use("analyse_food", {"text": "2 yumurta"}),
        use("analyze_items", "{not json"),
        use("analyze_items", {"foods": []}),
        items(("Yumurta", "2")),
        say("done"),
    )
    [reply] = run(model, "2 yumurta")
    assert "143 kcal" in reply.text
    errors = [m["content"] for m in model.seen[-1] if m["role"] == "tool"][:3]
    assert all(e.startswith("Error") for e in errors)


def test_the_model_sees_statuses_but_no_nutrition_numbers() -> None:
    model = ScriptedModel(items(("Yumurta", "2")), say("done"))
    run(model, "2 yumurta")
    tool_message = model.seen[-1][-1]["content"]
    assert '"status": "ok"' in tool_message
    assert "143" not in tool_message


def test_the_conversation_is_kept_for_the_next_message() -> None:
    model = ScriptedModel(
        items(("Peynir", "bir tutam")),
        say("done"),
        items(("Peynir", "30 gram")),
        say("done"),
    )
    first, second = run(model, "bir tutam peynir", "30 gramdı")
    assert "Kaç gram" in first.text
    assert "Toplam: 79.5 kcal" in second.text and "eksik" not in second.text
    assert "bir tutam peynir" in [m["content"] for m in model.seen[-1]]


# The next tests replay mistakes qwen3:1.7b really made, or could make.
LUNCH = "2 lahmacun, 1 bardak ayran ve bir tutam peynir"
FIRST = items(("Lahmacun", "2"), ("Ayran", "1 bardak"), ("Peynir", "bir tutam"))
RIGHT = items(("Lahmacun", "2"), ("Ayran", "1 bardak"), ("Peynir", "30 gram"))


def test_an_answer_about_one_food_cannot_change_another() -> None:
    wrong = items(("Lahmacun", "30 gram"), ("Ayran", "1"), ("Peynir", "bir tutam"))
    model = ScriptedModel(FIRST, say("done"), wrong, RIGHT, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı peynir")
    assert "Lahmacun: 250 g" in reply.text and "Ayran: 200 g" in reply.text
    assert "Toplam: 696.7 kcal" in reply.text


def test_an_answer_the_model_drops_is_not_replaced_by_a_guess() -> None:
    dropped = items(("Peynir", ""))
    model = ScriptedModel(FIRST, say("done"), dropped, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı peynir")
    assert reply.text == NO_RESULT


def test_the_model_may_send_only_the_changed_food() -> None:
    only_cheese = items(("Peynir", "30 gram"))
    model = ScriptedModel(FIRST, say("done"), only_cheese, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı peynir")
    assert "Toplam: 696.7 kcal" in reply.text


def test_an_old_message_cannot_replace_the_new_result() -> None:
    old = use("analyze_meal", {"meal_text": LUNCH})
    model = ScriptedModel(FIRST, say("done"), RIGHT, old, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı peynir")
    assert "Toplam: 696.7 kcal" in reply.text


def test_the_user_may_correct_a_food_we_did_not_ask_about() -> None:
    corrected = items(("Lahmacun", "3"), ("Ayran", "1 bardak"), ("Peynir", "30 gram"))
    model = ScriptedModel(FIRST, say("done"), corrected, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı, bir de lahmacun 3 taneydi")
    assert "Lahmacun: 375 g" in reply.text


def test_a_food_the_user_never_wrote_is_refused() -> None:
    model = ScriptedModel(items(("Köfte", "1 porsiyon")), say("done"))
    [reply] = run(model, "1 porsiyon kokoreç yedim")
    assert reply.text == NO_RESULT


def test_an_invented_amount_is_refused() -> None:
    model = ScriptedModel(items(("Pilav", "200 g")), say("done"))
    [reply] = run(model, "biraz pilav")
    assert reply.text == NO_RESULT


def test_number_words_and_suffixes_are_understood() -> None:
    model = ScriptedModel(items(("Yumurta", "2"), ("Peynir", "30 g")), say("done"))
    [reply] = run(model, "iki yumurtayla 30 gram peynirden yedim")
    assert "Toplam: 222.5 kcal" in reply.text


def test_a_plain_amount_for_one_question_needs_no_model() -> None:
    model = ScriptedModel(FIRST, say("done"))
    _, reply = run(model, LUNCH, "30 gramdı")
    assert "Toplam: 696.7 kcal" in reply.text
    assert (reply.steps, len(model.seen)) == (0, 2)  # both calls: first message


def test_a_plain_amount_for_two_questions_is_asked_again() -> None:
    two = items(("Peynir", "bir tutam"), ("Pilav", "bir tutam"))
    model = ScriptedModel(two, say("done"))
    _, reply = run(model, "bir tutam peynir ve bir tutam pilav", "30 gram")
    assert reply.text == "Hangisi 30 g: Peynir, Pilav?"


def test_a_plain_amount_keeps_an_estimate_an_estimate() -> None:
    first = items(("Pilav", "biraz"), ("Peynir", "bir tutam"))
    _, reply = run(
        ScriptedModel(first, say("done")), "biraz pilav, bir tutam peynir", "30 g"
    )
    assert "Pilav: 150 g (tahmini porsiyon)" in reply.text


def test_what_the_parser_could_not_read_stays_reported() -> None:
    parsed = (
        '{"items": [{"name": "Peynir", "amount": "bir tutam"},'
        ' {"name": "Elma", "amount": "1"}]}'
    )
    meal = "bir tutam peynir"
    model = ScriptedModel(use("analyze_meal", {"meal_text": meal}), say("done"))
    analyzer = Analyzer(parser=MealParser(FakeLlm(parsed)))
    _, reply = run(model, meal, "30 gram", analyzer=analyzer)
    assert "79.5 kcal" in reply.text and "Bu toplam eksik" in reply.text
    assert "Emin olamadığım için saymadım: Elma (1)" in reply.text


@pytest.mark.parametrize(
    ("message", "amount"),
    [
        ("30 gramdı", "30 g"),
        ("30", "30 g"),
        ("12,5 gr.", "12,5 g"),
        ("2 dilim", None),
        ("30 gramdı, lahmacun da 3 taneydi", None),
        ("bilmiyorum", None),
    ],
)
def test_only_a_plain_amount_is_read_as_grams(message: str, amount: str | None) -> None:
    assert grams_only(message) == amount


def test_a_new_meal_is_added_to_the_day() -> None:
    """Found by a user: this was refused as "the old foods are missing"."""
    dinner = items(("ciğer", "1 porsiyon"), ("tavuk", "5 kilo"), ("su", "1 bardak"))
    model = ScriptedModel(items(("Kola", "2")), say("done"), dinner, say("done"))
    first, second = run(
        model, "2 kola", "bir porsiyon ciğer, 5 kilo tavuk, bir bardak su"
    )
    assert "Toplam: 310.8 kcal" in first.text
    assert [i.name for i in second.result.items] == ["Kola", "ciğer", "tavuk", "su"]
    assert "Toplam: 9260.8 kcal" in second.text


def test_the_old_list_is_not_shown_as_the_answer_to_a_new_meal() -> None:
    old = items(("Kola", "2"))
    model = ScriptedModel(old, say("done"), old, say("done"))
    _, reply = run(model, "2 kola", "1 bardak ayran")
    assert reply.text == NO_RESULT


def test_the_same_food_in_a_new_meal_is_added_not_replaced() -> None:
    parsed = '{"items": [{"name": "Ayran", "amount": "1 bardak"}]}'
    model = ScriptedModel(
        items(("Ayran", "1 bardak")),
        say("done"),
        use("analyze_meal", {"meal_text": "akşam 1 bardak ayran"}),
        say("done"),
    )
    analyzer = Analyzer(parser=MealParser(FakeLlm(parsed)))
    _, reply = run(model, "1 bardak ayran", "akşam 1 bardak ayran", analyzer=analyzer)
    assert reply.text.count("Ayran: 200 g") == 2


def test_a_new_day_starts_empty() -> None:
    model = ScriptedModel(
        items(("Kola", "2")), say("done"), items(("Muz", "1")), say("done")
    )
    _, reset, reply = run(model, "2 kola", "sıfırla", "1 muz")
    assert reset.result is None
    assert [i.name for i in reply.result.items] == ["Muz"]
    assert "2 kola" not in [m["content"] for m in model.seen[-1]]
