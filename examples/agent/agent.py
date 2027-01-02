"""A small meal agent: a local LLM that uses the astra-nutrition MCP server.

The model only decides which tool to call and with which arguments. Everything
the user reads (foods, numbers, what is missing, the question about an amount)
is written by this code from the tool result, so the model cannot invent a
number or describe a status wrongly. Its tool calls are checked against the
user's messages (see guards.py).

Run (Ollama running, `ollama pull qwen3:1.7b`, package installed with [mcp]):
    python -m examples.agent.agent
"""

import asyncio
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from mcp import Client, StdioServerParameters

from astra_nutrition import AnalysisResult, ItemResult, ItemStatus
from examples.agent.guards import check_arguments, check_unchanged, grams_only

MAX_STEPS = 6  # model calls per user message

SYSTEM_PROMPT = """\
You turn what the user ate into tool calls. Your own text is never shown.
- New meal in the user's words: call analyze_meal.
- The user gives a missing amount or a correction: call analyze_items with ALL
  foods so far, in the user's own words, with the new amount.
- Never replace a food with a similar one and never invent an amount.
- When the tool result covers everything the user said, reply "done".
"""

NO_RESULT = "Hesaplayacak bir öğün bulamadım. Ne yediğini miktarıyla yazar mısın?"
STEP_LIMIT = "Bu mesajı tamamlayamadım. Öğünü daha kısa ve sade yazar mısın?"


class Model(Protocol):
    """One chat completion; tests use a scripted fake."""

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]: ...


@dataclass
class OpenAICompatibleModel:
    """Any OpenAI-compatible server: local Ollama by default, or for example Groq."""

    model: str = "qwen3:1.7b"
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "ollama"
    extra: dict[str, Any] = field(default_factory=dict)

    async def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=120) as http:
            response = await http.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "temperature": 0,
                    **self.extra,
                },
            )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]


@dataclass
class Reply:
    """What the user sees, and what happened on the way (for the evaluation)."""

    text: str
    result: AnalysisResult | None
    steps: int
    calls: list[dict[str, Any]]


class MealAgent:
    """One conversation. ``client`` is a connected MCP client."""

    def __init__(
        self, model: Model, client: Client, max_steps: int = MAX_STEPS
    ) -> None:
        self._model = model
        self._client = client
        self._max_steps = max_steps
        self._messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]
        self._user_messages: list[str] = []
        self._shown: AnalysisResult | None = None  # the last result the user saw

    async def send(self, user_text: str) -> Reply:
        """Answer one user message, with the model only if it is needed."""
        self._user_messages.append(user_text)
        self._messages.append({"role": "user", "content": user_text})
        if (amount := grams_only(user_text)) and self._shown:
            pending = _unknown(self._shown)
            if len(pending) > 1:
                text = f"Hangisi {amount}: {', '.join(i.name for i in pending)}?"
                self._messages.append({"role": "assistant", "content": text})
                return Reply(text, self._shown, 0, [])
            if pending:
                return await self._fill_in(amount)
        return await self._run_loop()

    async def _fill_in(self, amount: str) -> Reply:
        """The only open question got a plain amount: no model, no mistake."""
        items = [
            {"name": item.name, "amount": _amount_to_send(item, amount)}
            for item in self._shown.items
        ]
        function = {
            "name": "analyze_items",
            "arguments": json.dumps({"items": items}, ensure_ascii=False),
        }
        answer, result = await self._run_tool(function)
        self._messages.append({"role": "assistant", "content": answer})
        if result is None:
            return Reply(STEP_LIMIT, None, 0, [function])
        self._shown = result
        return Reply(report(result), result, 0, [function])

    async def _run_loop(self) -> Reply:
        """Let the model call tools until it stops or reaches the step limit."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in (await self._client.list_tools()).tools
        ]
        result: AnalysisResult | None = None
        made: list[dict[str, Any]] = []
        for step in range(1, self._max_steps + 1):
            message = await self._model.chat(self._messages, tools)
            calls = message.get("tool_calls") or []
            self._messages.append(
                {"role": "assistant", "content": message.get("content") or ""}
                | ({"tool_calls": calls} if calls else {})
            )
            if not calls:
                text = report(result) if result else NO_RESULT
                self._shown = result or self._shown
                return Reply(text, result, step, made)
            for call in calls:
                made.append(call["function"])
                answer, new_result = await self._run_tool(call["function"])
                result = new_result or result
                self._messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": answer}
                )
        return Reply(STEP_LIMIT, None, self._max_steps, made)

    async def _run_tool(
        self, function: dict[str, Any]
    ) -> tuple[str, AnalysisResult | None]:
        """Call the tool; a mistake becomes a message the model can act on."""
        try:
            arguments = json.loads(function["arguments"])
        except json.JSONDecodeError as exc:
            return f"Error: the arguments are not valid JSON ({exc}).", None
        if not isinstance(arguments, dict):
            return "Error: the arguments must be a JSON object.", None
        name = function["name"]
        if problem := check_arguments(name, arguments, self._user_messages):
            return f"Error: {problem}", None
        answer = await self._client.call_tool(name, arguments)
        if answer.is_error:
            return f"Error: {answer.content[0].text}", None
        result = AnalysisResult.model_validate(answer.structured_content)
        if name == "analyze_items":
            latest = self._user_messages[-1]
            if problem := check_unchanged(self._shown, result, latest):
                return f"Error: {problem}", None
            _keep_rejected(self._shown, result)
        return summary_for_model(result), result


def _unknown(result: AnalysisResult) -> list[ItemResult]:
    return [i for i in result.items if i.status == ItemStatus.AMOUNT_UNKNOWN]


def _amount_to_send(item: ItemResult, answer: str) -> str:
    if item.status == ItemStatus.AMOUNT_UNKNOWN:
        return answer
    # An estimate stays one: its amount was missing, vague or not the user's.
    return "" if item.status == ItemStatus.ESTIMATED else item.amount


def _keep_rejected(shown: AnalysisResult | None, new: AnalysisResult) -> None:
    """analyze_items does not know what the parser could not read before."""
    if shown and shown.rejected_items:
        new.rejected_items = shown.rejected_items
        new.totals.rejected = len(shown.rejected_items)
        new.totals.complete = False


def summary_for_model(result: AnalysisResult) -> str:
    """Names, amounts and statuses only: the model needs no numbers to add up."""
    return json.dumps(
        {
            "items": [
                {"name": i.name, "amount": i.amount, "status": i.status}
                for i in result.items
            ],
            "complete": result.totals.complete,
        },
        ensure_ascii=False,
    )


def report(result: AnalysisResult) -> str:
    """The answer for the user, written from the tool result alone."""
    lines = [_item_line(item) for item in result.items]
    t = result.totals
    lines.append(
        f"Toplam: {t.kcal:g} kcal | protein {t.protein_g:g} g | "
        f"karbonhidrat {t.carbs_g:g} g | yağ {t.fat_g:g} g"
    )
    if not t.complete:
        lines.append("Bu toplam eksik: sayılmayan yemekler var.")
    for rejected in result.rejected_items:
        lines.append(f"Okuyamadığım kısım: {rejected.raw}")
    if unknown := ", ".join(item.name for item in _unknown(result)):
        lines.append(f"Kaç gram yediğini yazar mısın: {unknown}?")
    return "\n".join(lines)


def _item_line(item: ItemResult) -> str:
    if item.status == ItemStatus.UNMATCHED:
        return f"- {item.name}: tabloda yok, toplama katılmadı"
    if item.status == ItemStatus.AMOUNT_UNKNOWN:
        return f"- {item.name}: miktarı anlaşılamadı, toplama katılmadı"
    note = " (tahmini porsiyon)" if item.status == ItemStatus.ESTIMATED else ""
    return f"- {item.name}: {item.grams:g} g{note}, {item.nutrition.kcal:g} kcal"


async def main() -> None:
    effort = os.environ.get("AGENT_REASONING_EFFORT", "none")
    model = OpenAICompatibleModel(
        model=os.environ.get("AGENT_MODEL", "qwen3:1.7b"),
        base_url=os.environ.get("AGENT_BASE_URL", "http://127.0.0.1:11434/v1"),
        api_key=os.environ.get("AGENT_API_KEY", "ollama"),
        # Without thinking the small model answers in seconds; set it to "" for a
        # server that does not know this option.
        extra={"reasoning_effort": effort} if effort else {},
    )
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "astra_nutrition.mcp_server"]
    )
    async with Client(server) as client:
        agent = MealAgent(model, client)
        while text := input("> ").strip():
            print((await agent.send(text)).text)


if __name__ == "__main__":
    asyncio.run(main())
