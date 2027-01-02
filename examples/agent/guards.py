"""Checks on the model's tool calls, against what the user really wrote.

The MCP server sees only what the model sends; this code also has the user's
messages, so it can tell when the two do not fit. Every check returns None or a
message for the model, which then gets another try within the step limit.
"""

import re
from typing import Any

from astra_nutrition import AnalysisResult, ItemResult, ItemStatus

_TURKISH = str.maketrans("çğıöşüâîû", "cgiosuaiu")
_NUMBER_WORDS = {
    "bir": "1",
    "iki": "2",
    "uc": "3",
    "dort": "4",
    "bes": "5",
    "alti": "6",
    "yedi": "7",
    "sekiz": "8",
    "dokuz": "9",
    "on": "10",
}


def words(text: str) -> list[str]:
    """Lower-case words and numbers without Turkish letters; "iki" becomes "2"."""
    folded = text.replace("İ", "i").replace("I", "ı").lower().translate(_TURKISH)
    found = re.findall(r"\d+(?:[.,]\d+)?|[a-z]+", folded)
    return [_NUMBER_WORDS.get(word, word) for word in found]


def grams_only(message: str) -> str | None:
    """The amount, if the message is nothing but one ("30 gramdı" -> "30 g").

    A bare number counts too: the agent asked for grams, while the analyzer
    would read "30" as 30 pieces.
    """
    match = re.fullmatch(
        r"\s*(\d+(?:[.,]\d+)?)\s*(?:(?:g|gr|gram)(?:d[ıi]r?)?)?\s*[.!]?\s*",
        message.lower(),
    )
    return f"{match[1]} g" if match else None


def _written(word: str, text_words: list[str]) -> bool:
    """A number must be there exactly; a word may have a suffix ("peynirden")."""
    if word[0].isdigit():
        return word in text_words
    return any(other.startswith(word) for other in text_words)


def check_arguments(
    tool: str, arguments: dict[str, Any], user_messages: list[str]
) -> str | None:
    """Foods, numbers and meal texts must come from the user, not from the model."""
    if tool == "analyze_meal":
        latest = words(user_messages[-1])
        if set(words(str(arguments.get("meal_text", "")))) - set(latest):
            return (
                "meal_text must be the user's latest message. For foods from "
                "earlier messages call analyze_items."
            )
    if tool == "analyze_items" and isinstance(arguments.get("items"), list):
        said = [word for message in user_messages for word in words(message)]
        for item in arguments["items"]:
            if not isinstance(item, dict):
                continue  # the server explains a wrong shape
            name, amount = str(item.get("name", "")), str(item.get("amount", ""))
            if not all(_written(word, said) for word in words(name)):
                return f"The user never wrote '{name}'. Use the user's own words."
            numbers = [word for word in words(amount) if word[0].isdigit()]
            if not all(_written(number, said) for number in numbers):
                return f"The user never wrote the amount '{amount}' for '{name}'."
    return None


def check_unchanged(
    shown: AnalysisResult | None, new: AnalysisResult, latest_message: str
) -> str | None:
    """A follow-up may change only what we asked about or what the user names."""
    if shown is None:
        return None
    latest = words(latest_message)
    kept = {(_key(item), item.grams) for item in new.items}
    for item in shown.items:
        named = any(_written(word, latest) for word in words(item.name))
        if item.status == ItemStatus.AMOUNT_UNKNOWN or named:
            continue
        if (_key(item), item.grams) not in kept:
            return (
                f"'{item.name}' must stay as '{item.amount}': the user did not "
                "mention it. Send all foods again and change only "
                f"{_asked(shown) or 'what the user named'}."
            )
    return None


def _key(item: ItemResult) -> str:
    return item.food_id or " ".join(words(item.name))


def _asked(result: AnalysisResult) -> str:
    return ", ".join(
        f"'{item.name}'"
        for item in result.items
        if item.status == ItemStatus.AMOUNT_UNKNOWN
    )
