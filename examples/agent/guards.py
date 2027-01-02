"""Checks on the model's tool calls, against what the user really wrote.

The MCP server sees only what the model sends; this code also has the user's
messages, so it can tell when the two do not fit. A problem becomes a message for
the model, which then gets another try within the step limit.
"""

import re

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


def check_meal_text(text: str, latest_message: str) -> str | None:
    """A new meal comes from the latest message, never from an older one."""
    if set(words(text)) - set(words(latest_message)):
        return (
            "meal_text must be the user's latest message. To change a food from "
            "an earlier message call analyze_items."
        )
    return None


def pick_new_items(
    items: list[dict[str, str]], day: AnalysisResult | None, latest_message: str
) -> tuple[list[dict[str, str]], str | None]:
    """The items the latest message is about, or a message for the model.

    Foods of the day that the user did not mention are left out, whatever amount
    the model gives them: the code keeps them as they are.
    """
    latest = words(latest_message)
    known = {_name(i.name): i for i in day.items} if day else {}
    picked = []
    for item in items:
        name, amount = str(item.get("name", "")), str(item.get("amount", ""))
        old = known.get(_name(name))
        named = all(_written(word, latest) for word in words(name))
        if not named and old is None:
            return [], f"The user never wrote '{name}'. Use the user's own words."
        asked = old is not None and old.status == ItemStatus.AMOUNT_UNKNOWN
        from_latest = _amount_written(amount, latest)
        if not named and not (asked and from_latest):
            continue
        numbers = [word for word in words(amount) if word[0].isdigit()]
        if not all(_written(number, latest) for number in numbers):
            return [], f"The user did not write the amount '{amount}' for '{name}'."
        if asked and not from_latest:
            return [], f"Send the new amount the user wrote for '{name}'."
        picked.append({"name": name, "amount": amount})
    if not picked:
        return [], "None of these foods is in the user's latest message."
    return picked, None


def add_to_day(
    day: AnalysisResult | None, new: AnalysisResult, *, correction: bool
) -> list[dict[str, str]]:
    """The whole day as analyze_items input: the old foods and the new ones.

    A new amount answers an open question about the same food. A correction also
    replaces a food that was already counted; a new meal is added next to it.
    """
    replaced = {_key(item) for item in new.items}
    kept = [
        item
        for item in (day.items if day else [])
        if _key(item) not in replaced
        or not (correction or item.status == ItemStatus.AMOUNT_UNKNOWN)
    ]
    # An estimate stays one: its amount was missing, vague or not the user's.
    return [
        {
            "name": item.name,
            "amount": "" if item.status == ItemStatus.ESTIMATED else item.amount,
        }
        for item in [*kept, *new.items]
    ]


def _amount_written(amount: str, latest: list[str]) -> bool:
    """A number is enough, since units are written in many ways ("30 g", "gram")."""
    parts = words(amount)
    numbers = [word for word in parts if word[0].isdigit()]
    return bool(parts) and all(_written(word, latest) for word in numbers or parts)


def _name(name: str) -> str:
    return " ".join(words(name))


def _key(item: ItemResult) -> str:
    return item.food_id or _name(item.name)
