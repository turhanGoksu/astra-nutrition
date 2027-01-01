"""MCP server: astra-nutrition as tools for LLM applications.

    pip install "astra-nutrition[mcp]"
    astra-nutrition-mcp        # started by the MCP host, talks over stdio

Two tools, both returning an AnalysisResult. An unmatched food or an
unreadable amount is an honest answer, so it is a normal result; a tool error
means that there is no result at all.

There is no food search on purpose: it would offer the nearest foods of a
missing one, and a model could pick one silently ("kokoreç" -> cola).

The server sees only what the model sends, not what the user wrote, so it cannot
tell when a model swaps a food or an amount. That check belongs to the host.
"""

import logging
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

try:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations
except ImportError as exc:
    raise ImportError(
        "The MCP server needs extra packages: pip install 'astra-nutrition[mcp]'"
    ) from exc

from astra_nutrition import AnalysisResult, Analyzer, ParseStatus, __version__

logger = logging.getLogger(__name__)

MAX_MEAL_CHARS = 1000  # same limit as the web API
MAX_ITEMS = 50

INSTRUCTIONS = """\
Nutrition of meals, in Turkish or English, from a fixed food table.

Every number you give the user must come from a tool result; never fill a gap
with your own estimate. Read the status of every item:
- ok: counted.
- estimated: counted with a default portion; say that it is an estimate.
- amount_unknown: NOT counted; ask the user for an amount. Grams always work;
  pieces, slices, glasses or spoons work only for some foods.
- unmatched: NOT counted; tell the user that the food is not in the table. Do
  not replace it with a similar food.
Never add numbers up yourself. For a new total, call analyze_items with all the
foods again, the old and the new ones, and use its totals.
When totals.complete is false, say that the total leaves something out.
"""

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
MealText = Annotated[
    Text,
    Field(
        max_length=MAX_MEAL_CHARS,
        description="What the user ate, in the user's own words.",
    ),
]


class MealItem(BaseModel):
    """One food with its amount."""

    name: Annotated[
        Text, Field(max_length=100, description="The food, as the user named it.")
    ]
    amount: Annotated[
        str,
        Field(
            max_length=100,
            description="For example '2', '30 g' or '1 bardak'. Leave it empty "
            "if the user gave none; never invent one.",
        ),
    ] = ""


# Both tools only compute: nothing is stored, changed or sent anywhere.
READ_ONLY = ToolAnnotations(
    read_only_hint=True, idempotent_hint=True, open_world_hint=False
)


def create_server(analyzer: Analyzer | None = None) -> MCPServer:
    """Build the server. Tests inject an analyzer with a fake parser."""
    analyzer = analyzer or Analyzer()
    server = MCPServer(
        "astra-nutrition", instructions=INSTRUCTIONS, version=__version__
    )

    @server.tool(annotations=READ_ONLY)
    def analyze_meal(meal_text: MealText) -> AnalysisResult:
        """Find the foods, grams and nutrition in a meal described in free text.

        Use it first for a meal the user describes in a sentence. Check the
        status of every item and totals.complete before you give a number.
        """
        try:
            _ = analyzer.parser  # loaded, or downloaded, on first use
        except Exception as exc:
            logger.exception("The meal parser model could not be loaded")
            raise ToolError(
                "The meal parser model could not be loaded, so no meal text can "
                "be read. Trying again will not help; tell the user."
            ) from exc
        result = analyzer.analyze(meal_text)
        failed = result.parse_status in (ParseStatus.ERROR, ParseStatus.INVALID_OUTPUT)
        # With rejected items there is something to report, so it is a result.
        if failed and not result.rejected_items:
            logger.error("Meal not parsed: %s", result.parse_error)
            raise ToolError(
                "This meal text could not be read, so there is no result. Ask the "
                "user to write the foods and amounts more simply."
            )
        return result

    @server.tool(annotations=READ_ONLY)
    def analyze_items(
        items: Annotated[list[MealItem], Field(min_length=1, max_length=MAX_ITEMS)],
    ) -> AnalysisResult:
        """Compute nutrition for foods whose names and amounts are already known.

        Use it after the user answered a question about an amount: pass all the
        foods of the meal, not only the changed one, so that the totals are
        right. For a free-text meal use analyze_meal.
        """
        return analyzer.analyze_items((item.name, item.amount) for item in items)

    return server


def main() -> None:
    create_server().run()  # stdio: stdout carries the protocol, logs go to stderr


if __name__ == "__main__":
    main()
