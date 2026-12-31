"""astra-nutrition: Turkish/English meal text -> foods, grams and nutrition.

Offline by default: a quantized GGUF parser on CPU, deterministic amount
normalization, and matching against a traceable USDA-based food table.

The names in ``__all__`` are the public API. Submodules are internal and may
change in any release.
"""

from importlib.metadata import PackageNotFoundError, version

from astra_nutrition.amounts import AmountStatus
from astra_nutrition.analyzer import (
    SCHEMA_VERSION,
    AnalysisResult,
    Analyzer,
    ItemResult,
    ItemStatus,
    Nutrition,
    Totals,
)
from astra_nutrition.foods import Food, FoodTable, FoodTableError
from astra_nutrition.matcher import MatchMethod
from astra_nutrition.parser import ParseStatus, RejectedItem

__all__ = [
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
]

try:
    __version__ = version("astra-nutrition")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"
