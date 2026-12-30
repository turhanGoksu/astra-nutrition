"""Record the JSON Schema of AnalysisResult in docs/schema/.

Refuses to record a changed format under an unchanged SCHEMA_VERSION, so a
format change cannot slip through by just running this script again.

Run (from the project root):
    python -m scripts.export_schema
"""

import json
import sys
from pathlib import Path
from typing import Any

from astra_nutrition import SCHEMA_VERSION, AnalysisResult

SCHEMA_PATH = Path("docs/schema/analysis_result.json")


def current_schema() -> dict[str, Any]:
    return AnalysisResult.model_json_schema(mode="serialization")


def recorded_version(schema: dict[str, Any]) -> str:
    return schema["properties"]["schema_version"]["default"]


def shape(node: Any) -> Any:
    """The schema without its texts and version, which are not the format."""
    if isinstance(node, list):
        return [shape(value) for value in node]
    if not isinstance(node, dict):
        return node
    return {
        key: {"type": "string"} if key == "schema_version" else shape(value)
        for key, value in node.items()
        if not (key in ("title", "description") and isinstance(value, str))
    }


def export(path: Path, schema: dict[str, Any], version: str) -> None:
    """Write the schema; ValueError if the format changed but not the version."""
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if shape(old) != shape(schema) and recorded_version(old) == version:
            raise ValueError(
                f"The result format changed but SCHEMA_VERSION is still {version}. "
                "Raise it first: minor for a new field, major for a breaking change."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    try:
        export(SCHEMA_PATH, current_schema(), SCHEMA_VERSION)
    except ValueError as exc:
        sys.exit(str(exc))
    print(f"Wrote {SCHEMA_PATH} (version {SCHEMA_VERSION})")
