"""K1-06 Guardrails: structured output leaves the assistant only with sufficient context (R_uUBI_18),
and only as an input to the forecast. It carries no device control and no market action (R_uUBI_32)."""
from __future__ import annotations

from .llm_to_dt_schema import ACTIONS

FIELDS = ("device", "action", "start", "end", "hours", "certainty", "probability", "when", "energy_change_kwh")


def sufficient(p: dict) -> bool:
    """A planned use needs a start time or a length. A skipped use and an absence are complete as stated."""
    return p["action"] != "use" or p["start"] is not None or p["hours"] > 0


def check(parameters: list[dict]) -> tuple[list[dict], int]:
    """The parameters that may go to the digital twin, reduced to the fields of the schema, and the number withheld."""
    passed = [{f: p[f] for f in FIELDS if f in p} for p in parameters if p["action"] in ACTIONS and sufficient(p)]
    return passed, len(parameters) - len(passed)
