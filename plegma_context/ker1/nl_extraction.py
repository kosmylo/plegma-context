"""K1-04 NL extraction: an open-source LLM turns the user's statements into structured parameters.

Occupancy, comfort and routine parameters (R_uUBI_01, 05, 10) as JSON with a time window (R_uUBI_27, 28).
The level of certainty goes to Uncertainty (K1-05), the JSON to the LLM-to-DT schema (K1-09).
"""
from __future__ import annotations

import json
from pathlib import Path

from .llm_to_dt_schema import json_schema

PROMPT = Path(__file__).resolve().parent / "prompts" / "extraction.txt"


def system_prompt(devices: list[str]) -> str:
    return PROMPT.read_text(encoding="utf-8").replace("{devices}", ", ".join(devices))


def parse(answer: str) -> dict:
    """The JSON object inside a model answer, with or without text around it."""
    start, end = answer.find("{"), answer.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(answer[start:end + 1])


def extract(llm, model: str | None, devices: list[str], day: str, transcript: str, problem: str = "") -> dict:
    """One reading of the session so far. `problem` names what was wrong with the last answer."""
    prompt = f"DATE OF THE PLANS: {day}\n\n{transcript}\n\nJSON:"
    if problem:
        prompt += f"\n\nYour last answer could not be read ({problem}). Answer again with the JSON object only."
    return parse(llm.generate(prompt, system_prompt(devices), model, json_schema(devices)))
