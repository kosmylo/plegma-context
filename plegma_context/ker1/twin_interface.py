"""K1-13 Twin interface: the assistant's only way to the digital twin.

It reads the current state when a user connects, sends validated parameters as an input parameter update
(R_uUBI_31) and brings back the twin's reaction for the explanation. Here it calls uUBI's implementation of
the federation (K2-04) in the same process.
"""
from __future__ import annotations

from .llm_to_dt_schema import from_json, to_json


class TwinInterface:
    def __init__(self, federation):
        self.federation = federation

    def state(self, day: int, devices: list[str]) -> list[dict]:
        """The routine that the twin expects for the day."""
        return self.federation.state(day, devices)

    def send(self, house: int, date: str, day: int, statement: str, parameters: list[dict]) -> tuple[dict, dict]:
        """Send the validated JSON with the original statement. Returns the JSON as sent and the twin's reaction."""
        update = {"house": house, "date": date, "statement": statement, "parameters": to_json(parameters)}
        return update, self.federation.update(day, from_json(update["parameters"]))
