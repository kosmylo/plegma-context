"""K1-01 Chat UI: natural-language interaction with the user (R_uUBI_34), readable presentation of the routine,
the forecast change and the clarification prompts (R_uUBI_35, 36), and the feedback control (R_uUBI_37).

Sessions are presented as text. `ConsoleUser` lets a person take the user's place at the keyboard.
"""
from __future__ import annotations

from .dialogue_manager import listing
from .llm_to_dt_schema import clock

LABEL = {"assistant": "ASSISTANT", "user": "USER     "}


def name(device: str) -> str:
    return device.replace("_", " ")


def length(hours: float) -> str:
    h = max(1, int(round(hours)))
    return f"{h} hour" + ("s" if h > 1 else "")


def opening(date, routine: list[dict]) -> str:
    """The first message of a session: tomorrow's routine as the twin expects it, and the invitation to state plans."""
    usual = [f"the {name(r['device'])} around {clock(r['start'])} for about {length(r['hours'])}" for r in routine if r["chance"] >= 0.5]
    text = f"Tomorrow is {date:%A} {date.day} {date:%B}. "
    if usual:
        text += f"From your routine I expect {listing(usual)}. "
    return text + f"What are your plans for {listing(['the ' + name(r['device']) for r in routine])}? Tell me also if nobody will be home."


def show(record: dict) -> None:
    for m in record["messages"]:
        print(f"{LABEL[m['from']]}  {m['text']}")


class ConsoleUser:
    """A person at the keyboard, in the place of the web UI."""

    def statement(self, opening: str) -> str:
        print(f"{LABEL['assistant']}  {opening}")
        return input(f"{LABEL['user']}  ")

    def answer(self, question: str, devices: list[str]) -> str:
        print(f"{LABEL['assistant']}  {question}")
        return input(f"{LABEL['user']}  ")

    def feedback(self, explanation: str, parameters: list[dict]) -> tuple[str, bool]:
        print(f"{LABEL['assistant']}  {explanation} Is that right? Answer yes, or tell me what to change.")
        text = input(f"{LABEL['user']}  ")
        return text, text.strip().lower().rstrip(".!") in ("", "y", "yes", "ok", "right", "correct", "yes that is right")
