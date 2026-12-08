"""K1-02 Dialogue manager: the session context over several turns (R_uUBI_38), the clarification of missing
context (R_uUBI_11, 16, 17) and the follow-up on the user's feedback (R_uUBI_23)."""
from __future__ import annotations


class Session:
    """The messages of one session, in order."""

    def __init__(self):
        self.messages: list[dict] = []

    def add(self, sender: str, kind: str, text: str) -> str:
        self.messages.append({"from": sender, "kind": kind, "text": text})
        return text

    def transcript(self) -> str:
        return "\n".join(f"{m['from'].upper()}: {m['text']}" for m in self.messages)

    def statement(self) -> str:
        """Everything the user said, as it goes to the digital twin with the JSON."""
        return " ".join(m["text"] for m in self.messages if m["from"] == "user" and m["kind"] != "feedback")


def listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def missing(parameters: list[dict]) -> list[str]:
    """Devices with a planned use that has no time yet."""
    return list(dict.fromkeys(p["device"] for p in parameters if p["action"] == "use" and p["start"] is None))


def question(devices: list[str]) -> str:
    return f"At what time will you use {listing(['the ' + d.replace('_', ' ') for d in devices])}?"
