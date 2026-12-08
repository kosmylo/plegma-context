"""K1-09 LLM-to-DT schema: the JSON schema of the structured parameters, and their validation (R_uUBI_30).

NL extraction fills one entry for each appliance of the session and one for the home, so every appliance gets
an explicit decision. Validation turns the entries into parameters. A parameter is one stated plan: a device or
the home, an action, a time window, how sure the user sounds, and whether it holds for tomorrow or as a lasting
routine.
"""
from __future__ import annotations

import re

from ..uc04.plegma import HOME

ACTIONS = ("use", "no_use", "away", "present")
PLANS = ("use", "no_use", "not_mentioned")      # what the user says about an appliance
HOME_PLANS = ("away", "present", "not_mentioned")  # what the user says about the home
CERTAINTY = ("certain", "probable", "uncertain")
WHEN = ("tomorrow", "every_day", "weekdays", "weekends")
TIME = re.compile(r"^\s*(\d{1,2})(?:\s*[:.h]\s*(\d{2})?)?\s*(a\.?m\.?|p\.?m\.?)?\s*$", re.IGNORECASE)


def json_schema(devices: list[str]) -> dict:
    """What NL extraction (K1-04) has to return: one entry per appliance and one for the home, all required."""
    use = {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}, "hours": {"type": "number"}},
           "required": ["start", "end", "hours"]}
    appliance = {"type": "object",
                 "properties": {"plan": {"type": "string", "enum": list(PLANS)},
                                "uses": {"type": "array", "items": use},
                                "certainty": {"type": "string", "enum": list(CERTAINTY)},
                                "when": {"type": "string", "enum": list(WHEN)}},
                 "required": ["plan", "uses", "certainty", "when"]}
    home = {"type": "object",
            "properties": {"plan": {"type": "string", "enum": list(HOME_PLANS)},
                           "start": {"type": "string"}, "end": {"type": "string"},
                           "certainty": {"type": "string", "enum": list(CERTAINTY)}},
            "required": ["plan", "start", "end", "certainty"]}
    return {"type": "object", "properties": {**{d: appliance for d in devices}, HOME: home}, "required": [*devices, HOME]}


def clock(x: float) -> str:
    minutes = int(round(x * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def hour_of(value) -> float | None:
    """A clock time as hours of the day. Reads 19:30, 19.30, 19h, 1930, 7 pm and plain numbers."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if 0 <= value <= 24 else None
    compact = re.fullmatch(r"\s*(\d{1,2})(\d{2})\s*", str(value or ""))
    if compact:
        hour, minute = int(compact.group(1)), int(compact.group(2))
        return hour + minute / 60 if hour <= 24 and minute < 60 else None
    match = TIME.match(str(value or ""))
    if not match:
        return None
    hour, minute, half = int(match.group(1)), int(match.group(2) or 0), (match.group(3) or "").lower().replace(".", "")
    if half:
        hour = hour % 12 + (12 if half == "pm" else 0)
    return hour + minute / 60 if hour <= 24 and minute < 60 else None


def _number(value) -> float:
    try:
        return max(float(value), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _choice(value, options: tuple, default: str) -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    return text if text in options else default


def _window(start, end, hours, whole_day: bool = False) -> tuple:
    """A stated window as (start, end, hours) in hours of the day. Without a start, a whole day if asked for."""
    start, end, hours = hour_of(start), hour_of(end), _number(hours)
    if start is not None and start >= 24:
        start = None
    if start is None:
        return (0.0, 24.0, 24.0) if whole_day else (None, None, hours)
    if end is None or end == start:
        end = min(start + hours, 24.0) if hours > 0 else (24.0 if whole_day else None)
    elif end < start:
        end = 24.0  # the part after midnight belongs to the next day
    return start, end, (end - start) if end is not None else hours


def validate(record: dict, devices: list[str]) -> list[dict]:
    """Check the JSON of NL extraction and turn its entries into parameters. Unreadable JSON raises ValueError."""
    if not isinstance(record, dict) or not any(isinstance(record.get(k), dict) for k in (*devices, HOME)):
        raise ValueError("the JSON has no entry for the appliances or the home")
    parameters = []
    for device in devices:
        item = record.get(device)
        if not isinstance(item, dict):
            continue
        plan, when = _choice(item.get("plan"), PLANS, "not_mentioned"), _choice(item.get("when"), WHEN, "tomorrow")
        if plan == "no_use":
            parameters.append({"device": device, "action": "no_use", "start": None, "end": None, "hours": 0.0,
                               "certainty": _choice(item.get("certainty"), CERTAINTY, "certain"), "when": when})
        elif plan == "use":
            uses = [u for u in item.get("uses") or [] if isinstance(u, dict)] or [{}]
            for u in uses:
                start, end, hours = _window(u.get("start"), u.get("end"), u.get("hours"))
                parameters.append({"device": device, "action": "use", "start": start, "end": end, "hours": hours,
                                   "certainty": _choice(item.get("certainty"), CERTAINTY, "probable"), "when": when})
    home = record.get(HOME)
    if isinstance(home, dict):
        plan = _choice(home.get("plan"), HOME_PLANS, "not_mentioned")
        if plan == "away":
            start, end, hours = _window(home.get("start"), home.get("end"), 0, whole_day=True)
            parameters.append({"device": HOME, "action": "away", "start": start, "end": end, "hours": hours,
                               "certainty": _choice(home.get("certainty"), CERTAINTY, "probable"), "when": "tomorrow"})
        elif plan == "present":
            parameters.append({"device": HOME, "action": "present", "start": None, "end": None, "hours": 0.0,
                               "certainty": _choice(home.get("certainty"), CERTAINTY, "certain"), "when": "tomorrow"})
    return parameters


def to_json(parameters: list[dict]) -> list[dict]:
    """Parameters as they travel to the digital twin: clock times as HH:MM."""
    return [{**p, "start": None if p["start"] is None else clock(p["start"]), "end": None if p["end"] is None else clock(p["end"])}
            for p in parameters]


def from_json(parameters: list[dict]) -> list[dict]:
    return [{**p, "start": hour_of(p["start"]), "end": hour_of(p["end"])} for p in parameters]
