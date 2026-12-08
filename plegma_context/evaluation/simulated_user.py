"""The simulated user of a Plegma home at the Chat UI (K1-01), for the controlled tests (TRL4).

Its plans are what the home really did on the next day, taken from uUBI's digital shadow. It states them the
way a person would: it forgets some, shifts some start times, leaves some times open and sometimes announces
a plan that stays undone. The rates sit under `household` in config.yaml.
"""
from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..ker1.chat_ui import length, name
from ..ker1.llm_to_dt_schema import CERTAINTY, clock
from ..ker1.usage_profile import UsageProfile
from ..uc04.plegma import HOME, History

PROMPT = Path(__file__).resolve().parent / "prompts" / "simulated_user.txt"
LEAD = {"certain": "will definitely", "probable": "will probably", "uncertain": "may"}
COLUMNS = ["day", "device", "action", "start", "end", "certainty", "timed", "happens"]
CLOCK_RANGE = re.compile(r"\b(\d{1,2})(?::(\d{2}))?\s*(?:-|–|to|till|until|and)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b")
CLOCK_HM = re.compile(r"\b(\d{1,2}):(\d{2})\s*(am|pm)?")
CLOCK_H = re.compile(r"\b(\d{1,2})\s*(am|pm)\b")
AWAY = re.compile(r"\b(?:away|out all day|nobody|no one|empty|won't be (?:at )?home|not be (?:at )?home)\b")


def _level(u: float, shares: list[float]) -> str:
    edges = np.cumsum(shares) / np.sum(shares)
    return CERTAINTY[min(int(np.searchsorted(edges, u, side="right")), 2)]


def intents(history: History, profile: UsageProfile, hh: dict, focus: dict[str, np.ndarray], occupancy: bool) -> pd.DataFrame:
    """What each household means to say about the next day.

    A real run of a device is mentioned with probability `recall`, and its start moves by a draw with spread
    `timing_sd_hours`. A device without a mentioned run gets a plan that stays undone with probability
    `phantom`, else "no use". A real absence is mentioned with probability `recall`, and replaces the plans
    for the devices. On a day at home the household says so. `timed` tells whether the first message carries
    the time, `happens` whether the plan is real.
    """
    house = history.days["house"].to_numpy()
    ordinal = history.days["date"].map(pd.Timestamp.toordinal).to_numpy()
    k = max((len(runs) for runs in history.runs.values()), default=1)
    rows, gone = [], np.zeros(len(house), dtype=bool)
    for i in np.flatnonzero(np.any(list(focus.values()), axis=0)) if occupancy else []:
        u = np.random.default_rng([hh["seed"], int(house[i]), int(ordinal[i]), 99]).random(2)
        real = bool(history.away[i])
        if u[0] < (hh["recall"] if real else hh["phantom_away"]):
            rows.append((i, HOME, "away", 0.0, 24.0, _level(u[1], hh["certainty"]["happens" if real else "cancelled"]), True, real))
            gone[i] = True
        elif not real:
            rows.append((i, HOME, "present", np.nan, np.nan, "certain", True, True))
    for j, device in enumerate(history.devices):
        for i in np.flatnonzero(focus[device] & ~gone):
            # one generator per home, day and device: a household keeps its draws across settings
            rng = np.random.default_rng([hh["seed"], int(house[i]), int(ordinal[i]), j])
            u, z = rng.random((k + 1, 3)), rng.normal(size=k + 1)
            said = False
            for m, (start, end) in enumerate(history.runs.get((int(i), device), [])):
                if u[m, 0] >= hh["recall"]:
                    continue
                s = int(np.clip(start + int(round(float(z[m]) * hh["timing_sd_hours"])), 0, 23))
                rows.append((i, device, "use", s, min(s + end - start, 24),
                             _level(u[m, 1], hh["certainty"]["happens"]), u[m, 2] >= hh["vague"], True))
                said = True
            if said:
                continue
            if u[k, 0] < hh["phantom"]:
                s, h = int(profile.usual_start[device][i]), int(round(profile.usual_hours[device][i]))
                rows.append((i, device, "use", s, min(s + h, 24),
                             _level(u[k, 1], hh["certainty"]["cancelled"]), u[k, 2] >= hh["vague"], False))
            else:
                rows.append((i, device, "no_use", np.nan, np.nan, "certain", True, False))
    said = pd.DataFrame(rows, columns=COLUMNS).astype({"day": int, "start": float, "end": float})
    said["hours"] = (said["end"] - said["start"]).fillna(0.0)
    return said


def encode(said: pd.DataFrame, levels: dict, clarify: bool) -> pd.DataFrame:
    """The parameters on record when every statement is read as intended, without an LLM."""
    events = said[["day", "device", "action", "start", "end", "hours"]].copy()
    untimed = (said["action"] == "use") & ~(said["timed"] | clarify)  # a clarification question brings the time
    events.loc[untimed, ["start", "end"]] = np.nan
    events["probability"] = said["certainty"].map(levels).astype(float)
    return events


def say(rows: list[dict]) -> str:
    """The household's message from fixed sentences."""
    parts = []
    for r in rows:
        if r["device"] == HOME:
            parts.append(f"We {LEAD[r['certainty']]} be away all day." if r["action"] == "away" else "We are at home tomorrow.")
        elif r["action"] == "no_use":
            parts.append(f"No {name(r['device'])} tomorrow.")
        elif r["timed"]:
            parts.append(f"I {LEAD[r['certainty']]} use the {name(r['device'])} from {clock(r['start'])} to {clock(r['end'])}.")
        else:
            parts.append(f"I {LEAD[r['certainty']]} use the {name(r['device'])} at some point, for about {length(r['hours'])}.")
    return " ".join(parts)


def facts(rows: list[dict]) -> str:
    """The same content as a list of facts, for the LLM that writes the message."""
    lines = []
    for r in rows:
        if r["device"] == HOME:
            lines.append(f"- home: nobody is home all day ({r['certainty']})" if r["action"] == "away" else "- home: someone is home all day")
        elif r["action"] == "no_use":
            lines.append(f"- {name(r['device'])}: no use")
        elif r["timed"]:
            lines.append(f"- {name(r['device'])}: use from {clock(r['start'])} to {clock(r['end'])} ({r['certainty']})")
        else:
            lines.append(f"- {name(r['device'])}: use, time not decided yet, about {length(r['hours'])} ({r['certainty']})")
    return "\n".join(lines)


def times(rows: list[dict], as_facts: bool = False) -> str:
    """The times of the uses, for the answer to a clarification question."""
    if as_facts:
        return "\n".join(f"- {name(r['device'])}: from {clock(r['start'])} to {clock(r['end'])}" for r in rows)
    return " ".join(f"The {name(r['device'])} from {clock(r['start'])} to {clock(r['end'])}." for r in rows)


def _hour(h: str, m: str, half: str) -> float:
    hour = int(h) % 12 + (12 if half == "pm" else 0) if half else int(h)
    return round((hour + int(m or 0) / 60) % 24, 2)


def clock_times(text: str) -> set[float]:
    """The clock times in a message, as hours of the day."""
    t = text.lower().replace("a.m.", "am").replace("p.m.", "pm")
    t = re.sub(r"\bmidnight\b", "00:00", re.sub(r"\b(?:noon|midday)\b", "12:00", t))
    found = set()
    for a, am, b, bm, half in CLOCK_RANGE.findall(t):
        found |= {_hour(a, am, half), _hour(b, bm, half)}
    found |= {_hour(h, m, half) for h, m, half in CLOCK_HM.findall(t)}
    return found | {_hour(h, "", half) for h, half in CLOCK_H.findall(t)}


def faithful(text: str, rows: list[dict]) -> bool:
    """A message keeps the clock times of the plan and its occupancy, and adds no other time.

    It speaks of an absence only when the plan states one. A household that forgot an absence leaves it out.
    """
    expected = {round(x % 24, 2) for r in rows if r["action"] == "use" and r["timed"] for x in (r["start"], r["end"])}
    if clock_times(text) != expected:
        return False
    away = any(r["device"] == HOME and r["action"] == "away" for r in rows)
    return bool(AWAY.search(text.lower())) == away


class SimulatedUser:
    """The user of one home on one evening. It writes its messages with the LLM, or from fixed sentences."""

    def __init__(self, job: dict, llm, cfg: dict):
        self.said, self.llm, self.cfg = job["said"], llm, cfg
        hh = cfg["household"]
        self.day = f"{job['date']:%A} {job['date'].day} {job['date']:%B %Y}"
        self.style = hh["styles"][zlib.crc32(f"{job['house']} {self.day}".encode()) % len(hh["styles"])]
        self.system = PROMPT.read_text(encoding="utf-8").replace("{language}", hh["language"])
        self.revealed: set[str] = set()  # devices whose time came with a clarification
        self.fallbacks = 0                # LLM messages replaced by fixed sentences
        self.fixed: list[str] = []        # messages written from fixed sentences

    def _write(self, lead: str, plans: str, fixed: str, rows: list[dict], writer: str | None = None) -> str:
        """A message from the LLM, or the fixed sentences when the LLM changes a clock time or the occupancy."""
        settings = self.cfg["llm"]
        if (writer or settings["writer"]) == "template":
            self.fixed.append(fixed)
            return fixed
        prompt = f"{lead}\n\nPLANS for {self.day}:\n{plans}\n\nSTYLE: {self.style}\n\nYour message:"
        text = self.llm.generate(prompt, self.system, settings["household_model"]).strip()
        if settings.get("writer_check", True) and not faithful(text, rows):
            self.fallbacks += 1
            self.fixed.append(fixed)
            return fixed
        return text

    def statement(self, opening: str) -> str:
        return self._write(f"ASSISTANT: {opening}", facts(self.said), say(self.said), self.said)

    def answer(self, question: str, devices: list[str]) -> str:
        meant = [r for r in self.said if r["action"] == "use" and r["device"] in devices]
        self.revealed |= set(devices)
        if not meant:
            return "I have no time in mind yet."
        return self._write(f"ASSISTANT: {question}", times(meant, as_facts=True), times(meant), [dict(r, timed=True) for r in meant])

    def feedback(self, explanation: str, parameters: list[dict]) -> tuple[str, bool]:
        """Accept the explanation, or object and restate the whole plan."""
        if not self.misread(parameters):
            return "Yes, that is right.", True
        plan = [dict(r, timed=r["timed"] or r["device"] in self.revealed) for r in self.said]
        lead = f"ASSISTANT: {explanation}\n\nThe assistant misunderstood you. Say so and restate all your plans below."
        writer = self.cfg["llm"].get("correction_writer", "template")
        return self._write(lead, facts(plan), "That is not right. " + say(plan), plan, writer), False

    def misread(self, parameters: list[dict]) -> list[dict]:
        """The household's plans that differ from what the assistant understood."""
        tolerance, wrong = self.cfg["household"]["tolerance_hours"], []
        for device in dict.fromkeys(r["device"] for r in self.said):
            meant = [dict(r, timed=r["timed"] or device in self.revealed) for r in self.said if r["device"] == device]
            got = [p for p in parameters if p["device"] == device]
            uses = sorted((p for p in got if p["action"] == "use"), key=lambda p: 99 if p["start"] is None else p["start"])
            action = "use" if uses else got[0]["action"] if got else "missing"
            if meant[0]["action"] == "present":  # only an absence contradicts a day at home
                wrong += meant if action == "away" else []
                continue
            late = any(p["start"] is not None and r["timed"] and abs(p["start"] - r["start"]) > tolerance
                       for r, p in zip(sorted(meant, key=lambda r: r["start"]), uses))
            if meant[0]["action"] != action or (action == "use" and late):
                wrong += meant
        named = {r["device"] for r in self.said}
        for p in parameters:  # plans that the household never made
            if p["device"] not in named and p["action"] not in ("no_use", "present"):
                wrong.append({"device": p["device"], "action": "no_use", "certainty": "certain", "timed": True})
                named.add(p["device"])
        return wrong
