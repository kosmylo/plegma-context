"""K2-04 Federation, as uUBI implements it for its twin.

It coordinates the digital shadow (K2-01), the usage profile (K1-10) and the household forecasts (K2-12).
A parameter update (T03) changes the state of the household's twin. The federation returns the twin's
reaction: what changes in the home, with the resulting change in demand (dataflow F01, step 10).
"""
from __future__ import annotations

import pandas as pd

from ..ker1.chat_ui import length, name
from ..ker1.dialogue_manager import listing
from ..ker1.llm_to_dt_schema import clock, from_json
from ..ker1.usage_profile import DAYS, UsageProfile
from ..uc04.plegma import HOME
from .digital_shadow import DigitalShadow
from .household_forecasts import HouseholdForecasts

FIELDS = ["day", "device", "action", "start", "end", "hours", "probability"]


def _plan(p: dict) -> str:
    if p["start"] is None:
        return f"for about {length(p['hours'])}"
    return f"from {clock(p['start'])}" + (f" to {clock(p['end'])}" if p["end"] is not None else "")


class Federation:
    def __init__(self, cfg: dict, shadow: DigitalShadow | None = None):
        self.cfg = cfg
        self.shadow = shadow or DigitalShadow(cfg)
        self.history = self.shadow.history
        self.profile = UsageProfile(self.history, cfg)
        self._forecasts = None

    @property
    def forecasts(self) -> HouseholdForecasts:
        """The household forecasts (K2-12). The models are trained on first use."""
        if self._forecasts is None:
            self._forecasts = HouseholdForecasts(self.cfg, self.history, self.profile)
        return self._forecasts

    def state(self, day: int, devices: list[str]) -> list[dict]:
        """The current state of the household's twin for a day: the routine it expects."""
        return self.profile.routine(day, devices)

    def update(self, day: int, parameters: list[dict]) -> dict:
        """Take a parameter update into the twin and return the twin's reaction with the change in demand."""
        h, prof = self.history, self.profile
        house, weekday = int(h.days["house"].iat[day]), h.days["date"].iat[day].dayofweek
        live = [p for p in parameters if p["when"] == "tomorrow" or weekday in DAYS[p["when"]]]
        stated, changes = {p["device"] for p in live}, []
        for d in dict.fromkeys(p["device"] for p in live if p["device"] != HOME):
            mine = [p for p in live if p["device"] == d]
            uses = [p for p in mine if p["action"] == "use"]
            routine = float(prof.p_use[d][day] * prof.e_use[d][day])
            if uses:
                expected = sum(p["probability"] * p["energy_change_kwh"] for p in uses)
                plan = f"the {name(d)} {listing([_plan(p) for p in uses])}"
            else:
                expected, plan = (1 - mine[0]["probability"]) * routine, f"no {name(d)}"
            changes.append({"device": d, "plan": plan + self._when(mine[0]), "energy_kwh": round(expected, 3),
                            "energy_change_kwh": round(expected - routine, 3)})
        for p in (p for p in live if p["device"] == HOME and p["action"] == "away"):
            whole = p["end"] - p["start"] >= 20  # with the home empty all day, the devices stay off as well
            unused = sum(float(prof.p_use[d][day] * prof.e_use[d][day]) for d in h.devices
                         if d not in stated and (house, d) in h.owned) if whole else 0.0
            plan = "an empty home all day" if whole else f"an empty home from {clock(p['start'])} to {clock(p['end'])}"
            changes.append({"device": HOME, "plan": plan + self._when(p),
                            "energy_change_kwh": round(p["probability"] * (p["energy_change_kwh"] - unused), 3)})
        return {"changes": changes, "energy_change_kwh": round(sum(c["energy_change_kwh"] for c in changes), 3)}

    @staticmethod
    def _when(p: dict) -> str:
        return "" if p["when"] == "tomorrow" else " " + p["when"].replace("_", " ")

    def parameters(self, records: list[dict]) -> pd.DataFrame:
        """The parameters of the interaction records as one table, with the lasting ones applied to the following days."""
        rows, self.profile.lasting = [], []
        for r in sorted(records, key=lambda r: (r["house"], r["date"])):
            parameters = from_json(r["update"]["parameters"])
            rows += [{"day": r["day"], **{f: p[f] for f in FIELDS[1:]}} for p in parameters if p["when"] == "tomorrow"]
            lasting = [p for p in parameters if p["when"] != "tomorrow"]
            if lasting:
                self.profile.update(r["day"], lasting)
        table = pd.DataFrame(rows, columns=FIELDS).astype({"day": int, "start": float, "end": float, "hours": float})
        standing = self.profile.standing()
        if len(standing):  # a plan for the day wins over the standing routine of the same device
            taken = set(zip(table["day"], table["device"]))
            keep = [(day, device) not in taken for day, device in zip(standing["day"], standing["device"])]
            table = pd.concat([table, standing[keep]], ignore_index=True).astype({"day": int, "start": float, "end": float})
        return table
