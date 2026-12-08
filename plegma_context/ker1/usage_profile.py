"""K1-10 Usage profile: the structured routine of each household, as applied to the digital twin.

The routine of a day comes from the earlier days in the digital shadow: how likely each device runs, at what
time, for how long and with how much energy. A lasting statement of the user (R_uUBI_06, 12), such as
"from now on the water heater runs in the morning", updates the profile. The twin then applies it on the
following days until the history has taken up the new routine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..uc04.plegma import History

DAYS = {"every_day": range(7), "weekdays": range(5), "weekends": (5, 6)}


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)


class UsageProfile:
    def __init__(self, history: History, cfg: dict):
        self.history, self.horizon = history, cfg["usage_profile"]["horizon_days"]
        self.lasting: list[dict] = []     # lasting parameters stated by the users, with house and day of the statement
        self.typical, self.share, self.p_use = {}, {}, {}        # device -> energy per hour of use, usual timing, chance of use
        self.usual_start, self.usual_hours, self.e_use = {}, {}, {}  # device -> usual hour, usual length, energy of a day with use
        house, date = history.days["house"].to_numpy(), history.days["date"].to_numpy()
        on_kwh, enough = cfg["devices"]["on_kwh"], cfg["devices"]["min_history_hours"]

        def before(x):  # sum over the earlier days of the same home
            return pd.DataFrame(x).groupby(house).cumsum().to_numpy().reshape(x.shape) - x

        def pooled(x):  # sum over the earlier days of all homes
            s = pd.DataFrame(x).groupby(date).sum().sort_index()
            return (s.cumsum() - s).reindex(date).to_numpy().reshape(x.shape)

        for d in history.devices:
            e = history.energy[d]
            on = (e >= on_kwh).astype(float)
            count = np.array([len(history.runs.get((i, d), [])) for i in range(len(house))], dtype=float)
            starts = np.zeros_like(e)
            for (i, device), runs in history.runs.items():
                if device == d:  # a run that comes over midnight from the day before started there
                    carried = i > 0 and house[i - 1] == house[i] and e[i - 1, 23] >= on_kwh
                    starts[i, [start for start, _ in runs if start > 0 or not carried]] += 1.0
            hours, energy, used = on.sum(axis=1), (e * on).sum(axis=1), on.any(axis=1).astype(float)
            own = before(hours) >= enough  # the home's own history, or all homes until it has enough

            def habit(num, den):
                return np.where(own, _ratio(before(num), before(den)), _ratio(pooled(num), pooled(den)))

            share = np.where(own[:, None], _ratio(before(on), before(hours)[:, None]), _ratio(pooled(on), pooled(hours)[:, None]))
            recent = pd.Series(used).groupby(house).transform(lambda v: v.shift(1).rolling(28, min_periods=7).mean())
            self.typical[d] = np.nan_to_num(habit(energy, hours))
            self.share[d] = np.where(np.isfinite(share), share, 1.0 / 24.0)
            self.p_use[d] = recent.fillna(0.5).to_numpy()
            self.usual_start[d] = np.where(own[:, None], before(starts), pooled(starts)).argmax(axis=1)
            self.usual_hours[d] = np.maximum(np.nan_to_num(habit(hours, count), nan=1.0), 1.0)
            self.e_use[d] = np.nan_to_num(habit(e.sum(axis=1) * used, used))
        # occupant-driven load of the rest of the home: its usual level per hour above the always-on level
        usual = pd.DataFrame(history.rest).groupby(house).transform(lambda v: v.shift(1).rolling(28, min_periods=7).mean()).to_numpy()
        self.occupant = np.nan_to_num(np.clip(usual - history.always_on[:, None], 0.0, None))

    def focus(self, limit: int | None = None) -> dict[str, np.ndarray]:
        """Devices a session is about on each day: the `limit` devices with the most uncertainty times energy."""
        h = self.history
        has = np.array([[(int(house), d) in h.owned for d in h.devices] for house in h.days["house"]])
        if limit is None or limit >= len(h.devices):
            return {d: has[:, j] for j, d in enumerate(h.devices)}
        score = np.stack([self.p_use[d] * (1 - self.p_use[d]) * self.e_use[d] for d in h.devices], axis=1)
        rank = (-np.where(has, score, -np.inf)).argsort(axis=1, kind="stable").argsort(axis=1, kind="stable")
        return {d: has[:, j] & (rank[:, j] < limit) for j, d in enumerate(h.devices)}

    def routine(self, day: int, devices: list[str]) -> list[dict]:
        """The routine of one day, per device: chance of use, usual start, usual length and energy."""
        return [{"device": d, "chance": float(self.p_use[d][day]), "start": int(self.usual_start[d][day]),
                 "hours": float(self.usual_hours[d][day]), "energy_kwh": float(self.p_use[d][day] * self.e_use[d][day])}
                for d in devices]

    def quantify(self, day: int, parameters: list[dict]) -> list[dict]:
        """Add the energy change to each parameter (R_uUBI_27): what a use adds, what a skipped use or an absence removes."""
        for p in parameters:
            d = p["device"]
            if p["action"] == "use":
                hours = p["hours"] if p["hours"] > 0 else float(round(self.usual_hours[d][day]))
                p["energy_change_kwh"] = round(float(hours * self.typical[d][day]), 3)
            elif p["action"] == "no_use":
                p["energy_change_kwh"] = -round(float(self.p_use[d][day] * self.e_use[d][day]), 3)
            elif p["action"] == "present":  # someone at home: the routine holds
                p["energy_change_kwh"] = 0.0
            else:  # away: the occupant-driven load in the window
                start, end = int(np.floor(p["start"])), int(np.ceil(p["end"]))
                p["energy_change_kwh"] = -round(float(self.occupant[day, start:end].sum()), 3)
        return parameters

    def update(self, day: int, parameters: list[dict]) -> None:
        """Take lasting parameters into the profile (dataflow F01, step 7)."""
        house = int(self.history.days["house"].iat[day])
        self.lasting = [p for p in self.lasting if not (p["house"] == house and p["device"] in {q["device"] for q in parameters})]
        self.lasting += [{**p, "house": house, "since": day} for p in parameters]

    def standing(self) -> pd.DataFrame:
        """Lasting parameters as parameters of the following days, within the horizon (step 8)."""
        days, rows = self.history.days, []
        for p in self.lasting:
            since = days["date"].iat[p["since"]]
            hit = (days["house"] == p["house"]) & (days["date"] >= since) & (days["date"] <= since + pd.Timedelta(days=self.horizon))
            hit &= days["date"].dt.dayofweek.isin(DAYS[p["when"]])
            rows += [{"day": int(i), **{k: p[k] for k in ("device", "action", "start", "end", "hours", "probability")}}
                     for i in np.flatnonzero(hit.to_numpy())]
        return pd.DataFrame(rows, columns=["day", "device", "action", "start", "end", "hours", "probability"])

