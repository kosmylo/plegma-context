"""K2-12 Household forecasts: the baseline forecast without LLM context, and the updated forecast with it.

Both are day-ahead forecasts from the 00:00 run (T02) with the model of plegma-baseline, so they share one
history. The baseline forecast is that model on the metered load (R_uUBI_39, 40). The updated forecast
(R_uUBI_02, 07, 13, 19) has two parts: a model of the rest of the home, and a model of the devices that takes
the stated parameters as extra inputs. A stated absence moves the rest of the home to its always-on level.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from plegma_baseline import features as F
from plegma_baseline.train import run_training

from ..ker1.usage_profile import UsageProfile
from ..uc04.plegma import HOME, KEYS, History

MODEL = "lgbm_global"


def complete(events: pd.DataFrame, profile: UsageProfile) -> pd.DataFrame:
    """Fill what a statement leaves open with the usual length of a use in that home."""
    ev = events.copy()
    usual = np.ones(len(ev))
    for d in profile.history.devices:
        mine = (ev["device"] == d).to_numpy()
        usual[mine] = np.round(profile.usual_hours[d][ev["day"].to_numpy()[mine]])
    use, timed = (ev["action"] == "use").to_numpy(), ev["start"].notna().to_numpy()
    ev["end"] = np.where(use & timed & ev["end"].isna(), np.minimum(ev["start"] + usual, 24.0), ev["end"])
    ev["hours"] = np.where(use & timed, ev["end"] - ev["start"], ev["hours"])
    ev["hours"] = np.where(use & ~timed & ~(ev["hours"] > 0), usual, ev["hours"])
    return ev


def inputs(profile: UsageProfile, events: pd.DataFrame, empty: np.ndarray) -> dict[str, np.ndarray]:
    """Model inputs per hour of the load table, and a first estimate of the stated energy in kWh (`first`).

    Per device: `stated` marks days with a statement, `hours` is the expected running time within the hour,
    `day` the expected hours of use over the day, `kwh` the expected energy from the home's energy per hour of use.
    A use without a time is spread over the day with the home's usual timing. `empty` lists the days with a
    stated absence for the whole day, on which every device counts as stated.
    """
    h, ev = profile.history, complete(events, profile)
    n, row, hour = len(h.days), h.row, h.hour
    out, first = {}, np.zeros((n, 24))
    for d in h.devices:
        mine = ev[ev["device"] == d]
        use = mine[mine["action"] == "use"]
        stated, hours, loose = np.zeros(n), np.zeros((n, 24)), np.zeros(n)
        stated[mine["day"].to_numpy()] = 1.0
        stated[empty] = 1.0
        timed, untimed = use[use["start"].notna()], use[use["start"].isna()]
        for i, s, e, p in zip(timed["day"], timed["start"], timed["end"], timed["probability"]):
            span = np.arange(int(np.floor(s)), min(int(np.ceil(e)), 24))
            hours[i, span] += p * (np.minimum(span + 1, e) - np.maximum(span, s))
        hours = np.minimum(hours, 1.0)
        np.add.at(loose, untimed["day"].to_numpy(), (untimed["probability"] * untimed["hours"]).to_numpy())
        kwh = (hours + loose[:, None] * profile.share[d]) * profile.typical[d][:, None]
        first += kwh
        out[f"par_{d}_stated"] = stated[row]
        out[f"par_{d}_hours"] = hours[row, hour]
        out[f"par_{d}_day"] = (hours.sum(axis=1) + loose)[row]
        out[f"par_{d}_kwh"] = kwh[row, hour]
    out["first"] = first[row, hour]
    return out


def _fingerprint(settings: dict, *frames) -> str:
    digest = hashlib.sha256(json.dumps({k: v for k, v in settings.items() if k != "paths"}, sort_keys=True, default=str).encode())
    for frame in frames:
        if frame is not None:
            digest.update(",".join(frame.columns).encode())
            digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


class HouseholdForecasts:
    """The forecasts on the baseline's test hours. `p` holds one row per test hour, `columns` names the forecasts."""

    def __init__(self, cfg: dict, history: History, profile: UsageProfile):
        self.cfg, self.base, self.history, self.profile = cfg, cfg["baseline"], history, profile
        self.static = F.load_static()
        self.parts = Path(cfg["paths"]["work_dir"]) / "parts"
        load, known = history.load[[*KEYS, "load_kwh"]], history.known

        base = self._train("baseline", load)
        rest = self._train("rest", load.assign(load_kwh=load["load_kwh"] - known))
        p = base[[*KEYS, "local_date", "y", MODEL]].rename(columns={MODEL: "baseline"})
        p = p.merge(rest[[*KEYS, MODEL]].rename(columns={MODEL: "rest"}), on=KEYS, how="left")
        self.pos = p[KEYS].merge(load[KEYS].assign(pos=np.arange(len(load))), on=KEYS, how="left")["pos"].to_numpy(dtype=int)

        # The device series sits on top of the home's recent mean load (`level`).
        # That keeps the model's scaling steady in weeks with little use of the devices.
        level = load[KEYS].merge(self._scale(load), on=KEYS, how="left")
        self.level = level.groupby("house")["scale"].bfill().to_numpy()
        self.series = load.assign(load_kwh=np.where(load["load_kwh"].notna(), known + self.level, np.nan))
        self.scale = load[KEYS].merge(self._scale(self.series), on=KEYS, how="left")["scale"].to_numpy()

        p["known"], p["level"], p["day"] = known[self.pos], self.level[self.pos], history.row[self.pos]
        p["always_on"] = history.always_on[p["day"].to_numpy()]
        self.p = p
        p["no_plan"] = self.devices("no_plan")
        p["two_part|no_plan"] = p["rest"] + p["no_plan"]
        self.columns = {("baseline", ""): "baseline", ("two_part", "no_plan"): "two_part|no_plan"}

    def _scale(self, series: pd.DataFrame) -> pd.DataFrame:
        return F.build_frame(series, self.history.env, self.static, self.base)[0][[*KEYS, "scale"]]

    def _train(self, name: str, series: pd.DataFrame, extra: pd.DataFrame | None = None) -> pd.DataFrame:
        """Test forecasts of the baseline pipeline on one series. A run with unchanged inputs is reused."""
        run = Path(self.base["paths"]["runs_dir"]) / name
        mark = _fingerprint(self.base, series, extra, self.history.env)
        if not ((run / "predictions.parquet").exists() and (run / "inputs.sha256").exists()
                and (run / "inputs.sha256").read_text() == mark):
            folder = self.parts / name
            folder.mkdir(parents=True, exist_ok=True)
            series.to_parquet(folder / "hourly_load.parquet", index=False)
            if self.history.env is not None:
                self.history.env.to_parquet(folder / "hourly_env.parquet", index=False)
            settings = copy.deepcopy(self.base)
            settings["paths"]["processed_dir"] = str(folder)
            context = None
            if extra is not None:
                context = str(folder / "parameters.parquet")
                extra.to_parquet(context, index=False)
            print(f"training: {name} ...", flush=True)
            run = run_training(settings, name, extra_path=context)
            (run / "inputs.sha256").write_text(mark)
        return pd.read_parquet(run / "predictions.parquet")

    def devices(self, name: str, events: pd.DataFrame | None = None, empty: np.ndarray | None = None) -> np.ndarray:
        """Forecast of the devices' energy on the test hours, in kWh, with the stated parameters as inputs."""
        extra, first = None, 0.0
        if events is not None:
            given = inputs(self.profile, events, np.array([], dtype=int) if empty is None else empty)
            first = given.pop("first")[self.pos]  # used where the model has no forecast
            for d in self.history.devices:
                given[f"par_{d}_kwh"] = given[f"par_{d}_kwh"] / self.scale  # same units as the model's target
            extra = self.history.load[KEYS].assign(**given)
        forecast = self._train(f"devices_{name}", self.series, extra)[[*KEYS, MODEL]]
        forecast = self.p[KEYS].merge(forecast, on=KEYS, how="left")[MODEL].to_numpy() - self.p["level"].to_numpy()
        return np.where(np.isnan(forecast), first, np.clip(forecast, 0.0, None))

    def add(self, name: str, events: pd.DataFrame | None = None, devices: np.ndarray | None = None,
            away: np.ndarray | None = None, devices_only: bool = False) -> None:
        """Add the updated forecast for one set of parameters, in two forms.

        two_part:    rest of the home + devices
        on_baseline: baseline forecast + energy change, the devices with the parameters minus the devices without

        `events` holds the parameters of all days. `devices` and `away` give the two parts directly instead.
        """
        p, h = self.p, self.history
        if events is not None:
            home = events[(events["device"] == HOME) & (events["action"] == "away")]
            chance = np.zeros((len(h.days), 24))
            for i, s, e, prob in zip(home["day"], home["start"], home["end"], home["probability"]):
                span = np.arange(int(np.floor(s)), min(int(np.ceil(e)), 24))
                chance[i, span] = np.maximum(chance[i, span], prob)
            away = chance[p["day"].to_numpy(), h.hour[self.pos]]
            empty = home.loc[home["end"] - home["start"] >= 20, "day"].to_numpy(dtype=int)
            devices = self.devices(re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"), events[events["device"] != HOME], empty)
        # A stated absence moves the home to its always-on level, with the probability of the statement.
        gone = 0.0 if away is None else np.where(p["always_on"].notna(), away, 0.0)
        level = p["always_on"].fillna(0.0)
        p[f"two_part|{name}"] = (1 - gone) * (p["rest"] + devices) + gone * np.minimum(p["rest"], level)
        p[f"on_baseline|{name}"] = ((1 - gone) * (p["baseline"] + devices - p["no_plan"]).clip(lower=0)
                                    + gone * np.minimum(p["baseline"], level))
        self.columns[("two_part", name)] = f"two_part|{name}"
        self.columns[("on_baseline", name)] = f"on_baseline|{name}"
        if devices_only:
            p[f"two_part|{name}, devices only"] = p["rest"] + devices
            self.columns[("two_part", f"{name}, devices only")] = f"two_part|{name}, devices only"
