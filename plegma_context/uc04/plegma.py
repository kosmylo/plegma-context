"""UC-04 uUBI infrastructure and data: the historical household data (Plegma) of uUBI's digital shadow.

Reads the hourly tables prepared by plegma-baseline (dataflow F08, step 4) and groups the plugs into the
devices a household talks about. It also derives what each home did on each day: the runs of every device
and the days on which the home looks empty.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["house", "utc"]
HOME = "home"  # the household itself, for occupancy statements


@dataclass
class History:
    load: pd.DataFrame        # house, utc, load_kwh, local_date, hour. Sorted by house and time.
    env: pd.DataFrame | None  # indoor and outdoor conditions
    devices: list[str]        # devices a household talks about
    owned: set                # (house, device) pairs with a plug
    known: np.ndarray         # device part of the metered load, per hour of `load`
    days: pd.DataFrame        # house, date: one row per household and local day
    row: np.ndarray           # day row of each hour of `load`
    hour: np.ndarray          # local hour of each hour of `load`
    energy: dict              # device -> days x 24, energy per local hour
    runs: dict                # (day row, device) -> [(start, end), ...] in local hours
    rest: np.ndarray          # days x 24, load of the rest of the home
    always_on: np.ndarray     # per day: always-on level of the home in kWh per hour, from earlier nights
    away: np.ndarray          # per day: True where the home looks empty all day


def _runs(on: np.ndarray, gap: int, keep: int) -> list[tuple[int, int]]:
    """Runs within one day as (start, end) hours. Runs up to `gap` hours apart count as one."""
    idx = np.flatnonzero(on)
    if idx.size == 0:
        return []
    cut = np.flatnonzero(np.diff(idx) > gap + 1)
    runs = list(zip(np.r_[idx[0], idx[cut + 1]].tolist(), (np.r_[idx[cut], idx[-1]] + 1).tolist()))
    return sorted(sorted(runs, key=lambda r: r[0] - r[1])[:keep])  # the longest runs, in order of time


def _occupancy(house: np.ndarray, rest: np.ndarray, in_use: np.ndarray, occ: dict) -> tuple[np.ndarray, np.ndarray]:
    """Always-on level per day, and the days of absence.

    Heuristic: an empty home stays at its always-on level (fridge, standby). The level is the median night
    load of the earlier days. A day counts as absence when no device runs and the rest of the home stays
    near that level in every hour.
    """
    first, last = occ["night_hours"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # days without readings
        night, peak, mean = np.nanmean(rest[:, first:last], axis=1), np.nanmax(rest, axis=1), np.nanmean(rest, axis=1)
    always_on = pd.Series(night).groupby(house).transform(
        lambda v: v.shift(1).rolling(occ["window_days"], min_periods=7).median()).to_numpy()
    measured = (~np.isnan(rest)).sum(axis=1) >= 20
    away = (measured & ~in_use & (always_on > 0)
            & (peak <= occ["peak_ratio"] * always_on) & (mean <= occ["mean_ratio"] * always_on))
    return always_on, away & bool(occ["enabled"])


def import_history(cfg: dict) -> History:
    base, dev = cfg["baseline"], cfg["devices"]
    proc = Path(base["paths"]["processed_dir"])
    if not (proc / "hourly_load.parquet").exists():
        raise FileNotFoundError(f"No prepared data in {proc}. Run `python -m plegma_baseline prepare` first.")
    load = pd.read_parquet(proc / "hourly_load.parquet")[[*KEYS, "load_kwh"]]
    load = load.sort_values(KEYS).reset_index(drop=True)
    local = load["utc"].dt.tz_convert(base["prepare"]["timezone"]).dt.tz_localize(None)
    load["local_date"], load["hour"] = local.dt.normalize(), local.dt.hour
    env = pd.read_parquet(proc / "hourly_env.parquet") if (proc / "hourly_env.parquet").exists() else None

    plugs = pd.read_parquet(proc / "hourly_appliances.parquet")
    plugs["plug"] = plugs["appliance"].str.replace(r"_\d+$", "", regex=True)
    for house, name in dev["rest_of_home"]:
        plugs = plugs[~((plugs["house"] == house) & ((plugs["appliance"] == name) | (plugs["plug"] == name)))]
    plugs["device"] = plugs["plug"].map(dev["plugs"])
    plugs = plugs.dropna(subset=["device"])
    devices = list(dict.fromkeys(dev["plugs"].values()))
    wide = plugs.groupby([*KEYS, "device"])["kwh"].sum().unstack("device").reset_index()
    wide = load[KEYS].merge(wide, on=KEYS, how="left")  # hours with a plug offline count as no use
    kwh = {d: wide[d].fillna(0.0).to_numpy() if d in wide else np.zeros(len(load)) for d in devices}
    known = np.minimum(sum(kwh.values()), load["load_kwh"].fillna(0.0).to_numpy())
    owned = {(int(h), d) for h, d in plugs[["house", "device"]].drop_duplicates().itertuples(index=False)}

    row = load.groupby(["house", "local_date"], sort=False).ngroup().to_numpy()
    days = load[["house", "local_date"]].drop_duplicates().rename(columns={"local_date": "date"}).reset_index(drop=True)
    hour, n = load["hour"].to_numpy(), len(days)
    energy, runs = {}, {}
    for d in devices:
        energy[d] = np.zeros((n, 24))
        np.add.at(energy[d], (row, hour), kwh[d])
        on = energy[d] >= dev["on_kwh"]
        for i in np.flatnonzero(on.any(axis=1)):
            runs[(int(i), d)] = _runs(on[i], dev["merge_gap_hours"], dev["max_runs_per_day"])
    rest_load = load["load_kwh"].to_numpy() - known
    read = ~np.isnan(rest_load)
    total, count = np.zeros((n, 24)), np.zeros((n, 24))
    np.add.at(total, (row[read], hour[read]), rest_load[read])
    np.add.at(count, (row[read], hour[read]), 1.0)
    rest = np.divide(total, count, out=np.full((n, 24), np.nan), where=count > 0)
    in_use = np.any([(energy[d] >= dev["on_kwh"]).any(axis=1) for d in devices], axis=0)
    always_on, away = _occupancy(days["house"].to_numpy(), rest, in_use, cfg["occupancy"])
    return History(load, env, devices, owned, known, days, row, hour, energy, runs, rest, always_on, away)


def humidity_check(history: History, tz: str) -> pd.DataFrame | None:
    """Median daily range of indoor humidity per home, on absence days (`away`) and on the other days (`home`).

    It checks the absence rule with a signal the rule never sees: an empty home shows a smaller range.
    """
    env = history.env
    if env is None or "int_hum" not in env:
        return None
    date = env["utc"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    span = env.assign(date=date).groupby(["house", "date"])["int_hum"].agg(["max", "min"])
    span = (span["max"] - span["min"]).rename("range").reset_index()
    days = history.days.assign(away=history.away).merge(span, on=["house", "date"], how="left")
    table = days.groupby(["house", "away"])["range"].median().unstack().rename(columns={True: "away", False: "home"})
    return table.reindex(columns=["away", "home"]).round(1)
