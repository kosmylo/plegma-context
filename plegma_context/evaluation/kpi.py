"""KPI1.1: WAPE of the baseline and of the updated forecasts at four scales, and the reduction on identical hours."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SCALES = ["home_hourly", "home_daily", "community_hourly", "community_daily"]
FORMS = ["baseline", "two_part", "on_baseline"]


def wape(y, f) -> float:
    return float(np.abs(f - y).sum() / y.sum())


def score(p: pd.DataFrame, col: str) -> dict:
    """WAPE per household (hourly and daily energy) and for all households summed (hourly and daily energy)."""
    day = p.groupby(["house", "local_date"]).agg(y=("y", "sum"), f=(col, "sum"), n=("y", "size"))
    day = day[day["n"] >= 20]
    hourly, daily = p.groupby("utc")[["y", col]].sum(), p.groupby("local_date")[["y", col]].sum()
    return {"home_hourly": wape(p["y"], p[col]), "home_daily": wape(day["y"], day["f"]),
            "community_hourly": wape(hourly["y"], hourly[col]), "community_daily": wape(daily["y"], daily[col])}


def intervals(p: pd.DataFrame, col: str, n_boot: int, seed: int = 0) -> tuple[str, str]:
    """95% intervals of the household reductions in % (hourly, daily energy), from resampling house-days."""
    errors = p.assign(a=(p["baseline"] - p["y"]).abs(), b=(p[col] - p["y"]).abs(), da=p["baseline"] - p["y"], db=p[col] - p["y"])
    days = errors.groupby(["house", "local_date"]).agg(a=("a", "sum"), b=("b", "sum"), da=("da", "sum"), db=("db", "sum"), n=("y", "size"))
    full = (days["n"] >= 20).to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(days), size=(n_boot, len(days)), dtype=np.int32)

    def band(a: np.ndarray, b: np.ndarray) -> str:
        boot = 100 * (1.0 - b[idx].sum(axis=1) / a[idx].sum(axis=1))
        return f"{np.percentile(boot, 2.5):.1f} to {np.percentile(boot, 97.5):.1f}"

    return (band(days["a"].to_numpy(), days["b"].to_numpy()),
            band(np.where(full, days["da"].abs(), 0.0), np.where(full, days["db"].abs(), 0.0)))


def across_homes(p: pd.DataFrame, col: str, n_boot: int, seed: int = 0) -> dict:
    """The reduction on the daily energy of one home, with its uncertainty across house-days and across homes.

    Days of one home are alike, so the second interval resamples whole homes. Leaving one home out at a time
    shows how much the result rests on a single home.
    """
    day = p.groupby(["house", "local_date"]).agg(y=("y", "sum"), b=("baseline", "sum"), u=(col, "sum"), n=("y", "size"))
    day = day[day["n"] >= 20]
    day["eb"], day["eu"] = (day["b"] - day["y"]).abs(), (day["u"] - day["y"]).abs()
    homes = day.groupby(level="house")[["eb", "eu"]].sum()
    rng = np.random.default_rng(seed)

    def boot(errors: pd.DataFrame) -> np.ndarray:
        idx = rng.integers(0, len(errors), size=(n_boot, len(errors)))
        return 100 * (1 - errors["eu"].to_numpy()[idx].sum(axis=1) / errors["eb"].to_numpy()[idx].sum(axis=1))

    by_day, by_home = boot(day), boot(homes)
    left = 100 * (1 - (homes["eu"].sum() - homes["eu"]) / (homes["eb"].sum() - homes["eb"]))
    return {"reduction": 100 * (1 - day["eu"].sum() / day["eb"].sum()), "days": len(day), "homes": len(homes),
            "days_interval": (np.percentile(by_day, 2.5), np.percentile(by_day, 97.5)),
            "homes_interval": (np.percentile(by_home, 2.5), np.percentile(by_home, 97.5)), "by_home": by_home,
            "lowest": (left.idxmin(), left.min()), "highest": (left.idxmax(), left.max())}


def tables(p: pd.DataFrame, columns: dict, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """WAPE per forecast, and the reduction against the baseline in %."""
    keys = sorted(columns, key=lambda key: FORMS.index(key[0]))
    result = pd.DataFrame({key: score(p, columns[key]) for key in keys}).T[SCALES]
    result.index.names = ["forecast", "context"]
    reduction = ((1 - result / result.loc[("baseline", "")]) * 100).drop(index=("baseline", ""))
    bands = [intervals(p, columns[key], n_boot) for key in reduction.index]
    reduction["home_hourly_95%"], reduction["home_daily_95%"] = [b[0] for b in bands], [b[1] for b in bands]
    return result, reduction


def report(p: pd.DataFrame, columns: dict, cfg: dict, name: str, title: str) -> None:
    result, reduction = tables(p, columns, cfg["kpi"]["n_boot"])
    runs = Path(cfg["paths"]["runs_dir"])
    pd.set_option("display.width", 200)
    days = p.groupby(["house", "local_date"]).ngroups
    print(f"\n{title}\n{len(p):,} test hours, {days:,} house-days, {p['house'].nunique()} homes.")
    print("\nWAPE")
    print(result.round(3).to_string())
    print(f"\nReduction against the baseline, in % (KPI1.1 target: {cfg['kpi']['target']:.0%})")
    print(reduction.round(1).to_string())
    result.to_csv(runs / f"{name}_wape.csv", float_format="%.4f")
    reduction.to_csv(runs / f"{name}_reduction.csv", float_format="%.2f")
    print(f"\nsaved to {runs / f'{name}_wape.csv'} and {runs / f'{name}_reduction.csv'}")
