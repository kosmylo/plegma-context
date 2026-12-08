"""KPI1.1 evaluation of uUBI in a controlled environment (TRL4): the data, three gates, and single sessions of F01."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import f01
from ..ker1 import chat_ui
from ..ker1.llm_to_dt_schema import clock, from_json
from ..ker1.nl_extraction import PROMPT as EXTRACTION
from ..ker1.twin_interface import TwinInterface
from ..ker2.federation import Federation
from ..llm import Ollama
from ..uc04.plegma import HOME, humidity_check
from . import simulated_user as H
from .kpi import across_homes, report, score

IDEAL = {"recall": 1.0, "timing_sd_hours": 0.0, "phantom": 0.0, "phantom_away": 0.0,
         "certainty": {"happens": [1, 0, 0], "cancelled": [1, 0, 0]}}
SURE = {"certain": 1.0, "probable": 1.0, "uncertain": 1.0}


def data(cfg: dict) -> None:
    """What uUBI's digital shadow holds per home: days, runs of each device, days of absence and their check."""
    fed = Federation(cfg)
    h = fed.history
    known = pd.Series(h.known).groupby(h.load["house"].to_numpy()).sum()
    total = h.load.groupby("house")["load_kwh"].sum()
    humidity = humidity_check(h, cfg["baseline"]["prepare"]["timezone"])
    rows = []
    for house, days in h.days.groupby("house"):
        row = {"house": house, "days": len(days), "device_share_%": round(100 * known[house] / total[house], 1),
               "away_days": int(h.away[days.index].sum())}
        for d in h.devices:
            row[f"{d}_runs"] = sum(len(h.runs.get((int(i), d), [])) for i in days.index) if (int(house), d) in h.owned else "-"
        if humidity is not None and house in humidity.index:
            row["humidity_range_away"], row["humidity_range_home"] = humidity.loc[house, "away"], humidity.loc[house, "home"]
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nThe devices hold {h.known.sum() / h.load['load_kwh'].sum():.0%} of the energy of all homes. "
          f"{h.away.mean():.1%} of the days count as absence.")
    if humidity is not None:
        both = humidity.dropna()
        print(f"Indoor humidity, median daily range in % points: smaller on absence days in "
              f"{int((both['away'] < both['home']).sum())} of the {len(both)} homes with absence days.")


def _said(fed: Federation, cfg: dict, every_device: bool = False, **changes) -> tuple[dict, pd.DataFrame]:
    """The devices in focus per day and what the households mean to say, for the configured household or a changed one."""
    focus = fed.profile.focus(None if every_device else cfg["dialogue"]["focus_devices"])
    return focus, H.intents(fed.history, fed.profile, {**cfg["household"], **changes}, focus, cfg["occupancy"]["enabled"])


def potential(cfg: dict) -> None:
    """Gate 1: what the plans of an ideal user are worth, with the digital shadow as the plans."""
    fed = Federation(cfg)
    f, h, occupancy = fed.forecasts, fed.history, cfg["occupancy"]["enabled"]
    f.add("perfect", devices=f.p["known"].to_numpy(), away=h.away[f.p["day"].to_numpy()].astype(float) if occupancy else None)
    for name, vague in (("schedule", 0.0), ("day_plan", 1.0)):
        _, said = _said(fed, cfg, every_device=True, **IDEAL, vague=vague)
        f.add(name, H.encode(said, SURE, clarify=False), devices_only=occupancy and name == "schedule")
    share = h.known.sum() / h.load["load_kwh"].sum()
    report(f.p, f.columns, cfg, "potential", f"Gate 1, potential. The devices hold {share:.0%} of the energy, "
           f"{h.away.mean():.1%} of the days count as absence.")


def noise(cfg: dict) -> None:
    """Gate 2: the reduction as the recall and timing of the simulated users get worse. Statements are read as intended."""
    fed, grid = Federation(cfg), cfg["noise_curve"]
    for recall in grid["recall"]:
        for spread in grid["timing_sd_hours"]:
            _, said = _said(fed, cfg, recall=recall, timing_sd_hours=spread)
            fed.forecasts.add(f"recall {recall:g}, timing {spread:g} h", H.encode(said, cfg["uncertainty"], cfg["dialogue"]["clarify"]))
    report(fed.forecasts.p, fed.forecasts.columns, cfg, "noise_curve",
           "Gate 2, noise curve. Statements are read as intended, without an LLM.")


def _sessions(fed: Federation, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """The configured households' statements, and the session inputs per day row."""
    focus, said = _said(fed, cfg)
    h, by_day = fed.history, {}
    for day, rows in said.groupby("day"):
        devices = [d for d in h.devices if focus[d][day]]
        if devices:
            by_day[int(day)] = {"day": int(day), "house": int(h.days["house"].iat[day]), "date": h.days["date"].iat[day],
                                "devices": devices, "said": rows.to_dict("records")}
    return said, by_day


def _run_id(cfg: dict, llm: Ollama) -> str:
    """Records are kept per combination of household, assistant settings, prompts and models."""
    settings = {key: cfg[key] for key in ("household", "dialogue", "uncertainty", "devices", "occupancy", "usage_profile")}
    settings["llm"] = {key: cfg["llm"].get(key) for key in ("writer", "correction_writer", "writer_check", "format", "think", "seed", "repairs")}
    settings["models"] = [llm.model(cfg["llm"]["household_model"]), llm.model(cfg["llm"]["extraction_model"])]
    settings["temperature"] = llm.temperature
    settings["prompts"] = [EXTRACTION.read_text(encoding="utf-8"), H.PROMPT.read_text(encoding="utf-8")]
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]


def _agreement(records: list[dict], by_day: dict, cfg: dict, pick) -> tuple[float, np.ndarray, int, int]:
    """Share of stated plans read with the right action, start errors in hours, absences added, plans compared."""
    agree, total, gaps, added = 0, 0, [], 0
    for r in records:
        said, got = by_day[r["day"]]["said"], from_json(pick(r))
        for device in dict.fromkeys(s["device"] for s in said):
            meant = sorted((s for s in said if s["device"] == device and s["action"] == "use"), key=lambda s: s["start"])
            mine = [p for p in got if p["device"] == device]
            uses = sorted((p for p in mine if p["action"] == "use"), key=lambda p: 99 if p["start"] is None else p["start"])
            stated, read = [s["action"] for s in said if s["device"] == device][0], "use" if uses else mine[0]["action"] if mine else "missing"
            total += 1
            agree += stated == read or (stated == "present" and read == "missing")
            gaps += [abs(p["start"] - s["start"]) for s, p in zip(meant, uses)
                     if p["start"] is not None and (s["timed"] or cfg["dialogue"]["clarify"])]
        away = any(s["device"] == HOME and s["action"] == "away" for s in said)
        added += not away and any(p["device"] == HOME and p["action"] == "away" for p in got)
    return agree / max(total, 1), np.array(gaps), added, total


def quality(records: list[dict], by_day: dict, cfg: dict) -> dict:
    """How closely the parameters on record follow what the households meant to say, before and after the feedback."""
    final = lambda r: r["update"]["parameters"]  # noqa: E731
    first = lambda r: r.get("before_feedback", r["update"]["parameters"])  # noqa: E731
    agree, gaps, added, total = _agreement(records, by_day, cfg, final)
    agree_first, gaps_first, added_first, _ = _agreement(records, by_day, cfg, first)
    natural = [r for r in records if not next(m for m in r["messages"] if m["from"] == "user").get("fixed")]
    agree_natural = _agreement(natural, by_day, cfg, first)[0] if natural else None
    within = lambda g: round(float((g <= 1).mean()), 3) if g.size else None  # noqa: E731
    n = len(records)
    return {"sessions": n,
            "unreadable_statements": sum(r["failed"] for r in records),
            "clarification_questions": sum(any(m["kind"] == "clarification" for m in r["messages"]) for r in records),
            "feedback_accepted": sum(r["feedback"] == "accepted" for r in records),
            "feedback_corrected": sum(r["feedback"] == "corrected" for r in records),
            "feedback_open": sum(r["feedback"] == "open" for r in records),
            "parameters_withheld": sum(r["withheld"] for r in records),
            "absences_added": added,
            "household_fixed_messages": sum(r.get("fixed_messages", 0) for r in records),
            "statements_from_llm": len(natural),
            "stated_plans": total,
            "action_agreement": round(agree, 3),
            "start_error_hours": round(float(gaps.mean()), 2) if gaps.size else None,
            "start_within_one_hour": within(gaps),
            "before_feedback": {"action_agreement": round(agree_first, 3), "absences_added": added_first,
                                "start_within_one_hour": within(gaps_first),
                                "action_agreement_llm_statements": None if agree_natural is None else round(agree_natural, 3)}}


def replay(cfg: dict, days: int | None = None) -> None:
    """Run dataflow F01 for the test days with the simulated users, and store the interaction records."""
    fed = Federation(cfg)
    llm = Ollama(cfg)
    run, (_, by_day) = _run_id(cfg, llm), _sessions(fed, cfg)
    order = np.random.default_rng(cfg["llm"]["seed"]).permutation(np.unique(fed.forecasts.p["day"]))
    order = [int(i) for i in order if int(i) in by_day][:days]  # a fixed order: a larger sample extends a smaller one
    done = {r["day"] for r in fed.shadow.interactions(run)}
    todo = [by_day[i] for i in order if i not in done]
    c = f01.Components(cfg, llm, fed.profile, TwinInterface(fed))

    def play(job: dict) -> dict:
        user = H.SimulatedUser(job, llm, cfg)
        record = f01.session(job, user, c)
        record["fixed_messages"] = user.fallbacks  # LLM messages of the household replaced by fixed sentences
        for m in record["messages"]:
            if m["from"] == "user" and m["text"] in user.fixed:
                m["fixed"] = True
        return record

    models = " and ".join(dict.fromkeys([llm.model(cfg["llm"]["household_model"]), llm.model(cfg["llm"]["extraction_model"])]))
    print(f"{len(order):,} sessions, {len(order) - len(todo):,} of them on record. Model: {models}.", flush=True)
    pool = ThreadPoolExecutor(cfg["llm"]["workers"])
    try:  # each finished session is on record at once, so a stopped run continues where it left off
        with fed.shadow.open_interactions(run) as out:
            for n, record in enumerate(pool.map(play, todo), 1):
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                if n % 50 == 0 or n == len(todo):
                    print(f"  {n:,} of {len(todo):,} sessions", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)
    chosen = set(order)
    result = quality([r for r in fed.shadow.interactions(run) if r["day"] in chosen], by_day, cfg)
    file = fed.shadow.interactions_file(run).with_suffix(".quality.json")
    file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("\nThe parameters on record against what the households meant to say")
    for key, value in result.items():
        if isinstance(value, dict):
            print(f"  {key}")
            for sub, v in value.items():
                print(f"    {sub:<32}{v}")
        else:
            print(f"  {key:<26}{value}")
    print(f"\n{llm.requests:,} requests sent to the LLM in this run.\nrecords in {fed.shadow.interactions_file(run)}\nsummary in {file}")


def kpi(cfg: dict) -> None:
    """Gate 3: KPI1.1 with the LLM in the loop, on the sessions on record. Writes the evaluation records (step 12)."""
    fed = Federation(cfg)
    run = _run_id(cfg, Ollama(cfg))
    records = fed.shadow.interactions(run)
    if not records:
        raise SystemExit("No sessions on record for these settings. Run `python -m plegma_context replay` first.")
    f, occupancy = fed.forecasts, cfg["occupancy"]["enabled"]
    said, _ = _sessions(fed, cfg)
    direct = H.encode(said, cfg["uncertainty"], cfg["dialogue"]["clarify"])
    covered = {r["day"] for r in records}
    f.add("direct", direct)
    f.add("llm", pd.concat([direct[~direct["day"].isin(covered)], fed.parameters(records)], ignore_index=True), devices_only=occupancy)
    p = f.p[f.p["day"].isin(covered)]
    report(p, f.columns, cfg, "kpi", "Gate 3, LLM in the loop. `direct` reads the statements as intended, `llm` takes them from the sessions.")

    # Step 12: K2-04 -> K2-01, the evaluation record with the baseline and the updated forecast
    updated = f"{cfg['kpi']['updated_forecast']}|llm"
    totals = p.groupby("day").agg(baseline=("baseline", "sum"), updated=(updated, "sum"), metered=("y", "sum")).round(3)
    evaluation = [{"flow": "F01", "house": r["house"], "date": r["date"], "statement": r["update"]["statement"],
                   "parameters": r["update"]["parameters"], "reaction": r["reaction"], "feedback": r["feedback"],
                   "baseline_kwh": totals.at[r["day"], "baseline"], "updated_kwh": totals.at[r["day"], "updated"],
                   "metered_kwh": totals.at[r["day"], "metered"]} for r in records if r["day"] in totals.index]
    forecasts = p[["house", "utc", "local_date", "y", "baseline", updated]].rename(columns={"y": "metered", updated: "updated"})
    files = fed.shadow.write_evaluation(run, evaluation, forecasts)

    k, target = across_homes(p, updated, cfg["kpi"]["n_boot"]), 100 * cfg["kpi"]["target"]
    print(f"\nKPI1.1, one home and daily energy, updated forecast `{updated}`: {k['reduction']:.1f}% lower WAPE than the "
          f"baseline ({k['days']:,} house-days, {k['homes']} homes, target {target:.0f}%)")
    print(f"  95% interval, resampling homes       {k['homes_interval'][0]:.1f} to {k['homes_interval'][1]:.1f}")
    print(f"  leaving one home out                 {k['lowest'][1]:.1f} (without house {k['lowest'][0]}) "
          f"to {k['highest'][1]:.1f} (without house {k['highest'][0]})")
    print(f"  resampled sets of homes at or above the target   {np.mean(k['by_home'] >= target):.0%}")

    homes = []
    for house, hours in p.groupby("house"):
        before, after = score(hours, "baseline"), score(hours, updated)
        homes.append({"house": house, "sessions": hours["day"].nunique(),
                      "baseline_hourly": before["home_hourly"], "updated_hourly": after["home_hourly"],
                      "reduction_hourly_%": 100 * (1 - after["home_hourly"] / before["home_hourly"]),
                      "baseline_daily": before["home_daily"], "updated_daily": after["home_daily"],
                      "reduction_daily_%": 100 * (1 - after["home_daily"] / before["home_daily"])})
    homes = pd.DataFrame(homes).round(3)
    file = Path(cfg["paths"]["runs_dir"]) / "kpi_by_house.csv"
    homes.to_csv(file, index=False)
    print("\nPer home, baseline forecast against updated forecast")
    print(homes.round({"reduction_hourly_%": 1, "reduction_daily_%": 1}).to_string(index=False))
    print(f"\nsaved to {file}\nevaluation records in {files[0]}\nhourly forecasts in {files[1]}")


def _pick(fed: Federation, cfg: dict, by_day: dict, house: int | None, date: str | None) -> dict:
    """The session of a house and date. Without a date: the first test day with two devices in use."""
    h = fed.history
    fits = np.ones(len(h.days), dtype=bool) if house is None else (h.days["house"] == house).to_numpy()
    if date is None:
        busy = np.array([sum(bool(h.runs.get((i, d))) for d in h.devices) for i in range(len(h.days))])
        fits = fits & (h.days["date"] >= pd.Timestamp(cfg["baseline"]["cv"]["first_test_month"] + "-01")).to_numpy()
        fits = fits & (busy >= min(2, busy[fits].max(initial=0)))
    else:
        fits = fits & (h.days["date"] == pd.Timestamp(date)).to_numpy()
    picks = [int(i) for i in np.flatnonzero(fits) if int(i) in by_day]
    if not picks:
        raise SystemExit("No such day in the data for a home with a monitored device.")
    return by_day[picks[0]]


def _show(fed: Federation, job: dict, record: dict) -> None:
    print("\nJSON sent to the digital twin\n" + json.dumps(record["update"], indent=2))
    print("\nReaction of the twin\n" + json.dumps(record["reaction"], indent=2))
    h = fed.history
    print("\nMetered on that day")
    if h.away[job["day"]]:
        print("  the home counts as empty")
    for d in job["devices"]:
        runs = h.runs.get((job["day"], d), [])
        for start, end in runs:
            print(f"  {chat_ui.name(d):<17}{clock(start)} to {clock(end)}  {h.energy[d][job['day'], start:end].sum():.2f} kWh")
        if not runs:
            print(f"  {chat_ui.name(d):<17}no use")


def example(cfg: dict, house: int | None = None, date: str | None = None) -> None:
    """One session of F01 with a simulated user, printed."""
    fed, llm = Federation(cfg), Ollama(cfg)
    job = _pick(fed, cfg, _sessions(fed, cfg)[1], house, date)
    record = f01.session(job, H.SimulatedUser(job, llm, cfg), f01.Components(cfg, llm, fed.profile, TwinInterface(fed)))
    print(f"House {job['house']}, plans for {job['date']:%A} {job['date'].day} {job['date']:%B %Y}. "
          f"Model: {llm.model(cfg['llm']['extraction_model'])}.\n")
    chat_ui.show(record)
    _show(fed, job, record)


def chat(cfg: dict, house: int | None = None, date: str | None = None) -> None:
    """One session of F01 with a person at the keyboard."""
    fed, llm = Federation(cfg), Ollama(cfg)
    job = _pick(fed, cfg, _sessions(fed, cfg)[1], house, date)
    print(f"House {job['house']}, plans for {job['date']:%A} {job['date'].day} {job['date']:%B %Y}. "
          f"Devices: {', '.join(chat_ui.name(d) for d in job['devices'])} and the {HOME}.\n")
    record = f01.session(job, chat_ui.ConsoleUser(), f01.Components(cfg, llm, fed.profile, TwinInterface(fed)))
    _show(fed, job, record)
