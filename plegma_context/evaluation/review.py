"""How the parameters on record differ from what the simulated users meant to say, by kind of difference.

It reads the interaction records of the configured run and sends no request to the LLM.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ..ker1.llm_to_dt_schema import clock, from_json, hour_of
from ..ker1.nl_extraction import parse
from ..ker2.federation import Federation
from ..llm import Ollama
from . import gates

KINDS = ["present read as away", "away added", "away read as missing", "no_use read as missing", "no_use read as use",
         "use read as missing", "use read as no_use", "use added", "start off by 12 h", "start off by 2 to 11 h"]


def _clock(x) -> str | None:
    return None if x is None or x != x else clock(x)


def differences(record: dict, said: list[dict], key: str = "update") -> Counter:
    """The kinds of difference between the meant plans and the parameters of one session."""
    got = from_json(record[key]["parameters"] if key == "update" else record.get(key, record["update"]["parameters"]))
    found, named = Counter(), {s["device"] for s in said}
    for device in dict.fromkeys(s["device"] for s in said):
        rows = [s for s in said if s["device"] == device]
        mine = [p for p in got if p["device"] == device]
        read = "use" if any(p["action"] == "use" for p in mine) else mine[0]["action"] if mine else "missing"
        if rows[0]["action"] == "present" and read != "away":
            continue  # a day at home is read right unless the assistant records an absence
        if rows[0]["action"] != read:
            found[f"{rows[0]['action']} read as {read}"] += 1
        meant = sorted((s for s in rows if s["action"] == "use"), key=lambda s: s["start"])
        uses = sorted((p for p in mine if p["action"] == "use" and p["start"] is not None), key=lambda p: p["start"])
        for s, p in zip(meant, uses):
            gap = abs(p["start"] - s["start"])
            if abs(gap - 12) <= 1:
                found["start off by 12 h"] += 1
            elif gap > 1:
                found["start off by 2 to 11 h"] += 1
    for p in got:
        if p["device"] not in named and p["action"] not in ("no_use", "present"):
            found["away added" if p["action"] == "away" else "use added"] += 1
    return found


def unreadable_times(cfg: dict, model: str) -> Counter:
    """Clock times in the model's raw answers that the LLM-to-DT schema could not read."""
    bad, cache = Counter(), Path(cfg["paths"]["work_dir"]) / "llm_cache.jsonl"
    if not cache.exists():
        return bad
    with open(cache, encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            if item["model"] != model:
                continue
            try:
                stack = [parse(item["response"])]
            except ValueError:
                continue
            while stack:  # every "start" and "end" anywhere in the answer
                value = stack.pop()
                if isinstance(value, dict):
                    for key, inner in value.items():
                        if key in ("start", "end") and inner not in ("", None) and hour_of(inner) is None:
                            bad[str(inner)] += 1
                        stack.append(inner)
                elif isinstance(value, list):
                    stack.extend(value)
    return bad


def review(cfg: dict, examples: int = 3) -> None:
    fed, llm = Federation(cfg), Ollama(cfg)
    model = llm.model(cfg["llm"]["extraction_model"])
    records = fed.shadow.interactions(gates._run_id(cfg, llm))
    if not records:
        raise SystemExit("No sessions on record for these settings. Run `python -m plegma_context replay` first.")
    _, by_day = gates._sessions(fed, cfg)
    before, after, still = Counter(), Counter(), []
    for r in records:
        said = by_day[r["day"]]["said"]
        before.update({k: 1 for k in differences(r, said, "before_feedback")})
        found = differences(r, said)
        after.update({k: 1 for k in found})
        if found and len(still) < examples:
            still.append((r, found))
    fixed = sum(r.get("fixed_messages", 0) for r in records)
    print(f"NL extraction with {model}: {len(records):,} sessions, {fixed:,} messages of the simulated users "
          f"from fixed sentences.\n\n{'sessions with the difference':<30}{'before feedback':>16}{'after feedback':>16}")
    for k in KINDS:
        print(f"  {k:<28}{before[k]:>16,}{after[k]:>16,}")
    bad = unreadable_times(cfg, model)
    print("\nclock times the schema could not read:", dict(bad.most_common(8)) or "none")
    for r, found in still:
        print(f"\n-- house {r['house']}, {r['date']}: {', '.join(found)}")
        print("   meant:", [(s["device"], s["action"], _clock(s["start"]), _clock(s["end"])) for s in by_day[r["day"]]["said"]])
        for m in r["messages"]:
            if m["from"] == "user":
                print(f"   USER ({m['kind']}{', fixed sentences' if m.get('fixed') else ''}): {m['text']}")
        print("   read:", [(p["device"], p["action"], p["start"], p["end"]) for p in r["update"]["parameters"]])
