"""Dataflow F01: user statement to updated forecast and explanation (uUBI_01 to uUBI_06).

`session` runs the steps of the process view for one household and one day, from the user's message to the
explanation, the feedback and the interaction record. The forecasts of step 9 and the evaluation record of
step 12 follow at the 00:00 run (T02) for all days at once, see `evaluation.gates.kpi`.
"""
from __future__ import annotations

from dataclasses import dataclass

from .ker1 import chat_ui, dialogue_manager, explanations, guardrails, uncertainty
from .ker1.llm_to_dt_schema import validate
from .ker1.nl_extraction import extract
from .ker1.twin_interface import TwinInterface
from .ker1.usage_profile import UsageProfile


@dataclass
class Components:
    cfg: dict
    llm: object            # the open-source LLM behind NL extraction (K1-04)
    profile: UsageProfile  # K1-10
    twin: TwinInterface    # K1-13


def session(job: dict, user, c: Components) -> dict:
    """One session. `user` gives the user's messages: a simulated user, or a person at the console."""
    d, l, devices = c.cfg["dialogue"], c.cfg["llm"], job["devices"]
    day = f"{job['date']:%A} {job['date'].day} {job['date']:%B %Y}"
    s = dialogue_manager.Session()
    record = {"flow": "F01", "day": job["day"], "house": job["house"], "date": f"{job['date']:%Y-%m-%d}", "attempts": 0}

    def understand() -> list[dict] | None:
        """Steps 3 to 5: K1-02 -> K1-04 with K1-05 -> K1-09. A reading that fails the schema is repeated."""
        problem = ""
        for _ in range(l["repairs"] + 1):
            record["attempts"] += 1
            try:
                found = validate(extract(c.llm, l["extraction_model"], devices, day, s.transcript(), problem), devices)
                return c.profile.quantify(job["day"], uncertainty.apply(found, c.cfg["uncertainty"]))
            except ValueError as err:
                problem = str(err)
        return None

    # T01: the user opens a session. K1-02 reads the twin's state through K1-13, and K1-01 shows the routine.
    s.add("assistant", "routine", chat_ui.opening(job["date"], c.twin.state(job["day"], devices)))
    # Step 1: K1-01 -> K1-02, the user's message
    s.add("user", "statement", user.statement(s.messages[-1]["text"]))
    parameters = understand()
    # Step 2: K1-02 -> K1-01, a clarification question when context is missing
    clarified = dialogue_manager.missing(parameters or []) if d["clarify"] else []
    if clarified:
        s.add("assistant", "clarification", dialogue_manager.question(clarified))
        s.add("user", "answer", user.answer(s.messages[-1]["text"], clarified))
        parameters = understand() or parameters
        clarified = [device for device in clarified if device not in dialogue_manager.missing(parameters)]
    record["feedback"] = "accepted"
    for turn in range(d["corrections"] + 1):
        # Steps 7 and 8: K1-04 -> K1-10 -> K1-09, lasting parameters update the usage profile
        lasting = [p for p in parameters or [] if p["when"] != "tomorrow"]
        if lasting:
            c.profile.update(job["day"], lasting)
        # Steps 5 and 6: K1-09 -> K1-06 -> K2-04 through K1-13, the validated JSON with the original statement
        passed, withheld = guardrails.check(parameters or [])
        update, reaction = c.twin.send(job["house"], record["date"], job["day"], s.statement(), passed)
        if turn == 0:  # what the assistant understood before the user's feedback
            record["before_feedback"] = update["parameters"]
        # Steps 10 and 11: K2-04 -> K1-03 through K1-13 -> K1-01, the twin's reaction as an explanation
        s.add("assistant", "explanation", explanations.explain(reaction, clarified, withheld))
        # Step 1 again: the user's feedback on the explanation. K1-02 follows up on an objection.
        text, accepted = user.feedback(s.messages[-1]["text"], passed)
        s.add("user", "feedback" if accepted else "correction", text)
        if accepted:
            break
        record["feedback"] = "open" if turn == d["corrections"] else "corrected"
        if turn < d["corrections"]:
            parameters = understand() or parameters
    # Step 13: K1-02 and K1-03 -> UC-04, the interaction record. It also carries the inputs of step 12.
    record.update(messages=s.messages, update=update, reaction=reaction, withheld=withheld,
                  clarified=clarified, failed=parameters is None)
    return record
