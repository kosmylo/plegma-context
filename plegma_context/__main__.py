"""Command line: python -m plegma_context <command>."""
from __future__ import annotations

import argparse
import logging

from .config import load_config
from .evaluation import gates, review
from .llm import LLMError


def main() -> None:
    ap = argparse.ArgumentParser(prog="plegma_context",
                                 description="FLEXI use case uUBI on Plegma: dataflow F01, user statement to updated forecast "
                                             "and explanation, and its KPI1.1 evaluation.")
    ap.add_argument("--config", help="YAML config (default: config.yaml in the repository folder)")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("data", help="what uUBI's digital shadow holds per home, with the check of the absence rule")
    sub.add_parser("potential", help="gate 1: what the plans of an ideal user are worth")
    sub.add_parser("noise", help="gate 2: the reduction as the user's recall and timing get worse")
    for name, text in (("example", "one session of F01 with the simulated user"),
                       ("chat", "one session of F01 with you as the user")):
        one = sub.add_parser(name, help=text)
        one.add_argument("--house", type=int)
        one.add_argument("--date", help="day of the plans, YYYY-MM-DD")
    run = sub.add_parser("replay", help="F01 for the test days with the simulated users")
    run.add_argument("--days", type=int, help="number of sessions (default: all test days)")
    sub.add_parser("kpi", help="gate 3: KPI1.1 with the LLM in the loop, and the evaluation records")
    sub.add_parser("review", help="the differences between the parameters on record and the meant plans, by kind")
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    try:
        cfg = load_config(args.config)
        if args.command in ("example", "chat"):
            getattr(gates, args.command)(cfg, args.house, args.date)
        elif args.command == "replay":
            gates.replay(cfg, args.days)
        elif args.command == "review":
            review.review(cfg)
        else:
            getattr(gates, args.command)(cfg)
    except (LLMError, FileNotFoundError) as err:
        raise SystemExit(str(err)) from None


if __name__ == "__main__":
    main()
