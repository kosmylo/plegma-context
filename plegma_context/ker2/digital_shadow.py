"""K2-01 Digital shadow of uUBI: the historical household data and the records that the system writes.

UC-04 puts the Plegma history in (dataflow F08, step 4). Dataflow F01 adds one interaction record per session
(step 13) and the evaluation records with the baseline and the updated forecast (step 12). KPI1.1 is computed
from these records. UC-04 implements uUBI's digital shadow and keeps the records as files.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..uc04.plegma import History, import_history


class DigitalShadow:
    def __init__(self, cfg: dict, history: History | None = None):
        self.folder = Path(cfg["paths"]["shadow_dir"])
        self.history = history or import_history(cfg)

    def interactions_file(self, run: str) -> Path:
        return self.folder / f"interactions_{run}.jsonl"

    def interactions(self, run: str) -> list[dict]:
        """The interaction records of a run, one per household and day."""
        file = self.interactions_file(run)
        if not file.exists():
            return []
        with open(file, encoding="utf-8") as fh:
            return list({r["day"]: r for r in map(json.loads, fh)}.values())

    def open_interactions(self, run: str):
        self.folder.mkdir(parents=True, exist_ok=True)
        return open(self.interactions_file(run), "a", encoding="utf-8")

    def write_evaluation(self, run: str, records: list[dict], forecasts: pd.DataFrame) -> tuple[Path, Path]:
        """Evaluation records per household and day, and the hourly baseline and updated forecasts next to the metered load."""
        self.folder.mkdir(parents=True, exist_ok=True)
        files = self.folder / f"evaluation_{run}.jsonl", self.folder / f"forecasts_{run}.parquet"
        with open(files[0], "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        forecasts.to_parquet(files[1], index=False)
        return files
