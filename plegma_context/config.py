"""Configuration: this repository's YAML file, the baseline's settings and the LLM settings in .env."""
from __future__ import annotations

from pathlib import Path

import yaml
from dotenv import load_dotenv
from plegma_baseline.config import load_config as load_baseline

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the YAML config. Relative paths resolve against the config file's folder."""
    p = Path(path).resolve() if path else (DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else Path("config.yaml").resolve())
    if not p.exists():
        raise FileNotFoundError("No config.yaml found. Run from the repository folder or pass --config.")
    with open(p, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for key, value in cfg["paths"].items():
        q = Path(value)
        cfg["paths"][key] = str(q if q.is_absolute() else (p.parent / q).resolve())
    if not Path(cfg["paths"]["baseline_config"]).exists():
        raise FileNotFoundError(f"Baseline config not found at {cfg['paths']['baseline_config']}. "
                                "Set paths.baseline_config to the config.yaml of plegma-baseline.")
    cfg["baseline"] = load_baseline(cfg["paths"]["baseline_config"])
    cfg["baseline"]["paths"]["runs_dir"] = cfg["paths"]["runs_dir"]  # every model run of this repository stays here
    load_dotenv(p.parent / ".env")
    load_dotenv()
    return cfg
