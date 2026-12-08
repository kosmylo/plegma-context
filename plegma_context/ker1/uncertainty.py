"""K1-05 Uncertainty: the probability of a stated plan, from the linguistic uncertainty markers (R_uUBI_29).

NL extraction (K1-04) reads how sure the user sounds. This component turns that level into a probability.
The probabilities sit under `uncertainty` in config.yaml.
"""
from __future__ import annotations


def apply(parameters: list[dict], levels: dict) -> list[dict]:
    for p in parameters:
        p["probability"] = float(levels[p["certainty"]])
    return parameters
