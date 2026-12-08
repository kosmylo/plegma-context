"""K1-03 Explanations: how the user's input changes the expected demand (R_uUBI_03, 08, 14, 22),
with a summary of the clarification (R_uUBI_20). The text states the twin's reaction and nothing else."""
from __future__ import annotations

from .dialogue_manager import listing


def explain(reaction: dict, clarified: list[str], withheld: int = 0) -> str:
    """Readable text of the twin's reaction: the change per plan, then the total against the routine."""
    parts = []
    for change in reaction["changes"]:
        kwh, plan = change["energy_change_kwh"], change["plan"][0].upper() + change["plan"][1:]
        against = "as in your routine" if abs(kwh) < 0.05 else f"{abs(kwh):.1f} kWh {'more' if kwh > 0 else 'less'} than your routine"
        if change.get("energy_kwh", 0) >= 0.05:
            parts.append(f"{plan} should take about {change['energy_kwh']:.1f} kWh, {against}.")
        else:
            parts.append(f"{plan} is as in your routine." if abs(kwh) < 0.05 else f"{plan} saves about {abs(kwh):.1f} kWh.")
    total = reaction["energy_change_kwh"]
    if not parts:
        text = "Tomorrow's forecast follows your routine."
    elif len(parts) == 1:
        text = parts[0]
    elif abs(total) < 0.05:
        text = " ".join(parts) + " In total, tomorrow's expected demand stays at your routine."
    else:
        side = "above" if total > 0 else "below"
        text = " ".join(parts) + f" In total, tomorrow's expected demand is {abs(total):.1f} kWh {side} your routine."
    if clarified:
        text += f" Your answer set the time of {listing(['the ' + d.replace('_', ' ') for d in clarified])}."
    if withheld:
        text += " One plan stays out until it has a time or a length." if withheld == 1 else f" {withheld} plans stay out until they have a time or a length."
    return text
