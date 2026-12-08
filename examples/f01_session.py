"""One session of dataflow F01 from Python, with a user who sends prepared messages.

The statement becomes validated parameters, the twin's reaction and an explanation. Run it from the
repository folder once plegma-baseline has prepared the data, with the LLM settings in .env:
    python examples/f01_session.py [path/to/config.yaml]
"""
import json
import sys

import numpy as np

from plegma_context import f01
from plegma_context.config import load_config
from plegma_context.ker1 import chat_ui
from plegma_context.ker1.twin_interface import TwinInterface
from plegma_context.ker2.federation import Federation
from plegma_context.llm import Ollama


class PreparedUser:
    """Takes the user's place at the Chat UI (K1-01) with prepared messages."""

    def statement(self, opening: str) -> str:
        return "We will probably be out from 6 to 11 pm. I'll run the washing machine tomorrow, no idea when yet."

    def answer(self, question: str, devices: list[str]) -> str:
        return "At 9 in the morning, for two hours."

    def feedback(self, explanation: str, parameters: list[dict]) -> tuple[str, bool]:
        return "Yes, that is right.", True


cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
federation = Federation(cfg)      # uUBI's twin: digital shadow, usage profile and household forecasts
history = federation.history

# The last day on record of the first home with a washing machine
house = int(min(h for h, device in history.owned if device == "washing_machine"))
day = int(np.flatnonzero(history.days["house"].to_numpy() == house)[-1])
job = {"day": day, "house": house, "date": history.days["date"].iat[day],
       "devices": [d for d in history.devices if (house, d) in history.owned]}

components = f01.Components(cfg, Ollama(cfg), federation.profile, TwinInterface(federation))
record = f01.session(job, PreparedUser(), components)

chat_ui.show(record)
print("\nParameter update sent to the twin (F01 step 6)\n" + json.dumps(record["update"], indent=2))
print("\nReaction of the twin (F01 step 10)\n" + json.dumps(record["reaction"], indent=2))
