# plegma-context

Day-ahead household load forecasting with context from the household, collected by an LLM energy assistant, on the [Plegma dataset](https://doi.org/10.15129/3b01a6c6-2efd-424a-b8b8-5fe7fa445ded) (13 homes in Attica, Greece).

This repository implements dataflow F01 of the FLEXI process view, "User statement to updated forecast and explanation", for use case uUBI. A user tells the energy assistant about tomorrow's plans. The assistant turns the statement into validated parameters. The household's digital twin reacts with the change in demand, and the household forecast is updated. KPI1.1 compares the updated forecast with the baseline forecast of plegma-baseline on identical hours.

## Highlights

- Dataflow F01 end to end, with one module per component of the FLEXI logical view: user interaction / human twin (KER1), federated digital twin (KER2) and uUBI infrastructure and data (UC-04).
- An open-source LLM, served by Ollama, reads the user's statements into a JSON schema with one entry for each appliance of the session and one for the home.
- Plans for air conditioners, water heaters, washing machines and dishwashers, and absences from home. Plans for tomorrow and lasting routines.
- The updated forecast adds a model of the devices, with the stated plans as inputs, to a model of the rest of the home. Both build on the plegma-baseline pipeline.
- Controlled tests at TRL4: simulated users state the real next-day plans of the Plegma homes with human errors, and three gates measure KPI1.1.
- Interaction and evaluation records in uUBI's digital shadow, as steps 12 and 13 of F01 describe.

## Results on Plegma

Test months January to September 2023: 2,727 house-days (64,020 hours) in 13 homes. Daily scores use the 2,624 house-days with at least 20 scored hours. The simulated users mention 85% of their next-day plans and give start times with a spread of about one hour. gemma3:27b writes the users' messages and gpt-oss:20b serves NL extraction.

| WAPE | One home, hourly | One home, daily energy | 13 homes summed, hourly | 13 homes summed, daily energy |
|---|---|---|---|---|
| Baseline forecast (plegma-baseline) | 0.7615 | 0.3395 | 0.3590 | 0.1663 |
| Two-part forecast without statements | 0.7856 | 0.3504 | 0.3578 | 0.1523 |
| Two-part forecast, statements read as meant | 0.6813 | 0.2664 | 0.3267 | 0.1242 |
| **Updated forecast: two-part, LLM in the loop** | **0.6850** | **0.2691** | **0.3296** | **0.1275** |
| Two-part, LLM in the loop, devices only | 0.7009 | 0.2864 | 0.3322 | 0.1268 |
| Baseline plus stated energy, LLM in the loop | 0.6798 | 0.2772 | 0.3333 | 0.1445 |
| **Reduction of the updated forecast** | **10.0%** | **20.8%** | **8.2%** | **23.3%** |

KPI1.1 is measured on the daily energy of one home. The updated forecast lowers the WAPE from 0.3395 to 0.2691, a reduction of **20.8%** against the target of 20%. Reductions come from the unrounded WAPE values.

- Resampling house-days gives a 95% interval of 18.1% to 23.2%. Resampling whole homes gives 13.4% to 28.0%, and leaving one home out gives 17.3% to 22.9%.
- Before the user's feedback, NL extraction reads the action of 99% of the stated plans right. After the feedback, 16 of the 2,727 sessions keep a difference.
- The dialogue with the LLM keeps almost all of the value of the statements: 20.8% against 21.5% for statements read as meant.
- Plans for the devices alone give 15.7%. The statements about occupancy add the rest.
- For one home, the two-part forecast without statements stays close to the baseline, so the gain there comes from the statements. Summed over the 13 homes, the two-part structure alone gives 8.4%.

The three gates show how the result builds up:

| Gate | The users state | One home, daily | One home, hourly |
|---|---|---|---|
| 1, potential | the metered energy of every device in every hour, and every absence | 50.8% | 49.3% |
| 1, potential | every run of every device with its times, and every absence | 30.6% | 28.4% |
| 1, potential | every run of every device with its length but without its times, and every absence | 28.9% | 5.3% |
| 2, noise curve | 85% of their plans, with starts spread by about one hour | 21.5% | 10.5% |
| 3, LLM in the loop | as in gate 2, in a dialogue with the assistant | 20.8% | 10.0% |

Daily energy keeps the value of every correctly stated plan, with or without its time. The hourly scale rewards exact timing.

## Installation

Python 3.10 or newer. This repository reuses the data preparation, features and model of plegma-baseline, so the two repositories sit side by side:

```bash
git clone <plegma-baseline-url> plegma-baseline
git clone <plegma-context-url> plegma-context
cd plegma-context
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ../plegma-baseline
pip install -e .
cp .env.example .env
```

The data come from plegma-baseline. Run its `download` and `prepare` steps once, as its README describes. `paths.baseline_config` in `config.yaml` points to the baseline's `config.yaml`.

## LLM settings

NL extraction and the simulated users call Ollama's native `/api/generate` endpoint without streaming. The settings live in `.env`:

| Variable | Meaning |
|---|---|
| `OLLAMA_URL` | Ollama server, or the address of an authenticating proxy. The client appends `/api/generate`. A URL that ends in `/generate` is used as it is. |
| `OLLAMA_KEY` | Bearer key, sent as `Authorization: Bearer <key>` |
| `OLLAMA_SERVER_ID` | `serverId` query parameter of the proxy. One id for all models, or pairs such as `mistral-nemo:12b=<id>,*=<id>`, where `*` stands for every other model |
| `MODEL_NAME` | Model for a role whose model is `null` in `config.yaml` |
| `ALLOWED_MODELS` | Models this project may call |
| `LLM_TEMPERATURE` | `0.0` for the KPI runs |

In `config.yaml`, `llm.extraction_model` and `llm.household_model` give each role its own model. `llm.format` sets how NL extraction asks for JSON: `schema` sends the JSON schema, `json` asks for plain JSON and `none` relies on the prompt. `llm.think` sets a thinking level per model, for example `{gpt-oss:20b: low}`. `llm.max_tokens` sets the longest answer per model. The prompts are text files in `plegma_context/ker1/prompts/` and `plegma_context/evaluation/prompts/`. Every answer is cached in `data/work/llm_cache.jsonl`, so a repeated run sends new requests only.

## Quick start

```bash
python -m plegma_context data      # what uUBI's digital shadow holds per home
python -m plegma_context example   # one F01 session with a simulated user
python -m plegma_context chat      # one F01 session with you as the user
python examples/f01_session.py     # one F01 session from Python
```

`example` and `chat` take `--house` and `--date`. `--config <file>` before the command selects another config file.

## Dataflow F01

F01 turns a user statement into an explanation of how the user's input changes the household's expected demand (scenarios uUBI_01 to uUBI_06). From one statement, NL extraction derives a parameter update for a time-bounded change, such as an absence, an update of the usage profile for a lasting change, such as a new routine, or both. `f01.py` runs the steps of the process view in order, and the comments in the code carry the step numbers.

| Step | From, to | In the code |
|---|---|---|
| T01 | The user opens a session | `chat_ui.opening` shows the routine that the twin expects, read through K1-13 |
| 1 | K1-01 Chat UI to K1-02 Dialogue manager | The user's message, and later the feedback on the explanation |
| 2 | K1-02 to K1-01 | `dialogue_manager.question` when a planned use has no time |
| 3, 4 | K1-02 to K1-04 NL extraction with K1-05 Uncertainty, then K1-09 | `nl_extraction.extract`, `uncertainty.apply` |
| 5 | K1-09 LLM-to-DT schema to K1-06 Guardrails | `llm_to_dt_schema.validate`, then `guardrails.check`. A reading that fails the schema is repeated. |
| 6 | K1-06 to K2-04 Federation, through K1-13 Twin interface | `TwinInterface.send`: the validated JSON with the original statement |
| 7, 8 | K1-04 to K1-10 Usage profile to K1-09 | `UsageProfile.update` for lasting changes such as "every day" |
| 9 | K2-04 to K2-09 Predictive models (K2-12 Household forecasts) | `HouseholdForecasts`: the baseline forecast (T02) and the updated forecast on new user parameters (T03) |
| 10 | K2-04 to K1-03 Explanations, through K1-13 | `Federation.update` returns the reaction of the twin with the change in demand |
| 11 | K1-03 to K1-01 | `explanations.explain` |
| 12 | K2-04 to K2-01 Digital shadow | `DigitalShadow.write_evaluation`: statement, JSON, reaction, baseline and updated forecast |
| 13 | K1-02, K1-03 to UC-04 | The interaction record: clarification dialogue, explanation and feedback |

Triggers: a user message starts a session (T01). New parameters change the state of uUBI's twin at once (T03). The household forecasts of a day come from its run at 00:00 Athens time (T02) and take the parameters stated before that day, so the baseline and the updated forecast share one history. Here they run as one job over the test period.

## Components

Each component of the logical view that F01 uses has one module. IDs, names and owners follow the logical view.

| ID | Component | Owner | Module | In this repository |
|---|---|---|---|---|
| K1-01 | Chat UI | UBI | `ker1/chat_ui.py` | Sessions as text. `chat` puts a person in the user's place. |
| K1-02 | Dialogue manager | UBI | `ker1/dialogue_manager.py` | Session context over several turns, clarification question, follow-up on the user's feedback |
| K1-03 | Explanations | UBI | `ker1/explanations.py` | The twin's reaction in words: the change per plan and in total, and a summary of the clarification |
| K1-04 | NL extraction | UIBK | `ker1/nl_extraction.py` | An open-source LLM reads the session into one entry per appliance and one for the home |
| K1-05 | Uncertainty | UBI | `ker1/uncertainty.py` | Certainty in the wording to probability |
| K1-06 | Guardrails | UIBK | `ker1/guardrails.py` | Parameters leave with sufficient context and with the fields of the schema only |
| K1-09 | LLM-to-DT schema | UIBK | `ker1/llm_to_dt_schema.py` | JSON schema of NL extraction, and its validation into parameters |
| K1-10 | Usage profile | UBI | `ker1/usage_profile.py` | Routine of each home from the digital shadow, updated by lasting changes |
| K1-13 | Twin interface | UIBK | `ker1/twin_interface.py` | Reads the twin's state, sends the parameter update, brings back the reaction |
| K2-01 | Digital shadow | UIBK | `ker2/digital_shadow.py` | uUBI's digital shadow, implemented by UC-04: history, interaction and evaluation records |
| K2-04 | Federation | UIBK | `ker2/federation.py` | uUBI's twin in the federation: parameter updates in, reaction with the change in demand out |
| K2-12 | Household forecasts | UBI | `ker2/household_forecasts.py` | Baseline and updated forecast, within the predictive models (K2-09) |
| UC-04 | uUBI infrastructure and data | UBI | `uc04/plegma.py` | Historical household data (Plegma), runs of the devices, days of absence and their check |

The KER1 components of UIBK run here in reference implementations behind the interfaces of the logical view, so that F01 runs end to end. Each one can be exchanged for its owner's implementation. The logical view lets each use case implement the federation for its twin, and UC-04 implements uUBI's digital shadow. `ker2/federation.py` and `ker2/digital_shadow.py` are these implementations for uUBI.

## The JSON between the assistant and the twin

A user writes: "AC from 1 to 5 pm probably. From now on I heat water every day at 7 for an hour. No laundry tomorrow. We are probably out from 6 to 11 pm."

NL extraction fills one entry for each appliance of the session (`use`, `no_use` or `not_mentioned`) and one for the home (`away`, `present` or `not_mentioned`). Every appliance thus gets an explicit decision:

```json
{
  "air_conditioner": {"plan": "use", "uses": [{"start": "13:00", "end": "17:00", "hours": 4}], "certainty": "probable", "when": "tomorrow"},
  "water_heater": {"plan": "use", "uses": [{"start": "07:00", "end": "08:00", "hours": 1}], "certainty": "certain", "when": "every_day"},
  "washing_machine": {"plan": "no_use", "uses": [], "certainty": "certain", "when": "tomorrow"},
  "home": {"plan": "away", "start": "18:00", "end": "23:00", "certainty": "probable"}
}
```

The LLM-to-DT schema (K1-09) validates the entries and turns them into parameters. Uncertainty (K1-05) adds the probability and the usage profile (K1-10) the energy of each plan. The twin interface (K1-13) sends the parameter update with the original statement:

```json
{
  "house": 3,
  "date": "2023-07-05",
  "statement": "AC from 1 to 5 pm probably. From now on I heat water every day at 7 for an hour. No laundry tomorrow. We are probably out from 6 to 11 pm.",
  "parameters": [
    {"device": "air_conditioner", "action": "use", "start": "13:00", "end": "17:00", "hours": 4.0,
     "certainty": "probable", "probability": 0.75, "when": "tomorrow", "energy_change_kwh": 3.12},
    {"device": "water_heater", "action": "use", "start": "07:00", "end": "08:00", "hours": 1.0,
     "certainty": "certain", "probability": 0.95, "when": "every_day", "energy_change_kwh": 1.5},
    {"device": "washing_machine", "action": "no_use", "start": null, "end": null, "hours": 0.0,
     "certainty": "certain", "probability": 0.95, "when": "tomorrow", "energy_change_kwh": -0.4},
    {"device": "home", "action": "away", "start": "18:00", "end": "23:00", "hours": 5.0,
     "certainty": "probable", "probability": 0.75, "when": "tomorrow", "energy_change_kwh": -2.36}
  ]
}
```

- `device` is an air conditioner, water heater, washing machine or dishwasher, or `home` for occupancy.
- `action` is `use`, `no_use`, `away` or `present`. A stated presence at home keeps the routine.
- `start`, `end` and `hours` give the time window.
- `certainty` comes from the wording and `probability` from Uncertainty (K1-05).
- `when` is `tomorrow` for a time-bounded change. `every_day`, `weekdays` and `weekends` mark a lasting change, which updates the usage profile.
- `energy_change_kwh` is the energy that the plan adds or removes, from the home's usage profile.

The reaction of the twin weighs each plan by its probability and compares it with the routine:

```json
{
  "changes": [
    {"device": "air_conditioner", "plan": "the air conditioner from 13:00 to 17:00", "energy_kwh": 2.34, "energy_change_kwh": 1.14},
    {"device": "water_heater", "plan": "the water heater from 07:00 to 08:00 every day", "energy_kwh": 1.425, "energy_change_kwh": 0.125},
    {"device": "washing_machine", "plan": "no washing machine", "energy_kwh": 0.02, "energy_change_kwh": -0.38},
    {"device": "home", "plan": "an empty home from 18:00 to 23:00", "energy_change_kwh": -1.77}
  ],
  "energy_change_kwh": -0.885
}
```

Explanations (K1-03) give the user: "The air conditioner from 13:00 to 17:00 should take about 2.3 kWh, 1.1 kWh more than your routine. The water heater from 07:00 to 08:00 every day should take about 1.4 kWh, 0.1 kWh more than your routine. No washing machine saves about 0.4 kWh. An empty home from 18:00 to 23:00 saves about 1.8 kWh. In total, tomorrow's expected demand is 0.9 kWh below your routine."

## uUBI's twin

Plegma is the data of uUBI, and the twin's rules rest on it:

- **Usage profile.** It learns from the earlier days of each home: the chance that a device runs, its usual start and length, and its energy per hour of use.
- **Absence.** An empty home stays at its always-on level, the median night load of its earlier nights. A day counts as absence in the history when no device runs and the load stays near that level in every hour. Indoor humidity, which the rule never reads, supports it: in most homes its daily range is smaller on absence days. A stated absence moves the forecast to the always-on level, with the probability of the statement.
- **Lasting changes.** A usage profile update applies on the following days for `usage_profile.horizon_days`. By then the history holds the new routine.
- **Updated forecast.** `two_part` adds a model of the devices, with the parameters as inputs, to a model of the rest of the home. `on_baseline` adds the energy change of the parameters to the baseline forecast. Both use the model of plegma-baseline, and `two_part` is the updated forecast of the evaluation record.

## Controlled tests (TRL4)

KPI1.1 foresees preferences that are collected and tested in controlled environments (TRL4), simulating realistic user-device interactions. The simulated user (`evaluation/simulated_user.py`) takes the user's place at the Chat UI:

- **Plans.** Its plans are what the home did on the next day: the runs of its devices from the plugs, and its days of absence. On a day at home it says so.
- **Human errors.** It mentions a share of its plans (`household.recall`), shifts start times (`timing_sd_hours`), leaves some times open (`vague`) and now and then announces a plan that stays undone (`phantom`). Its wording shows how sure it is.
- **Messages.** An LLM writes its messages in plain language. A message that changes a clock time or the occupancy of the plan gives way to fixed sentences. An objection to a wrong explanation restates the whole plan.

Three gates measure KPI1.1:

- **Gate 1, potential** (`potential`): ideal users state their plans exactly. The rows show what the plans are worth before any LLM takes part.
- **Gate 2, noise curve** (`noise`): the simulated users state their plans with the recall and timing of `noise_curve`, read as meant. The grid shows the statement quality that the assistant needs.
- **Gate 3, LLM in the loop** (`replay`, `kpi`): F01 runs for the test days with the simulated users and the LLM. `kpi` prints KPI1.1 and writes the evaluation records. `review` sorts the remaining differences between the parameters and the meant plans by kind.

Each gate prints the WAPE and the reduction against the baseline at four scales: one home hourly, one home daily energy, all homes summed hourly and all homes summed daily energy. `no_plan` is the two-part forecast without any statement, `direct` reads the statements as meant and `llm` takes them from the sessions. Rows marked `devices only` leave the occupancy statements out. The settings of the simulated user describe the household side of the test. Logged plans of real users can calibrate them.

## Commands

| Command | Purpose |
|---|---|
| `data` | What uUBI's digital shadow holds per home: days, runs of each device, days of absence and their humidity check |
| `potential` | Gate 1 |
| `noise` | Gate 2 |
| `example` | One F01 session with a simulated user, with the JSON, the reaction and the metered day |
| `chat` | One F01 session with you as the user |
| `replay` | F01 for the test days with the simulated users, with the interaction records. `--days N` limits the number of sessions. |
| `kpi` | Gate 3: KPI1.1 with its intervals, the results per home and the evaluation records |
| `review` | The differences between the parameters on record and the meant plans, before and after the feedback |

Run them as `python -m plegma_context <command>`. Model runs are stored in `runs/` and reused while their inputs stay the same. `replay` records each session as soon as it ends, so a stopped run continues where it left off. `--days N` takes the first N days of a fixed order, so a larger sample extends a smaller one. The full test period takes about 2,700 sessions and 6,500 LLM requests.

## Records in uUBI's digital shadow

| File in `data/shadow/` | Content | Requirements |
|---|---|---|
| `interactions_<id>.jsonl` | One record per session: messages, clarification dialogue, the parameters before and after the feedback, the JSON as sent, reaction, explanation, feedback | R_uUBI_21, 24, 33 |
| `evaluation_<id>.jsonl` | One record per household and day: statement, JSON, reaction, and the daily baseline, updated and metered energy | R_uUBI_04, 09, 15, 26, 33 |
| `forecasts_<id>.parquet` | Hourly baseline forecast, updated forecast and metered load | R_uUBI_04, 09, 15, 26 |
| `interactions_<id>.quality.json` | The parameters on record against the meant plans, before and after the feedback | |

`<id>` names one combination of user settings, assistant settings, prompts and models. The KPI tables go to `runs/`.

## Configuration

`config.yaml` holds every setting, grouped by component:

| Section | Component | Main settings |
|---|---|---|
| `devices` | UC-04 | Plugs that form each device, plugs that stay in the rest of the home |
| `occupancy` | UC-04 | Rule for the days of absence and the always-on level |
| `usage_profile` | K1-10 | Days on which a lasting change applies |
| `dialogue` | K1-02 | Devices per session, clarification, readings after the user objects |
| `uncertainty` | K1-05 | Probability of `certain`, `probable` and `uncertain` |
| `household` | Simulated user | Recall, timing spread, plans without a time, plans that stay undone, wording |
| `llm` | K1-04, simulated user | Models, JSON mode, thinking level, answer length, writer of the messages, parallel requests, retries |
| `noise_curve` | Gate 2 | Grid of recall and timing spread |
| `kpi` | KPI1.1 | Target, resamples for the intervals, form of the updated forecast |

## Plegma data notes

- **Devices.** House 8's `ac_1` column repeats its dishwasher series, and the water heaters of Houses 5 and 13 stay on and follow their thermostats. These three plugs stay in the rest of the home. The devices hold 36% of the energy of all homes.
- **Absences.** 14.4% of the days count as absence. They cluster in August and in April 2023, and the longest spells last about six weeks.

## Repository layout

```
plegma-context/
  config.yaml
  pyproject.toml
  .env.example
  plegma_context/
    __main__.py              command line
    config.py                settings from config.yaml and .env
    llm.py                   Ollama client with answer cache
    f01.py                   dataflow F01, steps 1 to 13
    ker1/                    user interaction / human twin (KER1)
      chat_ui.py             K1-01 Chat UI
      dialogue_manager.py    K1-02 Dialogue manager
      explanations.py        K1-03 Explanations
      nl_extraction.py       K1-04 NL extraction
      uncertainty.py         K1-05 Uncertainty
      guardrails.py          K1-06 Guardrails
      llm_to_dt_schema.py    K1-09 LLM-to-DT schema
      usage_profile.py       K1-10 Usage profile
      twin_interface.py      K1-13 Twin interface
      prompts/               prompt of NL extraction
    ker2/                    federated digital twin (KER2), uUBI's part
      digital_shadow.py      K2-01 Digital shadow of uUBI
      federation.py          K2-04 Federation, uUBI's twin
      household_forecasts.py K2-12 Household forecasts
    uc04/
      plegma.py              UC-04 uUBI infrastructure and data
    evaluation/              KPI1.1 evaluation in a controlled environment (TRL4)
      simulated_user.py      the simulated user
      gates.py               data summary, gates 1 to 3, single sessions
      kpi.py                 WAPE, reductions and intervals
      review.py              differences by kind
      prompts/               prompt of the simulated user
  examples/                  F01 session from Python
```

## Citation

Please cite this repository (see `CITATION.cff`) together with plegma-baseline and the dataset:

Athanasoulias, S. et al. The Plegma dataset: Domestic appliance-level and aggregate electricity demand with metadata from Greece. *Scientific Data* 11, 376 (2024). https://doi.org/10.1038/s41597-024-03208-0

## License

The code is released under the Apache License 2.0 (see `LICENSE`). The Plegma data are released under CC BY 4.0. The records in `data/` and the models in `runs/` derive from Plegma, so please credit the data descriptor when you share them.

## Acknowledgement

Developed in FLEXI, "Human-centered AI and Digital Twin powered energy system integration for flexibility markets". FLEXI is funded by CETPartnership, the Clean Energy Transition Partnership, under the 2024 joint call for research proposals, co-funded by the European Commission (GA N°101069750) and with the funding organisations FFG Austrian Research Promotion Agency (Austria), NWO Dutch Research Council (the Netherlands), Swedish Energy Agency (Sweden) and GSRI (Greece).

Co-funded by the European Union. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union. Neither the European Union nor the granting authority can be held responsible for them.
