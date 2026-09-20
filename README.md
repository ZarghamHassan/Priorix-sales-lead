# AI Sales-Lead Prioritization and Action Recommender

MBA group-project prototype. A sales team should spend time on the leads most likely to convert, with a clear next action and a draft message — not a spreadsheet of hunches.

This repository is **architecture first**. The folders, shared data contracts, and tool names are in place so each later module can plug into an agent without rewriting the rest of the system. The CRM, predictive model, scoring engine, LLM, LangGraph agent, and Streamlit dashboard are **not built yet**.

## Objective

Help a sales organization:

1. See which open leads deserve attention now
2. Understand *why* a lead is ranked high or low
3. Get a recommended next action (call, email, demo, nurture, …)
4. Start from a personalized outreach draft
5. Write the outcome back into the CRM

The live demo will use synthetic leads so we do not depend on a confidential customer database.

## Why we are building this incrementally

A full agent that predicts, explains, and writes to a CRM in one jump is hard to debug in a graded demo. Each module is a checkpoint:

| Phase | What must work before we continue |
| --- | --- |
| 0 — this repo | Layout, contracts, tool names |
| Module 1 | Repeatable fake CRM we can query and update |
| Module 2 | A conversion probability we can inspect |
| Module 3 | A transparent priority score on top of that probability |
| Module 4 | Human-readable explanation, action, and outreach text |
| Module 5 | An agent that *calls* those capabilities instead of hiding logic inside one prompt |
| Module 6 | A dashboard a non-technical audience can click through |

If Module 4’s LLM is unavailable on demo day, Modules 1–3 still show ranking. If the agent mis-routes, the underlying functions still run from the dashboard. Incremental delivery is a risk control, not just a project-management preference.

## The six modules

### Module 1 — CRM + synthetic lead database

- Generate realistic demo leads (`src/data_generator.py`)
- Clean and validate them (`src/data_cleaning.py`)
- Store them in local SQLite (`database/database.py`) with room for activities, cached scores, and outreach logs

**Agent tools this module will own:** `get_lead()`, `search_leads()`, `get_customer_history()`, `update_lead()`.

### Module 2 — Predictive conversion model

- Train a simple conversion classifier/regressor on processed leads
- Persist the artifact under `models/`
- Expose a single probability per lead (plus model version)

**Agent tool:** `predict_conversion()`.

Keep the model small and explainable (for example logistic regression or a shallow tree). The MBA story is “probability in, decision support out,” not a Kaggle leaderboard.

### Module 3 — AI priority scoring engine

- Combine conversion probability with business context: deal value, recency, engagement, strategic industry, etc.
- Return a rankable `priority_score` and the keys that drove it

**Agent tool:** `calculate_priority()`.

Scoring stays deterministic code. The LLM must not invent the rank.

### Module 4 — LLM explanation + recommendation

- Turn structured score inputs into a short explanation a salesperson can trust
- Choose a next action from a fixed set (call, email, schedule demo, …)
- Draft personalized outreach

**Agent tools:** `explain_lead()`, `recommend_action()`, `generate_outreach()`.

The LLM consumes Module 2–3 outputs; it does not replace them.

### Module 5 — Agentic AI sales agent (LangGraph)

- A graph, not a single prompt: look up lead → predict → score → explain → recommend → draft → (optionally) update CRM
- Each graph node calls a function in `tools/`
- Guardrails: no CRM write without an explicit update step; no score from the LLM

Code will live in `agent/` once this module starts.

### Module 6 — Streamlit dashboard and integration

- Queue of prioritized leads
- Detail pane: probability, priority, explanation, recommended action, outreach draft
- Buttons that invoke the same tools the agent uses (so UI and agent cannot drift)

Code will live in `dashboard/`.

## Intended agentic architecture

```
                    ┌──────────────────────────┐
                    │  Streamlit dashboard     │
                    │  (Module 6)              │
                    └────────────┬─────────────┘
                                 │ same tools
                                 ▼
                    ┌──────────────────────────┐
                    │  LangGraph sales agent   │
                    │  (Module 5)              │
                    └────────────┬─────────────┘
                                 │
          ┌──────────────────────┼──────────────────────┐
          ▼                      ▼                      ▼
   tools/get_lead          tools/predict          tools/calculate
   search / history        _conversion            _priority
   update_lead             (Module 2)             (Module 3)
          │                                             │
          ▼                                             ▼
   SQLite CRM                                   tools/explain_lead
   (Module 1)                                   recommend_action
                                                generate_outreach
                                                (Module 4 / LLM)
```

**Rule:** every major capability is a plain Python function first, then wrapped as a LangGraph tool. The agent orchestrates; it does not embed CRM SQL, sklearn calls, or scoring weights inside the prompt.

Planned tool names (frozen now, implemented later):

```
get_lead()
search_leads()
get_customer_history()
predict_conversion()
calculate_priority()
explain_lead()
recommend_action()
generate_outreach()
update_lead()
```

Shared record shapes live in `src/config.py` (`Lead`, `ConversionPrediction`, `PriorityResult`, `Recommendation`) so modules do not invent competing schemas.

## How the modules connect

1. **Data in:** generator → cleaner → SQLite (`data/raw` → `data/processed` → `database/leads.db`).
2. **Score:** `predict_conversion` reads a lead; `calculate_priority` reads the lead plus that probability.
3. **Advise:** LLM tools read lead + prediction + priority; they return text and a constrained action label.
4. **Act:** `generate_outreach` uses the action; `update_lead` writes status, notes, or last-touch back to SQLite.
5. **Show:** dashboard and agent are two clients of `tools/`. Neither talks to sklearn or SQLite except through those functions.

`app.py` is the future CLI/orchestrator. Today it only prints the project phase and the planned tool list.

## Repository layout

```
app.py                 # phase-0 entry point; later orchestration
requirements.txt       # no third-party packages required yet
README.md
data/raw/              # synthetic or exported CRM files
data/processed/        # cleaned tables ready to load
database/database.py   # CRM interface (SQLite planned)
src/config.py          # paths, dataclasses, tool name list
src/data_generator.py  # synthetic leads (stub)
src/data_cleaning.py   # cleaning pipeline (stub)
models/                # fitted conversion model (later)
agent/                 # LangGraph graph (later)
tools/                 # agent-callable wrappers (later)
dashboard/             # Streamlit UI (later)
tests/                 # module tests as each piece lands
```

## Run (phase 0)

Python 3.10 or newer. No `pip install` step yet.

```bash
python app.py
```

You should see the project name, phase `0-architecture`, and the nine planned tool names.

## What we are not doing in this phase

- No trained model, no LLM calls, no LangGraph graph, no Streamlit app
- No implementation of the nine tools (names and return types only)
- No extra frameworks — SQLite, a simple sklearn model, LangGraph, and Streamlit will be added when their module is scheduled
