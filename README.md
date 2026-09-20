# AI Sales-Lead Prioritization and Action Recommender

MBA group-project prototype. A sales team should spend time on the leads most likely to convert, with a clear next action and a draft message — not a spreadsheet of hunches.

**Current phase: Module 1 — CRM + synthetic lead database.** The predictive model, priority engine, LLM, LangGraph agent, and Streamlit dashboard are not built yet.

## Objective

Help a sales organization:

1. See which open leads deserve attention now
2. Understand *why* a lead is ranked high or low
3. Get a recommended next action (call, email, demo, nurture, …)
4. Start from a personalized outreach draft
5. Write the outcome back into the CRM

The live demo uses 500 synthetic B2B leads so we do not depend on a confidential customer database. SQLite (`database/crm.db`) is the single source of truth for those records.

## Why we are building this incrementally

A full agent that predicts, explains, and writes to a CRM in one jump is hard to debug in a graded demo. Each module is a checkpoint:

| Phase | What must work before we continue |
| --- | --- |
| 0 | Layout, contracts, tool names |
| Module 1 (done) | Repeatable fake CRM we can query and update |
| Module 2 | A conversion probability we can inspect |
| Module 3 | A transparent priority score on top of that probability |
| Module 4 | Human-readable explanation, action, and outreach text |
| Module 5 | An agent that *calls* those capabilities instead of hiding logic inside one prompt |
| Module 6 | A dashboard a non-technical audience can click through |

If a later LLM is unavailable on demo day, Module 1 still shows a working CRM. Incremental delivery is a risk control, not just a project-management preference.

## Module 1 — CRM + synthetic lead database

Purpose: give every later module one canonical lead table, generated the same way on every machine.

### Dataset fields

Each row is a `Lead` in `src/config.py` (there is no second lead class):

| Field | Meaning |
| --- | --- |
| `lead_id` | Stable id (`LD-0001` … `LD-0500`) |
| `company_name` | Unique fictional company |
| `industry` | B2B sector (SaaS, Manufacturing, Healthcare, …) |
| `location` | City / region |
| `company_size` | Employee count |
| `annual_revenue_cr` | Annual revenue in crore INR |
| `website_visits` | Recent site engagement |
| `emails_sent` / `emails_opened` | Outreach volume and response |
| `previous_calls` | Calls logged |
| `demo_requested` | Boolean |
| `budget_level` | `low`, `medium`, `high`, or `enterprise` |
| `decision_maker_identified` | Boolean |
| `days_since_last_contact` | Recency |
| `previous_conversion` | Whether they converted on a prior opportunity |
| `lead_created_date` | ISO date; not after 2026-09-20 |
| `converted` | Label for Module 2 (`0` or `1`) |

AI outputs (`predicted_probability`, `priority_score`, `ai_explanation`, `recommended_action`, `generated_message`) are **not** stored on the lead. They will live in the empty `lead_insights` table so future modules can attach scores without rewriting CRM facts.

### How synthetic data is generated

`src/data_generator.py` draws 500 leads with seed `42`:

- Company size, revenue, and budget move together (a 10-person firm is not given enterprise revenue).
- A hidden interest factor shapes website visits, email opens, calls, demo requests, and whether a decision maker is known.
- Conversion is a noisy logistic of those observed signals — **not** a trained model and **not** a hard rule. Demo requests, identified decision makers, higher engagement, recent contact, and prior conversion raise the *odds*. Some strong leads still lose; some quiet leads still win.
- The overall converted share is a realistic minority (with seed 42: 129 of 500, about 26%). That is a label for later modeling, not a performance claim.

Raw output: `data/raw/leads.csv`. After validation (no silent repairs): `data/processed/leads.csv`.

### How to initialize the database

Python 3.10+. Standard library only.

```bash
python3 app.py
```

That command:

1. Generates 500 leads
2. Validates uniqueness and field rules
3. Writes `data/raw/leads.csv`
4. Copies a validated file to `data/processed/leads.csv`
5. Recreates `database/crm.db`
6. Inserts all 500 rows

```bash
python3 app.py status    # phase + current SQLite row count
```

### Example database usage

```python
from database.database import get_lead_by_id, search_leads, update_lead

lead = get_lead_by_id("LD-0001")
saas_demos = search_leads(industry="SaaS", demo_requested=True)
update_lead("LD-0001", {"days_since_last_contact": 0, "previous_calls": 3})
```

Other helpers: `initialize_database()`, `insert_leads()`, `get_all_leads()`, `count_leads()`. Future agent tools should call these functions rather than embedding SQL.

### How to run the tests

```bash
python3 -m unittest discover -s tests -v
```

## The remaining modules

### Module 2 — Predictive conversion model (not started)

Train a simple conversion model on the CRM `converted` label. Persist under `models/`. Tool: `predict_conversion()`.

### Module 3 — Priority scoring engine (not started)

Combine probability with deal context in deterministic code. Tool: `calculate_priority()`.

### Module 4 — LLM explanation + recommendation (not started)

Tools: `explain_lead()`, `recommend_action()`, `generate_outreach()`.

### Module 5 — LangGraph sales agent (not started)

Orchestrate the functions above. Code will live in `agent/`.

### Module 6 — Streamlit dashboard (not started)

Same functions as the agent. Code will live in `dashboard/`.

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
   CRM functions             predict_conversion     calculate_priority
   get_lead_by_id            (Module 2)             (Module 3)
   search_leads
   update_lead
          │
          ▼
   SQLite CRM                explain / recommend / outreach
   database/crm.db           (Module 4 / LLM)
```

**Rule:** every major capability is a plain Python function first, then wrapped as a LangGraph tool. The agent must not embed SQL or scoring weights inside a prompt.

## How the modules connect

1. **Data in (Module 1):** generator → validator → SQLite.
2. **Score:** `predict_conversion` reads a lead; `calculate_priority` reads the lead plus that probability; results go to `lead_insights`.
3. **Advise:** LLM tools read lead + insights; they return text and a constrained action label.
4. **Act:** `update_lead` writes CRM fields only.
5. **Show:** dashboard and agent are two clients of the same functions.

## Repository layout

```
app.py                 # Module 1 CRM setup (python3 app.py)
requirements.txt       # no third-party packages required yet
README.md
data/raw/leads.csv     # generated snapshot
data/processed/leads.csv
database/crm.db        # created locally by app.py
database/database.py   # SQLite CRM API
src/config.py          # Lead contract, paths, seed
src/data_generator.py
src/data_cleaning.py
models/                # Module 2
agent/                 # Module 5
tools/                 # agent wrappers (later)
dashboard/             # Module 6
tests/
```

## What this phase does not include

- No machine learning, conversion model, or published accuracy claims
- No priority scoring, LLM calls, LangGraph graph, or Streamlit app
- No `tools/` wrappers yet — CRM access is via `database.database`
