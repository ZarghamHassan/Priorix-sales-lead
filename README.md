# Priorix:- AI Sales-Lead Prioritization and Action Recommender

MBA group-project prototype. A sales team should spend time on the leads most likely to convert, with a clear next action and a draft message — not a spreadsheet of hunches.

**Current phase: Module 6 — Streamlit Command Center.** The dashboard is a UI over Modules 1–5.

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
| Module 2 (done) | A conversion probability we can inspect |
| Module 3 (done) | A transparent priority score on top of that probability |
| Module 4 (done) | Human-readable explanation, action, and outreach text |
| Module 5 (done) | An agent that *calls* those capabilities instead of hiding logic inside one prompt |
| Module 6 (done) | A dashboard a non-technical audience can click through |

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

Python 3.10+. Module 1 uses the standard library only. Module 2 needs the packages in `requirements.txt`.

```bash
python3 -m src.bootstrap
```

That command:

1. Generates 500 leads
2. Validates uniqueness and field rules
3. Writes `data/raw/leads.csv`
4. Copies a validated file to `data/processed/leads.csv`
5. Recreates `database/crm.db`
6. Inserts all 500 rows

```bash
python3 -c "from database.database import count_leads; print(count_leads())"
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

## Module 2 — Predictive conversion model

Purpose: estimate **P(converted = 1)** for one B2B lead so later modules can rank and explain. This is a probability, not a priority score and not an LLM explanation.

The future agent will call `predict_conversion(lead)`. Training is a separate command; scoring only loads saved artifacts.

### What the model predicts

Given CRM activity and firmographics, the model returns:

- `probability` — number between 0 and 1
- `predicted_class` — 1 if probability ≥ 0.5, else 0
- `model_name` — which algorithm was selected

It does **not** decide who sales should call next (Module 3) and does **not** write a paragraph of reasoning (Module 4).

### Features used

Loaded from the Module 1 CRM (`get_all_leads()`), never from a second dataset.

| Included | Role |
| --- | --- |
| `industry`, `location`, `budget_level` | Categorical (one-hot; unknown levels ignored) |
| `company_size`, `annual_revenue_cr` | Firm size / opportunity scale |
| `website_visits`, `emails_sent`, `emails_opened`, `previous_calls` | Engagement |
| `demo_requested`, `decision_maker_identified`, `previous_conversion` | Sales-process flags (0/1) |
| `days_since_last_contact` | Recency |
| `lead_age_days` | Derived from `lead_created_date` vs fixed reference **2026-09-20** |
| `email_open_rate` | Derived: opened / sent |

**Never used:** `lead_id`, `company_name`, `converted` (the last is the label only). The system clock is not used as a feature.

Preprocessing is an sklearn `ColumnTransformer` inside a `Pipeline` (median impute + scale for numerics; most-frequent impute + one-hot for categoricals).

### Models tested

Both trained with seed **42**, `class_weight="balanced"`, stratified **80/20** train/test (400 / 100), then **5-fold stratified CV on the training set only**.

| Model | Train CV ROC-AUC | Train CV PR-AUC | Train CV F1 | Holdout ROC-AUC | Holdout precision | Holdout recall | Holdout F1 | Holdout accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.663 | 0.423 | 0.463 | 0.661 | 0.333 | 0.577 | 0.423 | 0.590 |
| **Random Forest (selected)** | **0.682** | 0.420 | 0.443 | **0.659** | **0.405** | **0.577** | **0.476** | **0.670** |

Class counts: 129 converted / 371 not converted (test split: 26 / 74).

### Evaluation methodology

1. Fit each candidate inside the same preprocessing pipeline.
2. Compare **mean ROC-AUC** on training-set CV (tie-break: PR-AUC, then F1). Accuracy is recorded but **not** used to pick a winner — most leads do not convert, so a dummy “always 0” model would look accurate.
3. Lock the winner, then score the holdout **once**. The test set is not used to retune.

Random Forest won on CV ROC-AUC (0.682 vs 0.663). Holdout ranking quality is similar for both (~0.66 ROC-AUC); we still keep Forest because selection was not allowed to peek at the test set.

### How to train

```bash
python3 -m pip install -r requirements.txt
python3 -m models.train_model
```

Writes:

- `models/artifacts/model.joblib`
- `models/artifacts/preprocessor.joblib`
- `models/artifacts/metadata.json`

### How to make a prediction

```python
from database.database import get_lead_by_id
from models.predictor import predict_conversion, get_prediction_factors

lead = get_lead_by_id("LD-0027")
print(predict_conversion(lead))
print(get_prediction_factors(lead))
```

`get_prediction_factors` is a structured helper for a future LLM (coefficients or importances), not the final salesperson explanation.

### Example (CRM lead LD-0027)

Stand-in for a slide “L027” example. Brightwell Cloud Works, Manufacturing, Hyderabad; demo requested; 7 website visits; 3 of 7 emails opened; last contact 7 days ago. Actual label: not converted.

| | |
| --- | --- |
| Predicted probability | 0.37 |
| Predicted class | 0 |
| Model | RandomForest |

Top **global** Random Forest importances (same ranking for every lead): email open rate, days since last contact, website visits, demo requested, annual revenue, company size.

### Limitations (synthetic data)

- Labels were generated with a noisy rule in Module 1. Metrics show the model can recover some of that signal; they are **not** a claim about real CRM accuracy.
- 500 rows is a teaching sample. ROC-AUC around 0.66 is modest and expected with injected noise.
- `predicted_class` at threshold 0.5 is a convenience. Prioritization should use the **probability**.
- Unseen industries/locations do not crash scoring (one-hot `handle_unknown="ignore"`), but the model has no real-world knowledge of those segments.

## Module 3 — AI priority scoring engine

Purpose: turn conversion probability into a **business queue**. Salespeople have limited daily capacity; they should not simply call the lead with the highest P(convert). A small, hot startup and a large, lukewarm account are not the same opportunity.

There is **no LLM** here. The score is a documented weighted sum so an MBA audience can audit it on a slide.

### Formula

Every component is first mapped to **0–100**, then:

```
priority_score =
    0.50 × conversion_score
  + 0.20 × deal_value_score
  + 0.15 × engagement_score
  + 0.15 × recency_score
```

Weights live in one place: `PRIORITY_WEIGHTS` in `src/config.py`. They are not copied through the codebase.

`conversion_score` is Module 2’s probability × 100 (0.82 → 82). The engine calls `predict_conversion`; it does not retrain the model.

### Component definitions

**Deal value.** Proxy = `annual_revenue_cr`. Normalized with **winsorized min–max** using frozen caps from the seed-42 CRM (~5th to 95th percentile): 5 to 1,300 crore. Revenue below 5 → 0; above 1,300 → 100. That stops one giant synthetic conglomerate from swallowing the scale. Caps are constants, not recomputed from the current batch, so scoring one lead is deterministic.

**Engagement.** Weighted mix of *normalized* signals (not a raw sum of counts):

| Signal | 0–100 mapping | Weight |
| --- | --- | --- |
| Website visits | linear, clipped at 40 | 0.20 |
| Email open rate | opened / sent; 0 if sent = 0 | 0.20 |
| Emails opened | linear, clipped at 12 | 0.15 |
| Previous calls | linear, clipped at 8 | 0.15 |
| Demo requested | 100 if true, else 0 | 0.15 |
| Decision maker identified | 100 if true, else 0 | 0.15 |

**Recency.** From `days_since_last_contact` only (no system clock): 0 days → 100; 120+ days → 0; linear in between (`RECENCY_HORIZON_DAYS = 120`).

### Categories

Configurable in `PRIORITY_CATEGORY_THRESHOLDS`:

| Score | Category |
| --- | --- |
| 80–100 | HIGH |
| 50–79.99 | MEDIUM |
| 0–49.99 | LOW |

### Sales capacity

`DEFAULT_DAILY_CAPACITY = 10` in `src/config.py`.

```python
from src.priority_engine import daily_priority_queue, rank_leads

daily_priority_queue(leads)          # top 10
rank_leads(leads, limit=10)          # same idea, explicit limit
```

Tie-break (deterministic): higher `priority_score`, then higher conversion probability, then `lead_id` ascending.

### API

```python
from database.database import get_all_leads, save_priority_insights
from src.priority_engine import calculate_priority, calculate_priorities, rank_leads

lead_result = calculate_priority(lead)
all_results = calculate_priorities(get_all_leads())
top10 = rank_leads(get_all_leads(), limit=10)
save_priority_insights(all_results)  # lead_insights table, not the leads row
```

`PriorityResult` (same contract in `src/config.py`) includes component scores, category, and `rationale_keys` such as `"strong engagement"` — structured facts for Module 4, not salesperson prose.

Refresh scores and print the daily queue:

```bash
python3 -m src.priority_engine
```

On the seed-42 CRM the highest score is **78.79 (MEDIUM)**. The HIGH band (80+) is defined and used when components are strong together; this noisy synthetic set simply does not produce many “perfect” leads. That is expected, not a bug.

## Module 4 — GenAI explanation, action, outreach

Purpose: turn **already-computed** CRM facts, conversion probabilities, and priority scores into salesperson-facing copy:

1. Why is this lead ranked here? (`explain_lead`)
2. What should we do next? (`recommend_action`)
3. What should we say? (`generate_outreach`)

The LLM does **not** recompute probability or priority. Those stay in Modules 2 and 3.

**The CRM and model are synthetic MBA-demo data**, not a production customer database. Prompts require that caveat.

### Architecture

```
src/llm/
  brief.py      # packs FACTS vs MODEL OUTPUTS; no invented keys
  prompts.py    # grounding + task instructions
  schemas.py    # LeadExplanation, ActionRecommendation, OutreachMessage
  client.py     # LLM_MODE=mock | live, OpenAI provider
  mock.py       # deterministic offline responses
  service.py    # public tools
```

Set `LLM_PROVIDER=openai` for the live provider. The client interface can later grow another vendor without changing `explain_lead`.

### Environment

Copy `.env.example` to `.env` (gitignored). Never commit a real key.

| Variable | Meaning |
| --- | --- |
| `LLM_MODE` | `mock` (default, no network) or `live` |
| `LLM_PROVIDER` | `openai` for live calls |
| `OPENAI_API_KEY` | required when `LLM_MODE=live` |
| `OPENAI_MODEL` | default `gpt-4o-mini` |

Live mode without a key raises a clear `LLMConfigError`. Keys are not logged.

```bash
LLM_MODE=mock python3 -m src.llm
```

### Structured outputs

- `LeadExplanation`: `summary`, `key_factors[]`, `caveats[]`
- `ActionRecommendation`: `recommended_action`, `urgency`, `rationale`, `confidence`
- `OutreachMessage`: `subject`, `message`, `tone`
- `Recommendation` in `src/config.py` still aggregates explanation + action + draft for a future agent

Malformed JSON is retried then rejected. Invalid actions are rejected. The CRM is not written by these functions.

### Allowed actions

- Schedule Demo
- Call Today
- Send Personalized Email
- Follow Up
- Send Proposal Follow Up
- Nurture
- Do Not Prioritize
- Senior Salesperson Review

### Hallucination safeguards

The prompt separates **FACTS** (CRM), **MODEL OUTPUTS** (probability/priority), and **INTERPRETATION**. The model is told not to invent decision-maker names, products, prices, competitors, conversations, pain points, or commitments. Unavailable items are listed explicitly. The application brief only includes a fixed CRM field set.

### Example workflow

```python
from database.database import get_lead_by_id
from src.llm import explain_lead, generate_outreach, recommend_action

lead = get_lead_by_id("LD-0027")
print(explain_lead(lead).to_dict())
print(recommend_action(lead).to_dict())
print(generate_outreach(lead).to_dict())
```

## Module 5 — Agentic AI (LangGraph)

This is the product’s **AI Sales Agent**. It is implemented with LangGraph in `agent/` and calls the Module 1–4 functions through `tools/`.

Cursor was used as a **coding assistant while building the repository**. Cursor is not the sales agent. The classroom demo should show this LangGraph graph calling tools, not a chat window in the IDE.

### Why an agent

Deterministic ML (Module 2) and the weighted priority formula (Module 3) answer “how likely?” and “how important?”. They do not decide *which sequence of work* a salesperson’s limited day requires. The agent reads a task, chooses tools, evaluates results, and only then answers.

Different requests produce different tool paths (not one `run_everything()`):

| Task | Typical tools |
| --- | --- |
| Why contact LD-0013? | get_lead → predict_conversion → calculate_priority → explain_lead |
| What should we do next on LD-0027? | … plus recommend_action |
| Prepare LD-0013 for outreach | … plus generate_outreach → record (approval) |
| Today’s top 10 | **rank_top_leads first**, then recommend_action on those 10 only |

### Tools

| Tool | Module |
| --- | --- |
| `get_lead`, `search_leads`, `get_customer_history` | 1 |
| `predict_conversion` | 2 |
| `calculate_priority`, `rank_top_leads` | 3 |
| `explain_lead`, `recommend_action`, `generate_outreach` | 4 |
| `record_agent_recommendation` | insights table, after human approval |

The agent must not invent CRM rows, override probabilities/priority, send email, or write insights without the approval interrupt.

### Human approval

`record_agent_recommendation` calls LangGraph `interrupt()` with the lead, action, explanation, and outreach draft. Resume with `APPROVE`, `EDIT`, or `CANCEL`. Cancel leaves `lead_insights` unchanged. Nothing is emailed.

### Mock mode

```bash
LLM_MODE=mock python3 -m agent.runner --demo analyze --verbose
LLM_MODE=mock python3 -m agent.runner --demo prioritize --verbose
LLM_MODE=mock python3 -m agent.runner --demo outreach --verbose --decision CANCEL
LLM_MODE=mock python3 -m agent.runner --lead LD-0013 --verbose --decision APPROVE
```

`--verbose` prints USER TASK → AGENT DECISION → TOOL CALLED → TOOL RESULT → FINAL RESULT.

Live planner: `LLM_MODE=live` plus `OPENAI_API_KEY` (same as Module 4). Never commit a key.

### Example execution trace (LD-0027 analysis)

```json
[
  {"step": 1, "tool": "get_lead", "purpose": "Retrieve CRM data", "status": "completed"},
  {"step": 2, "tool": "predict_conversion", "purpose": "Estimate conversion probability", "status": "completed"},
  {"step": 3, "tool": "calculate_priority", "purpose": "Calculate business priority", "status": "completed"},
  {"step": 4, "tool": "explain_lead", "purpose": "Explain ranking in salesperson language", "status": "completed"},
  {"step": 5, "tool": "recommend_action", "purpose": "Determine next sales action", "status": "completed"}
]
```

## Module 6 — Streamlit dashboard

The dashboard is an **interface only**. It does not re-implement scoring, prompts, or the agent. Cursor is not the sales agent; the LangGraph graph is.

```
CRM → Prediction → Priority → GenAI → LangGraph Agent → Streamlit Dashboard
```

### Install and run

```bash
python3 -m pip install -r requirements.txt
python3 -m src.bootstrap          # only if CRM sqlite is missing
LLM_MODE=mock python3 -m streamlit run app.py --server.port 43147
```

### Mock / live LLM

```bash
LLM_MODE=mock python3 -m streamlit run app.py --server.port 43147
```

The header shows **LLM MODE: MOCK**. No API key is required.

Live mode (`LLM_MODE=live`) needs `OPENAI_API_KEY` in a local `.env` that is not committed. The dashboard never prints the key.

### Dashboard sections

1. **Command Center** — KPIs and today's top 10 (Module 3 rank)
2. **Lead Prioritization** — filters and search
3. **Lead Analysis** — CRM + model + priority, then optional Module 4 buttons
4. **AI Sales Agent** — free-text task, tool trace, human approval
5. **CRM Management** — add / edit / delete leads, recalculate, reset demo data
6. **Demo / Trace** — Analyze LD-0027, Top 10 Today, Prepare LD-0013

### Demo scenarios

- Analyze LD-0027
- Prepare today's top 10 (rank first, then actions on 10 leads only)
- Edit a lead → Recalculate AI (Modules 2–3 inference only; the Random Forest is not retrained)
- Prepare LD-0013 for outreach → APPROVE / EDIT / CANCEL
- Reset Demo Data (rebuilds the seed-42 500-lead CRM)

CANCEL does not write `lead_insights`. Nothing is emailed.

### CRM Management

The **CRM Management** page writes to the same SQLite file as every other module: `database/crm.db`.

- **Add** — form fields are validated with Module 1 rules. Lead IDs are generated (`LD-0501`, …). Duplicate company names are rejected.
- **Edit** — `update_lead` persists the change, then stored prediction/priority/GenAI rows for that lead are cleared so stale scores cannot be shown as current.
- **Delete** — requires an explicit DELETE confirmation. CANCEL makes no change. Insights for that lead are removed with the CRM row.
- **Recalculate AI** — calls existing `predict_conversion()` and `calculate_priority()`. It does **not** retrain Random Forest.
- **Reset Demo Data** — runs the original Module 1 generator (seed 42) through `initialize_crm()` and restores exactly 500 leads.

The LangGraph agent has no second CRM: `get_lead` reads the live database after every add/edit/delete.

### Agentic workflow on the dashboard

1. Enter a task or click a demo preset.
2. `Run AI Sales Agent` calls the Module 5 LangGraph graph (not a second agent).
3. The **execution trace** lists each tool: get lead → predict → priority → explain → recommend → (optional) outreach.
4. If the graph hits `record_agent_recommendation`, Streamlit shows APPROVE / EDIT / CANCEL and resumes the same checkpointed thread.

### Human approval

The dashboard does not skip the LangGraph interrupt. APPROVE writes `lead_insights`. EDIT writes the edited action/message (still from the allowed action list). CANCEL leaves insights unchanged. Email is never sent.

## Intended agentic architecture

```
CRM
↓
Prediction (sklearn)
↓
Priority engine
↓
GenAI explanation / action / outreach
↓
LangGraph AI Sales Agent
↓
Streamlit Command Center
```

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
   update_lead / delete_lead / next_lead_id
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
4. **Act:** the agent may `record_agent_recommendation` into `lead_insights` only after human approval. It does not send email.
5. **Show:** dashboard and agent are two clients of the same functions.

## Repository layout

```
app.py                 # streamlit run app.py
requirements.txt       # pandas, scikit-learn, joblib, langgraph, streamlit
README.md
data/raw/leads.csv
data/processed/leads.csv
database/crm.db        # created locally by `python3 -m src.bootstrap` or first dashboard load
database/database.py
src/config.py
src/data_generator.py
src/data_cleaning.py
src/priority_engine.py
src/llm/               # Module 4
agent/                 # Module 5 LangGraph graph
tools/                 # thin LangGraph tools over Modules 1–4
models/train_model.py
models/predictor.py
models/preprocessing.py
models/model_selection.py
models/artifacts/      # trained pipeline + metadata
src/crm_ops.py
dashboard/             # Module 6
tests/
```

## Known limits

- Synthetic CRM and model — demo evidence, not production accuracy
- Mock LLM copy is deterministic templates unless LLM_MODE=live
- The agent does not send email or override Module 2/3 numbers
