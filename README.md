# EKAI v2.0 (Engineering Knowledge & Intelligence Agent)

EKAI is a modular, decision-first **engineering evaluation, critique, and roadmap intelligence system** built with Python, Pydantic v2, Streamlit, and Google Gemini (`google-genai`). It combines structured LLM reasoning with a **deterministic Decision Engine** so scores, verdicts, risk penalties, and confidence levels remain reproducible and auditable.

> For deeper technical details without duplicating content, see:
> - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module contracts, concurrency, timeout, and fallback isolation
> - [`docs/SCORING_FRAMEWORK.md`](docs/SCORING_FRAMEWORK.md) — exact weights, risk formula, verdict thresholds, and confidence math
> - [`docs/DEVELOPMENT_GUIDE.md`](docs/DEVELOPMENT_GUIDE.md) — local setup, testing, extending providers, and release hygiene

---

## 1. Project Overview

EKAI evaluates two engineering workflows through a unified v2.0 pipeline (`EKAIEngine`):
- **Idea Evaluation** (`mode="idea"`) — assess a proposed engineering idea before committing build effort.
- **Project Critique** (`mode="project"`) — review an existing or in-progress project description for technical gaps, risks, and improvements.

---

## 2. EKAI v2.0 Features

- **Structured Input Intelligence:** Extracts domain/category, problem/solution, features, stack, target users, constraints, stated facts vs. inferred assumptions, missing information, ambiguities, contradictions, and coherence.
- **Independent Strategist & Critic:** Run concurrently with zero cross-module report leakage (neither sees the other's output).
- **Deterministic Decision Engine:** Category-aware weighted scoring across 6 dimensions, favorability-normalized cost dimensions, severity-aware deduplicated risk scoring, mutually exclusive `BUILD` / `PIVOT` / `KILL` verdicts, and quality-independent confidence scoring.
- **Verdict-Aware Deterministic Roadmap Generator:** Produces DAG-validated, source-traceable `Roadmap` milestones tailored to `BUILD`, `PIVOT`, or `KILL` with qualitative effort tiers (`low`, `medium`, `high`).
- **Gemini Integration with Full Offline & Partial Fallback:** Uses Google's official `google-genai` SDK (`gemini-3.5-flash-lite` default) with module-level fallback isolation and zero-network offline mode.
- **Streamlit v2.0 Interface:** Execution status banner, Decision Summary card, optional user-triggered narrative summary, 5 structured tabs (`Overview & Profile`, `Criteria & Strategy`, `Critic & Risk Analysis`, `Roadmap`, `Execution Metadata`), `Use Live Gemini` toggle, and in-session evaluation history.

---

## 3. Architecture Overview

```mermaid
flowchart TD
    UI["app.py (Streamlit UI)"] --> Engine["ekai_core/engine.py (EKAIEngine)"]
    Engine --> II["1. Input Intelligence v2"]
    II --> Profile["ProjectProfile"]
    Profile --> Strat["2a. Strategist v2 (concurrent)"]
    Profile --> Crit["2b. Critic v2 (concurrent)"]
    Strat --> DE["3. DecisionEngine (deterministic)"]
    Crit --> DE
    DE --> RM["4. Roadmap Generator (deterministic + DAG check)"]
    RM --> Out["EvaluationResult + ExecutionMetadata"]
    Out --> UI
    UI -.->|"optional button click"| Exp["ai_explainer.py (explain_decision)"]
```

---

## 4. System Execution Pipeline

1. **Input Intelligence (`analyze_input`)** parses `raw_input` into a validated `ProjectProfile`, applying conservative source-grounding and anti-keyword-salad guards.
2. **Strategist (`evaluate_strategy`) & Critic (`critique_architecture`)** execute **independently and concurrently** via `ThreadPoolExecutor(max_workers=2)` using `ProjectProfile` and immutable `raw_input`.
3. **Decision Engine (`DecisionEngine.evaluate`)** computes cost normalizations, weighted score, risk penalty, rating band, mutually exclusive verdict, and confidence.
4. **Roadmap Generator (`generate_roadmap`)** produces a DAG-validated `Roadmap` matched to `BUILD`, `PIVOT`, or `KILL`.
5. **Orchestrator (`EKAIEngine.evaluate`)** aggregates per-module `ModuleExecutionMetadata` and returns a validated `EvaluationResult` with a single authoritative `execution_mode`.

---

## 5. Core Modules and Responsibilities

| Module | Responsibility |
|---|---|
| `app.py` | Streamlit UI, `Use Live Gemini` toggle, session history inspection, shared `render_evaluation_result()` renderer, optional narrative summary trigger. |
| `ekai_core/engine.py` | `EKAIEngine` and `evaluate_engineering_project()` orchestrator with bounded timeouts, non-blocking executor cleanup, and isolated fallbacks. |
| `ekai_core/schemas.py` | Strict Pydantic v2 models (`extra="forbid"`, `0–100` bounds) and `ModuleExecutionResult[TModel]`. |
| `ekai_core/config.py` | Centralized `.env` loading, `Settings`, `DEFAULT_GEMINI_MODEL`, `is_placeholder_secret()`, and `redact_secrets()`. |
| `ekai_core/llm/` | Provider-independent `LLMProvider` ABC (`base.py`) and `GeminiProvider` (`gemini_provider.py`). |
| `ekai_core/modules/input_intelligence.py` | Structured `ProjectProfile` extraction, conservative fact-grounding, short-input warning, and keyword-salad clamping. |
| `ekai_core/modules/strategist.py` | 6-dimension strategic evaluation, fact-vs-assumption validation, and cost-dimension normalization. |
| `ekai_core/modules/critic.py` | Adversarial critique, structured `RiskFinding` items, and deterministic `overall_risk_score` recomputation. |
| `ekai_core/modules/decision_engine.py` | Deterministic category weights, cost inversion, risk calculation/penalty, verdict rules, and confidence math. |
| `ekai_core/modules/roadmap_generator.py` | Deterministic `BUILD` / `PIVOT` / `KILL` roadmap builder and Kahn's algorithm DAG validator. |
| `ekai_core/modules/fallback_baseline.py` | Word-boundary, negation-aware deterministic fallback baseline and weighted category classifier. |
| `ekai_core/strategist.py`, `ekai_core/critic.py` | Legacy 6-tuple and 9-tuple compatibility adapters backed by the v2 deterministic baseline. |
| `ekai_core/ai_explainer.py` | Optional user-triggered prose narrative generator (`explain_decision()`). |

---

## 6. Scoring Framework

Evaluates 6 dimensions on a `0–100` favorability scale (higher is always better) using category-aware weights across 8 categories (`AI/ML`, `Web Development`, `Mobile Development`, `Cybersecurity`, `DevOps / Cloud`, `Systems Engineering`, `Data Engineering`, `General Software Engineering`).

- **Cost-dimension inversion:** `implementation_complexity` and `resource_requirements` preserve `raw_score` (`0–100` burden) and store normalized favorability as `score = 100 - raw_score`.
- **Risk penalty:** `overall_score = clamp(round(base_score - 0.15 * overall_risk_score), 0, 100)` (`DEFAULT_RISK_PENALTY_WEIGHT = 0.15` is a centralized initial heuristic parameter).
- **Rating bands:** `Strong` (`80–100`), `Adequate` (`60–79`), `Weak` (`0–59`).

See [`docs/SCORING_FRAMEWORK.md`](docs/SCORING_FRAMEWORK.md) for the complete weight matrix and worked equations.

---

## 7. Decision and Verdict System

Verdicts are mutually exclusive and evaluated in strict priority order (`KILL` → `BUILD` → `PIVOT`):
- **`KILL`:** `technical_feasibility < 30`, **or** `practical_usefulness < 30`, **or** `overall_risk_score >= 85`, **or** (`overall_score < 45` with sufficient evidence), **or** (commodity clone with sufficient evidence, `innovation < 35`, and `practical_usefulness < 40`).
- **`BUILD`:** `overall_score >= 70`, `technical_feasibility >= 55`, `practical_usefulness >= 55`, and `overall_risk_score < 75`.
- **`PIVOT`:** All remaining salvageable or underspecified cases.

---

## 8. Risk Assessment

`compute_overall_risk_score(critic)` computes a severity-aware, deduplicated score (`0–100`) where:
- Severity weights are `critical=32`, `high=22`, `medium=12`, `low=6`.
- Duplicate root causes collapse to the single highest-severity finding.
- Generic `strengths` credit (`min(12, len(strengths) * 4)`) can **only** offset non-critical `architecture` / `weakness` / `assumption` / `missing_requirement` items — **never** `security`, `failure`, or `critical` risks.

---

## 9. Confidence Calculation

Confidence is independent of project quality:

```text
confidence_score = clamp(round(0.40 * completeness + 0.30 * evidence + 0.20 * missing_info + 0.10 * consistency), 0, 100)
```

Bands: `High` (`>= 75`), `Medium` (`50–74`), `Low` (`< 50`). Consistency starts at `100` with cumulative clamped penalties (`-40` if `feasibility >= 80` and `risk >= 75`; `-25` if `overall_score >= 75` and `completeness < 35`).

---

## 10. Roadmap Generation

Generated deterministically by `ekai_core/modules/roadmap_generator.py`:
- **`BUILD`:** Short-term scope, security/risk foundations, MVP, and testing milestones + long-term hardening and strategic extensions.
- **`PIVOT`:** Gap/contradiction resolution, blocker mitigation, minimal validation spike, EKAI re-evaluation gate, and conditional long-term planning.
- **`KILL`:** Stop decision and rejection record, optional project archival (`mode="project"`), and reconsideration criteria (`suggested_tech_stack=[]`, `future_improvements=[]`, zero build tasks).
- Every milestone has `>= 1` `MilestoneSource` distinguishing project evidence from `standard_prerequisite` items and passes `validate_roadmap_dag()`.

---

## 11. Gemini Integration

- Uses Google's official `google-genai` SDK (`google-genai>=1.0.0,<2.0.0`) via `GeminiProvider`.
- Structured Pydantic outputs use `response_mime_type="application/json"` with `additionalProperties` stripped for Gemini API compatibility while enforcing `extra="forbid"` locally.
- Default model: `gemini-3.5-flash-lite` (configurable via `GEMINI_MODEL`).
- Retries **at most once** on `LLMResponseError` (malformed JSON / schema validation); **zero retries** on configuration, auth (`401`/`403`), rate-limit/quota (`429`), model-not-found (`404`), or network/timeout errors.
- All error logs and UI messages pass through `redact_secrets()`.

---

## 12. Offline and Fallback Modes

`EvaluationResult.execution_mode` is the single authoritative status field (computed across the 3 LLM modules: `input_intelligence`, `strategist`, `critic`):
- **`gemini`:** `0 / 3` LLM modules fell back.
- **`partial_fallback`:** `1` or `2 / 3` LLM modules fell back; successful sibling results are preserved untouched.
- **`deterministic_fallback`:** `3 / 3` fell back (e.g., missing API key, or `Use Live Gemini` toggled off with zero network calls).

---

## 13. Installation Instructions

- **Requirement:** Python 3.9+ (developed and verified on Python 3.12.9).

```bash
git clone https://github.com/Ekansharora26/EKAI.git
cd EKAI
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Dependencies in `requirements.txt`: `streamlit>=1.30.0,<2.0.0`, `python-dotenv>=1.0.0,<2.0.0`, `google-genai>=1.0.0,<2.0.0` (`pydantic` and `httpx` are installed as transitive dependencies of `google-genai`).

---

## 14. Environment Configuration

Copy `.env.example` to `.env`:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

Supported environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(required for live mode)* | Google Gemini API key. Never commit `.env` to Git. |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Target Gemini model ID for structured and text generation. |
| `EKAI_LLM_PROVIDER` | `gemini` | Provider identifier read by `ekai_core/config.py`. |
| `EKAI_LLM_TIMEOUT_SECONDS` | `20.0` | HTTP request timeout in seconds for `GeminiProvider`. |

If `GEMINI_API_KEY` is omitted or set to a placeholder, EKAI runs cleanly in `deterministic_fallback` mode.

---

## 15. Running EKAI

```bash
streamlit run app.py
```

In the sidebar, choose **Idea Evaluation** or **Project Critique**, toggle **Use Live Gemini** on or off, inspect saved evaluations in **Session History** without re-running Gemini, and optionally click **Generate Narrative Summary** for an extra prose summary via `explain_decision()`.

---

## 16. Running Tests

```bash
python -B -m unittest discover -s tests -v
python -m pip check
```

The test suite uses Python's standard-library `unittest` (no extra test dependencies required) and runs offline using mocked providers plus Streamlit `AppTest`. Current verified suite: **72 / 72 passing**.

---

## 17. Project Structure

```text
EKAI/
├── app.py                              # Streamlit v2.0 UI
├── requirements.txt                    # Runtime dependencies
├── .env.example                        # Placeholder environment configuration
├── .gitignore                          # Excludes .env, .venv/, __pycache__/, *.pyc, secrets
├── README.md                           # Project overview and quick start
├── docs/
│   ├── ARCHITECTURE.md                 # System architecture, concurrency, and fallback design
│   ├── SCORING_FRAMEWORK.md            # Exact weights, formulas, risk, verdict, and confidence rules
│   └── DEVELOPMENT_GUIDE.md            # Setup, testing, provider extension, and release workflow
├── ekai_core/
│   ├── __init__.py                     # Exports EKAIEngine, evaluate_engineering_project
│   ├── config.py                       # Settings, .env loader, secret redaction
│   ├── schemas.py                      # Strict Pydantic v2 contracts
│   ├── engine.py                       # Pipeline orchestrator with concurrent Strategist/Critic
│   ├── ai_explainer.py                 # Optional user-triggered narrative summary wrapper
│   ├── strategist.py                   # Legacy 6-tuple compatibility adapter
│   ├── critic.py                       # Legacy 9-tuple compatibility adapter
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py                     # LLMProvider ABC and LLMError hierarchy
│   │   └── gemini_provider.py          # google-genai implementation
│   └── modules/
│       ├── __init__.py
│       ├── input_intelligence.py       # Input Intelligence v2
│       ├── strategist.py               # Strategist v2
│       ├── critic.py                   # Critic v2
│       ├── decision_engine.py          # Deterministic DecisionEngine
│       ├── roadmap_generator.py        # Deterministic Roadmap Generator + DAG validator
│       └── fallback_baseline.py        # Deterministic fallback baseline
└── tests/
    ├── test_config_and_provider.py
    ├── test_critic_v2.py
    ├── test_decision_engine.py
    ├── test_engine.py
    ├── test_existing_app.py
    ├── test_fallback_heuristics.py
    ├── test_input_intelligence.py
    ├── test_roadmap_generator.py
    ├── test_schemas.py
    └── test_strategist_v2.py
```

---

## 18. Limitations and Future Development

**Current Limitations**
- **No persistent storage:** Evaluation history lives only in `st.session_state` and clears on refresh or restart.
- **Text-only project input:** EKAI evaluates user-provided descriptions; it does not yet clone, parse, or scan repository files directly.
- **Initial heuristic parameters:** `DEFAULT_RISK_PENALTY_WEIGHT = 0.15`, category weights, and severity weights are initial design parameters rather than empirically calibrated constants.
- **Conservative fact-grounding:** Paraphrased LLM `stated_facts` that lack verbatim substring or bigram alignment may be reclassified into `inferred_assumptions` (safe by design to prevent false confidence).
- **Single live provider implemented:** `LLMProvider` supports multiple backends, but only `GeminiProvider` is implemented today.
- **Upstream API availability:** Live Gemini calls can occasionally experience transient `503 UNAVAILABLE` spikes; EKAI isolates affected modules via deterministic fallback.

**Planned Future Areas**
- Persistent evaluation storage (e.g., SQLite) with run history and iteration diffs.
- Read-only repository/artifact ingestion (file tree, dependencies, README, tests) for evidence-backed critiques.
- Additional `LLMProvider` implementations behind `ekai_core/llm/base.py`.
- Empirical benchmark calibration of scoring weights and risk penalty parameters.
- Explicit `pydantic` pin in `requirements.txt` and CI automation.
