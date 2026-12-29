# EKAI v2.0 Development Guide

---

## 1. Environment Setup

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` (and optionally `GEMINI_MODEL`, `EKAI_LLM_PROVIDER`, `EKAI_LLM_TIMEOUT_SECONDS`) in `.env`. Never commit `.env` or real credentials.

Check environment health:
```bash
python -m pip check
git check-ignore -v .env
```

---

## 2. Running the App & Tests

```bash
# Run Streamlit UI
streamlit run app.py

# Run complete offline test suite (no bytecode written)
python -B -m unittest discover -s tests -v
```

### Test Suites
- `tests/test_schemas.py` — Pydantic v2 validation, bounds, required fields, `extra="forbid"`.
- `tests/test_config_and_provider.py` — Config, secret redaction, `GeminiProvider` structured parsing and error mapping.
- `tests/test_decision_engine.py` — Weight sums, worked examples, exact verdict boundaries, severity-aware/deduped risk, confidence clamping.
- `tests/test_fallback_heuristics.py` — Word boundaries, negation, keyword-salad rejection, category scenarios, empty inputs, repeatability.
- `tests/test_input_intelligence.py` — Fact grounding, short input vs. keyword salad, `ModuleExecutionResult[TModel]`, retries/fallbacks.
- `tests/test_strategist_v2.py` — Independent execution, evidence reclassification, cost normalization, retries/fallbacks.
- `tests/test_critic_v2.py` — Independent execution, security-risk override, isolated fallback preserving sibling `StrategistReport`.
- `tests/test_roadmap_generator.py` — `BUILD`/`PIVOT`/`KILL` plans, source traceability, DAG validation, legacy fields, determinism.
- `tests/test_engine.py` — Concurrency, bounded timeouts, sibling preservation, execution-mode aggregation, metadata validation.
- `tests/test_existing_app.py` — Legacy adapters, `ai_explainer` fallback, Streamlit `AppTest` workflows, offline toggle, history inspection.

> **Testing rule:** When testing `app.py` with Streamlit `AppTest`, patch `"ekai_core.engine.evaluate_engineering_project"` (the source module) rather than `"app.evaluate_engineering_project"`, because `AppTest.from_file()` executes `app.py` in an isolated namespace.

---

## 3. Extending EKAI Safely

### Adding a New LLM Provider
1. Create `ekai_core/llm/<provider>_provider.py` subclassing `LLMProvider` (`ekai_core/llm/base.py`).
2. Implement `generate_text(...)` and `generate_structured(..., response_schema=TModel)`.
3. Map SDK exceptions into the existing `LLMError` hierarchy (`LLMConfigurationError`, `LLMAuthenticationError`, `LLMRateLimitError`, `LLMModelNotFoundError`, `LLMNetworkError`, `LLMResponseError`) and redact secrets via `redact_secrets()`.
4. Wire provider selection in `evaluate_engineering_project()` / `ekai_core/config.py` without changing `modules/` or `DecisionEngine`.

### Adjusting Weights or Risk Parameters
- Modify only `CATEGORY_WEIGHTS` or `DEFAULT_RISK_PENALTY_WEIGHT` in `ekai_core/modules/decision_engine.py`.
- Re-run `tests/test_decision_engine.py` (verifies every category row sums to `1.00` and all worked boundaries hold).
- Update `docs/SCORING_FRAMEWORK.md` to stay synchronized with source.

---

## 4. Security & Release Hygiene

- Confirm `.env`, `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`, and `.streamlit/secrets.toml` remain in `.gitignore`.
- Run `git diff --check` and scan staged diffs before any commit to ensure zero credentials are included.
- Never print `Settings.gemini_api_key` or raw API keys in logs, exceptions, or UI components; always use `redact_secrets()`.
- Keep `docs/` and `README.md` synchronized with implemented code — do not document unimplemented features.
