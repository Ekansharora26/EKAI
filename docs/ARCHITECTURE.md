# EKAI v2.0 Architecture

This document details EKAI's internal architecture, data contracts, concurrency model, and failure-isolation guarantees as implemented in `C:\Temp\EKAI-postpush-verify`.

---

## 1. Design Principles

- **Separation of LLM reasoning and deterministic decisions:** Gemini extracts structure, qualitative analysis, and risk findings; `DecisionEngine` and `roadmap_generator.py` own all math, verdicts, risk aggregation, confidence, and milestone DAGs.
- **Strict independence:** `Strategist v2` and `Critic v2` both receive `(ProjectProfile, raw_input)` and never receive each other's report.
- **Provider abstraction:** All v2 reasoning modules depend solely on `ekai_core.llm.base.LLMProvider` (`generate_text`, `generate_structured`), never directly on `google-genai`.
- **Fail-safe isolation:** Any module failure or timeout triggers fallback **only for that module** without discarding successful sibling results.

---

## 2. Public Orchestrator Interface (`ekai_core/engine.py`)

- `EKAIEngine(provider=None, *, decision_engine=None, module_timeout_seconds=None, concurrent=True)`
  - `.evaluate(raw_input: str, mode: Literal["idea", "project"] = "idea") -> EvaluationResult`
- `evaluate_engineering_project(raw_input, mode="idea", *, provider=None, use_default_provider=True, module_timeout_seconds=None, concurrent=True) -> EvaluationResult`

Provider resolution:
- Uses an explicitly passed `provider` when given.
- Otherwise, if `use_default_provider=True`, calls `get_settings()` and creates `GeminiProvider(settings=settings)` only when `settings.has_valid_gemini_key` is `True`.
- Otherwise runs strictly in deterministic fallback mode (`provider=None`) with zero network calls.

---

## 3. Data Flow & Concurrency Model

```mermaid
sequenceDiagram
    participant UI as app.py
    participant E as EKAIEngine
    participant II as Input Intelligence
    participant S as Strategist v2
    participant C as Critic v2
    participant DE as DecisionEngine
    participant RM as Roadmap Generator

    UI->>E: evaluate_engineering_project(raw_input, mode)
    E->>II: analyze_input(raw_input, mode, provider)
    II-->>E: ModuleExecutionResult[ProjectProfile]
    par ThreadPoolExecutor(max_workers=2)
        E->>S: evaluate_strategy(profile, raw_input, provider)
        S-->>E: ModuleExecutionResult[StrategistReport]
    and
        E->>C: critique_architecture(profile, raw_input, provider)
        C-->>E: ModuleExecutionResult[CriticReport]
    end
    E->>DE: evaluate(profile, strategist, critic, ...)
    DE-->>E: DecisionSummary
    E->>RM: generate_roadmap(profile, strategist, critic, decision)
    RM-->>E: ModuleExecutionResult[Roadmap]
    E-->>UI: EvaluationResult (with ExecutionMetadata)
```

### Bounded Timeout & Non-Blocking Cleanup

- `EKAIEngine._effective_timeout()` returns:
  1. explicit `module_timeout_seconds` (if `> 0`), else
  2. `provider.timeout_seconds + 2.0` (respecting `HttpOptions(timeout=timeout_ms)`), else
  3. `DEFAULT_LLM_TIMEOUT_SECONDS + 2.0` (`22.0s`).
- `ThreadPoolExecutor(max_workers=2)` is managed **explicitly** (not with a blocking `with` block):
  - `wait({s_future, c_future}, timeout=timeout_s)` waits up to the bounded deadline.
  - Completed futures are collected into isolated local variables; any completed sibling result is always preserved.
  - Timed-out futures are canceled and replaced with isolated module-specific fallback (`timed_out=True`, `error_type="TimeoutError"`).
  - `finally: executor.shutdown(wait=False, cancel_futures=True)` ensures the return path never blocks on a hung worker thread.
  - Late worker completions cannot mutate the already-returned `EvaluationResult`.

---

## 4. Failure & Fallback Isolation Matrix

| Scenario | Preserved Live Results | Fallback Module(s) | `EvaluationResult.execution_mode` |
|---|---|---|---|
| All 3 LLM modules succeed | Profile, Strategist, Critic | None | `"gemini"` |
| `input_intelligence` fails | None | `input_intelligence` (+ any failing downstream module) | `"partial_fallback"` or `"deterministic_fallback"` |
| `strategist` fails or times out | Profile, `critic` | `strategist` | `"partial_fallback"` |
| `critic` fails or times out | Profile, `strategist` | `critic` | `"partial_fallback"` |
| Both `strategist` and `critic` fail | Profile | `strategist`, `critic` | `"partial_fallback"` |
| All 3 LLM modules fail / offline | Deterministic baseline | `input_intelligence`, `strategist`, `critic` | `"deterministic_fallback"` |
| `roadmap_generator` raises unexpectedly | Profile, Strategist, Critic, Decision | Minimal safe `Roadmap` | unchanged |

**Retry policy (per LLM module):**
- `LLMResponseError` (malformed JSON / schema mismatch): **max 1 retry** (`retry_count=1`) with corrective schema reminder, then module fallback.
- `LLMConfigurationError`, `LLMAuthenticationError`, `LLMRateLimitError`, `LLMModelNotFoundError`, `LLMNetworkError`, `LLMError`: **0 retries** (`retry_count=0`), immediate module fallback.

---

## 5. Key Pydantic v2 Contracts (`ekai_core/schemas.py`)

All models inherit from `_EKAIModel` (`extra="forbid"`, `str_strip_whitespace=True`).

- **`ProjectProfile`:** `raw_input`, `mode`, `category`, `domain`, `summary`, `problem_statement`, `proposed_solution`, `objectives`, `core_features`, `technologies`, `target_users`, `technical_constraints`, `resource_constraints`, `scope_summary`, `explicit_scope`, `is_coherent`, `stated_facts`, `inferred_assumptions`, `missing_information`, `ambiguities`, `contradictions`, `completeness_score` (`0–100`).
- **`CriterionScore`:** `name`, `score` (`0–100`), `raw_score` (`0–100 | None`), `is_cost_dimension`, `weight` (`0.0–1.0`), `rationale`, `facts`, `assumptions`.
- **`StrategistReport`:** 6 `CriterionScore` fields + `problem_solution_alignment`, `market_user_relevance`, `technical_approach`, `architecture_suitability`, `strategic_opportunities`, `recommended_next_steps`, `anti_patterns`, `is_commodity_clone`.
- **`RiskFinding` & `CriticReport`:** `overall_risk_score` (`0–100`), `risk_findings` (`category`, `description`, `severity`, `root_cause`), plus categorized lists (`strengths`, `security_concerns`, `architectural_risks`, `scalability_limitations`, `complexity_risks`, `dependency_risks`, `operational_risks`, `technical_weaknesses`, `missing_requirements`, `unrealistic_assumptions`, `potential_failures`, `strategic_improvements`).
- **`DecisionSummary`:** `overall_score`, `rating_band`, `verdict`, `confidence`, `confidence_score`, `risk_penalty`, `weighted_breakdown`, `cost_adjustments`, `calculation_explanation`.
- **`Roadmap`:** Preserves all 5 legacy `list[str]` fields (`suggested_tech_stack`, `development_milestones`, `implementation_stages`, `testing_strategy`, `future_improvements`) plus `verdict`, `summary`, `milestones: list[RoadmapMilestone]`, `validation_checkpoints`, `risk_mitigations`, `stop_or_reconsider_notes`.
- **`ModuleExecutionResult[TModel]`:** Application-constructed wrapper carrying `module_name`, `result`, `used_fallback`, `fallback_reason`, `error_type`, `retry_count`, `warnings`.
- **`ExecutionMetadata` & `ModuleExecutionMetadata`:** Per-module telemetry (`used_fallback`, `fallback_reason`, `error_type`, `retry_count`, `duration_ms`, `timed_out`, `warnings`) plus `total_duration_ms`, `concurrent_execution`, and aggregated `warnings`. `EvaluationResult.execution_mode` is the **single authoritative** execution-mode field.

---

## 6. Legacy Compatibility Adapters

- `ekai_core/strategist.py :: evaluate_idea(text)` preserves the 6-tuple contract `(verdict, viability, differentiation, resume_impact, do_next, avoid)` backed by `evaluate_idea_baseline()`.
- `ekai_core/critic.py :: critique_project(description)` preserves the 9-tuple contract `(overall, code_quality, architecture, domain_depth, documentation, confidence, strengths, weaknesses, suggestions)` backed by `critique_project_baseline()`.
- Both safely handle empty/whitespace input without raising `ValidationError`.
- `ekai_core/ai_explainer.py :: explain_decision(context)` remains intact and is invoked from `app.py` only when the user clicks **Generate Narrative Summary**.
