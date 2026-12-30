# EKAI v2.0 Scoring Framework

Every formula, weight, threshold, and rule below mirrors [`ekai_core/modules/decision_engine.py`](../ekai_core/modules/decision_engine.py) verbatim.

---

## 1. Six Evaluation Dimensions (`0–100`, Higher = Better)

| Dimension | Field | Type | Normalization |
|---|---|---|---|
| Technical Feasibility | `technical_feasibility` | Benefit | Direct (`0–100`) |
| Innovation | `innovation` | Benefit | Direct (`0–100`) |
| Implementation Complexity | `implementation_complexity` | **Cost (Inverted)** | `score = 100 - raw_score` |
| Scalability | `scalability` | Benefit | Direct (`0–100`) |
| Practical Usefulness | `practical_usefulness` | Benefit | Direct (`0–100`) |
| Resource Requirements | `resource_requirements` | **Cost (Inverted)** | `score = 100 - raw_score` |

For cost dimensions, `raw_score` (`0` = minimal burden, `100` = prohibitive burden) is preserved on `CriterionScore.raw_score` and recorded alongside `normalized_favorability` in `DecisionSummary.cost_adjustments`.

---

## 2. Category Weight Matrix (`CATEGORY_WEIGHTS`)

Every row sums to `1.00`. Unknown categories fall back to `General Software Engineering`.

| Category | Tech. Feasibility | Innovation | Impl. Complexity (Inv.) | Scalability | Practical Usefulness | Resource Req. (Inv.) | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| `AI/ML` | 0.20 | 0.18 | 0.12 | 0.15 | 0.20 | 0.15 | 1.00 |
| `Web Development` | 0.18 | 0.12 | 0.15 | 0.18 | 0.25 | 0.12 | 1.00 |
| `Mobile Development` | 0.18 | 0.12 | 0.16 | 0.14 | 0.26 | 0.14 | 1.00 |
| `Cybersecurity` | 0.22 | 0.14 | 0.14 | 0.14 | 0.24 | 0.12 | 1.00 |
| `DevOps / Cloud` | 0.20 | 0.10 | 0.15 | 0.23 | 0.22 | 0.10 | 1.00 |
| `Systems Engineering` | 0.22 | 0.14 | 0.16 | 0.20 | 0.18 | 0.10 | 1.00 |
| `Data Engineering` | 0.20 | 0.10 | 0.14 | 0.24 | 0.22 | 0.10 | 1.00 |
| `General Software Engineering` | 0.20 | 0.15 | 0.15 | 0.15 | 0.22 | 0.13 | 1.00 |

---

## 3. Overall Score, Risk Penalty & Rating Bands

```text
weighted_breakdown[dim] = round(weight[dim] * favorability_score[dim], 2)
base_score              = sum(weighted_breakdown.values())
risk_penalty            = round(DEFAULT_RISK_PENALTY_WEIGHT * overall_risk_score, 2)
overall_score           = clamp(round(base_score - risk_penalty), 0, 100)
```

- `DEFAULT_RISK_PENALTY_WEIGHT = 0.15` (initial configurable heuristic parameter, centralized in `DecisionEngine`; not an empirically validated constant).
- Rating bands (`compute_rating_band`):
  - **`Strong`:** `80–100`
  - **`Adequate`:** `60–79`
  - **`Weak`:** `0–59`

---

## 4. Risk Calculation (`compute_overall_risk_score`)

Severity weights (`_SEVERITY_WEIGHTS`):
- `critical`: `32`
- `high`: `22`
- `medium`: `12`
- `low`: `6`

Rules:
1. Merges **both** structured `CriticReport.risk_findings` and legacy string buckets so no risk is dropped when the other representation is populated (`INT-009`).
2. Deduplicates by normalized `root_cause`, exact description, or conservative canonical root-cause alias (`no_tests`, `no_docs`, `no_modularity`, `missing_auth`, `no_persistence`, `underspecified_scope`). When a legacy item matches a structured finding, the structured finding's explicit severity is preserved unless the legacy text triggers `_CRITICAL_TEXT_RE`.
3. Concrete legacy buckets carry full weights (`security_concerns`: `20`, `potential_failures`: `14`, `architectural_risks`: `14`, `technical_weaknesses`: `10`). Non-critical information gaps are capped separately (`missing_requirements`: `4` each, max `12`; `unrealistic_assumptions`: `5` each, max `10`) so incomplete input does not become a fake critical risk.
4. Critical-keyword escalation to `32` (non-offsettable) applies to `sql injection`, `plaintext`, `hardcoded secret`, `rce`, `remote code execution`, `xss`, `csrf`, `unauthenticated`, `data loss`, and `credential leak` in any bucket.
5. **Non-offsettable rule:** `mitigation_credit = min(12, len(critic.strengths) * 4)` applies **only** to offsettable items (`architecture`, `weakness`, `assumption`, `missing_requirement` below critical). `security`, `failure`, and `critical` findings are **never** offset by generic strengths.
6. `overall_risk_score = clamp(non_offsettable_risk + max(0, offsettable_risk - mitigation_credit), 0, 100)`.

---

## 5. Verdict Rules (`DecisionEngine.determine_verdict`)

Evaluated strictly in priority order (**`KILL` → `BUILD` → `PIVOT`**) so contradictory verdicts cannot occur:

```text
has_sufficient_evidence = (completeness_score >= 50) and (stated_facts_count >= 3 or explicit_scope)
```

1. **`KILL`** if any of:
   - `technical_feasibility < 30`
   - `practical_usefulness < 30`
   - `overall_risk_score >= 85`
   - `overall_score < 45 and has_sufficient_evidence`
   - `is_commodity_clone and has_sufficient_evidence and innovation < 35 and practical_usefulness < 40`
2. **`BUILD`** if all of:
   - `overall_score >= 70`
   - `technical_feasibility >= 55`
   - `practical_usefulness >= 55`
   - `overall_risk_score < 75`
3. **`PIVOT`** otherwise (includes underspecified or keyword-salad inputs with `overall_score < 45` and insufficient evidence).

---

## 6. Confidence Calculation (`DecisionEngine.calculate_confidence`)

Independent of project quality:

```text
c_comp = clamp(profile.completeness_score, 0, 100)
c_evid = 20 if (facts + assumptions == 0) else clamp(round(100 * facts / (facts + assumptions)), 0, 100)
c_miss = max(0, 100 - 15 * len(profile.missing_information))

c_cons = 100
if strategist.technical_feasibility.score >= 80 and critic.overall_risk_score >= 75:
    c_cons -= 40
if overall_score >= 75 and c_comp < 35:
    c_cons -= 25
contradiction_count = sum(1 for item in profile.contradictions if item.strip())
if contradiction_count > 0:
    c_cons -= min(60, contradiction_count * 20)
c_cons = clamp(c_cons, 0, 100)

confidence_score = clamp(round(0.40 * c_comp + 0.30 * c_evid + 0.20 * c_miss + 0.10 * c_cons), 0, 100)
```

Bands: `High` (`>= 75`), `Medium` (`50–74`), `Low` (`< 50`).

---

## 7. Deterministic Evidence & Category Safeguards

- **Word-boundary & negation matching:** Prevents `"email"` → AI and `"html"`/`"yaml"`/`"toml"` → ML false positives; checks a 3-token lookbehind negation window (`no`, `not`, `without`, `lack`, `lacks`, `missing`, etc.).
- **Conservative fact grounding (`is_claim_grounded_in_source`):** Token overlap alone is rejected. Claims must match on token boundaries **or** have `>= 80%` stemmed content-token overlap plus a contiguous 2-token stemmed bigram match, verbatim numeric/metric values, no polarity flip, and no collision with `missing_information`. Trailing sentence periods are stripped while preserving internal technical dots/decimals (`node.js`, `3.12`). Protected technical tokens (`https`, `saas`, `paas`, `iaas`, `ddos`, `cors`, `tls`, `grpc`, `aws`, `k8s`, etc.) bypass generic stemming.
- **Anchored rubrics & domain-specific critic checks:** `strategist.py` supplies 0–100 behavioral anchors (`EVALUATION_RUBRIC_ANCHORS`); `critic.py` injects category-specific adversarial checklists (`DOMAIN_ADVERSARIAL_CHECKLISTS`) with defensive-tool false-positive protection.
- **Deterministic security & contradiction detectors (`fallback_baseline.py`):** Detects prose critical vulnerabilities (`plaintext_credentials`, `sql_injection`, `zero_auth`, `no_encryption`, `hardcoded_secrets`, `rce`, `unauthenticated_access`) while skipping defensive-tool phrasing (`scanner`/`detector`/`analyzer`/`linter` before `for`, or defensive verbs/nouns). Populates `ProjectProfile.contradictions` for offline/cloud, zero-budget/extreme-infra, and compliance/missing-security conflicts.
- **Coherence & short-input guards:** Keyword-salad inputs fail `assess_text_coherence()` and are capped at `completeness_score <= 35`, `explicit_scope=False`, `stated_facts=[]`. Concise meaningful inputs (`< 8` words) stay coherent with a warning and `completeness_score <= 60`.
- **Weighted category tie-breaking:** Strong anchors (`3`) outweigh secondary terms (`2`); requires score `>= 2` for a specialized category; ties break by `CATEGORY_PRECEDENCE` (`Cybersecurity` > `Systems Engineering` > `DevOps / Cloud` > `Data Engineering` > `AI/ML` > `Mobile Development` > `Web Development`), falling back to `General Software Engineering`.
