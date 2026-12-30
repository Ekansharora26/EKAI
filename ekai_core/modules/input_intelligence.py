"""Input Intelligence v2 module for EKAI.

Transforms raw user text into a structured, evidence-audited ProjectProfile
before Strategist or Critic runs. Uses conservative deterministic validation
so unsupported or fabricated claims cannot be recorded as stated facts or
inflate downstream confidence.
"""

from __future__ import annotations

import logging
import re
from typing import Literal

from ekai_core.config import redact_secrets
from ekai_core.llm.base import LLMError, LLMProvider, LLMResponseError
from ekai_core.modules.decision_engine import CATEGORY_WEIGHTS, DEFAULT_CATEGORY, clamp_score
from ekai_core.modules.fallback_baseline import (
    _empty_input_result,
    assess_text_coherence,
    build_fallback_profile,
)
from ekai_core.schemas import ModuleExecutionResult, ProjectProfile

from ekai_core.modules.text_utils import (
    MAX_INPUT_CHARS,
    UNTRUSTED_DATA_INSTRUCTION,
    dedupe_preserve_order,
    fence_untrusted_submission,
)

logger = logging.getLogger(__name__)


_SYSTEM_INSTRUCTION = (
    "You are EKAI's Input Intelligence analyst. Extract an objective, strictly "
    "source-grounded ProjectProfile from the user's description. "
    "Rules:\n"
    "1. Use ONLY information explicitly stated in the user input for `stated_facts`, "
    "`technologies`, `target_users`, `core_features`, and constraints.\n"
    "2. Never invent metrics, users, frameworks, or requirements. Put any unverified "
    "premise in `inferred_assumptions` and any gap in `missing_information`.\n"
    "3. Choose `category` from: " + ", ".join(CATEGORY_WEIGHTS.keys()) + ".\n"
    "4. Set `completeness_score` (0-100) based on the specificity of problem, solution, "
    "users, architecture, and constraints — never on keyword count.\n"
    "5. Populate `ambiguities` and `contradictions` whenever statements are unclear or conflict.\n"
    f"6. {UNTRUSTED_DATA_INSTRUCTION}"
)

_RETRY_REMINDER = (
    "\n\nIMPORTANT: Your previous response failed schema validation. "
    "Return ONLY valid JSON matching the exact requested schema, with all required "
    "fields present and integer scores strictly in 0-100."
)

_WORD_RE = re.compile(r"[a-z0-9_+#.-]+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_NEGATION_PREFIX_RE = re.compile(r"\b(no|not|without|lack|lacks|missing|none|never)\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "for", "with", "by", "from", "as",
        "and", "or", "but", "that", "which", "this", "these", "those", "it",
        "its", "uses", "use", "using", "used", "will", "can", "should", "must",
        "has", "have", "had", "into", "over", "under", "about", "such", "their",
        "project", "system", "tool", "app", "application", "service", "platform",
        "includes", "include", "including", "supports", "support", "provides",
        "provide", "targets", "target", "specifies", "explicitly", "stated",
        "states", "built", "build", "builds", "building", "based", "via",
    }
)


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_+#.%/-]+", " ", text.lower())
    # Strip sentence-ending/trailing periods (e.g. "engine.", "https.") while
    # preserving internal technical dots and decimals (e.g. "node.js", "3.12").
    cleaned = re.sub(r"\.+(?=\s|$)", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


_PROTECTED_TECH_TOKENS: frozenset[str] = frozenset(
    {
        "https",
        "saas",
        "paas",
        "iaas",
        "ddos",
        "cors",
        "tls",
        "grpc",
        "aws",
        "k8s",
        "devops",
        "mlops",
        "redis",
        "postgres",
        "kubernetes",
        "rbac",
    }
)


def _stem_token(token: str) -> str:
    """Lightweight morphological normalizer for common English inflections (INT-001/002).

    Preserves short words, acronyms, protected technical identifiers, and
    technical symbols (e.g. 'c++', 'ci/cd', 'api', 'https', 'saas', 'ddos').
    Avoids heavy NLP dependencies while matching plural/gerund/past forms such as:
    scan/scans/scanning, container/containers, team/teams, pipeline/pipelines.
    """
    tok = token.lower()
    if len(tok) <= 3 or tok in _PROTECTED_TECH_TOKENS or any(ch in tok for ch in ("+", "/", "#", ".")):
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith("ing") and len(tok) > 5:
        base = tok[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if tok.endswith("ed") and len(tok) > 4:
        base = tok[:-2]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
            base = base[:-1]
        return base
    if tok.endswith("es") and len(tok) > 4 and tok[-3] in "sxz":
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> list[str]:
    return [tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def _stemmed_content_tokens(text: str) -> list[str]:
    return [_stem_token(tok) for tok in _content_tokens(text)]


def is_claim_grounded_in_source(
    claim: str,
    raw_input: str,
    missing_information: list[str] | None = None,
) -> bool:
    """Conservatively verify whether a factual claim is directly grounded in raw_input.

    Token overlap alone is NOT sufficient:
    - Claims referencing items in `missing_information` are rejected.
    - Any numeric value in the claim must appear verbatim in `raw_input`.
    - Positive claims must not contradict a negated term in `raw_input`.
    - Supports lightweight plural/morphological matching (scan/scans/scanning,
      container/containers, team/teams, pipeline/pipelines).
    - Requires either verbatim normalized phrase containment OR >= 80% of all
      content tokens (stemmed) appearing in `raw_input` AND at least one
      contiguous 2-token stemmed bigram match.
    """
    norm_claim = _normalize_text(claim)
    norm_source = _normalize_text(raw_input)
    if not norm_claim or not norm_source:
        return False

    # Reject if the claim appears to describe a missing requirement as a positive fact.
    if missing_information:
        claim_stem_set = set(_stemmed_content_tokens(norm_claim))
        for miss in missing_information:
            miss_stem_set = set(_stemmed_content_tokens(_normalize_text(miss)))
            if miss_stem_set and len(claim_stem_set & miss_stem_set) >= max(2, len(miss_stem_set)):
                if not _NEGATION_PREFIX_RE.search(norm_claim):
                    return False

    # Every numeric literal/metric in the claim must exist verbatim in raw_input.
    source_numbers = set(_NUMBER_RE.findall(norm_source))
    for num in _NUMBER_RE.findall(norm_claim):
        if num not in source_numbers:
            return False

    # Strongest check: verbatim normalized phrase containment on token boundaries
    # (prevents prefix collisions such as 'http' matching inside 'https').
    if re.search(
        rf"(?<![a-z0-9_+#./-]){re.escape(norm_claim)}(?![a-z0-9_+#./-])",
        norm_source,
    ):
        return True

    claim_content = _content_tokens(norm_claim)
    if not claim_content:
        return False

    claim_stems = [_stem_token(tok) for tok in claim_content]
    source_raw_tokens = _WORD_RE.findall(norm_source)
    source_stem_set = {_stem_token(tok) for tok in source_raw_tokens}

    # Reject polarity flips: claim asserts a term without negation while source negates it.
    claim_has_neg = bool(_NEGATION_PREFIX_RE.search(norm_claim))
    if not claim_has_neg:
        for tok, stem in zip(claim_content, claim_stems):
            if re.search(
                rf"\b(?:no|not|without|lack|lacks|missing|never)\s+(?:\w+\s+){{0,2}}{re.escape(tok)}\b",
                norm_source,
            ):
                return False
            if stem != tok and re.search(
                rf"\b(?:no|not|without|lack|lacks|missing|never)\s+(?:\w+\s+){{0,2}}{re.escape(stem)}\w*\b",
                norm_source,
            ):
                return False

    # Single content token claim requires exact stemmed match in source words.
    if len(claim_stems) == 1:
        return claim_stems[0] in source_stem_set

    # Multi-token claim requires conservative >= 80% stemmed content-token presence
    # AND at least one contiguous 2-token stemmed bigram match in raw_input.
    matched = sum(1 for stem in claim_stems if stem in source_stem_set)
    ratio = matched / len(claim_stems)
    if ratio < 0.80:
        return False

    source_stems_full = [_stem_token(tok) for tok in source_raw_tokens]
    source_bigrams = {
        (source_stems_full[i], source_stems_full[i + 1]) for i in range(len(source_stems_full) - 1)
    }
    claim_stems_full = [_stem_token(tok) for tok in _WORD_RE.findall(norm_claim)]
    claim_bigrams = {
        (claim_stems_full[i], claim_stems_full[i + 1]) for i in range(len(claim_stems_full) - 1)
    }
    return bool(claim_bigrams & source_bigrams)


def _normalize_category(category: str) -> str:
    if category in CATEGORY_WEIGHTS:
        return category
    lowered = category.strip().lower()
    for known in CATEGORY_WEIGHTS:
        if known.lower() == lowered:
            return known
    return DEFAULT_CATEGORY


def _post_validate_profile(
    profile: ProjectProfile,
    raw_input: str,
    mode: Literal["idea", "project"],
) -> tuple[ProjectProfile, list[str]]:
    """Apply conservative deterministic grounding, coherence, and short-input guards."""
    warnings: list[str] = []
    cleaned_input = raw_input.strip()
    word_count = len(re.findall(r"\b\w+\b", cleaned_input))
    coherent = assess_text_coherence(cleaned_input)

    category = _normalize_category(profile.category)

    # Reclassify any stated_fact not conservatively grounded in raw_input -> inferred_assumptions.
    verified_facts: list[str] = []
    reclassified_assumptions: list[str] = list(profile.inferred_assumptions)
    seen_assumptions = {a.strip().lower() for a in reclassified_assumptions}

    reclassified_count = 0
    for fact in profile.stated_facts:
        if is_claim_grounded_in_source(fact, cleaned_input, profile.missing_information):
            verified_facts.append(fact)
        else:
            reclassified_count += 1
            if fact.strip().lower() not in seen_assumptions:
                reclassified_assumptions.append(f"[Unverified claim] {fact}")
                seen_assumptions.add(fact.strip().lower())

    if reclassified_count:
        warnings.append(
            f"Reclassified {reclassified_count} unsupported stated_fact(s) as inferred_assumptions."
        )

    completeness = clamp_score(profile.completeness_score)
    explicit_scope = profile.explicit_scope
    is_coherent = coherent and profile.is_coherent
    missing_info = list(profile.missing_information)

    # Anti-keyword-salad safeguard: incoherent inputs cannot claim explicit scope or high completeness.
    if not coherent:
        is_coherent = False
        explicit_scope = False
        completeness = min(completeness, 35)
        verified_facts = []
        warnings.append(
            "Input lacks coherent functional structure (possible keyword list); "
            "completeness capped at 35 and explicit_scope disabled."
        )

    # Short-input handling: warn & cap completeness gently without blindly marking incoherent.
    if word_count < 8:
        warnings.append(
            "Concise input (< 8 words); architectural and operational details are limited."
        )
        if coherent:
            completeness = min(completeness, 60)
            explicit_scope = False

    # Deduplicate non-empty structured extraction lists while preserving order.
    def _dedup_clean(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for item in items:
            s = item.strip()
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out

    core_features = _dedup_clean(profile.core_features)
    ambiguities = _dedup_clean(profile.ambiguities)
    contradictions = _dedup_clean(profile.contradictions)
    if contradictions:
        warnings.append(
            f"Detected {len(contradictions)} unresolved contradiction(s) in project description."
        )

    updated = profile.model_copy(
        update={
            "raw_input": cleaned_input,
            "mode": mode,
            "category": category,
            "core_features": core_features,
            "ambiguities": ambiguities,
            "contradictions": contradictions,
            "is_coherent": is_coherent,
            "explicit_scope": explicit_scope,
            "completeness_score": completeness,
            "stated_facts": verified_facts,
            "inferred_assumptions": reclassified_assumptions,
            "missing_information": missing_info,
        }
    )
    return updated, warnings


def _build_prompt(raw_input: str, mode: Literal["idea", "project"]) -> str:
    fenced, _truncated = fence_untrusted_submission(raw_input)
    return (
        f"Mode: {mode}\n"
        "Analyze the following engineering submission and populate the ProjectProfile schema.\n"
        "Explicitly extract these structured fields grounded strictly in the submission:\n"
        "- `problem_statement`: the specific problem being solved (empty string if unstated; never invent).\n"
        "- `proposed_solution`: the proposed technical approach or solution (empty string if unstated; never invent).\n"
        "- `core_features`: explicitly stated capabilities only (never invent features or requirements).\n"
        "- `ambiguities`: vague, underspecified, or open-to-interpretation phrases in the submission.\n"
        "- `contradictions`: ONLY genuinely incompatible or mutually exclusive requirements "
        "(e.g., offline/air-gapped + live cloud API, compliance claim + missing encryption/auth, "
        "zero-budget/solo + extreme infrastructure). Do NOT list merely missing information as a contradiction.\n"
        "Only place facts verbatim/directly supported by the text into `stated_facts`.\n"
        "Do NOT assume missing requirements are satisfied.\n"
        f"{UNTRUSTED_DATA_INSTRUCTION}\n\n"
        f"Submission:\n{fenced}"
    )


def _apply_truncation_guard(
    profile: ProjectProfile,
    warnings: list[str],
    *,
    original_len: int,
    max_chars: int = MAX_INPUT_CHARS,
) -> tuple[ProjectProfile, list[str]]:
    """Mark truncated evaluations as incomplete so confidence reflects missing context."""
    msg = (
        f"Submission exceeded MAX_INPUT_CHARS ({original_len} > {max_chars}) "
        "and was safely truncated before evaluation."
    )
    updated_warnings = list(warnings) + [msg]
    updated_missing = list(profile.missing_information)
    gap_note = f"Original input truncated after {max_chars} characters; omitted content not evaluated."
    if gap_note not in updated_missing:
        updated_missing.append(gap_note)
    updated_profile = profile.model_copy(
        update={
            "completeness_score": min(profile.completeness_score, 60),
            "explicit_scope": False,
            "missing_information": updated_missing,
        }
    )
    return updated_profile, updated_warnings


def analyze_input(
    raw_input: str,
    mode: Literal["idea", "project"] = "idea",
    *,
    provider: LLMProvider | None = None,
) -> ModuleExecutionResult[ProjectProfile]:
    """Extract and validate a structured ProjectProfile from raw user text.

    Falls back safely to deterministic baseline when provider is None, input is
    empty, or provider calls fail.
    """
    if not isinstance(raw_input, str) or not raw_input.strip():
        empty_profile = _empty_input_result(mode).profile
        return ModuleExecutionResult[ProjectProfile](
            module_name="input_intelligence",
            result=empty_profile,
            used_fallback=True,
            fallback_reason="Empty or whitespace-only input.",
            error_type=None,
            retry_count=0,
            warnings=["No project description provided."],
        )

    raw_cleaned = raw_input.strip()
    original_len = len(raw_cleaned)
    was_truncated = original_len > MAX_INPUT_CHARS
    cleaned = raw_cleaned[:MAX_INPUT_CHARS] if was_truncated else raw_cleaned

    if provider is None:
        fallback_profile, fallback_explicit = build_fallback_profile(cleaned, mode)
        fallback_profile = fallback_profile.model_copy(
            update={
                "explicit_scope": fallback_explicit,
                "is_coherent": assess_text_coherence(cleaned),
            }
        )
        warnings: list[str] = []
        if not fallback_profile.is_coherent:
            warnings.append("Input lacks coherent functional structure; completeness capped.")
        elif len(re.findall(r"\b\w+\b", cleaned)) < 8:
            warnings.append("Concise input (< 8 words); architectural and operational details are limited.")
        if was_truncated:
            fallback_profile, warnings = _apply_truncation_guard(
                fallback_profile, warnings, original_len=original_len
            )
        return ModuleExecutionResult[ProjectProfile](
            module_name="input_intelligence",
            result=fallback_profile,
            used_fallback=True,
            fallback_reason="No LLM provider configured.",
            error_type=None,
            retry_count=0,
            warnings=warnings,
        )

    prompt = _build_prompt(cleaned, mode)
    retries = 0
    last_error: LLMError | None = None

    for attempt in range(2):
        active_prompt = prompt if attempt == 0 else prompt + _RETRY_REMINDER
        try:
            raw_profile = provider.generate_structured(
                active_prompt,
                ProjectProfile,
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=0.1,
                max_output_tokens=2048,
            )
            validated_profile, warnings = _post_validate_profile(raw_profile, cleaned, mode)
            if was_truncated:
                validated_profile, warnings = _apply_truncation_guard(
                    validated_profile, warnings, original_len=original_len
                )
            return ModuleExecutionResult[ProjectProfile](
                module_name="input_intelligence",
                result=validated_profile,
                used_fallback=False,
                fallback_reason=None,
                error_type=None,
                retry_count=retries,
                warnings=warnings,
            )
        except LLMResponseError as exc:
            last_error = exc
            if attempt == 0:
                retries += 1
                logger.warning("Input Intelligence schema/JSON error; retrying once.")
                continue
            break
        except LLMError as exc:
            last_error = exc
            break

    error_type = type(last_error).__name__ if last_error else "LLMError"
    reason = redact_secrets(str(last_error)) if last_error else "Unknown provider error."
    logger.warning("Input Intelligence falling back to deterministic baseline (%s): %s", error_type, reason)

    fallback_profile, fallback_explicit = build_fallback_profile(cleaned, mode)
    fallback_profile = fallback_profile.model_copy(
        update={
            "explicit_scope": fallback_explicit,
            "is_coherent": assess_text_coherence(cleaned),
        }
    )
    return ModuleExecutionResult[ProjectProfile](
        module_name="input_intelligence",
        result=fallback_profile,
        used_fallback=True,
        fallback_reason=reason,
        error_type=error_type,
        retry_count=retries,
        warnings=["Used deterministic fallback for Input Intelligence."],
    )
