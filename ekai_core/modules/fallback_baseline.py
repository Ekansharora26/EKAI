"""Clean deterministic fallback baseline for EKAI v2.0.

Replaces fragile substring checks with word-boundary matching, negation-window
guards, coherence-checked evidence/scope extraction, weighted category
classification, deduplicated severity-aware risk findings, and safe empty-input
handling.
"""

from __future__ import annotations

import re
from typing import Literal

from ekai_core.modules.decision_engine import (
    DEFAULT_CATEGORY,
    DecisionEngine,
    clamp_score,
    compute_overall_risk_score,
)
from ekai_core.schemas import (
    CriterionScore,
    CriticReport,
    EvaluationResult,
    ProjectProfile,
    RiskFinding,
    StrategistReport,
)

_NEGATION_WORDS = frozenset(
    {"no", "not", "without", "lack", "lacks", "lacking", "missing", "never", "neither", "nor", "zero"}
)

# Defensive-tool framing around a security term means the tool inspects/prevents
# that vulnerability rather than introducing it.
_DEFENSIVE_BEFORE_RE = re.compile(
    r"\b(?:detects?|detecting|scans?|scanning|analyzes?|analyzing|finds?|finding|"
    r"flags?|flagging|parses?|parsing|checks?|checking|monitors?|monitoring|"
    r"prevents?|preventing|blocks?|blocking|mitigates?|mitigating|stops?|stopping|"
    r"protects?\s+against|guards?\s+against|audits?|auditing|remediates?|remediating|"
    r"patches?|patching|fixes?|fixing|eliminates?|eliminating|tests?\s+for|"
    r"(?:scanner|detector|analyzer|linter|checker|prevention|mitigation|protection|guard|audit)\s+for)\b",
    re.IGNORECASE,
)
_DEFENSIVE_AFTER_RE = re.compile(
    r"^\s*(?:\w+\s+){0,2}(?:scanner|detector|analyzer|linter|checker|prevention|"
    r"mitigation|protection|defense|guard|firewall|waf|audit(?:ing)?|remediation|test(?:ing|s)?)\b",
    re.IGNORECASE,
)

# Prose-level critical security vulnerability patterns: (root_cause, regex, description).
_PROSE_SECURITY_RISK_PATTERNS: tuple[tuple[str, str, str], ...] = (
    (
        "plaintext_credentials",
        r"\bplaintext\s+(?:passwords?|credentials?|secrets?|api\s+keys?|tokens?|medical\s+records?|records?|pii|data)\b",
        "Stores sensitive credentials or records in plaintext without hashing or encryption.",
    ),
    (
        "sql_injection",
        r"\bsql\s+injection\b|\braw\s+sql\s+string\s+concatenation\b",
        "SQL injection exposure (e.g., raw SQL string concatenation).",
    ),
    (
        "zero_auth",
        r"\b(?:zero[- ]auth|no[- ]auth|no\s+auth(?:entication|orization)|without\s+auth(?:entication|orization))\b",
        "Explicitly lacks authentication or authorization controls.",
    ),
    (
        "no_encryption",
        r"\b(?:no\s+encryption|without\s+encryption|unencrypted)\b",
        "Sensitive data is explicitly stored or transmitted without encryption.",
    ),
    (
        "hardcoded_secrets",
        r"\b(?:hard[- ]?coded\s+(?:secrets?|credentials?|passwords?|api\s+keys?|tokens?))\b",
        "Contains hardcoded secrets, passwords, or API credentials.",
    ),
    (
        "rce",
        r"\b(?:rce|remote\s+code\s+execution)\b",
        "Remote code execution (RCE) exposure detected.",
    ),
    (
        "unauthenticated_access",
        r"\b(?:unauthenticated(?:\s+access|\s+endpoint|\s+api|\s+admin)?|public\s+admin\s+panel)\b",
        "Allows unauthenticated or public administrative access.",
    ),
)

_OFFLINE_CUE_RE = re.compile(
    r"\b(?:100%\s+offline|offline[- ]only|air[- ]gapped|zero\s+network(?:\s+access)?|no\s+internet(?:\s+access)?)\b",
    re.IGNORECASE,
)
_CLOUD_API_CUE_RE = re.compile(
    r"\b(?:live\s+cloud(?:\s+\w+){0,2}\s+api|cloud\s+llm\s+api|remote\s+cloud\s+api|external\s+cloud\s+api|calls?\s+a\s+live\s+cloud)\b",
    re.IGNORECASE,
)
_LOW_RESOURCE_CUE_RE = re.compile(
    r"\b(?:zero[- ]budget|no\s+budget|\$0\s+budget|solo\s+(?:developer|student|founder|weekend)|single\s+laptop)\b",
    re.IGNORECASE,
)
_EXTREME_INFRA_CUE_RE = re.compile(
    r"\b(?:70b\s+(?:foundation\s+)?model|foundation\s+model\s+from\s+scratch|gpu\s+cluster|global\s+autonomous|radar\s+infrastructure|real-time\s+multiplayer\s+3d\s+physics\s+mmo)\b",
    re.IGNORECASE,
)
_COMPLIANCE_CLAIM_RE = re.compile(
    r"\b(?:hipaa|pci[- ]dss|soc\s*2|gdpr|iso\s*27001|fedramp)\s+(?:compliance|compliant)\b|\bfull\s+compliance\b",
    re.IGNORECASE,
)
_MISSING_SECURITY_CONTROL_RE = re.compile(
    r"\b(?:zero[- ]auth|no[- ]auth|unauthenticated|no\s+auth(?:entication|orization)|no\s+encryption|unencrypted|plaintext|no\s+audit(?:\s+logging)?)\b",
    re.IGNORECASE,
)


def _is_defensive_mention(text: str, start: int, end: int) -> bool:
    """Return True if a security term appears in a defensive tool context."""
    # Inspect the clause immediately preceding the match (back to sentence/comma boundary).
    clause_start = max(
        text.rfind(".", 0, start),
        text.rfind(";", 0, start),
        text.rfind(",", 0, start),
        start - 80,
    )
    before = text[max(0, clause_start + 1) : start]
    after = text[end : min(len(text), end + 40)]
    if _DEFENSIVE_BEFORE_RE.search(before):
        return True
    if _DEFENSIVE_AFTER_RE.search(after):
        return True
    return False


def detect_prose_security_risks(text: str) -> list[tuple[str, str, str]]:
    """Detect concrete critical security vulnerabilities described in prose.

    Skips mentions framed as defensive scanners, detectors, analyzers, or
    prevention tools. Returns list of (root_cause, severity, description).
    """
    findings: list[tuple[str, str, str]] = []
    seen_roots: set[str] = set()
    for root_cause, pattern, description in _PROSE_SECURITY_RISK_PATTERNS:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if _is_defensive_mention(text, match.start(), match.end()):
                continue
            if root_cause not in seen_roots:
                seen_roots.add(root_cause)
                findings.append((root_cause, "critical", description))
            break
    return findings


_SINGLE_DEVICE_CUE_RE = re.compile(
    r"\b(?:single[- ]device|single[- ]node|embedded|standalone\s+desktop|offline\s+desktop)\b",
    re.IGNORECASE,
)
_INFINITE_DISTRIBUTED_CUE_RE = re.compile(
    r"\b(?:infinite|unlimited)\s+(?:(?:horizontal|distributed|elastic|kubernetes)\s+){0,3}scal(?:ing|ability)\b|"
    r"\binfinite\s+distributed\s+kubernetes\b",
    re.IGNORECASE,
)
_IMPLAUSIBLE_ABSOLUTE_RE = re.compile(
    r"\b(?:0\s*ms\s+latency|zero[- ]latency|100%\s+uptime|99\.9999+%\s+uptime|"
    r"100%\s+accuracy(?:\s+guaranteed)?|100%\s+lossless\s+compression\s+of\s+arbitrary|"
    r"lossless\s+compression\s+of\s+arbitrary\s+already[- ]compressed)\b",
    re.IGNORECASE,
)


def detect_contradictions(text: str) -> list[str]:
    """Deterministically detect explicit contradictions and impossible claims."""
    contradictions: list[str] = []
    if _OFFLINE_CUE_RE.search(text) and _CLOUD_API_CUE_RE.search(text):
        contradictions.append(
            "Offline or air-gapped requirement conflicts with calling a live cloud API."
        )
    if _LOW_RESOURCE_CUE_RE.search(text) and _EXTREME_INFRA_CUE_RE.search(text):
        contradictions.append(
            "Zero-budget, solo, or single-laptop scope conflicts with extreme infrastructure or compute requirements."
        )
    if _COMPLIANCE_CLAIM_RE.search(text) and _MISSING_SECURITY_CONTROL_RE.search(text):
        contradictions.append(
            "Regulatory compliance claim conflicts with explicitly missing core security or audit controls."
        )
    if _SINGLE_DEVICE_CUE_RE.search(text) and _INFINITE_DISTRIBUTED_CUE_RE.search(text):
        contradictions.append(
            "Single-device, local, or embedded architecture conflicts with unlimited distributed scalability claims."
        )
    if _IMPLAUSIBLE_ABSOLUTE_RE.search(text):
        contradictions.append(
            "Contains physically implausible or unqualified absolute guarantee (e.g., 0ms latency, 100% uptime/accuracy, or lossless random compression)."
        )
    return contradictions

# Fixed tie-breaking precedence when two categories tie on weighted score.
CATEGORY_PRECEDENCE: tuple[str, ...] = (
    "Cybersecurity",
    "Systems Engineering",
    "DevOps / Cloud",
    "Data Engineering",
    "AI/ML",
    "Mobile Development",
    "Web Development",
)

# Weighted category indicators: (regex_pattern, weight).
# Strong domain anchors carry weight 3; secondary indicators carry weight 2.
# Ambiguous standalone terms ("memory", "parser", "systems") are contextualized
# so incidental mentions do not misclassify other domains.
_CATEGORY_WEIGHTED_PATTERNS: dict[str, tuple[tuple[str, int], ...]] = {
    "Cybersecurity": (
        (r"\bcybersecurity\b", 3),
        (r"\bcve\b", 3),
        (r"\bowasp\b", 3),
        (r"\bsarif\b", 3),
        (r"\bpentest(?:ing)?\b", 3),
        (r"\bvulnerability\b", 3),
        (r"\bsql\s+injection\b", 3),
        (r"\bplaintext\s+(?:passwords?|credentials?)\b", 3),
        (r"\bsecurity\b", 2),
        (r"\bsecrets?\b", 2),
        (r"\bencryption\b", 2),
        (r"\brbac\b", 2),
        (r"\baudit(?:or|ing)?\b", 2),
    ),
    "Systems Engineering": (
        (r"\bsystems?\s+(?:engineering|programming|software)\b", 3),
        (r"\boperating\s+system\b", 3),
        (r"\bkernel\b", 3),
        (r"\bcompiler\b", 3),
        (r"\bembedded\b", 3),
        (r"\bmemory\s+(?:allocator|management|safety|leak)\b", 3),
        (r"\bsyscall\b|\bposix\b", 3),
        (r"\brust\b|\bc\+\+\b", 2),
        (r"\bconcurrency\b|\block-free\b|\bdaemon\b", 2),
        (r"\bparser\s+generator\b|\bbytecode\b", 2),
    ),
    "DevOps / Cloud": (
        (r"\bdevops\b", 3),
        (r"\bkubernetes\b|\bk8s\b", 3),
        (r"\bdocker(?:file|files|-compose)?\b", 3),
        (r"\bterraform\b", 3),
        (r"\bci/cd\b|\bgithub actions\b", 3),
        (r"\bhelm\b", 3),
        (r"\bcloud\b|\bmonitoring\b|\bobservability\b", 2),
        (r"\bdeploy(?:ment)?\b|\bcluster\b", 2),
    ),
    "Data Engineering": (
        (r"\bdata engineering\b", 3),
        (r"\betl\b|\belt\b", 3),
        (r"\bspark\b|\bairflow\b|\bdbt\b|\bkafka\b", 3),
        (r"\bdata pipeline\b|\bwarehouse\b", 3),
        (r"\bsql\b|\bstreaming\b", 2),
    ),
    "AI/ML": (
        (r"\bartificial intelligence\b|\bmachine learning\b|\bdeep learning\b", 3),
        (r"\bpytorch\b|\btensorflow\b|\bscikit-learn\b", 3),
        (r"\bneural network\b", 3),
        (r"\bllm\b|\brag\b", 3),
        (r"\bai\b|\bml\b", 2),
        (r"\bagent(?:ic)?\b|\bchatbot\b", 2),
    ),
    "Mobile Development": (
        (r"\bmobile\s+(?:app|development)\b|\bandroid\b|\bios\b", 3),
        (r"\bflutter\b|\breact native\b", 3),
        (r"\bswift\b|\bkotlin\b", 2),
    ),
    "Web Development": (
        (r"\bweb\s+(?:app|application|dashboard|development|service)\b", 3),
        (r"\bfastapi\b|\bdjango\b|\bflask\b", 3),
        (r"\breact\b|\bnext\.?js\b", 3),
        (r"\bfrontend\b|\bbackend\b|\brest api\b|\bgraphql\b", 2),
        (r"\bhtml\b|\bcss\b|\bweb\b", 2),
    ),
}

_TECH_CATALOG: tuple[tuple[str, str], ...] = (
    ("Python", r"\bpython\b"),
    ("TypeScript", r"\btypescript\b"),
    ("JavaScript", r"\bjavascript\b"),
    ("Rust", r"\brust\b"),
    ("Go", r"\bgolang\b"),
    ("Docker", r"\bdocker(?:file|-compose)?\b"),
    ("Kubernetes", r"\bkubernetes\b|\bk8s\b"),
    ("CI/CD", r"\bci/cd\b|\bgithub actions\b"),
    ("FastAPI", r"\bfastapi\b"),
    ("Django", r"\bdjango\b"),
    ("Flask", r"\bflask\b"),
    ("React", r"\breact\b"),
    ("Node.js", r"\bnode\.?js\b"),
    ("Flutter", r"\bflutter\b"),
    ("PostgreSQL", r"\bpostgres(?:ql)?\b"),
    ("SQLite", r"\bsqlite\b"),
    ("Redis", r"\bredis\b"),
    ("PyTorch", r"\bpytorch\b"),
    ("TensorFlow", r"\btensorflow\b"),
    ("LLM / GenAI", r"\bllm\b|\bgemini\b|\bopenai\b|\bgpt\b"),
    ("SARIF", r"\bsarif\b"),
    ("REST API", r"\brest api\b"),
)

_TARGET_USER_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Developers / Engineers", r"\b(developers?|engineers?|devops|programmers?|teams?)\b"),
    ("Security Teams", r"\b(security teams?|appsec|auditors?|soc)\b"),
    ("Students / Learners", r"\b(students?|learners?|beginners?)\b"),
    ("Enterprise / Businesses", r"\b(enterprises?|businesses?|organizations?|saas)\b"),
)

_DIFFERENTIATOR_PATTERNS: tuple[str, ...] = (
    r"\bworkflow\b", r"\borchestration\b", r"\bevaluation\b", r"\bmetrics?\b",
    r"\bbenchmark\b", r"\brbac\b", r"\bencryption\b", r"\bsarif\b", r"\bci/cd\b",
    r"\bpipeline\b", r"\bcach(?:e|ing)\b", r"\bast\b", r"\bparser\b|\bparses\b",
    r"\btelemetry\b", r"\bautonom(?:y|ous)\b", r"\bunit tests?\b|\btesting\b",
    r"\brollback\b", r"\baudit\b",
)

_COMMODITY_PATTERNS: tuple[str, ...] = (
    r"\bchatbot\b", r"\btodo(?:\s+list|\s+app)?\b", r"\bcalculator\b",
    r"\bnotes?\s+app\b", r"\bweather\s+app\b", r"\bgeneric\s+crud\b",
    r"\bwrapper\b",
)

_CONNECTOR_RE = re.compile(
    r"\b(a|an|the|is|are|that|which|for|to|with|using|via|from|into|where|when|while|and|or|in|on|of)\b",
    re.IGNORECASE,
)
_ACTION_VERB_RE = re.compile(
    r"\b(build|builds|create|creates|parse|parses|detect|detects|monitor|monitors|"
    r"track|tracks|manage|manages|serve|serves|analyze|analyzes|automate|automates|"
    r"scan|scans|audit|audits|train|trains|deploy|deploys|generate|generates|"
    r"validate|validates|store|stores|output|outputs|format|formats|route|routes|"
    r"schedule|schedules|triage|triages|encrypt|encrypts|index|indexes|compile|compiles)\b",
    re.IGNORECASE,
)


def _has_negation_before(text: str, match_start: int, window: int = 3) -> bool:
    prefix = text[:match_start]
    tokens = re.findall(r"[A-Za-z0-9_'-]+", prefix.lower())
    recent = tokens[-window:] if window > 0 else []
    return any(tok in _NEGATION_WORDS for tok in recent)


def has_positive_signal(text: str, pattern: str) -> bool:
    """Return True if pattern matches on a non-negated occurrence."""
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        if not _has_negation_before(text, match.start()):
            return True
    return False


def has_negated_signal(text: str, pattern: str) -> bool:
    """Return True if pattern appears explicitly negated (e.g., 'no readme')."""
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        if _has_negation_before(text, match.start()):
            return True
    return False


def assess_text_coherence(text: str) -> bool:
    """Check whether text has normal phrase/sentence structure rather than a raw keyword salad.

    Requires normal English structural words (articles/prepositions/conjunctions >= 2,
    or at least 1 action verb + 1 structural word), non-repetitive vocabulary, and
    rejects repeated identical/near-identical sentences (ADV-05).
    """
    raw_sentences = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
    if len(raw_sentences) >= 4:
        norm_sentences = [
            re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s.lower())).strip()
            for s in raw_sentences
        ]
        norm_sentences = [s for s in norm_sentences if s]
        if len(norm_sentences) >= 4 and (len(set(norm_sentences)) / len(norm_sentences)) < 0.50:
            return False

    connectors = len(_CONNECTOR_RE.findall(text))
    action_verbs = len(_ACTION_VERB_RE.findall(text))
    words = re.findall(r"\b\w+\b", text)
    unique_ratio = (len({w.lower() for w in words}) / len(words)) if words else 0.0
    has_structure = connectors >= 2 or (action_verbs >= 1 and connectors >= 1)
    return has_structure and unique_ratio >= 0.45


def classify_category(text: str) -> str:
    """Deterministically classify project text using weighted domain indicators.

    Requires score >= 2 to select a specialized category; breaks ties using
    CATEGORY_PRECEDENCE; falls back to General Software Engineering.
    """
    scores: dict[str, int] = {}
    for category in CATEGORY_PRECEDENCE:
        total = 0
        for pat, weight in _CATEGORY_WEIGHTED_PATTERNS[category]:
            if re.search(pat, text, flags=re.IGNORECASE):
                total += weight
        scores[category] = total

    best_score = max(scores.values(), default=0)
    if best_score < 2:
        return DEFAULT_CATEGORY

    for category in CATEGORY_PRECEDENCE:
        if scores[category] == best_score:
            return category
    return DEFAULT_CATEGORY


def build_fallback_profile(text: str, mode: Literal["idea", "project"]) -> tuple[ProjectProfile, bool]:
    """Extract a deterministic ProjectProfile plus explicit_scope flag."""
    cleaned = text.strip()
    words = re.findall(r"\b\w+\b", cleaned)
    word_count = len(words)
    is_coherent = assess_text_coherence(cleaned)

    category = classify_category(cleaned)
    technologies = [
        label for label, pat in _TECH_CATALOG if has_positive_signal(cleaned, pat)
    ]
    target_users = [
        label for label, pat in _TARGET_USER_PATTERNS if has_positive_signal(cleaned, pat)
    ]

    has_architecture = has_positive_signal(cleaned, r"\b(architecture|modular|design|cli|api|microservice|pipeline)\b")
    has_testing = has_positive_signal(cleaned, r"\b(tests?|testing|pytest|unittest|ci/cd|evaluation|metrics)\b")
    has_docs = has_positive_signal(cleaned, r"\b(readme|documentation|docs|guide)\b")
    has_security = has_positive_signal(cleaned, r"\b(auth|rbac|encryption|secrets?|cve|security|sarif)\b")
    has_persistence = has_positive_signal(cleaned, r"\b(database|postgres|sqlite|redis|storage|persist(?:ence)?)\b")
    has_constraints = bool(
        re.search(r"\b(\d+\s*(?:ms|s|rps|users?|gb|mb)|offline|real-time|local|open-source)\b", cleaned, re.IGNORECASE)
    )

    stated_facts: list[str] = []
    if is_coherent:
        if technologies:
            stated_facts.append(f"Specifies technologies: {', '.join(technologies)}.")
        if target_users:
            stated_facts.append(f"Identifies target users: {', '.join(target_users)}.")
        if has_architecture:
            stated_facts.append("Describes concrete architectural or interface structure.")
        if has_testing:
            stated_facts.append("Includes testing, CI/CD, or evaluation mechanisms.")
        if has_docs:
            stated_facts.append("References project documentation or README.")
        if has_security:
            stated_facts.append("Addresses security, auth, or vulnerability controls.")
        if has_constraints:
            stated_facts.append("States operational constraints or deployment context.")
        if has_negated_signal(cleaned, r"\b(persist(?:ence)?|auth(?:entication)?|tests?|readme|target audience)\b"):
            stated_facts.append("Explicitly states missing persistence, auth, or audience scope.")
    inferred_assumptions: list[str] = []
    missing_information: list[str] = []
    if not is_coherent:
        inferred_assumptions.append("Intended workflow and functional relationships are unstated.")
        missing_information.append("Coherent problem statement explaining what the system does and how components connect.")
    if not target_users:
        inferred_assumptions.append("Target user workflow and adoption path are assumed.")
        missing_information.append("Target user persona and concrete adoption scenario.")
    if not technologies:
        inferred_assumptions.append("Implementation stack is unspecified and assumed standard.")
        missing_information.append("Proposed technology stack and runtime dependencies.")
    if not has_architecture:
        inferred_assumptions.append("System boundaries and component architecture are assumed.")
        missing_information.append("High-level architecture and module boundaries.")
    if not has_testing:
        inferred_assumptions.append("Verification and quality-assurance strategy is assumed.")
        missing_information.append("Testing, validation, or evaluation criteria.")
    if not has_persistence and mode == "project":
        missing_information.append("Data persistence or state management details.")

    completeness = 15
    if word_count >= 12:
        completeness += 15
    if word_count >= 25:
        completeness += 10
    if technologies:
        completeness += 15
    if target_users:
        completeness += 15
    if has_architecture:
        completeness += 10
    if has_testing:
        completeness += 10
    if has_docs or has_security or has_constraints:
        completeness += 10
    if not is_coherent:
        completeness = min(completeness, 35)
    completeness = clamp_score(completeness)

    scope_signals = sum([
        bool(technologies),
        bool(target_users),
        has_architecture,
        has_testing or has_security or has_constraints,
    ])
    explicit_scope = is_coherent and word_count >= 10 and scope_signals >= 2

    objectives = [cleaned[:180] + ("..." if len(cleaned) > 180 else "")]
    summary = f"{category} {'project' if mode == 'project' else 'idea'}: {objectives[0]}"

    profile = ProjectProfile(
        raw_input=cleaned,
        mode=mode,
        category=category,
        summary=summary,
        objectives=objectives,
        technologies=technologies,
        target_users=target_users,
        stated_facts=stated_facts,
        inferred_assumptions=inferred_assumptions,
        missing_information=missing_information,
        contradictions=detect_contradictions(cleaned),
        completeness_score=completeness,
        is_coherent=is_coherent,
        explicit_scope=explicit_scope,
    )
    return profile, explicit_scope


def detect_commodity_clone(
    text: str,
    profile: ProjectProfile,
    innovation_score: int,
    usefulness_score: int,
) -> bool:
    """Deterministic, evidence-based commodity-clone detector."""
    has_commodity_phrase = any(
        re.search(pat, text, flags=re.IGNORECASE) for pat in _COMMODITY_PATTERNS
    )
    if not has_commodity_phrase:
        return False

    differentiators = sum(
        1 for pat in _DIFFERENTIATOR_PATTERNS if has_positive_signal(text, pat)
    )
    if differentiators >= 2:
        return False

    return innovation_score < 35 and usefulness_score < 40


def build_fallback_strategist_and_critic(
    text: str,
    profile: ProjectProfile,
) -> tuple[StrategistReport, CriticReport, bool]:
    """Generate deterministic StrategistReport, CriticReport, and commodity flag."""
    is_coherent = assess_text_coherence(text)
    has_mod = is_coherent and has_positive_signal(text, r"\b(clean|modular|structured|typed|architecture|design)\b")
    has_tests = is_coherent and has_positive_signal(text, r"\b(tests?|testing|pytest|unittest|ci/cd|evaluation|metrics)\b")
    has_docs = is_coherent and has_positive_signal(text, r"\b(readme|documentation|docs)\b")
    has_sec = is_coherent and has_positive_signal(text, r"\b(auth|rbac|encryption|secrets?|cve|security|sarif)\b")
    has_scale_cue = is_coherent and has_positive_signal(text, r"\b(cli|stateless|async|cache|caching|docker|kubernetes|pipeline|distributed)\b")
    has_paid_heavy = bool(re.search(r"\b(gpu cluster|proprietary dataset|enterprise license|custom hardware)\b", text, re.IGNORECASE))
    has_commodity = any(re.search(pat, text, flags=re.IGNORECASE) for pat in _COMMODITY_PATTERNS)
    diff_count = sum(1 for pat in _DIFFERENTIATOR_PATTERNS if has_positive_signal(text, pat)) if is_coherent else 0

    no_persist = has_negated_signal(text, r"\b(persist(?:ence)?|database|storage)\b")
    no_auth = has_negated_signal(text, r"\b(auth(?:entication|orization)?)\b")
    no_audience = has_negated_signal(text, r"\b(target audience|users?)\b")
    no_readme = has_negated_signal(text, r"\b(readme|documentation|docs)\b")
    no_modular = has_negated_signal(text, r"\b(modular|clean)\b")

    # 1. Technical Feasibility (benefit)
    feas = 60 if is_coherent else 48
    if profile.technologies and is_coherent:
        feas += 12
    if has_mod:
        feas += 10
    if has_tests:
        feas += 8
    if profile.completeness_score >= 70:
        feas += 5
    feas = clamp_score(feas)

    # 2. Innovation (benefit)
    innov = 48 if is_coherent else 35
    if diff_count >= 1:
        innov += min(24, diff_count * 8)
    if has_commodity and diff_count < 2:
        innov -= 26 if profile.completeness_score >= 50 else 12
    innov = clamp_score(innov)

    # 3. Implementation Complexity (cost -> favorability = 100 - raw_cost)
    raw_complexity = 42 if is_coherent else 52
    if has_mod:
        raw_complexity -= 12
    if is_coherent and has_positive_signal(text, r"\b(cli|focused|single-purpose|lightweight)\b"):
        raw_complexity -= 10
    if len(profile.technologies) >= 5:
        raw_complexity += 10
    if profile.completeness_score < 40:
        raw_complexity += 5
    raw_complexity = clamp_score(raw_complexity)
    comp_fav = clamp_score(100 - raw_complexity)

    # 4. Scalability (benefit)
    scale = 55 if is_coherent else 45
    if has_scale_cue:
        scale += 22
    if has_mod:
        scale += 8
    if no_persist:
        scale -= 22
    scale = clamp_score(scale)

    # 5. Practical Usefulness (benefit)
    useful = 56 if is_coherent else 40
    if profile.target_users and is_coherent:
        useful += 16
    if diff_count >= 1 or has_sec:
        useful += 14
    if has_docs:
        useful += 4
    if no_audience:
        useful -= 34
    elif has_commodity and diff_count == 0 and not profile.target_users:
        useful -= 18 if profile.completeness_score >= 50 else 10
    useful = clamp_score(useful)

    # 6. Resource Requirements (cost -> favorability = 100 - raw_burden)
    raw_resource = 28
    if has_paid_heavy:
        raw_resource += 40
    if is_coherent and has_positive_signal(text, r"\b(open-source|local|cli|python|sqlite)\b"):
        raw_resource -= 15
    raw_resource = clamp_score(raw_resource)
    res_fav = clamp_score(100 - raw_resource)

    # Critic findings (deduplicated by root_cause)
    strengths: list[str] = []
    tech_weaknesses: list[str] = []
    arch_risks: list[str] = []
    missing_reqs: list[str] = list(profile.missing_information)
    sec_concerns: list[str] = []
    unrealistic: list[str] = []
    failures: list[str] = []
    improvements: list[str] = []
    risk_findings: list[RiskFinding] = []
    do_next: list[str] = []
    avoid: list[str] = []

    if has_mod:
        strengths.append("Describes modular or well-structured architecture.")
    elif no_modular:
        msg = "Modularity or code structure is explicitly missing."
        tech_weaknesses.append(msg)
        improvements.append("Refactor into clean, single-responsibility modules.")
        risk_findings.append(RiskFinding(category="weakness", description=msg, severity="medium", root_cause="no_modularity"))

    if has_tests:
        strengths.append("Includes testing or evaluation criteria.")
    else:
        msg = "Automated testing or evaluation metrics are not specified."
        tech_weaknesses.append(msg)
        improvements.append("Add unit/integration tests and measurable acceptance criteria.")
        do_next.append("Define measurable test and evaluation criteria.")
        risk_findings.append(RiskFinding(category="weakness", description=msg, severity="low", root_cause="no_tests"))

    if has_docs:
        strengths.append("Includes documentation or README.")
    elif no_readme or profile.mode == "project":
        msg = "Documentation or README coverage is missing or unclear."
        tech_weaknesses.append(msg)
        improvements.append("Add a clear README with setup, architecture, and usage examples.")
        risk_findings.append(RiskFinding(category="weakness", description=msg, severity="low", root_cause="no_docs"))

    prose_security_risks = detect_prose_security_risks(text)
    prose_risk_roots = {root for root, _sev, _desc in prose_security_risks}
    has_critical_security_defect = bool(prose_security_risks)

    if has_sec and not has_critical_security_defect:
        strengths.append("Explicitly considers security or verification controls.")
    elif prose_security_risks:
        for root_cause, severity, desc in prose_security_risks:
            sec_concerns.append(desc)
            improvements.append("Remediate critical security defect before deployment or release.")
            risk_findings.append(
                RiskFinding(
                    category="security",
                    description=desc,
                    severity=severity,
                    root_cause=root_cause,
                )
            )
    elif no_auth or profile.category in {"Web Development", "Mobile Development", "Cybersecurity"}:
        msg = "Authentication, authorization, or input validation is not specified."
        sec_concerns.append(msg)
        improvements.append("Define authentication, authorization, and secret-handling boundaries.")
        risk_findings.append(
            RiskFinding(
                category="security",
                description=msg,
                severity="high" if no_auth else "medium",
                root_cause="missing_auth",
            )
        )

    if no_persist:
        msg = "Lacks state persistence or storage design (risk of data loss on restart)."
        arch_risks.append(msg)
        failures.append("Session/data loss on restart without persistence.")
        risk_findings.append(RiskFinding(category="failure", description=msg, severity="medium", root_cause="no_persistence"))

    if profile.completeness_score < 50:
        msg = "Underspecified scope leaves integration and failure modes undefined."
        arch_risks.append(msg)
        unrealistic.append("Assumes critical runtime constraints without explicit specification.")
        do_next.append("Clarify target users, core workflow, and failure handling before building.")
        risk_findings.append(RiskFinding(category="architecture", description=msg, severity="high", root_cause="underspecified_scope"))

    is_clone = detect_commodity_clone(text, profile, innov, useful)
    if is_clone:
        avoid.append("Avoid building an undifferentiated wrapper without a specific user workflow.")
        do_next.append("Identify a concrete niche pain point and measurable technical differentiator.")
    else:
        do_next.append("Implement a focused MVP around the highest-value user workflow.")
        avoid.append("Avoid adding secondary features before validating core reliability.")

    strategist = StrategistReport(
        technical_feasibility=CriterionScore(
            name="Technical Feasibility",
            score=feas,
            rationale="Derived from specified stack, architectural clarity, and testability.",
            facts=profile.stated_facts,
            assumptions=profile.inferred_assumptions,
        ),
        innovation=CriterionScore(
            name="Innovation",
            score=innov,
            rationale="Derived from differentiating engineering mechanisms vs. generic patterns.",
        ),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity",
            score=comp_fav,
            raw_score=raw_complexity,
            is_cost_dimension=True,
            rationale=f"Raw complexity={raw_complexity}; normalized favorability=100-{raw_complexity}={comp_fav}.",
        ),
        scalability=CriterionScore(
            name="Scalability",
            score=scale,
            rationale="Derived from statelessness, container/pipeline cues, and persistence.",
        ),
        practical_usefulness=CriterionScore(
            name="Practical Usefulness",
            score=useful,
            rationale="Derived from target user clarity and concrete problem-solving signals.",
        ),
        resource_requirements=CriterionScore(
            name="Resource Requirements",
            score=res_fav,
            raw_score=raw_resource,
            is_cost_dimension=True,
            rationale=f"Raw resource burden={raw_resource}; normalized favorability=100-{raw_resource}={res_fav}.",
        ),
        recommended_next_steps=do_next,
        anti_patterns=avoid,
    )

    preliminary_critic = CriticReport(
        overall_risk_score=0,
        risk_findings=risk_findings,
        strengths=strengths,
        technical_weaknesses=tech_weaknesses,
        architectural_risks=arch_risks,
        missing_requirements=missing_reqs,
        security_concerns=sec_concerns,
        unrealistic_assumptions=unrealistic,
        potential_failures=failures,
        strategic_improvements=improvements,
    )
    risk_score = compute_overall_risk_score(preliminary_critic)
    critic = preliminary_critic.model_copy(update={"overall_risk_score": risk_score})

    return strategist, critic, is_clone


def _empty_input_result(mode: Literal["idea", "project"]) -> EvaluationResult:
    """Return a safe, schema-valid PIVOT result when input is empty or whitespace."""
    profile = ProjectProfile(
        raw_input="[EMPTY_INPUT]",
        mode=mode,
        category=DEFAULT_CATEGORY,
        summary="No project description provided.",
        missing_information=["Project description, goals, target users, and architecture."],
        completeness_score=0,
    )
    strategist = StrategistReport(
        technical_feasibility=CriterionScore(name="Technical Feasibility", score=52, rationale="No input provided."),
        innovation=CriterionScore(name="Innovation", score=52, rationale="No input provided."),
        implementation_complexity=CriterionScore(
            name="Implementation Complexity", score=50, raw_score=50, is_cost_dimension=True, rationale="No input provided."
        ),
        scalability=CriterionScore(name="Scalability", score=52, rationale="No input provided."),
        practical_usefulness=CriterionScore(name="Practical Usefulness", score=52, rationale="No input provided."),
        resource_requirements=CriterionScore(
            name="Resource Requirements", score=50, raw_score=50, is_cost_dimension=True, rationale="No input provided."
        ),
        recommended_next_steps=["Provide a clear description of the project idea, target users, and technical scope."],
        anti_patterns=["Avoid evaluating empty or underspecified prompts."],
    )
    critic = CriticReport(
        overall_risk_score=20,
        missing_requirements=["Project description, goals, target users, and architecture."],
        strategic_improvements=["Describe the problem, proposed solution, and target users."],
    )
    decision = DecisionEngine().evaluate(profile, strategist, critic, is_commodity_clone=False, explicit_scope=False)
    return EvaluationResult(
        profile=profile,
        strategist=strategist,
        critic=critic,
        decision=decision,
        roadmap=None,
        ai_explanation="",
        execution_mode="deterministic_fallback",
        provider_name="deterministic",
        model_name="fallback-v2",
    )


def _run_baseline(text: str, mode: Literal["idea", "project"]) -> EvaluationResult:
    if not isinstance(text, str) or not text.strip():
        return _empty_input_result(mode)

    profile, explicit_scope = build_fallback_profile(text, mode)
    strategist, critic, is_clone = build_fallback_strategist_and_critic(text, profile)
    decision = DecisionEngine().evaluate(
        profile,
        strategist,
        critic,
        is_commodity_clone=is_clone,
        explicit_scope=explicit_scope,
    )
    return EvaluationResult(
        profile=profile,
        strategist=strategist,
        critic=critic,
        decision=decision,
        roadmap=None,
        ai_explanation="",
        execution_mode="deterministic_fallback",
        provider_name="deterministic",
        model_name="fallback-v2",
    )


def evaluate_idea_baseline(text: str) -> EvaluationResult:
    """Run deterministic v2 fallback evaluation for an engineering idea."""
    return _run_baseline(text, mode="idea")


def critique_project_baseline(description: str) -> EvaluationResult:
    """Run deterministic v2 fallback critique for a project description."""
    return _run_baseline(description, mode="project")
