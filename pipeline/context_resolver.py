"""
Backend Context Resolver — LLM-first refactor (Phase A).

The resolver is now a HINT BUILDER. It packs prior-turn signals (last entity,
last period, prior rows, deictic flags) into structured fields for the LLM
Router to consume. It does NOT decide is_followup / followup_kind /
standalone_query — those are the Router LLM's job.

The only deterministic decision retained is RESET detection ("forget that",
"ignore the previous"), which sets ``clear_context=True``. The LLM Router then
honours that hint by wiping inheritance.

Public entry point: ``resolve_context(...)`` returns a frozen ``ResolverResult``
with all decision fields neutralised (is_followup=False, followup_kind="new",
needs_llm_rewrite=True). The Router LLM is unconditionally called for every
non-shortcut turn.

This is a HARD-SWITCH refactor — the old multi-rule decision tree is removed.
Greeting / non-ERP / schema / supplier shortcuts still happen in
``pipeline.intent_classifier.quick_classify`` (called by the Router itself),
NOT here.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import ERP_KEYWORDS
import config

log = logging.getLogger("erp")
from pipeline.date_utils import detect_date_keyword, parse_explicit_date_keyword
from pipeline.intent_classifier import IMPLICIT_FOLLOWUP_PAT, RESET_CONTEXT_PAT


# ── Result type ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ResolverResult:
    """Hints packed for the Router LLM. The decision fields below are kept for
    backward compatibility with callers (the LangGraph node)
    but are now neutralised — the resolver no longer decides is_followup or
    standalone_query. The Router LLM is the single source of truth for those.

    Decision fields (kept for compat, always set as below):
      is_followup       : False — the LLM decides.
      followup_kind     : "new" — the LLM decides.
      standalone_query  : Always equals raw_query (no resolver rewriting).
      inherited_period_keyword : Always None — the LLM decides.
      inherited_entity_name    : Always None — the LLM decides.
      confidence        : 0.30 fixed — low so the Router LLM always runs.
      needs_llm_rewrite : True — every turn defers to the Router LLM.

    Hint fields (NEW, consumed by Router LLM's user-prompt builder):
      clear_context     : RESET_CONTEXT_PAT matched in raw query.
      has_result_deictic: _RESULT_SET_DEICTIC_PAT matched in raw query
                          ("in this", "among those", "of the top N").
      has_pronoun       : IMPLICIT_FOLLOWUP_PAT matched in raw query
                          (informational signal; LLM weighs it).
      raw_date_keyword  : detect_date_keyword(raw) — user supplied a fresh date.
      prior_top_entity  : Pass-through of the prior turn's ranked top entity.
      prior_date_keyword: Pass-through of the prior turn's date keyword.
      prior_rows_compact: Pass-through of the prior turn's compact result rows.
      trace             : Breadcrumb for logs.
    """
    # Decision fields (legacy, neutralised)
    is_followup: bool = False
    followup_kind: str = "new"
    standalone_query: str = ""
    inherited_period_keyword: Optional[str] = None
    inherited_entity_name: Optional[str] = None
    confidence: float = 0.30
    needs_llm_rewrite: bool = True

    # Hint fields (load-bearing for Router LLM)
    clear_context: bool = False
    has_result_deictic: bool = False
    has_pronoun: bool = False
    raw_date_keyword: Optional[str] = None
    prior_top_entity: Optional[Dict[str, Any]] = None
    prior_date_keyword: Optional[str] = None
    prior_rows_compact: List[Dict[str, Any]] = field(default_factory=list)

    trace: List[str] = field(default_factory=list)


# ── Continuity signal (promoted out of agents/schema_entity.py) ─────────────


# Result-set deictic markers — "of these", "in this", "among those" etc.
# When this fires AND prior result rows exist, the resolver hands off to the
# LLM Router for rewriting because templated rewrites can't safely pick which
# row from the prior result the user means.
_RESULT_SET_DEICTIC_PAT = re.compile(
    r"\b(?:in|of|from|among)\s+(?:this|that|these|those)\b"
    r"|\bof\s+(?:the\s+)?(?:top|first|second|third|last)\b"
    r"|\bthe\s+top\s+one\b"
    r"|\b(?:they|them)\b",
    re.IGNORECASE,
)

# Public alias for downstream gates (sql_author prior_rows injection). The
# leading-underscore name is the legacy in-module reference; keep both.
RESULT_SET_DEICTIC_PAT = _RESULT_SET_DEICTIC_PAT

# Pronoun-only prefix — covers "his sales", "their orders", "show his details".
# Used by rule 2 to detect entity inheritance without a result-set deictic.
_PRONOUN_PREFIX_PAT = re.compile(
    r"\b(?:his|her|its?|their|theirs|hers|they|them)\b",
    re.IGNORECASE,
)


def _is_bare_followup(raw_query: str) -> bool:
    """True when the query is structurally dependent on prior context.

    Short query (< 5 content words) with no standalone business subject
    and no request verb — meaning it can only make sense as a continuation
    of the prior turn. Catches patterns that regex misses:
    "after gst", "first one", "the top", "this years", "for last month".

    NOT a bare followup if:
    - It contains a core ERP subject noun (sales, invoice, customer, etc.)
    - It contains a request verb (show, list, get, etc.)
    - It contains an explicit reset pattern
    """
    q = (raw_query or "").strip().lower()
    if not q or RESET_CONTEXT_PAT.search(q):
        return False

    tokens = [t for t in re.findall(r'[a-z]+', q) if len(t) >= 2]
    if len(tokens) >= 5:
        return False

    _SUBJECT_NOUNS = {
        "sales", "purchase", "purchases", "invoice", "invoices",
        "payment", "payments", "receipt", "receipts", "journal", "journals",
        "order", "orders", "stock", "inventory",
        "account", "accounts", "ledger", "balance", "balances",
        "revenue", "profit", "loss", "expense", "expenses", "income",
        "customer", "customers", "product", "products", "item", "items",
        "supplier", "suppliers", "vendor", "vendors", "branch", "branches",
        "employee", "employees", "salary", "salaries",
        "asset", "assets", "liability", "liabilities",
        "report", "reports", "transaction", "transactions",
        "bill", "bills", "collection", "collections",
        "entry", "entries", "voucher", "vouchers",
    }
    _REQUEST_VERBS = {
        "show", "list", "get", "find", "tell", "give", "display", "fetch",
        "view", "see", "load", "print",
    }

    if any(t in _SUBJECT_NOUNS for t in tokens):
        return False
    if any(t in _REQUEST_VERBS for t in tokens):
        return False

    return True


def has_continuity_signal(
    raw_query: str,
    pre_resolved: Optional[Dict[str, Any]] = None,
) -> bool:
    """Whether this turn is genuinely about the same subject as the prior turn.

    Promoted out of ``agents/schema_entity.py`` so the resolver and schema_entity
    use the same definition. A thin alias remains there for backward compat —
    behaviour must match the original 3-arg implementation byte-for-byte so the
    three existing call sites in schema_entity are unaffected.

    Returns True when ALL of:
      - pre_resolved is non-empty (no resolved entities → no continuity to detect)
      AND EITHER:
        a. The raw query contains a continuation signal — pronoun (he/his/its/
           their/etc.), demonstrative ("in this", "in that"), or possessive
           entity reference ("show details", "his sales"). Matches
           ``IMPLICIT_FOLLOWUP_PAT``.
        b. The raw query contains any pre-resolved entity value as a substring
           (case-insensitive), token-prefix tolerant ("madau" matches "MADAU
           BANTWAL").

    The router-rewritten ``standalone_query`` is intentionally NOT checked — the
    LLM sometimes hallucinates inheritance into rewrites, and trusting only raw
    user input is the whole point of this gate.
    """
    if not pre_resolved:
        return False
    haystack = (raw_query or "").lower()
    if IMPLICIT_FOLLOWUP_PAT.search(haystack):
        return True
    # Structural fallback: short query with no business subject
    # catches regex-missed patterns like "after gst", "first one", "this years"
    if _is_bare_followup(raw_query):
        log.info("HAS_CONTINUITY: bare-followup structural fallback fired for %r", raw_query[:60])
        return True
    if config.FRAME_V2_ENABLED:
        # Entity names are resolved by the schema-backed entity layer in v2.
        # Avoid substring inheritance because short names can collide with
        # ordinary words such as "product" or "process".
        return False
    _SKIP_KEYS = {
        "_raw", "_brand_filters", "_cross_column_collision",
        "_replan_hint", "_known_values",
    }
    for key, val in pre_resolved.items():
        if key in _SKIP_KEYS:
            continue
        candidates: list[str] = []
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip().lower())
        elif isinstance(val, list):
            for v in val:
                if isinstance(v, str) and v.strip():
                    candidates.append(v.strip().lower())
        for full_val in candidates:
            tokens = [full_val] + [t for t in full_val.split() if len(t) >= 4]
            if any(t in haystack for t in tokens):
                return True
    return False


# ── Period keyword → human label ────────────────────────────────────────────


_CANONICAL_PERIOD_LABELS = {
    "TODAY": "today",
    "YESTERDAY": "yesterday",
    "THIS_WEEK": "this week",
    "LAST_WEEK": "last week",
    "THIS_MONTH": "this month",
    "LAST_MONTH": "last month",
    "THIS_QUARTER": "this quarter",
    "LAST_QUARTER": "last quarter",
    "THIS_YEAR": "this year",
    "LAST_YEAR": "last year",
    "YEAR_TO_DATE": "year to date",
    "FISCAL_YEAR_TO_DATE": "fiscal year to date",
    "THIS_FISCAL_YEAR": "this fiscal year",
    "LAST_FISCAL_YEAR": "last fiscal year",
    "LAST_7_DAYS": "last 7 days",
    "LAST_30_DAYS": "last 30 days",
    "LAST_90_DAYS": "last 90 days",
    "LAST_180_DAYS": "last 180 days",
}

_MONTH_NUM_TO_NAME = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

_EXPLICIT_MONTH_RE = re.compile(r"^EXPLICIT_M(\d{1,2})_(\d{4})$")
_EXPLICIT_RANGE_RE = re.compile(r"^EXPLICIT_RANGE_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})$")


def period_label_from_keyword(keyword: Optional[str]) -> Optional[str]:
    """Convert an internal date keyword to a human-readable phrase.

    "THIS_MONTH" → "this month"
    "EXPLICIT_M1_2026" → "January 2026"
    "EXPLICIT_RANGE_2025-01-01_2025-04-01" → "from 2025-01-01 to 2025-04-01"
    Unknown keyword → None (caller skips period injection).
    """
    if not keyword:
        return None
    if keyword in _CANONICAL_PERIOD_LABELS:
        return _CANONICAL_PERIOD_LABELS[keyword]
    m = _EXPLICIT_MONTH_RE.match(keyword)
    if m:
        month_num = int(m.group(1))
        year = m.group(2)
        month_name = _MONTH_NUM_TO_NAME.get(month_num)
        return f"{month_name} {year}" if month_name else None
    m = _EXPLICIT_RANGE_RE.match(keyword)
    if m:
        return f"from {m.group(1)} to {m.group(2)}"
    return None


# ── Helpers ─────────────────────────────────────────────────────────────────


def _query_has_erp_metric(raw_query: str) -> bool:
    """True if the raw query contains any ERP_KEYWORDS token (sales, invoices,
    orders, etc.). Gates rule 3 (period-only inheritance) so we don't inherit a
    date for "thanks" or other off-topic short turns.
    """
    cleaned = re.sub(r"[^a-z\s]", "", (raw_query or "").lower())
    return any(k in cleaned for k in ERP_KEYWORDS)


def _strip_trailing_punct(text: str) -> str:
    return (text or "").rstrip(" .?!;:")


def _append_phrase(query: str, phrase: str) -> str:
    """Append `phrase` to `query` with a single space, dedup if already there."""
    base = _strip_trailing_punct(query)
    if not base:
        return phrase
    if phrase.lower() in base.lower():
        return base
    return f"{base} {phrase}"


def _detect_entity_name(
    top_entity: Optional[Dict[str, Any]],
    pre_resolved: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Pick the most authoritative entity name available.

    Priority: top_entity.name (canonical, ranked) → pre_resolved["customer"] →
    pre_resolved["product"] → pre_resolved["salesman"]. Returns None if nothing.
    """
    if top_entity and top_entity.get("name"):
        return str(top_entity["name"]).strip() or None
    pre_resolved = pre_resolved or {}
    for key in ("customer", "product", "salesman"):
        val = pre_resolved.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list) and val and isinstance(val[0], str):
            return val[0].strip()
    return None


def _build_inherited_query(
    raw_query: str,
    base_question: Optional[str],
    entity_name: Optional[str],
    period_label: Optional[str],
) -> str:
    """Construct a self-contained query string from the available scaffolding.

    Strategy:
      - If raw is a bare pronoun reference (e.g. "show his sales"), prefer the
        raw verb/noun structure but suffix entity + period.
      - If raw is a bare period reference (e.g. "what about last month"), use
        the base_question as scaffold and append the new period.
      - Otherwise, append entity + period to whichever is non-empty.

    The output is intentionally simple — the goal is to give downstream nodes
    (schema_entity, sql_author) a clean self-contained query, not literary
    polish. Any odd phrasing falls through to the LLM Router via
    needs_llm_rewrite.
    """
    raw_clean = _strip_trailing_punct(raw_query or "")
    if _PRONOUN_PREFIX_PAT.search(raw_clean):
        # "show his sales" → drop the pronoun, suffix entity + period.
        scaffold = _PRONOUN_PREFIX_PAT.sub("", raw_clean).strip()
        scaffold = re.sub(r"\s{2,}", " ", scaffold) or raw_clean
    elif _detect_date_only_followup(raw_clean):
        # "what about jan 2026" / "and last month" — base_question carries the
        # metric, raw carries the new period that has ALREADY been parsed and
        # passed in as period_label.
        scaffold = base_question or raw_clean
    else:
        scaffold = raw_clean or base_question or ""

    out = scaffold
    if entity_name:
        out = _append_phrase(out, f"for {entity_name}")
    if period_label:
        out = _append_phrase(out, f"for {period_label}")
    return out


_DATE_ONLY_FOLLOWUP_PAT = re.compile(
    r"^\s*(?:and\s+|what\s+about\s+|how\s+about\s+|now\s+|then\s+|also\s+)?"
    r"(?:for\s+|in\s+)?"
    r"[A-Za-z0-9\s,/-]{1,40}\s*\??$"
)


def _detect_date_only_followup(raw_clean: str) -> bool:
    """Heuristic: True when raw is a short modifier-only utterance with no
    obvious verb ("what about jan 2026", "for last month", "and Q3").
    """
    if not raw_clean:
        return False
    has_verb = re.search(
        r"\b(show|list|get|give|find|tell|count|sum|compare|"
        r"display|fetch|return|see|view|how\s+many|how\s+much|what\s+is)\b",
        raw_clean, re.IGNORECASE,
    )
    if has_verb:
        return False
    return bool(_DATE_ONLY_FOLLOWUP_PAT.match(raw_clean))


# ── Main entry point ────────────────────────────────────────────────────────


def resolve_context(
    *,
    raw_query: str,
    last_date_keyword: Optional[str] = None,
    last_date_from: Optional[str] = None,
    last_date_to: Optional[str] = None,
    last_intent: Optional[str] = None,
    base_question: Optional[str] = None,
    pre_resolved_entities: Optional[Dict[str, Any]] = None,
    last_result_top_entity: Optional[Dict[str, Any]] = None,
    last_result_rows_compact: Optional[List[Dict[str, Any]]] = None,
    has_session_context: bool = False,
) -> ResolverResult:
    """Pack prior-turn signals into a ResolverResult for the Router LLM.

    The resolver no longer decides is_followup / standalone_query / inheritance.
    The Router LLM is the load-bearing decision-maker. This function:

      1. Detects RESET phrases ("forget that") → sets clear_context=True.
      2. Detects pronouns and result-set deictics in the raw query → packs
         them as boolean hints (has_pronoun, has_result_deictic).
      3. Passes through prior-turn signals (top entity, date keyword, rows
         compact) unchanged for the Router LLM's user-prompt builder.
      4. Returns standalone_query = raw_query verbatim. No rewriting.

    All decision fields (is_followup, followup_kind, inherited_*) are set to
    their neutral defaults so the Router LLM is invoked unconditionally.

    See the LLM-first refactor plan: regex shortcuts live in quick_classify
    (greetings / non-ERP / schema / supplier); the resolver only builds hints.
    """
    trace: List[str] = []
    raw = (raw_query or "").strip()

    # Hint: explicit reset phrase ("forget that", "ignore that", "not asking
    # about X"). The Router LLM uses this to set clear_context=True and wipe
    # any inheritance from the prior turn.
    is_reset = bool(raw and RESET_CONTEXT_PAT.search(raw))
    if is_reset:
        trace.append("hint:reset")

    # Hint: result-set deictic ("in this list", "among those", "of the top N").
    # The Router LLM uses this to decide whether prior_rows_compact is relevant.
    has_deictic = bool(raw and _RESULT_SET_DEICTIC_PAT.search(raw))
    if has_deictic:
        trace.append("hint:result-set-deictic")

    # Hint: pronoun / demonstrative continuation signal + structural bare-followup
    # fallback ("after gst", "first one", "the top"). Informational — the LLM may
    # use it to decide entity inheritance but is NOT bound by it.
    has_pronoun = bool(raw and (IMPLICIT_FOLLOWUP_PAT.search(raw) or _is_bare_followup(raw)))
    if has_pronoun:
        trace.append("hint:continuation-signal")

    # Hint: did the user supply their own date keyword in this turn?
    raw_kw = detect_date_keyword(raw)
    if raw_kw == "EXPLICIT":
        raw_kw = parse_explicit_date_keyword(raw) or raw_kw
    if raw_kw:
        trace.append(f"hint:raw-date={raw_kw}")

    if not has_session_context:
        trace.append("no-session-context")

    return ResolverResult(
        # Decision fields — neutralised. Router LLM decides.
        is_followup=False,
        followup_kind="new",
        standalone_query=raw,
        inherited_period_keyword=None,
        inherited_entity_name=None,
        confidence=0.30,
        needs_llm_rewrite=True,
        # Hint fields — what the Router LLM consumes.
        clear_context=is_reset,
        has_result_deictic=has_deictic,
        has_pronoun=has_pronoun,
        raw_date_keyword=raw_kw,
        prior_top_entity=last_result_top_entity if has_session_context else None,
        prior_date_keyword=last_date_keyword if has_session_context else None,
        prior_rows_compact=list(last_result_rows_compact or []) if has_session_context else [],
        trace=trace,
    )
