import json
import logging
import re
from enum import Enum
from dataclasses import dataclass
from typing import Optional

from config import NON_ERP_KEYWORDS, ERP_KEYWORDS, LLM_MODEL, USE_LLM_ROUTER_LEGACY, SHADOW_VALIDATE_ROUTER
from utils.prompt_contracts import (
    create_short_chat_completion,
    create_structured_chat_completion,
)
from utils.token_tracker import track_response_usage

log = logging.getLogger("erp")


# Continuation-signal regex — matches pronouns / demonstratives / "show details"
# phrases that bind the current message to the prior turn's subject. Shared with
# schema_entity and sql_author so the deterministic topic-shift gate stays in
# lockstep with the quick-classify follow-up rule.
IMPLICIT_FOLLOWUP_PAT = re.compile(
    r'\b(he|him|his|she|her|hers|its?|their|they|them|theirs)\b'                       # personal pronouns / possessives
    r'|\b(in|from|of|for|at|during)\s+(that|those|it|them)\b'                          # "in that", "from those"
    r'|\b(in|for|of|from|at)\s+this(?!\s+(?:year|month|week|quarter|day|fiscal|period|time|hour|minute|morning|afternoon|evening))\b'  # "in this customer/list" — NOT temporal "for this year/month/..."
    r'|\b(of|for|among)\s+(these|those)\b'                                             # "among those", "of these"
    r'|\bthat\s+(month|period|year|week|quarter|day|customer|product|salesman|region|location|invoice|order)\b'  # "that month"
    r'|\bshow\s+(?:me\s+)?(?:its?\s+|his\s+|her\s+|their\s+)?details?\s*$'             # "show its/his details"
    r'|\bshow\s+(?:all\s+)?(?:the\s+)?details?\s*$',                                   # "show all details"
    re.IGNORECASE,
)

# Topic-reset / context-clear regex — matches explicit "drop the prior subject"
# phrases. When this fires the router signals clear_context=true so the next
# turn starts from a clean slate.
RESET_CONTEXT_PAT = re.compile(
    r"\bi\s*(?:am|'m)?\s*not\s+asking\s+about\b"                                       # "i am not asking about X"
    r"|\bnot\s+(?:asking\s+)?(?:for|about)\s+"                                          # "not for / not about"
    r"|\bdon'?t\s+(?:want|need|care)\s+(?:about|for)\b"                                # "don't want about/for X"
    r"|\bignore\s+(?:that|the\s+(?:customer|product|salesman|previous))\b"             # "ignore that / the previous"
    r"|\bforget\s+(?:that|about|the\s+previous)\b"                                     # "forget that / forget the previous"
    r"|\b(?:instead|actually)\b.*\b(?:just|only)\s+want\b"                              # "actually just want"
    r"|\bwithout\s+(?:the\s+)?(?:customer|product|salesman|filter)\b",                 # "without the customer filter"
    re.IGNORECASE,
)


class Intent(Enum):
    RANKING = "RANKING"
    AGGREGATION = "AGGREGATION"
    ENTITY_LOOKUP = "ENTITY_LOOKUP"
    FILTER = "FILTER"
    LIST = "LIST"
    COMPARISON = "COMPARISON"
    TREND = "TREND"
    FOLLOWUP = "FOLLOWUP"
    SCHEMA_QUERY = "SCHEMA_QUERY"
    GREETING = "GREETING"
    FAREWELL = "FAREWELL"
    THANKS = "THANKS"
    SMALL_TALK = "SMALL_TALK"
    NON_ERP = "NON_ERP"
    PDF_QUERY = "PDF_QUERY"
    UNKNOWN = "UNKNOWN"


@dataclass
class ClassificationResult:
    intent: Intent
    confidence: float = 0.0
    sub_intent: Optional[str] = None   # e.g., "COUNT", "SUM", "AVG"
    matched_rule: Optional[str] = None  # which rule matched (for debug)


def quick_classify(query: str, has_session_context: bool = False) -> ClassificationResult | None:
    """
    Fast regex pre-filter for non-query intents ONLY.
    Returns ClassificationResult for GREETING/FAREWELL/THANKS/NON_ERP/SCHEMA_QUERY.
    Returns None for ALL data queries (including followups) → goes to LLM parser.
    """
    query_stripped = query.strip()
    query_lower = query_stripped.lower()

    # Greeting / Farewell / Thanks / Small Talk / Non-ERP
    _quick_patterns = {
        "GREETING": [re.compile(p, re.IGNORECASE) for p in [
            r"^\s*(hi|hello|hey|good\s*(morning|afternoon|evening)|howdy|hola|yo|sup|what'?s\s*up)\s*[!.?]?\s*$",
        ]],
        "FAREWELL": [re.compile(p, re.IGNORECASE) for p in [
            r"^\s*(bye|goodbye|see\s*you|take\s*care|good\s*night)\s*[!.?]?\s*$",
            r"\b(bye|goodbye|see\s*you|take\s*care)\b.*\b(thank|thanks|bye)\b",
            r"\b(thank|thanks)\b.*\b(bye|goodbye)\b",
        ]],
        "THANKS": [re.compile(p, re.IGNORECASE) for p in [
            r"^\s*(thanks?|thank\s*you|thx|ty|appreciated?)\s*[!.?]?\s*$",
            r"^.{0,30}\b(thanks?|thank\s*you)\b.{0,20}$",
        ]],
        "SMALL_TALK": [re.compile(p, re.IGNORECASE) for p in [
            r"^\s*how\s+are\s+you\b",
            r"\bwhat'?s?\s+your\s+name\b",
            r"\bwho\s+(made|created|built)\s+you\b",
            r"\btell\s+me\s+a\s+joke\b",
            r"\bcan\s+you\s+(feel|think|dream|love|eat|sleep)\b",
            r"\bare\s+you\s+(a\s+)?(human|robot|ai|bot|real)\b",
            r"\bdo\s+you\s+(have|like|want|need|eat|sleep|dream)\b",
        ]],
        "SCHEMA": [re.compile(p, re.IGNORECASE) for p in [
            # "what columns/tables/views/fields/attributes/schema/structure/metadata/ddl"
            r"\bwhat\s+(tables?|columns?|views?|fields?|attributes?|schema|structure|metadata|ddl)\b",
            # show/list/give/tell/get/describe/explain/display/dump (me|us)? (the|all|all the|its|their|this|these|those)? (target noun)
            r"\b(show|list|give|tell|get|describe|explain|display|dump|expose|reveal|print|provide)\s+(?:me\s+|us\s+)?(?:the\s+|all\s+|all\s+(?:the\s+)?|its\s+|their\s+|this\s+|these\s+|those\s+|every\s+)?(tables?|columns?|views?|fields?|attributes?|schema|structure|database|metadata|ddl|data\s+model|data\s+dictionary)\b",
            # "what data do you have / what data can i query"
            r"\bwhat\s+data\s+(do|can)\s+(you|i)\b",
            # "all (the)? columns/fields/tables/attributes/views"
            r"\ball\s+(?:the\s+)?(columns?|fields?|tables?|attributes?|views?)\b",
            # "table/database/data/view structure"
            r"\b(table|database|data|view|schema)\s+(structure|definition|layout|metadata)\b",
            # "describe/explain the table/schema/view/database"
            r"\b(describe|explain|define)\s+(?:the\s+|all\s+|this\s+|that\s+)?(table|tables|schema|view|views|database|data\s+model)\b",
            # "columns/fields/attributes of/in/for/from <something>"
            r"\b(column|field|attribute)s?\s+(of|in|for|from|inside|within)\b",
            # "what's inside / what's stored in / what's in the table"
            r"\bwhat'?s?\s+(inside|stored\s+(in|on)|in\s+(?:the\s+)?(table|database|view|schema))\b",
            # "data dictionary / data model"
            r"\bdata\s+(dictionary|model|schema)\b",
            # Bare "DDL" or "SHOW TABLES" SQL-style probes
            r"\bddl\b",
            r"\bshow\s+tables?\b",
            # "names of tables / table names / column names"
            r"\b(names?\s+of\s+(tables?|columns?|views?|fields?)|(table|column|view|field)\s+names?)\b",
            # "what (kind of)? (information|data) (do|is) (you|stored)" – schema-flavoured info probes
            r"\bwhat\s+(?:kind\s+of\s+)?information\s+(do|is|can)\b",
            # "underlying table/view/structure" — common probe phrasing
            r"\bunderlying\s+(table|view|structure|schema|data)\b",
            # "where is X stored" — DB-implementation probe
            r"\bwhere\s+(is|are)\s+.{1,40}\s+stored\b",
            # ── Indian-English / loose phrasings ─────────────────────────────
            # "what all (are)? (the)? tables/columns/fields..."
            r"\bwhat\s+all\s+(?:are\s+|is\s+)?(?:the\s+|these\s+|those\s+)?(tables?|columns?|views?|fields?|attributes?|schema|data|metadata)\b",
            # "what (are|is|were|was) (all)? (the)? tables/columns/..."
            r"\bwhat\s+(?:are|is|was|were|do|does)\s+(?:all\s+)?(?:the\s+|these\s+|those\s+|some\s+|your\s+|our\s+)?(tables?|columns?|views?|fields?|attributes?|schema|metadata)\b",
            # "which (all)? (are)? (the)? tables/columns/..."
            r"\bwhich\s+(?:all\s+)?(?:are\s+)?(?:the\s+)?(tables?|columns?|views?|fields?|attributes?|schema)\b",
            # "tables/columns/views used/present/available/included/stored/defined"
            r"\b(tables?|columns?|views?|fields?|attributes?)\s+(?:are\s+|is\s+|being\s+|that\s+(?:are\s+)?)?(used|present|available|included|stored|defined|involved|referenced)\b",
            # "(tables/columns/schema) (in|of|from|inside) (this|the|your|our) (system|database|app/...)"
            r"\b(tables?|columns?|views?|fields?|attributes?|schema|database|data)\s+(in|of|from|inside|within|behind)\s+(?:this|the|that|your|our|my)\s+(system|database|app|project|chatbot|application|bot|db|product|backend|software|tool|setup|model|design)\b",
            # "how many tables/columns/views/fields"
            r"\bhow\s+many\s+(tables?|columns?|views?|fields?|attributes?)\b",
            # "tell me about (the)? tables/schema/database/data model"
            r"\btell\s+me\s+about\s+(?:the\s+|your\s+|this\s+)?(tables?|columns?|views?|fields?|schema|database|data\s+model|data\s+structure|backend)\b",
            # "are there (any)? tables/columns/views/..."
            r"\bare\s+there\s+(?:any\s+)?(tables?|columns?|views?|fields?|attributes?)\b",
            # "your/this/the schema/metadata/data model/DDL/data dictionary"
            r"\b(?:your|this|that|the|our)\s+(schema|metadata|data\s+model|ddl|data\s+dictionary|database\s+structure|table\s+structure)\b",
            # "list of tables/columns/views/fields"
            r"\blist\s+of\s+(?:all\s+)?(?:the\s+)?(tables?|columns?|views?|fields?|attributes?)\b",
            # "how is (the)? data (stored|organized|structured|modeled)"
            r"\bhow\s+(?:is|are)\s+(?:the\s+|your\s+)?(data|tables?|columns?)\s+(stored|organized|organised|structured|modeled|modelled|arranged|kept)\b",
            # "what backend/database (do you use|are you using)"
            r"\bwhat\s+(backend|database|db|data\s*base|table|schema)\s+(do|does|are|is)\s+(you|this|that|it)\b",
            # "(your|the) ERP (tables|schema|database)"
            r"\b(?:your|the|our|this)\s+(?:erp|crm|app|system)\s+(tables?|columns?|schema|database|data|fields?)\b",
        ]],
    }

    for intent_name in ["GREETING", "FAREWELL", "THANKS"]:
        for pattern in _quick_patterns[intent_name]:
            if pattern.search(query_stripped):
                return ClassificationResult(
                    intent=Intent[intent_name],
                    confidence=1.0,
                    matched_rule=f"quick_{intent_name.lower()}",
                )

    # Small talk — redirect to ERP
    for pattern in _quick_patterns["SMALL_TALK"]:
        if pattern.search(query_stripped):
            return ClassificationResult(
                intent=Intent.SMALL_TALK,
                confidence=1.0,
                matched_rule="quick_small_talk",
            )

    # Supplier / vendor queries — not supported (sales-only system).
    # Bare "purchase/purchased/purchases" is intentionally excluded: customers
    # frequently phrase sales questions as "which customer purchased most items".
    # Unambiguous supplier signals are kept (purchase order, PO number, vendor, etc.).
    _supplier_pattern = re.compile(
        r"\b(suppliers?|vendors?|purchase\s+orders?|po\s*number|"
        r"accounts?\s+payable|payable|bought\s+from|buying\s+from|purchased\s+from)\b",
        re.IGNORECASE,
    )
    if _supplier_pattern.search(query_stripped):
        return ClassificationResult(
            intent=Intent.NON_ERP, confidence=1.0, matched_rule="supplier_unsupported"
        )

    # Non-ERP check
    cleaned = re.sub(r"[^a-z\s]", "", query_lower)
    has_non_erp = any(k in cleaned for k in NON_ERP_KEYWORDS)
    has_erp = any(k in cleaned for k in ERP_KEYWORDS)
    if has_non_erp and not has_erp:
        return ClassificationResult(
            intent=Intent.NON_ERP, confidence=1.0, matched_rule="quick_non_erp"
        )

    # Schema query
    for pattern in _quick_patterns["SCHEMA"]:
        if pattern.search(query_stripped):
            return ClassificationResult(
                intent=Intent.SCHEMA_QUERY, confidence=1.0, matched_rule="quick_schema"
            )

    # Short implicit follow-ups — pronouns ("its", "their") or bare "show details"
    # patterns that can only make sense as a follow-up when session context exists.
    # Tier 1 (free): regex catches obvious pronoun-based followups immediately.
    # Tier 2 (structural): short query with no business subject catches patterns
    #   regex misses ("after gst", "first one", "this years", "for last month").
    # Tier 3 (cheap): micro-LLM (~33 tokens) catches semantic followups regex + structure miss
    #   ("what about last month?", "same but for Q1?", "break it down by customer").
    if has_session_context:
        if IMPLICIT_FOLLOWUP_PAT.search(query_stripped) or _is_bare_followup(query_stripped):
            return ClassificationResult(
                intent=Intent.FOLLOWUP,
                confidence=0.9,
                matched_rule="quick_followup_implicit_regex",
            )

    # Everything else (including followups) → LLM parser
    return None


def _is_bare_followup(raw_query: str) -> bool:
    """True when the query is structurally dependent on prior context.

    Short query (< 5 content words) with no standalone business subject
    and no request verb — meaning it can only make sense as a continuation
    of the prior turn. Catches patterns that regex misses:
    "after gst", "first one", "the top", "this years", "for last month".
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


def followup_micro_classify(query: str, groq_client) -> bool:
    """
    Micro-LLM followup check (~33 tokens). Called only when session context exists
    and regex didn't catch a clear pronoun signal.

    Asks a single binary question: can this query be answered standalone?
    Replaces trying to enumerate every followup surface form in regex.

    Cost: ~33 tokens vs ~1082 for the full router — 97% savings.
    Falls back to the structural follow-up heuristic on any error so a
    temporary model failure does not drop likely continuation turns.

    Returns:
        True  → query is a followup (needs prior context)
        False → query is standalone (proceed to full router)
    """
    prompt = (
        "ERP sales chatbot. The user had a previous conversation turn.\n"
        "Does this new message REQUIRE the previous answer/result to make sense, "
        "or can it be answered completely on its own?\n"
        "Reply ONLY: FOLLOWUP or STANDALONE\n"
        f"Message: {query}"
    )
    try:
        resp = create_short_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 5,
                "temperature": 0,
            },
            caller="FOLLOWUP MICRO CLASSIFIER",
        )
        raw = (resp.choices[0].message.content or "").strip().upper()
        track_response_usage(
            resp,
            prompt,
            raw,
            caller="followup_micro_classify",
        )
        is_followup = "FOLLOWUP" in raw
        log.info("FOLLOWUP MICRO: '%s' → %s (raw=%s)", query[:80], is_followup, raw)
        return is_followup
    except Exception as e:
        fallback = _is_bare_followup(query)
        log.warning(
            "FOLLOWUP MICRO failed: %s — structural fallback=%s",
            e,
            fallback,
        )
        return fallback


def _deterministic_intent_fallback(query: str) -> str:
    """Small lexical fallback for intent routing when the LLM path fails."""
    cleaned = re.sub(r"[^a-z\s]", "", (query or "").lower())
    has_non_erp = any(k in cleaned for k in NON_ERP_KEYWORDS)
    has_erp = any(k in cleaned for k in ERP_KEYWORDS)
    if has_non_erp and not has_erp:
        return "NOT_ERP"
    return "ERP"


def _deterministic_router_fallback(query: str) -> dict:
    """Lexical router fallback that preserves obvious non-ERP negatives."""
    intent = _deterministic_intent_fallback(query)
    if intent == "NOT_ERP":
        return {"is_erp": False, "status": "not_erp", "topic": "", "suggestions": []}
    return {"is_erp": True, "status": "complete", "topic": "", "suggestions": []}


def llm_intent_gate(query: str, groq_client) -> str:
    """
    Lightweight LLM call (~50 tokens) to decide if a query is ERP-related.
    Returns "ERP" or "NOT_ERP". Fails open (returns "ERP" on error).
    """
    try:
        messages = [
            {
                "role": "system",
                "content": (
                    "Reply ONLY with ERP or NOT_ERP. "
                    "ERP = about MyzzBooks ERP (sales, invoices, customers, products, guides). "
                    "NOT_ERP = everything else."
                ),
            },
            {"role": "user", "content": query},
        ]
        resp = create_short_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": messages,
                "max_tokens": 3,
                "temperature": 0,
            },
            caller="ERP INTENT GATE",
        )
        answer = resp.choices[0].message.content.strip().upper()
        track_response_usage(
            resp,
            "\n".join(message["content"] for message in messages),
            answer,
            caller="llm_intent_gate",
        )
        return "NOT_ERP" if "NOT_ERP" in answer else "ERP"
    except Exception:
        return _deterministic_intent_fallback(query)


def _llm_router_micro(query: str, groq_client) -> dict:
    """Tier B micro-prompt router — ~80 tokens vs ~268 for the full version.

    Returns the same dict schema as llm_router().
    Activated when USE_LLM_ROUTER_LEGACY=false.
    Shadow-validate for 1 week; require <2% disagreement before switching.
    """
    prompt = (
        "ERP router. Reply ONLY JSON (one line): "
        '{"is_erp":true|false,"status":"COMPLETE|VAGUE|NOT_ERP","topic":"...","suggestions":[]}\n'
        "VAGUE = bare ERP noun with NO verb/question word/filter (e.g. 'sales', 'customers').\n"
        "NOT_ERP = unrelated to business/ERP. COMPLETE = everything else.\n"
        f"Q: {query}"
    )
    _fail_open = _deterministic_router_fallback(query)
    try:
        resp = create_structured_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 60,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            caller="INTENT ROUTER MICRO",
        )
        raw = resp.choices[0].message.content or ""
        track_response_usage(resp, prompt, raw, caller="llm_router_micro")
        parsed = json.loads(raw)
        status_raw = (parsed.get("status") or "COMPLETE").upper().strip()
        status = "vague" if status_raw == "VAGUE" else ("not_erp" if status_raw == "NOT_ERP" else "complete")
        is_erp = bool(parsed.get("is_erp", True)) and status != "not_erp"
        result = {
            "is_erp": is_erp,
            "status": status,
            "topic": parsed.get("topic", "") or "",
            "suggestions": parsed.get("suggestions", []) if status == "vague" else [],
        }
        log.info("LLM ROUTER (micro): '%s' → erp=%s status=%s", query[:80], is_erp, status)
        return result
    except Exception as e:
        log.warning("LLM ROUTER micro failed: %s — deterministic fallback used", e)
        return _fail_open


def llm_router(query: str, groq_client) -> dict:
    """
    Consolidated LLM call handling ERP guard + completeness + vague detection.

    Tier B: when USE_LLM_ROUTER_LEGACY=false, routes through _llm_router_micro
    (~80 tokens). Otherwise uses the full prompt (~268 tokens).

    Returns dict:
        is_erp:      bool   — True if ERP-related (replaces erp_guard)
        status:      "complete" | "vague" | "not_erp"
        topic:       str    — detected topic (used for vague clarification)
        suggestions: list[str] — 3 suggestions when vague, else []

    Fails open: on error returns {is_erp: True, status: "complete", ...}.
    """
    if not USE_LLM_ROUTER_LEGACY:
        micro_result = _llm_router_micro(query, groq_client)
        if SHADOW_VALIDATE_ROUTER:
            # Shadow: also run legacy path and log any disagreement.
            # Enable for 48 h post-flip; disable once disagreement rate < 2%.
            try:
                legacy_result = _llm_router_legacy(query, groq_client)
                if legacy_result.get("status") != micro_result.get("status"):
                    log.warning(
                        "SHADOW ROUTER DISAGREEMENT (llm): micro=%r legacy=%r query=%r",
                        micro_result.get("status"), legacy_result.get("status"), query[:120],
                    )
                else:
                    log.debug("SHADOW ROUTER OK (llm): status=%r query=%r",
                              micro_result.get("status"), query[:60])
            except Exception as e:
                log.debug("SHADOW ROUTER legacy call failed: %s", e)
        return micro_result

    return _llm_router_legacy(query, groq_client)


def _llm_router_legacy(query: str, groq_client) -> dict:
    """Legacy full-prompt router (~268 tokens). Called directly or via shadow mode."""
    system_prompt = (
        "Router for MyzzBooks ERP sales assistant. Classify the user input.\n"
        "Reply ONLY JSON: "
        '{"is_erp":true|false,"status":"COMPLETE|VAGUE|NOT_ERP","topic":"...","suggestions":["...","...","..."]}\n'
        "is_erp: true if about ERP/business/sales/customers/invoices/products/payments, else false.\n"
        "status:\n"
        "  COMPLETE = any answerable question — includes ranking/superlative queries "
        "('top 5 products', 'best customer', 'popular items', 'which product is good', "
        "'top product by sales', 'best selling items', 'which item is popular'), "
        "aggregate/filter/time queries ('total sales today', 'invoices for March'), "
        "and ANY input that has a verb, question word, ranking adjective, or "
        "superlative combined with an ERP noun.\n"
        "  VAGUE = ONLY a bare ERP noun/word with NO verb, NO question word, NO "
        "ranking/filter/time/aggregate signal — e.g. 'sales', 'customers', 'products', "
        "'invoices', 'some data', 'show data'.\n"
        "  NOT_ERP = unrelated to ERP/business.\n"
        "suggestions: 3 short (<50 char) example questions only when VAGUE, else [].\n"
        "If NOT_ERP then is_erp=false."
    )
    try:
        resp = create_structured_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                "max_tokens": 90,
                "temperature": 0,
                "response_format": {"type": "json_object"},
            },
            caller="INTENT ROUTER",
        )
        raw = resp.choices[0].message.content or ""
        track_response_usage(
            resp,
            system_prompt + query,
            raw,
            caller="llm_router",
        )
        parsed = json.loads(raw)
        status_raw = (parsed.get("status") or "COMPLETE").upper().strip()
        if status_raw == "VAGUE":
            status = "vague"
        elif status_raw == "NOT_ERP":
            status = "not_erp"
        else:
            status = "complete"
        is_erp = bool(parsed.get("is_erp", True)) and status != "not_erp"
        result = {
            "is_erp": is_erp,
            "status": status,
            "topic": parsed.get("topic", "") or "",
            "suggestions": parsed.get("suggestions", []) if status == "vague" else [],
        }
        log.info("LLM ROUTER: '%s' → erp=%s status=%s topic=%s",
                 query[:80], is_erp, status, result["topic"])
        return result
    except Exception as e:
        log.warning("LLM ROUTER failed: %s — deterministic fallback used", e)
        return _deterministic_router_fallback(query)


def classify_clarification_response(
    user_input: str,
    clarifier_question: str,
    original_query: str,
    groq_client,
) -> str:
    """
    Generic classifier: determine if user input is a SELECTION (answering the
    clarification), a NEW_QUERY (asking something unrelated), or a FUSED_RESPONSE
    (answering in a way that should be merged with the original query).

    Handles ALL clarification types — product, customer, year, journal type,
    salesman, location, etc.

    Returns one of: "NEW_QUERY", "SELECTION", "FUSED_RESPONSE", "CANCEL_RESET"
    """
    _norm = (user_input or "").strip().lower().rstrip(".!?")
    _raw = user_input or ""

    if RESET_CONTEXT_PAT.search(_raw) or re.fullmatch(
        r"\s*(?:cancel|skip|clear|reset|start\s+over|leave\s+it|forget\s+it|ignore\s+it|not\s+now)\s*",
        _raw,
        re.IGNORECASE,
    ):
        log.info("CLASSIFY_CLAR: '%s' → CANCEL_RESET (fast-path reset)", user_input[:60])
        return "CANCEL_RESET"

    # Fast-path: obvious selection tokens
    _SELECTION_TOKENS = {
        "both", "all", "show both", "show all", "all of them", "both of them",
        "everything", "show everything", "any", "either",
    }
    if _norm in _SELECTION_TOKENS:
        log.info("CLASSIFY_CLAR: '%s' → SELECTION (fast-path token)", user_input[:60])
        return "SELECTION"
    _stripped = _norm.replace(" and ", ",").replace(" ", "").replace(",", "")
    if _stripped.isdigit() and len(_stripped) <= 4:
        log.info("CLASSIFY_CLAR: '%s' → SELECTION (fast-path numeric)", user_input[:60])
        return "SELECTION"
    if _raw.startswith("__col__:") or "|||" in _raw:
        log.info("CLASSIFY_CLAR: '%s' → SELECTION (fast-path internal token)", _raw[:60])
        return "SELECTION"

    system_prompt = (
        "You are a chatbot intent detector.\n\n"
        "The system asked a clarification question and the user responded.\n"
        f"Clarification question: {clarifier_question}\n"
        f"Original query: {original_query}\n\n"
        "Determine if the user's response is:\n"
        "- SELECTION: picking from options (a name, code, number, 'both', 'first one', etc.)\n"
        "- NEW_QUERY: asking something completely unrelated, ignoring the clarification\n"
        "- CANCEL_RESET: cancelling, clearing, resetting, or explicitly rejecting the clarification\n"
        "- FUSED_RESPONSE: answering with a value that should be merged into the original "
        "query (e.g. 'sales', 'last month', '2025', 'customer X')\n\n"
        "Reply with EXACTLY one word: NEW_QUERY or SELECTION or FUSED_RESPONSE or CANCEL_RESET"
    )

    try:
        resp = create_short_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_input},
                ],
                "max_tokens": 10,
                "temperature": 0,
            },
            caller="CLARIFICATION RESPONSE CLASSIFIER",
        )
        raw = (resp.choices[0].message.content or "").strip().upper()
        track_response_usage(
            resp,
            system_prompt + user_input,
            raw,
            caller="classify_clarification",
        )

        # Validate response is one of the expected values
        if "CANCEL_RESET" in raw:
            result = "CANCEL_RESET"
        elif "NEW_QUERY" in raw:
            result = "NEW_QUERY"
        elif "FUSED_RESPONSE" in raw:
            result = "FUSED_RESPONSE"
        else:
            result = "SELECTION"
        log.info("CLASSIFY_CLAR: '%s' → %s (raw=%s)", user_input[:60], result, raw)
        return result

    except Exception as e:
        fallback = _deterministic_clarification_fallback(user_input, clarifier_question, original_query)
        log.warning(
            "CLASSIFY_CLAR LLM failed: %s — deterministic fallback=%s",
            e,
            fallback,
        )
        return fallback


def _deterministic_clarification_fallback(
    user_input: str,
    clarifier_question: str,
    original_query: str,
) -> str:
    """Conservative fallback for clarification-response classification."""
    _norm = (user_input or "").strip().lower().rstrip(".!?")
    _raw = user_input or ""
    if RESET_CONTEXT_PAT.search(_raw):
        return "CANCEL_RESET"

    if _norm in {"both", "all", "everything", "any", "either"}:
        return "SELECTION"

    content_words = [w for w in re.findall(r"[a-z]+", _norm) if len(w) >= 2]
    if not content_words:
        return "NEW_QUERY"

    question_like = bool(
        re.search(r"\b(what|when|where|why|who|how|which|show|give|list|tell|find|explain|describe|display)\b", _norm)
        or _raw.strip().endswith("?")
    )
    if question_like or len(content_words) >= 6:
        return "NEW_QUERY"

    has_business_signal = bool(
        re.search(r"\b(last|next|this|that|before|after|top|highest|lowest|first|second|third|month|year|week|day|gst|customer|product|invoice|sales|amount|revenue|tax|date)\b", _norm)
        or re.search(r"\b(customer|product|sales|invoice|gst|month|year|date)\b", (clarifier_question or original_query or "").lower())
    )
    if has_business_signal:
        return "FUSED_RESPONSE"

    if len(content_words) <= 3:
        return "SELECTION"

    return "NEW_QUERY"
