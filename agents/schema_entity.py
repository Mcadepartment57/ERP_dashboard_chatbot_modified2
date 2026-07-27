"""
Schema + Entity Agent node.

Deterministic sequential pipeline â€” zero LLM calls in this node.

Pipeline:
  1. link_schema        â€” SchemaLinker.link()          (deterministic)
  2. detect_date        â€” detect_date_keyword() regex   (deterministic)
  3. get_examples       â€” ExampleStore.select_examples() (deterministic)
  4. extract_entity_refs â€” token extraction, no LLM     (deterministic)
  5. resolve_entities   â€” cross-column fuzzy match + confidence scoring (deterministic)
  6. clarification      â€” state return if ambiguous     (deterministic)
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Dict, Tuple, Optional

from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_structured_chat_completion,
)
from pipeline.date_utils import detect_date_keyword, parse_explicit_date_keyword
from pipeline.clarification import check_clarification_needed, ClarificationRequest, ClarificationOption
from pipeline.intent_classifier import Intent, IMPLICIT_FOLLOWUP_PAT
from pipeline.entity_extractor import ExtractedEntities
from pipeline.entity_confidence import calculate_entity_confidence
from pipeline.query_slots import extract_query_slots, inject_exact_filters
from agents.state import AgentState
from agents.timeout_utils import with_node_timeout
from config import (
    CUSTOMER_DRILLDOWN_THRESHOLD, SALESMAN_DRILLDOWN_THRESHOLD,
    PRODUCT_DRILLDOWN_THRESHOLD, ENTITY_INTENT_DETECTION_ENABLED, LLM_MODEL,
    ENTITY_GATE_FALLBACK_MODEL,
)

if TYPE_CHECKING:
    from agents.dependencies import AgentDependencies


# Frame-aware rescue helper: if the normalized query frame already carries
# enough structured context, later clarification should be avoided.
def _query_frame_has_actionable_slots(frame: Optional[Dict]) -> bool:
    if not isinstance(frame, dict) or not frame:
        return False
    for key in ("metric", "dimension", "period_keyword", "tax_mode", "result_scope", "sort", "grain"):
        val = frame.get(key)
        if val not in (None, "", [], {}):
            return True
    if frame.get("limit") not in (None, "", [], {}):
        return True
    entities = frame.get("entities") or {}
    return bool(entities)


# â”€â”€ Continuity-signal helper for topic-shift detection â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# Canonical implementation lives in pipeline/context_resolver.has_continuity_signal
# (promoted there in PR 2 so the Backend Context Resolver and schema_entity share
# one definition). This 3-arg shim preserves the legacy signature â€” the unused
# standalone_query parameter is intentionally NOT checked: the router LLM can
# hallucinate inheritance into rewrites, so only the raw user input is trusted.
from pipeline.context_resolver import has_continuity_signal as _has_continuity_signal_impl


def _has_continuity_signal(raw_query: str, standalone_query: str, pre_resolved: Dict) -> bool:
    """Backward-compat shim â€” delegates to pipeline.context_resolver.has_continuity_signal.

    The `standalone_query` argument is intentionally unused (the router rewrite
    is not trusted because the LLM sometimes hallucinates inheritance into it).
    Kept in the signature so existing call-sites don't need to change.
    """
    return _has_continuity_signal_impl(raw_query, pre_resolved)


# â”€â”€ Serialise ClarificationRequest for interrupt payload â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _clarif_to_dict(cr: ClarificationRequest) -> Dict:
    result = {
        "question": cr.question,
        "options": [{"label": o.label, "value": o.value} for o in cr.options],
        "field": cr.field,
        "original_query": cr.original_query,
        "allow_multiple": cr.allow_multiple,
        "context_text": cr.context_text,
    }
    if cr.column_groups:
        result["column_groups"] = cr.column_groups
    if cr.matches_by_col:
        result["matches_by_col"] = cr.matches_by_col
    if cr.cross_ref:
        result["cross_ref"] = cr.cross_ref
    return result


# â”€â”€ Step 4: direct (LLM-free) entity token extraction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

# Honorific titles â€” when one of these precedes a name, combine them into a
# single candidate ("mr ashraf") so the fuzzy matcher can find DB entries that
# store the title as part of the name (e.g. Salesman = "Mr. Ashraf").
_HONORIFIC_TITLES: frozenset = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sir", "madam", "sheikh", "haji", "eng",
})

# Words that are never entity names â€” same set as pipeline/nl2sql_pipeline.py
_SCHEMA_ENTITY_SKIP_WORDS: frozenset = frozenset({
    "which", "who", "what", "where", "when", "how", "is", "are", "was",
    "were", "has", "have", "had", "does", "that", "those", "these", "the",
    "a", "an", "and", "or", "for", "of", "in", "on", "at", "to", "by",
    "with", "from", "as", "me", "my", "our", "its",
    "give", "show", "tell", "get", "find", "list", "display", "fetch",
    "selling", "sold", "purchased", "bought", "ordered", "delivered",
    "performing", "performed", "generated", "achieved", "made",
    "year", "month", "week", "day", "today", "yesterday", "quarter",
    # Plural time words â€” appear in queries but are never entity names
    "years", "months", "weeks", "days", "quarters",
    "jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
    "oct", "nov", "dec", "january", "february", "march", "april",
    "june", "july", "august", "september", "october", "november", "december",
    "last", "this", "next", "current", "previous", "recent", "past",
    "balance", "outstanding", "pending", "invoice", "invoices", "order",
    "orders", "quotation", "quotations", "inquiry", "enquiry", "enquiries",
    "return", "returns", "delivery", "deliveries", "sales", "revenue",
    "amount", "value", "quantity", "count", "number", "rate", "percent",
    "stock", "stocks", "inventory",
    # Financial metric words â€” never standalone entity names in ERP queries
    "discount", "discounts", "discounted",
    "profit", "profits", "loss", "losses", "margin", "margins",
    "payment", "payments", "collection", "collections",
    "receipt", "receipts", "credit", "debit",
    "price", "prices", "cost", "costs", "charge", "charges",
    "total", "subtotal", "nettotal", "grand",
    "performance", "performer", "performers", "performing", "ranking",
    # Universal quantifiers / query operators â€” never entity names
    "every", "each", "all", "any", "none", "both",
    # Common query adjectives / comparators
    "more", "less", "higher", "lower", "greater", "smaller", "fewer",
    "having", "compare", "compared", "versus", "against",
    "wise", "based", "overall", "across", "among", "between", "above",
    "below", "over", "under", "than", "into",
    # Prepositions / conjunctions / structural words (Ã¢â€°Â¥4 chars) â€” never entity names
    "without", "within", "about", "after", "before", "since", "until",
    "against", "along", "around", "beside", "except", "inside", "outside",
    "toward", "through", "during", "despite", "beyond",
    "although", "because", "however", "therefore", "whereas", "whether",
    "also", "even", "just", "like", "much", "only", "same",
    "some", "such", "them", "then", "there", "their", "they", "very", "well",
    "will", "your", "here", "been", "upon", "when", "thus", "else", "from",
    "report", "data", "details", "info", "information", "summary",
    "product", "products", "customer", "customers", "salesman", "salesmen",
    "item", "items", "category", "brand", "type", "group", "region",
    "city", "state", "location", "area", "zone", "district",
    # Ranking operators
    "top", "bottom", "best", "worst", "highest", "lowest", "most", "least",
    "first", "latest", "recent", "newest", "oldest",
})


# Maps user-visible column labels (and synonyms) to internal column types.
# These are the words users type when they explicitly specify what they mean,
# e.g. "sales by customer prestige" or "salesperson ahmed this month".
_COLUMN_HINT_MAP: dict = {
    "customer": "customer", "customers": "customer",
    "client": "customer", "clients": "customer",
    "consumer": "customer", "consumers": "customer",
    "party": "customer", "parties": "customer",
    "buyer": "customer", "buyers": "customer",
    "account": "customer", "accounts": "customer",
    "salesman": "salesman", "salesmen": "salesman",
    "salesperson": "salesman", "salespersons": "salesman",
    "salespeople": "salesman", "salesrep": "salesman",
    "salesexecutive": "salesman",
    "product": "product", "products": "product",
    "item": "product", "items": "product",
    "goods": "product", "material": "product", "materials": "product",
    "sku": "product",
    "location": "location", "locations": "location",
    "city": "location", "cities": "location",
    "branch": "location", "branches": "location",
    "place": "location", "area": "location",
    "region": "location", "zone": "location",
}


def _get_column_hint_for_token(query: str, tok: str) -> Optional[str]:
    """Return the column type if `tok` immediately follows a column keyword in the query.

    Examples:
      "sales by customer prestige this month"  + tok="prestige"  â†’ "customer"
      "salesperson ahmed this year"            + tok="ahmed"     â†’ "salesman"
      "show me sales of prestige"              + tok="prestige"  â†’ None
    """
    q_lower = query.lower()
    tok_lower = re.escape(tok.lower())
    for keyword, col_type in _COLUMN_HINT_MAP.items():
        # Match column-keyword hints even when the extracted token is only the
        # final word of a longer name, e.g. "customer named pro prestige" with
        # tok="prestige".
        pattern = (
            r'\b' + re.escape(keyword) + r'\b'
            r'(?:\s+(?:named?|called|for|of|is))?'
            r'(?:\s+\w+){0,4}\s+'
            + tok_lower + r'\b'
        )
        if re.search(pattern, q_lower):
            return col_type
    return None


# â”€â”€ LLM entity gate â€” single source of truth for entity candidate extraction â”€â”€

import json as _json

_ENTITY_GATE_SYSTEM = (
    "You are a named-entity extractor for an ERP sales chatbot.\n"
    "Output ONLY a JSON object: {\"entities\": [\"Name1\", \"Name2\"]} â€” no prose, no explanation.\n"
    "If there are no named entities, output: {\"entities\": []}\n\n"
    "EXTRACT: proper names only â€” company names, person names, product/brand names, city/branch names.\n"
    "DO NOT extract:\n"
    "- Action verbs or gerunds (creating, using, make, build, open, entering, adding, saving, etc.)\n"
    "- Status/condition words (pending, overdue, delivered, approved, converted, returned, etc.)\n"
    "- Generic ERP terms (invoice, order, quotation, inquiry, sales, payment, balance, total, etc.)\n"
    "- Time or date references (today, yesterday, this month, last year, Q1, january, etc.)\n"
    "- Pronouns and follow-up words (this, that, it, those, what, how, which, after, before)\n"
    "- Conversational phrases (tell me more, explain this, what can I do with this, etc.)\n\n"
    "EXAMPLES:\n"
    "Q: 'total quotations converted to invoice last month'  â†’ {\"entities\": []}\n"
    "Q: 'customers with overdue payments'                   â†’ {\"entities\": []}\n"
    "Q: 'so after creating this what can I make using this' â†’ {\"entities\": []}\n"
    "Q: 'what can I do with this'                          â†’ {\"entities\": []}\n"
    "Q: 'show me highest sales month this year'             â†’ {\"entities\": []}\n"
    "Q: 'sales of VEEN by Ahmed this month'                 â†’ {\"entities\": [\"VEEN\", \"Ahmed\"]}\n"
    "Q: 'orders from Al Futtaim'                           â†’ {\"entities\": [\"Al Futtaim\"]}\n"
    "Q: 'sales in Dubai branch last month'                  â†’ {\"entities\": [\"Dubai\"]}\n"
    "Q: 'sales of prestige last month'                      â†’ {\"entities\": [\"prestige\"]}"
    + UNTRUSTED_DATA_RULES
)


def _llm_entity_gate(query: str, groq_client, model: str) -> list | None:
    """LLM-only entity extraction â€” the single source of truth for named entity detection.

    Uses response_format=json_object so the API enforces valid JSON at the protocol level;
    the model physically cannot return narrative text instead of the expected structure.

    Returns:
      list  â€” candidates as (text, None) tuples (empty list = no entities found).
      None  â€” only when the API call itself fails (network error, rate limit exhausted).
              Callers treat None as "no entities" â€” they do NOT fall back to direct extraction.

    Design principle: the LLM is the only authority on whether a token is a proper name.
    Regex/keyword heuristics (direct extraction) are too brittle â€” they match common English
    words like "creating", "using", "make" as false-positive entity candidates.
    On any failure the safe default is [] (no entities), not a keyword guess.
    """

    # â”€â”€ Stage 1: API call with JSON mode enforced â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # JSON mode is preserved through the shared OpenAI/Groq compatibility path.
    def _call_model(m: str):
        kwargs = dict(
            model=m,
            messages=[
                {"role": "system", "content": _ENTITY_GATE_SYSTEM},
                {"role": "user", "content": query},
            ],
            max_tokens=100,
            temperature=0,
            response_format={"type": "json_object"},
        )
        return create_structured_chat_completion(
            groq_client,
            kwargs,
            caller="SCHEMA ENTITY GATE",
        )

    resp = None
    try:
        resp = _call_model(model)
    except Exception as exc:
        exc_str = str(exc)
        _is_rate_limit = "429" in exc_str or "RateLimitError" in type(exc).__name__
        _is_not_found = "404" in exc_str or "NotFoundError" in type(exc).__name__

        if _is_not_found:
            log.warning("[SchemaEntity] LLM entity gate: model not found (404) â€” no entities")
            return None

        elif _is_rate_limit and ENTITY_GATE_FALLBACK_MODEL and ENTITY_GATE_FALLBACK_MODEL != model:
            log.warning(
                "[SchemaEntity] LLM entity gate: primary rate-limited (429) â€” retrying with %s",
                ENTITY_GATE_FALLBACK_MODEL,
            )
            try:
                resp = _call_model(ENTITY_GATE_FALLBACK_MODEL)
            except Exception as exc2:
                log.warning("[SchemaEntity] LLM entity gate: fallback model also failed (%s) â€” no entities", exc2)
                return None
        else:
            log.warning("[SchemaEntity] LLM entity gate: API call failed (%s: %s) â€” no entities", type(exc).__name__, exc)
            return None

    # â”€â”€ Stage 2: Token tracking (non-fatal) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    try:
        from utils.token_tracker import track_token_usage
        track_token_usage(
            input_tokens=getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0,
            output_tokens=getattr(resp.usage, "completion_tokens", 0) if resp.usage else 0,
            caller="schema_entity_gate",
        )
    except Exception:
        pass

    # â”€â”€ Stage 3: Parse JSON response â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # With json_object mode enabled the model always returns valid JSON.
    # The parse block is still guarded for safety (non-json_object retry path).
    try:
        content = resp.choices[0].message.content
        log.info("[SchemaEntity] LLM entity gate raw: %r", str(content)[:120] if content else None)

        if isinstance(content, list):
            raw = " ".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
        elif content is not None:
            raw = str(content)
        else:
            raw = ""

        raw = re.sub(r"```(?:json)?\s*|\s*```", "", raw).strip()
        if not raw:
            log.info("[SchemaEntity] LLM entity gate: empty response â†’ no entities")
            return []

        data = _json.loads(raw)

        # Accept {"entities": [...]} or a bare array
        entities_list = data.get("entities", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])

        candidates: list = []
        seen: set = set()
        for v in entities_list:
            if not v or str(v).strip().lower() in ("null", "none", ""):
                continue
            name = str(v).strip().lower()
            # Drop tokens the LLM shouldn't have included (date phrases, known skip-words)
            if name in _SCHEMA_ENTITY_SKIP_WORDS:
                log.info("[SchemaEntity] LLM entity gate â†’ skip-word filtered: '%s'", name)
                continue
            if detect_date_keyword(name):
                log.info("[SchemaEntity] LLM entity gate â†’ date phrase filtered: '%s'", name)
                continue
            if name not in seen:
                seen.add(name)
                candidates.append((name, None))

        log.info("[SchemaEntity] LLM entity gate â†’ entities=%s candidates=%s", entities_list, [c for c, _ in candidates])
        return candidates

    except Exception as exc:
        # With json_object mode this should never happen.  If it does (non-json_object retry
        # path, or malformed partial response), return [] â€” not the direct-extraction fallback.
        # The LLM is the authority; a parse failure means "no usable entities found".
        log.warning("[SchemaEntity] LLM entity gate: parse error (%s: %s) â†’ returning []", type(exc).__name__, exc)
        return []


# â”€â”€ Step 5: cross-column entity resolution with confidence scoring â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _title_filter(candidate: str, matches: list) -> list:
    """For a combined title+name candidate (e.g. 'mr ashraf'), keep only DB
    values whose stored name also contains the title token.  This prevents
    token_set_ratio from matching unrelated entities that share only the bare
    name (e.g. customer 'Ashraf Trading' being matched by 'mr ashraf')."""
    parts = candidate.split()
    if not parts or parts[0] not in _HONORIFIC_TITLES:
        return matches  # not a title candidate â€” no filtering
    title = parts[0]
    kept = []
    for m in matches:
        m_lower = m.lower()
        # Accept if the title appears as a word-boundary token (handles "mr.", "mr ", etc.)
        if re.search(r'\b' + re.escape(title) + r'\.?\b', m_lower):
            kept.append(m)
    return kept


def _resolve_entities_sync(
    entity_extractor,
    query: str,
    candidates: list,
    date_keyword: str = None,
    table_names: list = None,
    schema_registry=None,
) -> Tuple[Optional[ExtractedEntities], dict, dict]:
    """
    Fuzzy-match candidate tokens against ALL DB columns simultaneously.

    Each token is tried against customer, salesman, and product. When a token
    matches only one column it is auto-resolved. When it matches multiple columns
    confidence scoring picks the winner (or flags for clarification).

    For combined title+name candidates (e.g. 'mr ashraf') the matches are first
    filtered to only DB values that contain the title word.  If no title-bearing
    matches exist, the search is retried with just the bare name so that entities
    stored without the honorific (e.g. Salesman = 'Ashraf') are still found via
    confidence scoring.

    When date_keyword is provided (e.g. "THIS_MONTH", "THIS_YEAR"), the entity
    matching uses date-filtered queries FIRST to find entities active in that period.

    Returns:
        entities_obj    â€” ExtractedEntities instance (for clarification check)
        resolved_dict   â€” column-name-keyed dict for NL2SQLGenerator  e.g. {"Customer Name": "Mr. Ashraf"}
        ambiguous_info  â€” {"customer": True, ...} for any ambiguous refs
    """
    try:
        entity_extractor._ensure_db_values_loaded()
    except Exception as exc:
        log.warning("[SchemaEntity] _ensure_db_values_loaded error: %s", exc)
        return None, {}, {}

    entities = ExtractedEntities(raw_query=query)
    resolved: dict = {}
    ambiguous_info: dict = {}
    resolved_count = 0

    already_resolved_tokens: set = set()

    for candidate_entry in candidates:
        # candidates is a list of (text, constituents_or_None[, llm_hint_col]) tuples
        llm_hint_col = None
        if isinstance(candidate_entry, tuple):
            tok = candidate_entry[0]
            constituents = candidate_entry[1] if len(candidate_entry) > 1 else None
            llm_hint_col = candidate_entry[2] if len(candidate_entry) > 2 else None
        else:
            tok, constituents = candidate_entry, None

        if tok in already_resolved_tokens:
            continue
        # Skip if all constituent tokens were already consumed by a phrase match
        if constituents and all(c in already_resolved_tokens for c in constituents):
            continue
        # Skip any candidate that is itself a date/time phrase (e.g. "this year", "last month").
        # These are temporal references, not entity names â€” matching them against customer/
        # salesman columns always produces false cross-column collisions.
        if detect_date_keyword(tok):
            log.info("[SchemaEntity] resolve_entities â†’ skipping date-phrase candidate '%s'", tok)
            continue

        # When date_keyword is present, use date-filtered queries FIRST to find
        # only entities active in that period (e.g., customers with sales "this year").
        # For EXPLICIT dates (e.g. "march"), resolve to a concrete month+year keyword
        # so the entity queries can filter by that specific period.
        _effective_date_keyword = date_keyword
        if date_keyword == "EXPLICIT":
            _parsed = parse_explicit_date_keyword(query)
            if _parsed:
                _effective_date_keyword = _parsed
        _use_date_filter = bool(
            _effective_date_keyword and _effective_date_keyword not in ("EXPLICIT", None)
        )
        _had_date_filter = bool(_use_date_filter)  # preserve before potential fallback reset
        c_matches, s_matches, p_matches, l_matches = [], [], [], []
        # Track whether each column's matches came from the date-filtered query (True)
        # or from the all-time fallback (False). Used to avoid claiming "had sales in X"
        # for results that were never actually date-filtered.
        _c_date_filtered = False
        _s_date_filtered = False
        _p_date_filtered = False

        # Location matching â€” always run (no date-filtered variant needed)
        try:
            if hasattr(entity_extractor, "resolve_location_multiple"):
                l_matches = entity_extractor.resolve_location_multiple(tok, max_results=5)
        except Exception:
            l_matches = []

        if _use_date_filter:
            # Try date-filtered FIRST - only entities with activity in date period
            try:
                c_matches = entity_extractor.query_customers_with_date(
                    tok, _effective_date_keyword, max_results=CUSTOMER_DRILLDOWN_THRESHOLD
                )
                if c_matches:
                    _c_date_filtered = True
            except Exception:
                c_matches = []
            try:
                s_matches = entity_extractor.query_salesman_with_date(
                    tok, _effective_date_keyword, max_results=SALESMAN_DRILLDOWN_THRESHOLD
                )
                if s_matches:
                    _s_date_filtered = True
            except Exception:
                s_matches = []
            try:
                p_matches = entity_extractor.query_products_with_date(
                    tok, _effective_date_keyword, max_results=PRODUCT_DRILLDOWN_THRESHOLD + 1
                )
                if p_matches:
                    _p_date_filtered = True
            except Exception:
                p_matches = []

            # If date filter found salesman/customer but NOT products, also run
            # all-time product matching so cross-column disambiguation can work.
            # A product brand like "Prestige" may have sales in the period yet the
            # date-filtered product query can return empty (e.g. HAVING SUM<=0 due
            # to returns). Without this, the product entity is silently dropped and
            # NL2SQL has to guess the entity type from query text alone.
            if _use_date_filter and not p_matches and (c_matches or s_matches):
                try:
                    p_matches = entity_extractor.resolve_product_multiple(
                        tok, max_results=PRODUCT_DRILLDOWN_THRESHOLD + 1
                    )
                    _p_date_filtered = False  # mark as all-time, not date-filtered
                except Exception:
                    p_matches = []

            # Similarly, check all-time customer if date-filtered customer is empty
            # but another column has results. This ensures customers with no sales in
            # the period (e.g. "Prestige" with no April sales) still appear as a
            # clarification option rather than being silently dropped.
            if _use_date_filter and not c_matches and (s_matches or p_matches):
                try:
                    _c_alltime = entity_extractor.resolve_customer_multiple(
                        tok, max_results=CUSTOMER_DRILLDOWN_THRESHOLD
                    )
                    if _c_alltime:
                        c_matches = _c_alltime
                        _c_date_filtered = False
                        log.info(
                            "[SchemaEntity] all-time customer fallback '%s' â†’ %d match(es)",
                            tok, len(c_matches),
                        )
                except Exception:
                    pass

            # Similarly, check all-time salesman if date-filtered salesman is empty
            # but another column has results.
            if _use_date_filter and not s_matches and (c_matches or p_matches):
                try:
                    _s_alltime = entity_extractor.resolve_salesman_multiple(
                        tok, max_results=SALESMAN_DRILLDOWN_THRESHOLD
                    )
                    if _s_alltime:
                        s_matches = _s_alltime
                        _s_date_filtered = False
                        log.info(
                            "[SchemaEntity] all-time salesman fallback '%s' â†’ %d match(es)",
                            tok, len(s_matches),
                        )
                except Exception:
                    pass

            # Fall back to all-time if date-filtered returned empty.
            # For each category: if date-filtered empty AND all-time has matches,
            # signal "no data in period" to avoid confusing all-time results.
            if not c_matches and not s_matches and not p_matches:
                _use_date_filter = False
                if _had_date_filter:
                    _peek_customers = []
                    _peek_salesmen = []
                    _peek_products = []
                    # Check all-time counts per category
                    try:
                        _peek_customers = entity_extractor.resolve_customer_multiple(
                            tok, max_results=CUSTOMER_DRILLDOWN_THRESHOLD + 1
                        )
                    except Exception:
                        pass
                    try:
                        _peek_salesmen = entity_extractor.resolve_salesman_multiple(
                            tok, max_results=SALESMAN_DRILLDOWN_THRESHOLD + 1
                        )
                    except Exception:
                        pass
                    try:
                        _peek_products = entity_extractor.resolve_product_multiple(
                            tok, max_results=PRODUCT_DRILLDOWN_THRESHOLD + 1
                        )
                    except Exception:
                        pass
                    # If date-filtered empty and any all-time entity OR location matched,
                    # signal "no data in period" â€” never fall back to location or all-time data.
                    _has_any_alltime = (
                        len(_peek_customers) > 0
                        or len(_peek_salesmen) > 0
                        or len(_peek_products) > 0
                    )
                    if _has_any_alltime or l_matches:
                        # Secondary check: entity may have activity in other linked
                        # tables that the primary date-filtered queries don't cover.
                        # For example, balance/ledger queries only exist in
                        # V_CustomerJournalTransactions, not in V_InvoiceHeader.
                        # Check every linked table that has the entity column; if
                        # ANY has data in the period, don't signal no_data_in_period.
                        _found_in_linked = False
                        if table_names and schema_registry and _effective_date_keyword:
                            _entity_col = None
                            if _peek_customers:
                                _entity_col = getattr(entity_extractor, "_customer_col", "Customer Name")
                            elif _peek_salesmen:
                                _entity_col = getattr(entity_extractor, "_salesman_col", None)
                            if _entity_col:
                                for _tbl in table_names:
                                    try:
                                        if not schema_registry.column_exists(_entity_col, _tbl):
                                            continue
                                    except Exception:
                                        continue
                                    try:
                                        _tbl_matches = entity_extractor.query_entity_in_view(
                                            entity_col=_entity_col,
                                            name_ref=tok,
                                            date_keyword=_effective_date_keyword,
                                            view=_tbl,
                                        )
                                        if _tbl_matches:
                                            _found_in_linked = True
                                            log.info(
                                                "[SchemaEntity] '%s' found in linked table "
                                                "%s for %s â€” skipping no_data_in_period",
                                                tok, _tbl, _effective_date_keyword,
                                            )
                                            break
                                    except Exception:
                                        continue

                        if _found_in_linked:
                            # Entity has activity in a linked table â€” fall through
                            # so it gets resolved from all-time data. The SQL
                            # generator will still apply the date filter.
                            pass
                        else:
                            # Entity searched for has no data in this period (either it exists
                            # all-time, or only a location matched coincidentally).
                            # Never fall back to location or all-time data â€” tell the user
                            # there is no data for this period.
                            ambiguous_info.setdefault("no_data_in_period", []).append(
                                {"ref": tok, "date_keyword": _effective_date_keyword}
                            )
                            log.info(
                                "[SchemaEntity] '%s' has no activity in %s period"
                                " â†’ no_data_in_period (customers=%d, salesmen=%d, products=%d)",
                                tok, _effective_date_keyword,
                                len(_peek_customers), len(_peek_salesmen), len(_peek_products),
                            )
                            continue  # skip token â€” handled via immediate response

        # When date filter is active, keep date-filtered results as-is â€” including
        # empty ones. Never fill an empty date-filtered column with all-time data.
        if not _use_date_filter:
            if not c_matches:
                try:
                    c_matches = entity_extractor.resolve_customer_multiple(tok, max_results=CUSTOMER_DRILLDOWN_THRESHOLD)
                except Exception:
                    c_matches = []
            if not s_matches:
                try:
                    s_matches = entity_extractor.resolve_salesman_multiple(tok, max_results=SALESMAN_DRILLDOWN_THRESHOLD)
                except Exception:
                    s_matches = []
            if not p_matches:
                try:
                    p_matches = entity_extractor.resolve_product_multiple(tok, max_results=PRODUCT_DRILLDOWN_THRESHOLD + 1)
                except Exception:
                    p_matches = []

        # For title+name candidates: narrow results to title-bearing DB values.
        # If nothing survives the filter, fall back to a bare-name search so
        # entities stored without the honorific are still reachable.
        tok_parts = tok.split()
        if len(tok_parts) > 1 and tok_parts[0] in _HONORIFIC_TITLES:
            c_filtered = _title_filter(tok, c_matches)
            s_filtered = _title_filter(tok, s_matches)
            p_filtered = _title_filter(tok, p_matches)
            if c_filtered or s_filtered or p_filtered:
                # At least one DB value has the title â€” use precise results
                c_matches, s_matches, p_matches = c_filtered, s_filtered, p_filtered
                log.info(
                    "[SchemaEntity] title-filter '%s' â†’ customer=%d salesman=%d product=%d",
                    tok, len(c_matches), len(s_matches), len(p_matches),
                )
            else:
                # No entity stores the title â€” retry with the bare name
                bare = " ".join(tok_parts[1:])
                log.info(
                    "[SchemaEntity] title-filter '%s' â†’ no title matches; "
                    "retrying with bare name '%s'",
                    tok, bare,
                )
                try:
                    c_matches = entity_extractor.resolve_customer_multiple(bare, max_results=CUSTOMER_DRILLDOWN_THRESHOLD)
                except Exception:
                    c_matches = []
                try:
                    s_matches = entity_extractor.resolve_salesman_multiple(bare, max_results=SALESMAN_DRILLDOWN_THRESHOLD)
                except Exception:
                    s_matches = []
                try:
                    p_matches = entity_extractor.resolve_product_multiple(bare, max_results=5)
                except Exception:
                    p_matches = []

        hit_cols: dict = {}
        if c_matches:
            if _use_date_filter:
                log.info("[SchemaEntity] date-filtered '%s' â†’ customer=%d (%s)", tok, len(c_matches), _effective_date_keyword)
            hit_cols["customer"] = c_matches
        if s_matches:
            hit_cols["salesman"] = s_matches
        if p_matches:
            hit_cols["product"] = p_matches
        if l_matches:
            hit_cols["location"] = l_matches

        if not hit_cols:
            continue

        # â”€â”€ Explicit column-type hint â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # When the user explicitly names the column type in their query
        # (e.g. "customer prestige", "salesperson ahmed"), restrict resolution
        # to ONLY that column.  This prevents cross-column disambiguation from
        # firing when the user has already told us what they mean.
        _col_hint = _get_column_hint_for_token(query, tok)
        if _col_hint:
            if _col_hint in hit_cols:
                # User-specified column has a match â€” narrow hit_cols to it only.
                hit_cols = {_col_hint: hit_cols[_col_hint]}
                log.info(
                    "[SchemaEntity] column hint '%s' for '%s' â†’ restricted to %s (%d match(es))",
                    _col_hint, tok, _col_hint, len(hit_cols[_col_hint]),
                )
            else:
                # User said "customer X" but X is not in customer column at all.
                log.info(
                    "[SchemaEntity] column hint '%s' for '%s' â†’ not found in %s",
                    _col_hint, tok, _col_hint,
                )
                entities.column_hint_not_found.append({"ref": tok, "col": _col_hint})
                already_resolved_tokens.add(tok)
                if constituents:
                    already_resolved_tokens.update(constituents)
                continue

        # â”€â”€ Location preposition fast-path â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # When the token immediately follows "in/at/from/to/within" in the query
        # AND fuzzy-matches a location, resolve as location without entering
        # cross-column confidence competition.
        if l_matches:
            _kw_escaped = re.escape(tok)
            if re.search(
                r'\b(?:in|at|from|to|within)\s+\S*' + _kw_escaped,
                query, re.IGNORECASE
            ):
                _assign_resolved("location", l_matches[0], entities, resolved, entity_extractor)
                resolved_count += 1
                already_resolved_tokens.add(tok)
                if constituents:
                    already_resolved_tokens.update(constituents)
                log.info(
                    "[SchemaEntity] location preposition '%s' â†’ '%s' (%d candidates)",
                    tok, l_matches[0], len(l_matches),
                )
                continue

        if len(hit_cols) == 1:
            # Unambiguous â€” only one column matched
            col, matches = list(hit_cols.items())[0]
            if len(matches) == 1:
                _assign_resolved(col, matches[0], entities, resolved, entity_extractor)
                resolved_count += 1
                already_resolved_tokens.add(tok)
                if constituents:
                    already_resolved_tokens.update(constituents)
            elif col == "location":
                # Multiple location matches â†’ auto-resolve to top match (no clarification for locations)
                _assign_resolved(col, matches[0], entities, resolved, entity_extractor)
                resolved_count += 1
                already_resolved_tokens.add(tok)
                if constituents:
                    already_resolved_tokens.update(constituents)
                log.info("[SchemaEntity] location '%s' â†’ top match '%s' (of %d)", tok, matches[0], len(matches))
            else:
                _col_df = {"customer": _c_date_filtered, "salesman": _s_date_filtered, "product": _p_date_filtered}
                _assign_ambiguous(col, tok, matches, entities, ambiguous_info,
                                  resolved=resolved, entity_extractor=entity_extractor,
                                  date_keyword=_effective_date_keyword if _col_df.get(col) else None,
                                  date_filtered=_col_df.get(col, False))
        else:
            # Multiple columns matched.
            # Location is never treated as an entity-type collision â€” it has its own
            # preposition fast-path above. Exclude it from cross-column disambiguation
            # so that "salesman + location" doesn't block resolution of the salesman.
            non_loc_hits = {k: v for k, v in hit_cols.items() if k != "location"}
            _col_df = {"customer": _c_date_filtered, "salesman": _s_date_filtered, "product": _p_date_filtered}

            if len(non_loc_hits) == 0:
                # Only location matched â€” not a real entity-type collision, skip
                pass

            elif len(non_loc_hits) == 1:
                col, matches = next(iter(non_loc_hits.items()))
                if l_matches:
                    # One entity type AND location both matched â€” ask the user to pick.
                    log.info(
                        "[SchemaEntity] cross-column '%s' â†’ %s + location collision â€” asking",
                        tok, col,
                    )
                    unresolved_entry: dict = {
                        "ref": tok,
                        "column_matches": {**non_loc_hits, "location": l_matches},
                    }
                    if _had_date_filter and _effective_date_keyword:
                        unresolved_entry["date_filtered"] = True
                        unresolved_entry["date_keyword"] = _effective_date_keyword
                    entities.unresolved_refs.append(unresolved_entry)
                    ambiguous_info["cross_column"] = True
                else:
                    # Only one entity-type matched, no location â€” auto-resolve.
                    log.info(
                        "[SchemaEntity] cross-column '%s' â†’ auto-resolved to %s (%d match(es))",
                        tok, col, len(matches),
                    )
                    if len(matches) == 1:
                        _assign_resolved(col, matches[0], entities, resolved, entity_extractor)
                        resolved_count += 1
                        already_resolved_tokens.add(tok)
                        if constituents:
                            already_resolved_tokens.update(constituents)
                    else:
                        _assign_ambiguous(col, tok, matches, entities, ambiguous_info,
                                          resolved=resolved, entity_extractor=entity_extractor,
                                          date_keyword=_effective_date_keyword if _col_df.get(col) else None,
                                          date_filtered=_col_df.get(col, False))

            # Multiple entity-type columns matched â€” always ask the user to pick.
            elif len(non_loc_hits) >= 2:
                log.info(
                    "[SchemaEntity] cross-column '%s' â†’ collision %s â€” asking column type",
                    tok, {c: len(m) for c, m in non_loc_hits.items()},
                )
                unresolved_entry: dict = {
                    "ref": tok,
                    "column_matches": {
                        **non_loc_hits,
                        **({"location": l_matches} if l_matches else {}),
                    },
                }
                if _had_date_filter and _effective_date_keyword:
                    unresolved_entry["date_filtered"] = True
                    unresolved_entry["date_keyword"] = _effective_date_keyword
                entities.unresolved_refs.append(unresolved_entry)
                ambiguous_info["cross_column"] = True

    log.info(
        "[SchemaEntity] resolve_entities â†’ resolved=%d ambiguous=%s",
        resolved_count, ambiguous_info,
    )

    if resolved:
        resolved["_raw"] = entities   # SQL Author uses this for "explicit entities" check

    return entities, resolved, ambiguous_info


def _assign_resolved(col: str, match: str, entities: ExtractedEntities, resolved: dict, entity_extractor) -> None:
    """Assign a single unambiguous match to the correct entity slot."""
    if col == "customer":
        entities.customer_names.append(match)
        resolved[entity_extractor._customer_col] = match
    elif col == "salesman":
        entities.salesman = match
        resolved[entity_extractor._salesman_col] = match
    elif col == "product":
        entities.product_names.append(match)
        resolved[entity_extractor._product_col] = match
    elif col == "location":
        resolved[entity_extractor._location_col] = match


def _pick_best_cross_col(hit_cols: dict, llm_hint_col: str, tok: str, query: str,
                          c_matches: list, s_matches: list, p_matches: list, l_matches: list) -> str:
    """Pick the most likely column when a token matches multiple columns."""
    if llm_hint_col and llm_hint_col in hit_cols:
        return llm_hint_col
    # Try confidence scoring first
    try:
        result = calculate_entity_confidence(tok, query, c_matches, s_matches, p_matches)
        if result.winner and result.winner in hit_cols:
            return result.winner
    except Exception:
        pass
    # Fallback priority: product > customer > salesman > location
    for p in ("product", "customer", "salesman", "location"):
        if p in hit_cols:
            return p
    return next(iter(hit_cols))


def _assign_ambiguous(col: str, ref: str, matches: list, entities: ExtractedEntities, ambiguous_info: dict, resolved: dict = None, entity_extractor=None, date_keyword: str = None, date_filtered: bool = False) -> None:
    """Convert a multi-match entity to a LIKE filter â€” no disambiguation popup."""
    if col == "location":
        return  # location is already auto-resolved to top match elsewhere

    col_name = None
    if entity_extractor:
        if col == "customer":
            col_name = entity_extractor._customer_col or "Customer Name"
        elif col == "product":
            col_name = entity_extractor._product_col or "Product Name"
        elif col == "salesman":
            col_name = entity_extractor._salesman_col or "Salesman"

    if col_name and resolved is not None:
        resolved.setdefault("_brand_filters", {})[col_name] = ref
        log.info(
            "[SchemaEntity] multi-match '%s' â†’ LIKE filter on [%s] (%d candidates)",
            ref, col_name, len(matches),
        )


# â”€â”€ Clarification resume helper â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _apply_clarification_choice(
    user_choice: str, resolved: dict, cr: ClarificationRequest,
    entity_extractor=None, date_keyword: str = None,
) -> dict:
    """
    Merge the user's disambiguation choice into resolved_entities.
    user_choice is a string like "1", "Prestige Construction", or a product code.

    Handles the cross-column clarification envelope formats:
      __col__:<type>:<ref>   â€” stage-1: user picked a column type (e.g. Customer vs Product)
      <type>:<name>          â€” flat picker: user picked a specific entity in a specific column
    In both cases stale entries from the other columns are evicted so the SQL
    generator only sees the correct entity filter.
    """
    if not cr:
        return resolved

    user_lower = (user_choice or "").strip().lower()
    chosen_value = None

    try:
        idx = int(user_choice.strip()) - 1
        if 0 <= idx < len(cr.options):
            chosen_value = cr.options[idx].value
    except (ValueError, AttributeError):
        pass

    if chosen_value is None:
        for opt in cr.options:
            if user_lower in (opt.label.lower(), opt.value.lower()):
                chosen_value = opt.value
                break

    if chosen_value is None:
        chosen_value = user_choice.strip()

    log.info("[SchemaEntity] clarification resolved: field=%s value=%s", cr.field, chosen_value)

    updated = dict(resolved)
    field = (cr.field or "").lower()

    # â”€â”€ Cross-column: plain keyword â†’ __col__ envelope â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # When the user replied with a bare column-type word ("salesman", "customer",
    # "product", "location") to a cross_column clarification, convert it to the
    # internal __col__:<type>:<ref> form so the logic below can apply it.
    _CROSS_COL_ALIASES = {
        "customer": "customer", "customers": "customer", "client": "customer",
        "clients": "customer", "consumer": "customer", "buyer": "customer",
        "salesman": "salesman", "salesmen": "salesman", "salesperson": "salesman",
        "salespeople": "salesman", "salesrep": "salesman",
        "product": "product", "products": "product", "item": "product",
        "items": "product", "goods": "product",
        "location": "location", "locations": "location", "city": "location",
        "cities": "location", "branch": "location", "branches": "location",
        "area": "location", "region": "location",
    }
    if (
        field == "cross_column"
        and cr is not None
        and cr.cross_ref
        and isinstance(chosen_value, str)
        and not chosen_value.startswith("__col__:")
        and ":" not in chosen_value
    ):
        _mapped = _CROSS_COL_ALIASES.get(user_lower)
        if _mapped:
            chosen_value = f"__col__:{_mapped}:{cr.cross_ref}"
            log.info(
                "[SchemaEntity] cross-column plain keyword '%s' â†’ %s",
                user_lower, chosen_value,
            )

    # â”€â”€ Cross-column envelope handling â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # User picked a column type (e.g. "Customer"). Apply a LIKE filter on that
    # column using the original search term â€” no second value-level popup.
    if isinstance(chosen_value, str) and chosen_value.startswith("__col__:"):
        try:
            _, col_type, ref = chosen_value.split(":", 2)
        except ValueError:
            col_type, ref = "", chosen_value
        col_type = col_type.strip().lower()
        ref = ref.strip()

        # Evict stale keys from other column types
        if entity_extractor:
            for stale_key in (
                entity_extractor._customer_col,
                entity_extractor._product_col,
                entity_extractor._salesman_col,
            ):
                updated.pop(stale_key, None)
        for k in ("customer_names", "product_names", "salesman_names", "cross_column"):
            updated.pop(k, None)

        # Inject a LIKE filter for the chosen column
        col_name = None
        if entity_extractor:
            if col_type == "customer":
                col_name = entity_extractor._customer_col or "Customer Name"
            elif col_type == "product":
                col_name = entity_extractor._product_col or "Product Name"
            elif col_type == "salesman":
                col_name = entity_extractor._salesman_col or "Salesman"
            elif col_type == "location":
                col_name = getattr(entity_extractor, "_location_col", None) or "Location Name"
        if col_name:
            updated.setdefault("_brand_filters", {})[col_name] = ref
            log.info("[SchemaEntity] cross-column choice '%s' â†’ LIKE filter on [%s]", ref, col_name)
        return updated

    # Flat cross-column picker: value encoded as "<type>:<name>"
    if field == "cross_column" and isinstance(chosen_value, str) and ":" in chosen_value:
        col_type, name = chosen_value.split(":", 1)
        col_type = col_type.strip().lower()
        name = name.strip()
        if col_type in ("customer", "product", "salesman"):
            _apply_cross_column_to_dict(updated, col_type, [name], entity_extractor)
            return updated

    # â”€â”€ Standard field-name branches â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Check for exact field matches FIRST (e.g., "product_code" before "product")
    # Get the actual column name from entity_extractor for proper SQL generation
    product_code_col = None
    if entity_extractor and hasattr(entity_extractor, '_product_code_col'):
        product_code_col = entity_extractor._product_code_col
    # Fallback to standard column name if not available
    if not product_code_col:
        product_code_col = "Product Code"
    
    if field in ("customer_names", "customer"):
        updated["customer_names"] = [chosen_value]
    elif field == "product_code":
        # Product code from clarification - use actual column name for exact filter
        updated[product_code_col] = chosen_value
    elif field in ("product_names", "product"):
        # For too_many clarification (no options) validate the user's free-text input
        # against known product codes and names before trusting it.
        if not cr.options and entity_extractor and hasattr(entity_extractor, 'find_product_exact'):
            match = entity_extractor.find_product_exact(chosen_value)
            if match is None:
                updated["_product_not_found"] = chosen_value
            elif match[0] == 'code':
                updated[product_code_col] = match[1]
            else:
                # Name match: match = ('name', exact_name, code_or_None)
                code = match[2]
                if code:
                    updated[product_code_col] = code
                else:
                    updated["product_names"] = [match[1]]
        else:
            updated["product_names"] = [chosen_value]
    elif field in ("salesman_names", "salesman"):
        updated["salesman_names"] = [chosen_value]
    else:
        updated[field] = chosen_value

    return updated


def _apply_cross_column_to_dict(
    updated: dict, col_type: str, resolved_values: list, entity_extractor
) -> None:
    """
    Evict all stale entity-column entries then write the resolved values
    for the chosen col_type. Mutates updated in place.
    """
    # Evict dynamic column-name entries (e.g. "Customer Name", "Product Name")
    if entity_extractor:
        for stale_key in (
            entity_extractor._customer_col,
            entity_extractor._product_col,
            entity_extractor._salesman_col,
        ):
            if stale_key and stale_key in updated:
                updated.pop(stale_key)
    # Evict plural slot keys and the generic cross_column sentinel
    for k in ("customer_names", "product_names", "salesman_names", "cross_column"):
        updated.pop(k, None)

    # Write the resolved values for the chosen column
    if not resolved_values:
        return
    if col_type == "customer":
        updated["customer_names"] = resolved_values
        if entity_extractor and entity_extractor._customer_col:
            updated[entity_extractor._customer_col] = resolved_values[0]
    elif col_type == "product":
        updated["product_names"] = resolved_values
        if entity_extractor and entity_extractor._product_col:
            updated[entity_extractor._product_col] = resolved_values[0]
    elif col_type == "salesman":
        updated["salesman_names"] = resolved_values
        if entity_extractor and entity_extractor._salesman_col:
            updated[entity_extractor._salesman_col] = resolved_values[0]


# â”€â”€ Node factory â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def make_schema_entity_node(deps: "AgentDependencies"):
    """Return a LangGraph node function for the Schema + Entity agent."""

    schema_linker = deps.schema_linker
    example_store = deps.example_store
    entity_extractor = deps.entity_extractor
    groq_client = deps.groq_client

    @with_node_timeout("schema_entity")
    async def schema_entity_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        raw_query = state.get("preprocessed_query") or query
        pre_resolved = state.get("pre_resolved_entities") or {}
        is_followup = state.get("is_followup", False)
        prior_base = state.get("base_question", "") or ""
        clear_context = bool(state.get("clear_context", False))

        # Tracks whether this turn detected a topic shift (user moved away from
        # the prior subject). Propagated to app.py so the SESSION's
        # last_resolved_entities / last_result_top_entity / last_result_rows_compact
        # are wiped â€” otherwise the stale subject persists across turns and gets
        # re-inherited the next time a continuation signal ("of that") fires.
        topic_shifted = False
        transition_authority = state.get("transition_authority")
        transition_type = state.get("transition_type")
        authoritative_frame_transition = transition_authority == "frame_v2"
        if authoritative_frame_transition:
            topic_shifted = bool(state.get("topic_shifted", False))

        # When the router signalled an explicit reset (e.g. "i am not asking
        # about madau"), drop all inherited entity slots up-front. Internal
        # markers like _brand_filters are also wiped because the user rejected
        # the whole subject, not just the value.
        if clear_context and pre_resolved:
            log.info(
                "[SchemaEntity] clear_context=true â€” discarding pre_resolved=%s",
                [k for k in pre_resolved.keys() if not k.startswith("_")],
            )
            pre_resolved = {}
            topic_shifted = True
        elif authoritative_frame_transition and topic_shifted and pre_resolved:
            log.info(
                "[SchemaEntity] FrameV2 transition=%s â€” discarding inherited pre_resolved=%s",
                transition_type,
                [k for k in pre_resolved.keys() if not k.startswith("_")],
            )
            pre_resolved = {}

        # CRITICAL: Only reuse prior entities when this is genuinely a follow-up.
        # For new queries (is_followup=False), always run fresh entity resolution
        # so the user can select different entities or see updated options.
        _should_reuse = is_followup and pre_resolved and prior_base

        # Topic-shift gate (load-bearing): even when is_followup is True, only
        # reuse prior entity values when the current message contains an explicit
        # continuation signal OR re-references the entity by name. Otherwise the
        # router LLM may have hallucinated entity inheritance ("ok show me last
        # months sales" â†’ wrongly rewritten as "...for MADAU BANTWAL...") and we
        # must protect the SQL generator from that drift.
        if (not authoritative_frame_transition) and _should_reuse and not (
            pre_resolved.get("_brand_filters") or pre_resolved.get("_cross_column_collision")
        ):
            if not _has_continuity_signal(raw_query, query, pre_resolved):
                _dropped = {
                    k: v for k, v in pre_resolved.items()
                    if not k.startswith("_") and (isinstance(v, str) or isinstance(v, list))
                }
                log.info(
                    "[SchemaEntity] Topic shift detected â€” dropping inherited entities: %s",
                    _dropped,
                )
                pre_resolved = {}
                _should_reuse = False
                topic_shifted = True

        # Cross-column clarification resume: when the user has already picked a
        # column type (Customer / Salesman / Location), pre_resolved carries the
        # resulting _brand_filters (or _cross_column_collision marker). Re-running
        # fresh entity resolution on the original query would re-trigger the same
        # collision and loop. Honor the user's explicit choice.
        if not _should_reuse and pre_resolved and (
            pre_resolved.get("_brand_filters") or pre_resolved.get("_cross_column_collision")
        ):
            _should_reuse = True
            log.info(
                "[SchemaEntity] cross-column resume â†’ reusing pre_resolved=%s",
                list(pre_resolved.keys()),
            )
        if topic_shifted and raw_query and raw_query != query:
            log.info(
                "[SchemaEntity] topic shift -> using raw query for schema/entity/SQL: %r",
                raw_query[:120],
            )
            query = raw_query

        # â”€â”€ Step 1: link_schema (deterministic) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            tables, schema_ddl = schema_linker.link(
                query,
                query_frame=state.get("query_frame") or state.get("prior_query_frame"),
                last_result_top_entity=state.get("last_result_top_entity"),
                recent_turns=state.get("recent_turns"),
            )
            table_names = [t.name if hasattr(t, "name") else str(t) for t in tables]
            log.info("[SchemaEntity] link_schema â†’ tables=%s", table_names)
        except Exception as exc:
            log.warning("[SchemaEntity] link_schema error: %s", exc)
            tables, schema_ddl, table_names = [], "", []

        # â”€â”€ Step 2: detect_date (deterministic regex, zero LLM) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        date_keyword = detect_date_keyword(query)
        log.info("[SchemaEntity] detect_date â†’ %s", date_keyword)

        # Date fallback on follow-ups: if the current query has no date phrase
        # but the prior turn established one (e.g. "in January"), inherit it.
        # Without this, "in this which has highest sales" after "sales of Madau
        # in January" silently drops the January filter.
        date_inherited_from_session = False
        if date_keyword is None and not topic_shifted:
            _frame_kw = (state.get("query_frame") or {}).get("period_keyword")
            if _frame_kw:
                date_keyword = _frame_kw
                date_inherited_from_session = True
                log.info("[SchemaNode] date inherited from query_frame: %s", date_keyword)
        _period_explicitly_cleared = "period_keyword" in (
            (state.get("frame_delta") or {}).get("clear_slots") or []
        )
        if (
            date_keyword is None
            and state.get("base_question")
            and not state.get("clear_context")
            and not topic_shifted
            and not _period_explicitly_cleared
        ):
            last_kw = state.get("last_date_keyword")
            if last_kw:
                date_keyword = last_kw
                date_inherited_from_session = True
                # If the inherited keyword is the generic EXPLICIT marker, resolve
                # it against the prior standalone query so downstream date-filtered
                # entity lookups (line ~434) get a concrete EXPLICIT_M{m}_{y}.
                if date_keyword == "EXPLICIT":
                    _prior = state.get("last_standalone_query") or state.get("base_question") or ""
                    if _prior:
                        _resolved_kw = parse_explicit_date_keyword(_prior)
                        if _resolved_kw:
                            date_keyword = _resolved_kw
                log.info(
                    "[SchemaEntity] date inherited from session: %s (prior turn had a date filter)",
                    date_keyword,
                )

        # â”€â”€ Step 3: get_examples (deterministic embedding retrieval) â”€â”€â”€â”€â”€â”€
        try:
            few_shot_examples = example_store.select_examples(query, max_examples=1)
            log.info("[SchemaEntity] get_examples â†’ count=%d", len(few_shot_examples))
        except Exception as exc:
            log.warning("[SchemaEntity] get_examples error: %s", exc)
            few_shot_examples = []

        # â”€â”€ Step 4+5: resolve entities (use pre_resolved only for genuine follow-ups) â”€
        # When _should_reuse=False (new query), run full fresh entity resolution
        # so user can select different entities or see updated options.

        # LLM-first: the Router LLM is the single source of truth for entity
        # inheritance (state['inherited_entities']). The old last_result_top_entity
        # synthesis block that bypassed the Router's decision is REMOVED â€” it was
        # the cause of context-bleed when the continuity gate's regex misfired.
        # The Router LLM already has last_result_top_entity as a structured hint
        # (PRIOR_TURN.top_entity) and explicitly decides whether to inherit it.
        _synthesized_pre: dict = {}
        router_inherited = state.get("inherited_entities") or {}
        if is_followup and not pre_resolved and router_inherited and not clear_context:
            # The Router LLM returned inherited_entities â€” map them into
            # pre_resolved so the existing _should_reuse path picks them up.
            # Router keys are type-labels ("customer", "product", "salesman"),
            # but pre_resolved keys are DB column names (e.g. "[Customer Name]").
            for col_type, name in router_inherited.items():
                db_col = {
                    "customer": entity_extractor._customer_col,
                    "product": entity_extractor._product_col,
                    "salesman": entity_extractor._salesman_col,
                }.get(col_type.lower())
                if db_col and name:
                    _synthesized_pre[db_col] = name
            if _synthesized_pre:
                log.info(
                    "[SchemaEntity] Using Router-inherited entities: %s",
                    _synthesized_pre,
                )

        if _should_reuse:
            log.info("[SchemaEntity] Using pre-resolved entities for follow-up: %s", list(pre_resolved.keys()))
            resolved_entities = dict(pre_resolved)
            entities_obj = None
            ambiguous_info = {}
        else:
            # Full fresh entity resolution â€” extracts from current query, not prior turn.
            # Topic-shift protection: when the user moved on (no continuity signal,
            # no pre_resolved kept), run entity extraction against the RAW user
            # query rather than the router's rewritten standalone. This blocks the
            # case where the LLM router hallucinated entity inheritance by
            # embedding the prior subject into the standalone query text (e.g.
            # raw="ok show me last months sales" rewritten to "...for MADAU
            # LLM-first: topic-shift detection now relies on the Router LLM's
            # structured output. If the Router returned inherited_entities={} AND
            # there is no prior pre_resolved and no synthesized_pre (from Router),
            # the user moved to a new topic â€” extract from raw_query so the
            # router's standalone rewrite (which may contain entity hints appended
            # by build_standalone) does not pollute fresh resolution.
            _topic_shifted = (
                topic_shifted
                or (
                    (not authoritative_frame_transition)
                    and is_followup
                    and not _should_reuse
                    and not _synthesized_pre       # Router returned no inherited entities
                    and not router_inherited       # Double-check: state['inherited_entities']={}
                    and bool(state.get("base_question"))
                    and state.get("query_frame", {}).get("result_scope") != "prior_result"
                )
            )
            if _topic_shifted and not topic_shifted:
                topic_shifted = True
                raw_date_keyword = detect_date_keyword(raw_query)
                if raw_date_keyword == "EXPLICIT":
                    raw_date_keyword = parse_explicit_date_keyword(raw_query) or raw_date_keyword
                if raw_date_keyword:
                    date_keyword = raw_date_keyword
                    date_inherited_from_session = False
                elif date_inherited_from_session:
                    date_keyword = None
                    date_inherited_from_session = False
                try:
                    schema_ddl = deps.schema_registry.format_ddl()
                    table_names = list(deps.schema_registry.tables.keys())
                    log.info("[SchemaEntity] inferred topic shift -> refreshed full schema context")
                except Exception as exc:
                    log.warning("[SchemaEntity] inferred topic-shift schema refresh failed: %s", exc)

            _extract_source = raw_query if _topic_shifted else query
            if _topic_shifted and _extract_source != query:
                log.info(
                    "[SchemaEntity] Topic shift (Router: no inherited_entities) â€” "
                    "extracting from raw query, not router rewrite"
                )
            # Merge C: when the Router LLM already extracted entities in the
            # same call that classified continuation + actions, reuse them
            # and skip our own LLM gate. router_extracted_entities is None
            # when the router LLM didn't fire (fresh query) â€” in that case
            # we fall back to firing the gate ourselves.
            router_entities = state.get("router_extracted_entities")
            if router_entities is not None and not _topic_shifted:
                # Router authoritatively reported the entity list (possibly []).
                # Build candidate tuples in the same shape _llm_entity_gate returns
                # so the downstream resolver behaves identically.
                seen_lc: set = set()
                entity_candidates = []
                for name in router_entities:
                    name_clean = (name or "").strip()
                    if not name_clean:
                        continue
                    lc = name_clean.lower()
                    if lc in _SCHEMA_ENTITY_SKIP_WORDS:
                        continue
                    if detect_date_keyword(lc):
                        continue
                    if lc in seen_lc:
                        continue
                    seen_lc.add(lc)
                    entity_candidates.append((lc, None))
                log.info(
                    "[SchemaEntity] Using Router-extracted entities (Merge C): %s",
                    [c for c, _ in entity_candidates],
                )
            elif ENTITY_INTENT_DETECTION_ENABLED and groq_client is not None:
                # LLM is the single authority for entity extraction.
                # It understands semantic context (distinguishes "having" gerund from
                # "Having Co" customer name) that no keyword heuristic can.
                # JSON mode (response_format=json_object) enforces valid JSON at the
                # API level â€” the model cannot return narrative text.
                entity_candidates = _llm_entity_gate(_extract_source, groq_client, LLM_MODEL) or []
            else:
                entity_candidates = []

            # Initialize resolved_entities before the filter block so substring matches
            # can pre-populate it before _resolve_entities_sync runs.
            resolved_entities = {}

            # Use actual pre_resolved OR synthesized entries from last_result_top_entity.
            _effective_pre = pre_resolved or _synthesized_pre

            if _effective_pre and prior_base:
                pre_resolved_values: set = set()
                pre_resolved_value_lower: set = set()
                pre_resolved_typed: dict = {}  # lower_val â†’ (orig_val, col_key)
                for k, v in _effective_pre.items():
                    if k in ("_raw", "_replan_hint"):
                        continue
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str) and item.strip():
                                s = item.strip()
                                pre_resolved_values.add(s)
                                pre_resolved_value_lower.add(s.lower())
                                pre_resolved_typed[s.lower()] = (s, k)
                    elif isinstance(v, str) and v.strip():
                        s = v.strip()
                        pre_resolved_values.add(s)
                        pre_resolved_value_lower.add(s.lower())
                        pre_resolved_typed[s.lower()] = (s, k)

                exact_candidates = []
                substring_candidates = []
                filtered_candidates = []
                for cand, tokens in entity_candidates:
                    cand_lower = cand.lower()
                    exact_skip = cand_lower in pre_resolved_value_lower
                    substring_match = (
                        not exact_skip
                        and any(cand_lower in pv.lower() or pv.lower() in cand_lower
                                for pv in pre_resolved_values)
                    )
                    if exact_skip:
                        exact_candidates.append(cand)
                    elif substring_match:
                        substring_candidates.append((cand, tokens, cand_lower))
                    else:
                        filtered_candidates.append((cand, tokens))

                if exact_candidates:
                    log.info(
                        "[SchemaEntity] Skipping %d pre-resolved entity(ies): %s",
                        len(exact_candidates), exact_candidates,
                    )

                if substring_candidates:
                    log.info(
                        "[SchemaEntity] Mapping %d substring entity(ies) to typed pre-resolved: %s",
                        len(substring_candidates), [c for c, _, _ in substring_candidates],
                    )
                    for cand, tokens, cand_lower in substring_candidates:
                        # Scan pre_resolved_typed for an entry whose full-value key
                        # contains (or is contained by) cand_lower. This handles the
                        # case where the LLM gate extracts "jaquar" (short brand name)
                        # but pre_resolved_typed is keyed by the full DB value
                        # "jaquar acs-wht-87801 wall hung basin". A direct
                        # .get(cand_lower) would miss it; scanning finds the match.
                        matched_entry = None
                        for pv_lower, entry in pre_resolved_typed.items():
                            if cand_lower in pv_lower or pv_lower in cand_lower:
                                matched_entry = entry
                                break
                        if matched_entry:
                            orig_val, col_key = matched_entry
                            if col_key not in resolved_entities:
                                resolved_entities[col_key] = orig_val
                                log.info(
                                    "[SchemaEntity] Typed resolved '%s' from pre_resolved as %s='%s'",
                                    cand, col_key, orig_val,
                                )
                    entity_candidates = filtered_candidates
                    log.info(
                        "[SchemaEntity] Remaining candidates after pre-resolved filter: %s",
                        [c for c, _ in entity_candidates],
                    )
                elif exact_candidates:
                    entity_candidates = filtered_candidates

            # Run entity resolution on remaining (non-pre-resolved) candidates.
            # On topic-shift turns, use the raw query as the resolution-context
            # text so the LLM-rewritten standalone (which may contain
            # hallucinated entity names) is never the source.
            entities_obj, _fresh_resolved, ambiguous_info = _resolve_entities_sync(
                entity_extractor, _extract_source, entity_candidates,
                date_keyword=date_keyword,
                table_names=table_names, schema_registry=deps.schema_registry,
            )
            # Merge: pre-populated entries (from _effective_pre) take priority;
            # fresh results fill in any additional entities from the current query.
            for k, v in _fresh_resolved.items():
                if k not in resolved_entities:
                    resolved_entities[k] = v

        # When a specific entity (customer, product, or salesman) is resolved but
        # no date was mentioned, the default THIS_MONTH safety net should not
        # fire â€” the user wants the full history for that entity.
        # Handle both fresh resolution and pre-resolved (follow-up) cases.
        # Should we suppress THIS_MONTH default? Yes when:
        # - is_followup=True and entity resolved, OR
        # - pre_resolved was merged back and has named entities
        _has_known_entity = (
            _should_reuse
            or bool(_synthesized_pre)
            or (
                pre_resolved and prior_base
                and any(
                    v for k, v in pre_resolved.items()
                    if k not in ("_raw", "_brand_filters", "_replan_hint") and v
                )
            )
        )
        _entity_resolved_without_date = (
            date_keyword is None
            and (
                (_has_known_entity and bool(
                    resolved_entities.get("customer_names")
                    or resolved_entities.get(entity_extractor._customer_col)
                    or resolved_entities.get("product_names")
                    or resolved_entities.get(entity_extractor._product_col)
                    or resolved_entities.get("salesman_names")
                    or resolved_entities.get(entity_extractor._salesman_col)
                    or resolved_entities.get("_brand_filters")
                    or resolved_entities.get(entity_extractor._location_col)
                ))
                or (not _has_known_entity and entities_obj is not None and bool(
                    entities_obj.customer_names or entities_obj.customer_ambiguous
                    or entities_obj.product_names or entities_obj.product_ambiguous
                    or entities_obj.salesman or entities_obj.salesman_ambiguous
                    or entities_obj.product_brand_refs
                ))
                or (not _has_known_entity and bool(resolved_entities.get("_brand_filters")))
                or (not _has_known_entity and resolved_entities.get(entity_extractor._location_col) is not None)
            )
        )

        # â”€â”€ No-data-in-period early exit â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # When entity resolution found no activity in the requested period
        # (e.g. brand "artize" has 0 sales this month but many all-time products),
        # return a professional message instead of a confusing "too many matches" prompt.
        effective_is_followup = False if topic_shifted else is_followup
        effective_followup_kind = "new" if topic_shifted else state.get("followup_kind", "new")
        _no_data_entries = ambiguous_info.get("no_data_in_period", [])
        if _no_data_entries and not _should_reuse:
            from config import PERIOD_LABEL_MAP
            import re as _re
            _MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
            def _fmt_explicit_period(dk: str) -> str:
                m = _re.match(r"EXPLICIT_M(\d+)_(\d+)", dk or "")
                if m:
                    mon, yr = int(m.group(1)), m.group(2)
                    return f"{_MONTH_NAMES[mon-1]} {yr}"
                return "that period"
            _entry = _no_data_entries[0]
            _ref_label = _entry["ref"].title()
            _dk = _entry.get("date_keyword", "") or ""
            _period_str = PERIOD_LABEL_MAP.get(_dk, (None,))[0] or _fmt_explicit_period(_dk)
            return {
                "standalone_query": query,
                "immediate_response": (
                    f"No sales data found for **{_ref_label}** in {_period_str}. "
                    f"Try asking about a different time period, such as last month or this year."
                ),
                "clarification_payload": None,
                "needs_clarification": False,
                "selected_tables": table_names,
                "schema_ddl": schema_ddl,
                "resolved_entities": {},
                "few_shot_examples": few_shot_examples,
                "date_keyword": date_keyword,
                "is_followup": effective_is_followup,
                "followup_kind": effective_followup_kind,
                "topic_shifted": topic_shifted,
                "entity_resolved_without_date": False,
            }

        # â”€â”€ Step 6: clarification (state-based â€” interrupt() requires Python 3.11+) â”€
        # Skip if we already have pre-resolved entities from prior turn (genuine follow-up)
        # State-based approach: return needs_clarification=True so app.py shows the
        # question and re-invokes the graph with the user's choice as pre_resolved_entities.
        elif entities_obj and any(ambiguous_info.values()):
            cr = check_clarification_needed(
                query=query,
                intent=Intent.UNKNOWN,
                entities=entities_obj,
                entity_extractor=entity_extractor,
                query_frame=query_frame,
            )
            if cr is not None:
                if (
                    _query_frame_has_actionable_slots(query_frame)
                    and (query_frame.get("result_scope") == "prior_result" or state.get("last_result_top_entity"))
                ):
                    log.info("[SchemaEntity] Ambiguous entities rescued by query_frame â€” continuing without clarification")
                else:
                    log.info("[SchemaEntity] Ambiguous entities â†’ state-based clarification")
                    return {
                        "standalone_query": query,
                        "needs_clarification": True,
                        "clarification_payload": _clarif_to_dict(cr),
                        "selected_tables": table_names,
                        "schema_ddl": schema_ddl,
                        "resolved_entities": resolved_entities,
                        "few_shot_examples": few_shot_examples,
                        "date_keyword": date_keyword,
                        "is_followup": effective_is_followup,
                        "followup_kind": effective_followup_kind,
                        "topic_shifted": topic_shifted,
                        "entity_resolved_without_date": _entity_resolved_without_date,
                        "date_inherited_from_session": date_inherited_from_session,
                    }

        log.info(
            "[SchemaEntity] Done â†’ tables=%s ddl_chars=%d entities=%s date=%s",
            table_names, len(schema_ddl), list(resolved_entities.keys()), date_keyword,
        )

        return {
            "standalone_query": query,
            "selected_tables": table_names,
            "schema_ddl": schema_ddl,
            "resolved_entities": resolved_entities,
            "few_shot_examples": few_shot_examples,
            "date_keyword": date_keyword,
            "entity_resolved_without_date": _entity_resolved_without_date,
            "date_inherited_from_session": date_inherited_from_session,
            "needs_clarification": False,
            "clarification_payload": None,
            "topic_shifted": topic_shifted,
            "is_followup": effective_is_followup,
            "followup_kind": effective_followup_kind,
        }

    return schema_entity_node


# â”€â”€ Refactored split factories â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
#
# The original schema_entity_node combined three deterministic steps (schema
# retrieval, date detection, example selection) with a potentially-LLM-using
# entity extraction step.  The two factories below separate those concerns:
#
#   schema_node  â€” always zero LLM calls; fast FAISS + regex + embedding
#   entity_node  â€” LLM-conditional; ~60 % of queries skip the gate entirely
#
# Graph topology:  Ã¢â‚¬Â¦ â†’ planner â†’ schema_node â†’ entity_node â†’ pattern_matcher â†’ Ã¢â‚¬Â¦


def make_schema_node(deps: "AgentDependencies"):
    """Pure deterministic schema-retrieval node â€” zero LLM calls.

    Runs steps 1-3 of the original pipeline:
      1. link_schema   â€” SchemaLinker.link()  (FAISS hybrid keyword + cosine)
      2. detect_date   â€” detect_date_keyword() regex
      3. get_examples  â€” ExampleStore.select_examples() (embedding retrieval)

    Populates state keys: selected_tables, schema_ddl, few_shot_examples,
    date_keyword, date_inherited_from_session.
    Always routes unconditionally to entity_node.
    """
    schema_linker = deps.schema_linker
    example_store = deps.example_store
    schema_registry = deps.schema_registry

    @with_node_timeout("schema_entity")
    async def schema_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        is_followup = state.get("is_followup", False)

        # â”€â”€ Step 1: link_schema (deterministic FAISS hybrid) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        try:
            tables, schema_ddl = schema_linker.link(
                query,
                query_frame=state.get("query_frame") or state.get("prior_query_frame"),
                last_result_top_entity=state.get("last_result_top_entity"),
                recent_turns=state.get("recent_turns"),
            )
            table_names = [t.name if hasattr(t, "name") else str(t) for t in tables]
            log.info("[SchemaNode] link_schema â†’ tables=%s", table_names)
        except Exception as exc:
            log.warning("[SchemaNode] link_schema error: %s", exc)
            table_names, schema_ddl = [], ""

        # Schema continuity: on follow-ups with weak schema matches (< 2 tables),
        # fall back to full registry DDL so downstream NL2SQL can access all tables.
        if is_followup and len(table_names) < 2:
            log.info("[SchemaNode] follow-up with weak schema (%s) â†’ using full registry DDL", table_names)
            schema_ddl = schema_registry.format_ddl()
            table_names = list(schema_registry.tables.keys())

        # â”€â”€ Step 2: detect_date (deterministic regex) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        date_keyword = detect_date_keyword(query)
        log.info("[SchemaNode] detect_date â†’ %s", date_keyword)

        date_inherited_from_session = False
        if date_keyword is None:
            _frame_kw = (state.get("query_frame") or {}).get("period_keyword")
            if _frame_kw:
                date_keyword = _frame_kw
                date_inherited_from_session = True
                log.info("[SchemaNode] date inherited from query_frame: %s", date_keyword)
        _period_explicitly_cleared = "period_keyword" in (
            (state.get("frame_delta") or {}).get("clear_slots") or []
        )
        if (
            date_keyword is None
            and state.get("base_question")
            and not state.get("clear_context")
            and not _period_explicitly_cleared
        ):
            last_kw = state.get("last_date_keyword")
            if last_kw:
                date_keyword = last_kw
                date_inherited_from_session = True
                if date_keyword == "EXPLICIT":
                    _prior = (
                        state.get("last_standalone_query")
                        or state.get("base_question")
                        or ""
                    )
                    if _prior:
                        _resolved_kw = parse_explicit_date_keyword(_prior)
                        if _resolved_kw:
                            date_keyword = _resolved_kw
                log.info("[SchemaNode] date inherited from session: %s", date_keyword)

        # â”€â”€ Step 3: get_examples (deterministic embedding retrieval) â”€â”€â”€â”€â”€
        try:
            few_shot_examples = example_store.select_examples(query, max_examples=1)
            log.info("[SchemaNode] get_examples â†’ count=%d", len(few_shot_examples))
        except Exception as exc:
            log.warning("[SchemaNode] get_examples error: %s", exc)
            few_shot_examples = []

        return {
            "selected_tables": table_names,
            "schema_ddl": schema_ddl,
            "few_shot_examples": few_shot_examples,
            "date_keyword": date_keyword,
            "date_inherited_from_session": date_inherited_from_session,
        }

    return schema_node


def make_entity_node(deps: "AgentDependencies"):
    """Entity extraction and resolution node (LLM-conditional).

    Reads schema fields written by schema_node from state, then runs
    steps 4-6 of the original pipeline:
      4. extract_entity_refs â€” blocklist pre-filter + optional LLM gate
      5. resolve_entities    â€” cross-column fuzzy match + confidence scoring
      6. clarification       â€” interrupt if still ambiguous

    LLM is skipped when the pre-filter finds zero candidates (~60 % of
    queries are pure aggregation/ranking with no named entity).
    """
    entity_extractor = deps.entity_extractor
    groq_client = deps.groq_client

    @with_node_timeout("schema_entity")
    async def entity_node(state: AgentState) -> dict:
        query = state["standalone_query"]
        raw_query = state.get("preprocessed_query") or query
        pre_resolved = state.get("pre_resolved_entities") or {}
        is_followup = state.get("is_followup", False)
        prior_base = state.get("base_question", "") or ""
        clear_context = bool(state.get("clear_context", False))
        query_frame = state.get("query_frame") or {}

        topic_shifted = False
        transition_authority = state.get("transition_authority")
        transition_type = state.get("transition_type")
        authoritative_frame_transition = transition_authority == "frame_v2"
        if authoritative_frame_transition:
            topic_shifted = bool(state.get("topic_shifted", False))

        # â”€â”€ Explicit reset â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if clear_context and pre_resolved:
            log.info(
                "[EntityNode] clear_context=true â€” discarding pre_resolved=%s",
                [k for k in pre_resolved.keys() if not k.startswith("_")],
            )
            pre_resolved = {}
            topic_shifted = True

        # â”€â”€ Follow-up reuse gate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if authoritative_frame_transition and topic_shifted and pre_resolved:
            log.info(
                "[EntityNode] FrameV2 transition=%s - discarding inherited pre_resolved=%s",
                transition_type,
                [k for k in pre_resolved.keys() if not k.startswith("_")],
            )
            pre_resolved = {}
        _should_reuse = is_followup and pre_resolved and prior_base

        if (not authoritative_frame_transition) and _should_reuse and not (
            pre_resolved.get("_brand_filters") or pre_resolved.get("_cross_column_collision")
        ):
            if not _has_continuity_signal(raw_query, query, pre_resolved):
                _dropped = {
                    k: v for k, v in pre_resolved.items()
                    if not k.startswith("_") and (isinstance(v, str) or isinstance(v, list))
                }
                log.info(
                    "[EntityNode] Topic shift detected â€” dropping inherited entities: %s",
                    _dropped,
                )
                pre_resolved = {}
                _should_reuse = False
                topic_shifted = True

        if not _should_reuse and pre_resolved and (
            pre_resolved.get("_brand_filters") or pre_resolved.get("_cross_column_collision")
        ):
            _should_reuse = True
            log.info(
                "[EntityNode] cross-column resume â†’ reusing pre_resolved=%s",
                list(pre_resolved.keys()),
            )
        if topic_shifted and raw_query and raw_query != query:
            log.info(
                "[EntityNode] topic shift -> using raw query for entity/SQL: %r",
                raw_query[:120],
            )
            query = raw_query

        # â”€â”€ Read schema fields set by schema_node â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # These were computed deterministically by the preceding node and
        # written to state â€” no need to recompute here.
        date_keyword = state.get("date_keyword")
        date_inherited_from_session = state.get("date_inherited_from_session", False)
        table_names = state.get("selected_tables", [])
        schema_ddl = state.get("schema_ddl", "")
        few_shot_examples = state.get("few_shot_examples", [])
        if topic_shifted:
            raw_date_keyword = detect_date_keyword(raw_query)
            if raw_date_keyword == "EXPLICIT":
                raw_date_keyword = parse_explicit_date_keyword(raw_query) or raw_date_keyword
            if raw_date_keyword:
                date_keyword = raw_date_keyword
                date_inherited_from_session = False
            elif date_inherited_from_session:
                date_keyword = None
                date_inherited_from_session = False
            try:
                schema_ddl = deps.schema_registry.format_ddl()
                table_names = list(deps.schema_registry.tables.keys())
                log.info("[EntityNode] topic shift -> refreshed full schema context")
            except Exception as exc:
                log.warning("[EntityNode] topic-shift schema refresh failed: %s", exc)

        # â”€â”€ Step 4+5: entity resolution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        _synthesized_pre: dict = {}
        router_inherited = state.get("inherited_entities") or {}
        if is_followup and not pre_resolved and router_inherited and not clear_context:
            for col_type, name in router_inherited.items():
                db_col = {
                    "customer": entity_extractor._customer_col,
                    "product": entity_extractor._product_col,
                    "salesman": entity_extractor._salesman_col,
                }.get(col_type.lower())
                if db_col and name:
                    _synthesized_pre[db_col] = name
            if _synthesized_pre:
                log.info("[EntityNode] Using Router-inherited entities: %s", _synthesized_pre)

        if _should_reuse:
            log.info("[EntityNode] Using pre-resolved entities for follow-up: %s", list(pre_resolved.keys()))
            resolved_entities = dict(pre_resolved)
            entities_obj = None
            ambiguous_info = {}
        else:
            _topic_shifted = (
                topic_shifted
                or (
                    (not authoritative_frame_transition)
                    and is_followup
                    and not _should_reuse
                    and not _synthesized_pre
                    and not router_inherited
                    and bool(state.get("base_question"))
                    and query_frame.get("result_scope") != "prior_result"
                )
            )
            if _topic_shifted and not topic_shifted:
                topic_shifted = True
                raw_date_keyword = detect_date_keyword(raw_query)
                if raw_date_keyword == "EXPLICIT":
                    raw_date_keyword = parse_explicit_date_keyword(raw_query) or raw_date_keyword
                if raw_date_keyword:
                    date_keyword = raw_date_keyword
                    date_inherited_from_session = False
                elif date_inherited_from_session:
                    date_keyword = None
                    date_inherited_from_session = False
                try:
                    schema_ddl = deps.schema_registry.format_ddl()
                    table_names = list(deps.schema_registry.tables.keys())
                    log.info("[EntityNode] inferred topic shift -> refreshed full schema context")
                except Exception as exc:
                    log.warning("[EntityNode] inferred topic-shift schema refresh failed: %s", exc)

            _extract_source = raw_query if _topic_shifted else query
            if _topic_shifted and _extract_source != query:
                log.info(
                    "[EntityNode] Topic shift â€” extracting from raw query, not router rewrite"
                )

            # Merge C: when the Router LLM already extracted entities in the
            # same call that classified continuation + actions, reuse them
            # and skip our own LLM gate. router_extracted_entities is None
            # when the router LLM didn't fire (fresh query / embedding-skip /
            # quick_classify shortcut) â€” only in that case do we run the gate
            # ourselves. The router LLM sees the same raw user input the
            # On topic shifts, run our own gate on the selected extraction source instead.
            router_entities = state.get("router_extracted_entities")
            if router_entities is not None and not _topic_shifted:
                seen_lc: set = set()
                entity_candidates = []
                for name in router_entities:
                    name_clean = (name or "").strip()
                    if not name_clean:
                        continue
                    lc = name_clean.lower()
                    if lc in _SCHEMA_ENTITY_SKIP_WORDS:
                        continue
                    if detect_date_keyword(lc):
                        continue
                    if lc in seen_lc:
                        continue
                    seen_lc.add(lc)
                    entity_candidates.append((lc, None))
                log.info(
                    "[EntityNode] Using Router-extracted entities (Merge C): %s",
                    [c for c, _ in entity_candidates],
                )
            elif ENTITY_INTENT_DETECTION_ENABLED and groq_client is not None:
                # LLM is the single authority for entity extraction.
                entity_candidates = _llm_entity_gate(_extract_source, groq_client, LLM_MODEL) or []
            else:
                entity_candidates = []

            resolved_entities = {}
            _effective_pre = pre_resolved or _synthesized_pre

            if _effective_pre and prior_base:
                pre_resolved_values: set = set()
                pre_resolved_value_lower: set = set()
                pre_resolved_typed: dict = {}
                for k, v in _effective_pre.items():
                    if k in ("_raw", "_replan_hint"):
                        continue
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, str) and item.strip():
                                s = item.strip()
                                pre_resolved_values.add(s)
                                pre_resolved_value_lower.add(s.lower())
                                pre_resolved_typed[s.lower()] = (s, k)
                    elif isinstance(v, str) and v.strip():
                        s = v.strip()
                        pre_resolved_values.add(s)
                        pre_resolved_value_lower.add(s.lower())
                        pre_resolved_typed[s.lower()] = (s, k)

                exact_candidates = []
                substring_candidates = []
                filtered_candidates = []
                for cand, tokens in entity_candidates:
                    cand_lower = cand.lower()
                    exact_skip = cand_lower in pre_resolved_value_lower
                    substring_match = (
                        not exact_skip
                        and any(
                            cand_lower in pv.lower() or pv.lower() in cand_lower
                            for pv in pre_resolved_values
                        )
                    )
                    if exact_skip:
                        exact_candidates.append(cand)
                    elif substring_match:
                        substring_candidates.append((cand, tokens, cand_lower))
                    else:
                        filtered_candidates.append((cand, tokens))

                if exact_candidates:
                    log.info(
                        "[EntityNode] Skipping %d pre-resolved entity(ies): %s",
                        len(exact_candidates), exact_candidates,
                    )

                if substring_candidates:
                    log.info(
                        "[EntityNode] Mapping %d substring entity(ies) to typed pre-resolved: %s",
                        len(substring_candidates), [c for c, _, _ in substring_candidates],
                    )
                    for cand, tokens, cand_lower in substring_candidates:
                        matched_entry = None
                        for pv_lower, entry in pre_resolved_typed.items():
                            if cand_lower in pv_lower or pv_lower in cand_lower:
                                matched_entry = entry
                                break
                        if matched_entry:
                            orig_val, col_key = matched_entry
                            if col_key not in resolved_entities:
                                resolved_entities[col_key] = orig_val
                                log.info(
                                    "[EntityNode] Typed resolved '%s' from pre_resolved as %s='%s'",
                                    cand, col_key, orig_val,
                                )
                    entity_candidates = filtered_candidates
                    log.info(
                        "[EntityNode] Remaining candidates after pre-resolved filter: %s",
                        [c for c, _ in entity_candidates],
                    )
                elif exact_candidates:
                    entity_candidates = filtered_candidates

            entities_obj, _fresh_resolved, ambiguous_info = _resolve_entities_sync(
                entity_extractor, _extract_source, entity_candidates,
                date_keyword=date_keyword,
                table_names=table_names, schema_registry=deps.schema_registry,
            )
            for k, v in _fresh_resolved.items():
                if k not in resolved_entities:
                    resolved_entities[k] = v

        # â”€â”€ Entity-resolved-without-date flag â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        _has_known_entity = (
            _should_reuse
            or bool(_synthesized_pre)
            or (
                pre_resolved and prior_base
                and any(
                    v for k, v in pre_resolved.items()
                    if k not in ("_raw", "_brand_filters", "_replan_hint") and v
                )
            )
        )
        _entity_resolved_without_date = (
            date_keyword is None
            and (
                (_has_known_entity and bool(
                    resolved_entities.get("customer_names")
                    or resolved_entities.get(entity_extractor._customer_col)
                    or resolved_entities.get("product_names")
                    or resolved_entities.get(entity_extractor._product_col)
                    or resolved_entities.get("salesman_names")
                    or resolved_entities.get(entity_extractor._salesman_col)
                    or resolved_entities.get("_brand_filters")
                    or resolved_entities.get(entity_extractor._location_col)
                ))
                or (not _has_known_entity and entities_obj is not None and bool(
                    entities_obj.customer_names or entities_obj.customer_ambiguous
                    or entities_obj.product_names or entities_obj.product_ambiguous
                    or entities_obj.salesman or entities_obj.salesman_ambiguous
                    or entities_obj.product_brand_refs
                ))
                or (not _has_known_entity and bool(resolved_entities.get("_brand_filters")))
                or (
                    not _has_known_entity
                    and resolved_entities.get(entity_extractor._location_col) is not None
                )
            )
        )

        # â”€â”€ No-data-in-period early exit â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        effective_is_followup = False if topic_shifted else is_followup
        effective_followup_kind = "new" if topic_shifted else state.get("followup_kind", "new")
        _no_data_entries = ambiguous_info.get("no_data_in_period", [])
        if _no_data_entries and not _should_reuse:
            from config import PERIOD_LABEL_MAP
            import re as _re
            _MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

            def _fmt_explicit_period(dk: str) -> str:
                m = _re.match(r"EXPLICIT_M(\d+)_(\d+)", dk or "")
                if m:
                    mon, yr = int(m.group(1)), m.group(2)
                    return f"{_MONTH_NAMES[mon - 1]} {yr}"
                return "that period"

            _entry = _no_data_entries[0]
            _ref_label = _entry["ref"].title()
            _dk = _entry.get("date_keyword", "") or ""
            _period_str = PERIOD_LABEL_MAP.get(_dk, (None,))[0] or _fmt_explicit_period(_dk)
            return {
                "standalone_query": query,
                "immediate_response": (
                    f"No sales data found for **{_ref_label}** in {_period_str}. "
                    f"Try asking about a different time period, such as last month or this year."
                ),
                "clarification_payload": None,
                "needs_clarification": False,
                "selected_tables": table_names,
                "schema_ddl": schema_ddl,
                "resolved_entities": {},
                "few_shot_examples": few_shot_examples,
                "date_keyword": date_keyword,
                "is_followup": effective_is_followup,
                "followup_kind": effective_followup_kind,
                "topic_shifted": topic_shifted,
                "entity_resolved_without_date": False,
            }

        # â”€â”€ Step 6: clarification â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        elif entities_obj and any(ambiguous_info.values()):
            cr = check_clarification_needed(
                query=query,
                intent=Intent.UNKNOWN,
                entities=entities_obj,
                entity_extractor=entity_extractor,
                query_frame=query_frame,
            )
            if cr is not None:
                if (
                    _query_frame_has_actionable_slots(query_frame)
                    and (query_frame.get("result_scope") == "prior_result" or state.get("last_result_top_entity"))
                ):
                    log.info("[EntityNode] Ambiguous entities rescued by query_frame â€” continuing without clarification")
                else:
                    log.info("[EntityNode] Ambiguous entities â†’ state-based clarification")
                    return {
                        "standalone_query": query,
                        "needs_clarification": True,
                        "clarification_payload": _clarif_to_dict(cr),
                        "selected_tables": table_names,
                        "schema_ddl": schema_ddl,
                        "resolved_entities": resolved_entities,
                        "few_shot_examples": few_shot_examples,
                        "date_keyword": date_keyword,
                        "is_followup": effective_is_followup,
                        "followup_kind": effective_followup_kind,
                        "topic_shifted": topic_shifted,
                        "entity_resolved_without_date": _entity_resolved_without_date,
                        "date_inherited_from_session": date_inherited_from_session,
                    }

        log.info(
            "[EntityNode] Done â†’ tables=%s ddl_chars=%d entities=%s date=%s",
            table_names, len(schema_ddl), list(resolved_entities.keys()), date_keyword,
        )

        return {
            "standalone_query": query,
            "selected_tables": table_names,
            "schema_ddl": schema_ddl,
            "resolved_entities": resolved_entities,
            "few_shot_examples": few_shot_examples,
            "date_keyword": date_keyword,
            "entity_resolved_without_date": _entity_resolved_without_date,
            "date_inherited_from_session": date_inherited_from_session,
            "needs_clarification": False,
            "clarification_payload": None,
            "topic_shifted": topic_shifted,
            "is_followup": effective_is_followup,
            "followup_kind": effective_followup_kind,
        }

    return entity_node





