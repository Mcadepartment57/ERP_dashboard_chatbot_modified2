"""
Clarification System: Detects ambiguous queries and generates clarification questions.

When entity extraction is ambiguous (multiple customer matches, missing time period,
unclear metric), this module generates a clarification question instead of guessing.

Returns None if no clarification needed, or a ClarificationRequest with the question.
"""

import re as _re
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from utils.logger import log
from pipeline.intent_classifier import Intent
from pipeline.entity_extractor import ExtractedEntities

_MONTH_NAMES = ["January","February","March","April","May","June",
                "July","August","September","October","November","December"]

def _format_period_label(date_keyword: str) -> str:
    m = _re.match(r"EXPLICIT_M(\d+)_(\d+)", date_keyword or "")
    if m:
        mon, yr = int(m.group(1)), m.group(2)
        return f"{_MONTH_NAMES[mon - 1]} {yr}"
    return date_keyword.replace("_", " ").title()


@dataclass
class ClarificationOption:
    """A single option the user can pick."""
    label: str       # Display text: "Prestige Construction"
    value: str       # Value to use: "Prestige Construction"


@dataclass
class ClarificationRequest:
    """A clarification question to present to the user."""
    question: str                           # "Did you mean..."
    options: List[ClarificationOption]      # Possible choices
    field: str                              # Which field this clarifies: "customer", "date", "metric"
    original_query: str = ""                # The query that triggered this
    allow_multiple: bool = False            # Show "Both / All" button
    context_text: str = ""                  # e.g. "Found in Customers and Products"
    column_groups: Optional[Dict] = None    # {"customer": [...options], "product": [...options]}
    # Per-column option lists stashed at cross-column detection time so the
    # follow-up clarification can reuse them without re-resolving. Each value
    # is a list of {"label": str, "value": str} dicts.
    matches_by_col: Optional[Dict[str, List[Dict[str, str]]]] = None
    # The original ambiguous reference token (e.g. "prestige") — used to build
    # a friendly follow-up question.
    cross_ref: str = ""


def check_clarification_needed(
    query: str,
    intent: Intent,
    entities: ExtractedEntities,
    known_customers: list = None,
    known_products: list = None,
    known_salesman: list = None,
    known_cities: list = None,
    entity_extractor=None,
    plan=None,
    query_frame: Optional[Dict] = None,
) -> Optional[ClarificationRequest]:
    """
    Check if the query needs clarification before proceeding.

    Returns a ClarificationRequest if clarification is needed, None otherwise.

    Checks (in order):
    1. Multiple close customer name matches
    2. Multiple close product name matches
    3. Cross-column ambiguous entity (unresolved_refs)
    4. Missing date range for aggregation/trend queries
    5. Ambiguous metric for aggregation queries
    """
    has_entity_ambiguity = bool(
        entities.customer_ambiguous or
        entities.product_ambiguous or
        entities.salesman_ambiguous or
        entities.unresolved_refs
    )

    if _frame_rescues_clarification(query_frame, has_entity_ambiguity=has_entity_ambiguity):
        return None

    # -1. Column-hint not found: user explicitly said "customer X" but X doesn't exist
    #     in that column.  Report it professionally right away — no further checks needed.
    if entities.column_hint_not_found:
        item = entities.column_hint_not_found[0]
        ref = item.get("ref", "")
        col = item.get("col", "entity")
        col_label = col.title()
        return ClarificationRequest(
            question=(
                f"No {col_label} named '{ref}' was found in the system. "
                f"Please verify the {col_label.lower()} name and try again."
            ),
            options=[],
            field="not_found",
            original_query=query,
        )

    # 0. When entity ambiguity exists but no date is specified, ask for date FIRST.
    #    This lets us pre-filter disambiguation options to only entities active in that period.
    if has_entity_ambiguity:
        date_clarification = _check_missing_date(query, intent, entities, plan=plan,
                                                  for_entity_ambiguity=True)
        if date_clarification:
            return date_clarification

    # 1. Check for ambiguous customer names (uses fuzzy multi-match if extractor available)
    clarification = _check_ambiguous_customer(query, entities, entity_extractor=entity_extractor,
                                              known_customers=known_customers)
    if clarification:
        return clarification

    # 2. Check for ambiguous product names
    clarification = _check_ambiguous_product(query, entities, entity_extractor=entity_extractor,
                                             known_products=known_products)
    if clarification:
        return clarification

    # 2b. Check for ambiguous salesman names
    clarification = _check_ambiguous_salesman(query, entities)
    if clarification:
        return clarification

    # 3. Cross-column entity check (unresolved_refs populated in build_plan_from_parsed)
    if entity_extractor and entities.unresolved_refs:
        clarification = _check_cross_column(query, entities, entity_extractor)
        if clarification:
            return clarification

    # 4. Check for missing date range on aggregation/trend queries
    clarification = _check_missing_date(query, intent, entities, plan=plan)
    if clarification:
        return clarification

    # 5. Check for ambiguous metric
    clarification = _check_ambiguous_metric(query, intent, entities)
    if clarification:
        return clarification

    return None


def _frame_rescues_clarification(
    frame: Optional[Dict],
    *,
    has_entity_ambiguity: bool = False,
) -> bool:
    """True when the normalized query frame already carries enough structure
    to continue without asking a clarification question."""
    if not isinstance(frame, dict) or not frame:
        return False

    actionable = any(
        frame.get(key) not in (None, "", [], {})
        for key in ("metric", "dimension", "period_keyword", "tax_mode", "result_scope", "sort", "grain")
    ) or frame.get("limit") not in (None, "", [], {}) or bool(frame.get("entities") or {})

    if not actionable:
        return False

    # Entity-type ambiguity must be resolved by the user unless the frame has
    # already bound a typed reference. A period-only frame is not enough to
    # choose between customer/product/salesman/location.
    if has_entity_ambiguity and frame.get("result_scope") != "prior_result" and not frame.get("entities"):
        return False

    # Strong rescue only when the turn is clearly a continuation / modification
    # rather than a brand-new ambiguous query.
    if frame.get("result_scope") == "prior_result":
        return True
    if frame.get("period_keyword") or frame.get("tax_mode"):
        return True
    return False


def _check_ambiguous_customer(
    query: str,
    entities: ExtractedEntities,
    entity_extractor=None,
    known_customers: list = None,
) -> Optional[ClarificationRequest]:
    """Check for ambiguous customer refs using pre-computed customer_ambiguous list.
    Falls back to re-running multi-match on already-resolved names for legacy paths."""
    # Primary path: build_plan_from_parsed already detected multiple matches
    if entities.customer_ambiguous:
        entry = entities.customer_ambiguous[0]  # take first ambiguous ref
        ref = entry["ref"]
        if entry.get("too_many"):
            return ClarificationRequest(
                question=f"Found {len(entry['matches'])} customers matching '{ref}'. Which one did you mean?",
                options=[ClarificationOption(label=m, value=m) for m in entry["matches"]],
                field="customer",
                original_query=query,
                allow_multiple=True,
                context_text=f"Found {len(entry['matches'])} customers matching '{ref}'",
            )
        matches = entry["matches"]
        if len(matches) >= 2:
            options = [ClarificationOption(label=m, value=m) for m in matches]
            if entry.get("date_filtered") and entry.get("date_keyword"):
                period_label = _format_period_label(entry["date_keyword"])
                question = f"Multiple '{ref}' customers had sales {period_label}. Which one?"
            else:
                question = f"Multiple customers match '{ref}'. Which one did you mean?"
            return ClarificationRequest(
                question=question,
                options=options,
                field="customer",
                original_query=query,
                allow_multiple=True,
                context_text=f"Found {len(options)} customers matching '{ref}'",
            )

    # Legacy fallback: re-run multi-match on already-resolved names (e.g. from test path)
    if not entities.customer_names:
        return None

    for name in entities.customer_names:
        if entity_extractor is not None:
            matches = entity_extractor.resolve_customer_multiple(name)
        elif known_customers:
            name_lower = name.lower()
            matches = [k for k in known_customers
                       if name_lower in k.lower() or k.lower().startswith(name_lower)]
        else:
            continue

        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) < 2:
            continue

        # Already an exact match — no ambiguity
        exact = [m for m in unique_matches if m.lower() == name.lower()]
        if exact and len(exact) == len(unique_matches):
            continue

        top_matches = unique_matches
        options = [ClarificationOption(label=m, value=m) for m in top_matches]
        return ClarificationRequest(
            question=f"Multiple customers match '{name}'. Which one did you mean?",
            options=options,
            field="customer",
            original_query=query,
            allow_multiple=True,
            context_text=f"Found {len(top_matches)} customers matching '{name}'",
        )

    return None


def _check_ambiguous_product(
    query: str,
    entities: ExtractedEntities,
    entity_extractor=None,
    known_products: list = None,
) -> Optional[ClarificationRequest]:
    """Check for ambiguous product refs using pre-computed product_ambiguous list."""
    # Primary path: build_plan_from_parsed already detected multiple matches
    if entities.product_ambiguous:
        entry = entities.product_ambiguous[0]
        ref = entry["ref"]
        _date_filtered = entry.get("date_filtered", False)
        _date_kw = entry.get("date_keyword", "")
        log.info("CLARIFICATION: product_ambiguous entry - ref='%s', date_filtered=%s, date_keyword='%s'",
               ref, _date_filtered, _date_kw)
        if entry.get("too_many"):
            return ClarificationRequest(
                question=(
                    f"More than 5 products match '{ref}'. "
                    f"Please enter the full product name or product code to narrow it down."
                ),
                options=[],
                field="product",
                original_query=query,
                allow_multiple=False,
                context_text=f"More than 5 products match '{ref}'",
            )
        matches = entry["matches"]
        if len(matches) >= 2:
            top = matches[:5]
            # Use ProductCode as value for stable WHERE clauses
            _has_codes = False
            if entity_extractor and hasattr(entity_extractor, 'get_product_code'):
                codes = [entity_extractor.get_product_code(m) for m in top]
                _has_codes = any(codes)
                if _has_codes:
                    options = [ClarificationOption(label=m, value=c if c else m)
                               for m, c in zip(top, codes)]
                else:
                    options = [ClarificationOption(label=m, value=m) for m in top]
            else:
                options = [ClarificationOption(label=m, value=m) for m in top]
            if entry.get("date_filtered") and entry.get("date_keyword"):
                period_label = _format_period_label(entry["date_keyword"])
                question = f"Multiple '{ref}' products had sales {period_label}. Which one?"
            else:
                question = f"Multiple products match '{ref}'. Which one did you mean?"
            return ClarificationRequest(
                question=question,
                options=options,
                field="product_code" if _has_codes else "product",
                original_query=query,
                allow_multiple=True,
                context_text=f"Found {len(options)} products matching '{ref}'",
            )

    # Legacy fallback
    if not entities.product_names:
        return None

    for name in entities.product_names:
        if entity_extractor is not None:
            matches = entity_extractor.resolve_product_multiple(name)
        elif known_products:
            name_lower = name.lower()
            matches = [k for k in known_products
                       if name_lower in k.lower() or k.lower().startswith(name_lower)]
        else:
            continue

        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) < 2:
            continue

        exact = [m for m in unique_matches if m.lower() == name.lower()]
        if exact and len(exact) == len(unique_matches):
            continue

        top_matches = unique_matches
        # Use ProductCode as value for stable WHERE clauses
        _has_codes = False
        if entity_extractor and hasattr(entity_extractor, 'get_product_code'):
            codes = [entity_extractor.get_product_code(m) for m in top_matches]
            _has_codes = any(codes)
            if _has_codes:
                options = [ClarificationOption(label=m, value=c if c else m)
                           for m, c in zip(top_matches, codes)]
            else:
                options = [ClarificationOption(label=m, value=m) for m in top_matches]
        else:
            options = [ClarificationOption(label=m, value=m) for m in top_matches]
        return ClarificationRequest(
            question=f"Multiple products match '{name}'. Which one did you mean?",
            options=options,
            field="product_code" if _has_codes else "product",
            original_query=query,
            allow_multiple=True,
            context_text=f"Found {len(top_matches)} products matching '{name}'",
        )

    return None


def _check_ambiguous_salesman(
    query: str,
    entities: ExtractedEntities,
) -> Optional[ClarificationRequest]:
    """Check for ambiguous salesman refs using pre-computed salesman_ambiguous list."""
    if not entities.salesman_ambiguous:
        return None
    entry = entities.salesman_ambiguous[0]
    ref = entry["ref"]
    if entry.get("too_many"):
        return ClarificationRequest(
            question=f"Found {len(entry['matches'])} salesmen matching '{ref}'. Which one did you mean?",
            options=[ClarificationOption(label=m, value=m) for m in entry["matches"]],
            field="salesman",
            original_query=query,
            allow_multiple=False,
            context_text=f"Found {len(entry['matches'])} salesmen matching '{ref}'",
        )
    matches = entry["matches"]
    if len(matches) >= 2:
        options = [ClarificationOption(label=m, value=m) for m in matches]
        if entry.get("date_filtered") and entry.get("date_keyword"):
            period_label = _format_period_label(entry["date_keyword"])
            question = f"Multiple '{ref}' salesmen had sales {period_label}. Which one?"
        else:
            question = f"Multiple salesmen match '{ref}'. Which one did you mean?"
        return ClarificationRequest(
            question=question,
            options=options,
            field="salesman",
            original_query=query,
            allow_multiple=False,
            context_text=f"Found {len(options)} salesmen matching '{ref}'",
        )
    return None


def _check_cross_column(
    query: str,
    entities: ExtractedEntities,
    entity_extractor,
) -> Optional[ClarificationRequest]:
    """Called when entities.unresolved_refs is non-empty.

    Instead of showing clickable option buttons, asks the user a natural-language
    question: "Are you referring to a customer, salesman, or product named 'X'?"
    The user replies with a plain column-type word and the pipeline re-runs.
    """
    if not entities.unresolved_refs:
        return None

    for ref_info in entities.unresolved_refs:
        ref = ref_info.get("ref", "")
        col_matches = ref_info.get("column_matches", {})
        col_matches = {k: v for k, v in col_matches.items() if v}
        if not col_matches:
            continue

        col_names = [c for c in col_matches if c != "location"]
        loc_matches = col_matches.get("location", [])

        if len(col_names) == 1 and not loc_matches:
            # Only one non-location column type, no location — handled upstream.
            continue

        # Build a readable list of the column types that matched.
        all_col_names = list(col_names)
        if loc_matches:
            all_col_names.append("location")

        col_labels_list = [c.title() for c in all_col_names]
        if len(col_labels_list) == 1:
            options_text = col_labels_list[0]
        elif len(col_labels_list) == 2:
            options_text = f"{col_labels_list[0]} or {col_labels_list[1]}"
        else:
            options_text = ", ".join(col_labels_list[:-1]) + f", or {col_labels_list[-1]}"

        return ClarificationRequest(
            question=(
                f"Are you referring to a {options_text} named '{ref}'? "
                f"Please specify — for example, reply with `customer`, `salesman`, "
                f"`product`, or `location`."
            ),
            options=[],
            field="cross_column",
            original_query=query,
            allow_multiple=False,
            context_text=f"Ambiguous: found in {options_text}",
            cross_ref=ref,
            matches_by_col={c: col_matches.get(c, []) for c in all_col_names},
        )

    return None


def _check_missing_date(
    query: str,
    intent: Intent,
    entities: ExtractedEntities,
    plan=None,
    for_entity_ambiguity: bool = False,
) -> Optional[ClarificationRequest]:
    """Check if a date-sensitive query is missing a time period.
    When for_entity_ambiguity=True, applies to ALL data query intents
    (so date is asked before entity disambiguation).
    """
    if for_entity_ambiguity:
        # Ask date for any data query intent when entities are ambiguous
        all_data_intents = {
            Intent.AGGREGATION, Intent.TREND, Intent.COMPARISON,
            Intent.ENTITY_LOOKUP, Intent.LIST, Intent.FILTER, Intent.RANKING,
        }
        if intent not in all_data_intents:
            return None
    else:
        # Standard path: only check for intents that typically need a date range
        date_sensitive_intents = {Intent.AGGREGATION, Intent.TREND, Intent.COMPARISON}
        if intent not in date_sensitive_intents:
            return None

    # If date range is already specified via entities, no clarification needed
    if entities.date_range:
        return None

    # If the plan already has date filters (LLM path: dates go directly to plan.filters),
    # no clarification needed — include ALL dynamic date operators, not just DATE_EQ/BETWEEN
    if plan is not None:
        date_ops = {
            "DATE_EQ", "DATE_BETWEEN",
            "DATE_TODAY", "DATE_THIS_MONTH", "DATE_LAST_MONTH",
            "DATE_THIS_YEAR", "DATE_LAST_YEAR", "DATE_THIS_WEEK", "DATE_LAST_WEEK",
            "DATE_FUTURE",
        }
        if any(f.operator in date_ops for f in plan.filters):
            return None
        # COMPARISON plan stores dates in _comparison_periods, not filters
        if hasattr(plan, '_comparison_periods') and plan._comparison_periods:
            return None

    q_lower = query.lower()

    # Skip if the query already contains explicit time period keywords
    time_period_indicators = [
        "this month", "last month", "this year", "last year",
        "this week", "last week", "today", "yesterday",
        "this quarter", "last quarter",
        "vs ", "versus ", "compare",
    ]
    if any(ind in q_lower for ind in time_period_indicators):
        return None

    # Skip if the query already contains broad time indicators
    broad_indicators = ["all time", "overall", "lifetime", "entire"]
    if any(ind in q_lower for ind in broad_indicators):
        return None
    # "ever" / "all" as standalone time indicators (not "all details", "every product")
    if _re.search(r'\ball\s+(?:time|sales|data|records)\b', q_lower):
        return None

    # For trend queries, a date range is more important
    if intent == Intent.TREND:
        return ClarificationRequest(
            question="What time period would you like to see the trend for?",
            options=[
                ClarificationOption(label="This Year", value="this year"),
                ClarificationOption(label="Last Year", value="last year"),
                ClarificationOption(label="This Month", value="this month"),
                ClarificationOption(label="Last 6 Months", value="last 180 days"),
            ],
            field="date",
            original_query=query,
        )

    # For aggregation, suggest common periods
    if intent == Intent.AGGREGATION:
        return ClarificationRequest(
            question="What time period are you asking about?",
            options=[
                ClarificationOption(label="This Month", value="this month"),
                ClarificationOption(label="Last Month", value="last month"),
                ClarificationOption(label="This Year", value="this year"),
            ],
            field="date",
            original_query=query,
        )

    # For entity lookup / list / filter / ranking with ambiguous entities, ask date first
    if for_entity_ambiguity and intent in {Intent.ENTITY_LOOKUP, Intent.LIST, Intent.FILTER, Intent.RANKING}:
        return ClarificationRequest(
            question="What time period are you looking for?",
            options=[
                ClarificationOption(label="This Month", value="this month"),
                ClarificationOption(label="Last Month", value="last month"),
                ClarificationOption(label="This Year", value="this year"),
                ClarificationOption(label="Last Year", value="last year"),
            ],
            field="date",
            original_query=query,
        )

    return None


def _check_ambiguous_metric(
    query: str,
    intent: Intent,
    entities: ExtractedEntities,
) -> Optional[ClarificationRequest]:
    """Check if the query is about a metric but doesn't specify which one."""
    # Only check for ranking/aggregation with no clear metric
    if intent not in (Intent.RANKING, Intent.AGGREGATION):
        return None

    # If metric is already identified, no clarification needed
    if entities.metric:
        return None

    q_lower = query.lower()

    # Check if the query is vague about what to measure
    vague_patterns = [
        "top customer", "best customer", "top client",
        "top product", "best product",
        "how is", "how are", "how's",
    ]

    is_vague = any(p in q_lower for p in vague_patterns)
    if not is_vague:
        return None

    # Don't clarify if there are other strong signals
    if any(w in q_lower for w in ["sales", "revenue", "balance", "quantity", "amount", "invoice", "count"]):
        return None

    return ClarificationRequest(
        question="Which metric would you like to see?",
        options=[
            ClarificationOption(label="Sales Amount", value="sales"),
            ClarificationOption(label="Invoice Count", value="invoice count"),
            ClarificationOption(label="Quantity", value="quantity"),
            ClarificationOption(label="Balance", value="balance"),
        ],
        field="metric",
        original_query=query,
    )


# DISABLED: _check_missing_columns
# def _check_missing_columns(
#     query: str,
#     intent: Intent,
#     entities: ExtractedEntities,
# ) -> Optional[ClarificationRequest]:
#     ...


def format_clarification_response(clarification: ClarificationRequest) -> str:
    """Format a clarification request as a user-facing message."""
    lines = [clarification.question]
    for i, opt in enumerate(clarification.options, 1):
        lines.append(f"  {i}. {opt.label}")
    lines.append("\nPlease reply with the number or name of your choice.")
    return "\n".join(lines)


def resolve_clarification(
    user_response: str,
    clarification: ClarificationRequest,
    original_query: str,
) -> str:
    """
    Resolve a clarification response by modifying the original query.

    Args:
        user_response: User's reply (e.g., "1", "Prestige Construction", "this month", "both")
        clarification: The original clarification request
        original_query: The query that triggered the clarification

    Returns:
        Modified query with the clarification applied.
    """
    response = user_response.strip()
    response_lower = response.lower()

    # Handle "not_found" terminal clarifications — user can only ask a new question.
    if clarification.field == "not_found":
        return original_query

    # Handle cross-column clarification where user replies with a plain column-type
    # keyword (e.g. "customer", "salesman", "product", "location").
    # Since we no longer show option buttons for cross_column, the user's reply is
    # free text — map it to the correct __col__ envelope so _apply_clarification
    # can build the right modified query.
    if clarification.field == "cross_column" and clarification.cross_ref:
        _col_aliases = {
            "customer": "customer", "customers": "customer",
            "client": "customer", "clients": "customer",
            "consumer": "customer", "consumers": "customer",
            "party": "customer", "parties": "customer",
            "buyer": "customer",
            "salesman": "salesman", "salesmen": "salesman",
            "salesperson": "salesman", "salespersons": "salesman",
            "salespeople": "salesman",
            "product": "product", "products": "product",
            "item": "product", "items": "product",
            "goods": "product",
            "location": "location", "locations": "location",
            "city": "location", "cities": "location",
            "branch": "location", "branches": "location",
            "place": "location", "area": "location",
            "region": "location",
        }
        mapped_col = _col_aliases.get(response_lower)
        if mapped_col:
            return _apply_clarification(
                original_query, "cross_column",
                f"__col__:{mapped_col}:{clarification.cross_ref}",
            )

    # Handle "both", "all", "all of them" — only when allow_multiple is True
    if response_lower in ("both", "all", "all of them", "all above") and clarification.allow_multiple:
        all_values = [opt.value for opt in clarification.options]
        return _apply_clarification(original_query, clarification.field, all_values)

    # Handle "1 and 2", "1,2", "1 & 2" — multi-number selection
    nums = _re.findall(r'\d+', response)
    if len(nums) > 1 and clarification.allow_multiple:
        chosen = []
        for n in nums:
            idx = int(n) - 1
            if 0 <= idx < len(clarification.options):
                chosen.append(clarification.options[idx].value)
        if chosen:
            return _apply_clarification(original_query, clarification.field, chosen)

    # Try to match by single number
    try:
        idx = int(response) - 1
        if 0 <= idx < len(clarification.options):
            chosen_value = clarification.options[idx].value
            return _apply_clarification(original_query, clarification.field, chosen_value)
    except ValueError:
        pass

    # Try to match by label/value (normalize whitespace for comparison
    # since preprocessing may collapse double spaces in product names)
    response_normalized = " ".join(response_lower.split())
    for opt in clarification.options:
        opt_label_normalized = " ".join(opt.label.lower().split())
        opt_value_normalized = " ".join(opt.value.lower().split())
        if response_normalized in (opt_label_normalized, opt_value_normalized):
            return _apply_clarification(original_query, clarification.field, opt.value)

    # If no match, treat the response as a new free-form value
    return _apply_clarification(original_query, clarification.field, response)


def _apply_clarification(query: str, field: str, value) -> str:
    """Apply a clarification value to the original query.
    value can be a str or List[str] (for multi-select).
    """
    # ── Multi-select (both / all / 1 and 2) ──────────────────────────────
    if isinstance(value, list):
        if field == "customer":
            names = " and ".join(f'"{v}"' for v in value)
            return f"{query} for customer {names}"
        elif field == "product_code":
            codes = " and ".join(f'"{v}"' for v in value)
            return f"{query} for product code {codes}"
        elif field == "product":
            names = " and ".join(f'"{v}"' for v in value)
            return f"{query} for product {names}"
        elif field in ("salesman",):
            names = " and ".join(f'"{v}"' for v in value)
            return f"{query} for salesman {names}"
        # Generic fallback for list
        return f"{query} for {' and '.join(value)}"

    # ── Single value ──────────────────────────────────────────────────────
    if field == "customer":
        # "customer named X" format triggers _scope_match in _detect_entities_from_query,
        # scoping entity detection to customer-only on the next pipeline pass.
        # This prevents the original ambiguous keyword (e.g. "jaquar") from being
        # re-detected as a product after the user has already chosen "Customer".
        if isinstance(value, str) and "|||" in value:
            name, code = value.split("|||", 1)
            name = name.strip()
            code = code.strip()
            if code:
                return f'{query} customer named {name} with customer code {code}'
            return f"{query} customer named {name}"
        return f"{query} customer named {value}"
    elif field == "product_code":
        return f"{query} for product code {value}"
    elif field == "product":
        # "product named X" (no quotes) allows prescanned_products to find the
        # full product name as a substring, and _scope_match scopes detection
        # to product-only, suppressing re-detection of the original brand term.
        return f"{query} product named {value}"
    elif field == "date":
        if value.lower() == "all time":
            return f"{query} all time"
        return f"{query} {value}"
    elif field == "metric":
        return f"{query} by {value}"
    elif field == "columns":
        return f"{query} showing {value}"
    elif field == "cross_column":
        # Two-stage form: "__col__:customer:prestige" — user picked a column,
        # rewrite so the next round only searches that column.
        if isinstance(value, str) and value.startswith("__col__:"):
            _, col_type, ref = value.split(":", 2)
            col_type = col_type.strip()
            ref = ref.strip()
            if col_type == "location":
                return f"{query} in {ref}"
            if col_type in ("customer", "salesman", "product"):
                return f"{query} {col_type} named {ref}"
            return f"{query} for {ref}"
        # value is "type:Name" e.g. "customer:Prestige Construction"
        if ":" in value:
            col_type, name = value.split(":", 1)
            col_type = col_type.strip()
            name = name.strip()
            if col_type == "customer":
                return f"{query} for customer {name}"
            elif col_type == "product":
                return f"{query} for product {name}"
            elif col_type == "salesman":
                return f"{query} for salesman {name}"
            elif col_type in ("city", "location"):
                return f"{query} in {name}"
        return f"{query} for {value}"
    elif field == "salesman":
        # "salesman named X" triggers _scope_match, same reasoning as customer above.
        return f"{query} salesman named {value}"
    elif field == "city":
        return f"{query} in {value}"
    return query
