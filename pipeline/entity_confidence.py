"""
Entity confidence scoring for cross-column ambiguity resolution.

Calculates confidence scores to auto-resolve entity type when confidence is high,
and only asks clarification when scores are close.
"""

import re as _re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


CONFIDENCE_THRESHOLD = 0.60
SCORE_TOLERANCE = 0.12

# Tokens that appear in company/business names but not in product names or personal names.
_COMPANY_TOKENS: frozenset = frozenset({
    "co", "corp", "ltd", "llc", "pvt", "limited", "inc",
    "enterprises", "enterprise", "trading", "traders", "company",
    "brothers", "brother", "sons", "son", "international", "industries",
    "industry", "group", "store", "stores", "shop", "shops",
    "agency", "agencies", "supplier", "suppliers", "distributor", "distributors",
    "wholesale", "retail", "exports", "imports", "services",
})


@dataclass
class ConfidenceResult:
    winner: Optional[str]
    confidence: float
    scores: Dict[str, float]
    needs_clarification: bool
    reason: str


def _text_based_column_signals(
    keyword: str,
    customer_matches: List[str],
    salesman_matches: List[str],
    product_matches: List[str],
) -> Dict[str, float]:
    """
    Derive column affinity signals from the MATCHED DB VALUES themselves.
    

    No query-text pattern matching — fully independent of how the user
    phrased the query. Signals come from what the DB actually returned.

    Product brand signal  : keyword is the first token of most product matches
                            → it is a brand prefix, strongly product.
    Customer company signal: customer matches contain common business-name tokens
                            (ENTERPRISES, TRADERS, LTD, etc.) → corporate customer.
    Salesman name signal  : matches look like short personal names (≤3 tokens,
                            no company tokens) → person, not company.
    """
    kw = keyword.lower().strip()
    signals = {"customer": 0.0, "salesman": 0.0, "product": 0.0}

    # ── Product brand prefix ──────────────────────────────────────────────
    if product_matches:
        brand_hits = sum(
            1 for m in product_matches
            if m.lower().split()[0] == kw
        )
        brand_ratio = brand_hits / len(product_matches)
        if brand_ratio >= 0.5:
            # Scale: 50% prefix → +0.25, 100% prefix → +0.50
            signals["product"] += brand_ratio * 0.5

    # ── Customer company-name pattern ─────────────────────────────────────
    if customer_matches:
        company_hits = sum(
            1 for m in customer_matches
            if any(tok in _COMPANY_TOKENS for tok in m.lower().split())
        )
        company_ratio = company_hits / len(customer_matches)
        if company_ratio >= 0.5:
            signals["customer"] += company_ratio * 0.3

    # ── Salesman personal-name pattern ────────────────────────────────────
    if salesman_matches:
        name_hits = sum(
            1 for m in salesman_matches
            if len(m.split()) <= 3
            and not any(tok in _COMPANY_TOKENS for tok in m.lower().split())
        )
        name_ratio = name_hits / len(salesman_matches)
        if name_ratio >= 0.5:
            signals["salesman"] += name_ratio * 0.3

    return signals


def calculate_entity_confidence(
    keyword: str,
    query: str,
    customer_matches: List[str],
    salesman_matches: List[str],
    product_matches: List[str],
) -> ConfidenceResult:
    """
    Calculate confidence score per column type.

    Base score is ratio-based (how many of the total matches belong to each
    column). Text signals from the matched DB values are added on top.
    A single honorific check on the query handles the salesman-vs-customer
    personal-name edge case.

    Returns the winner column (if confident enough) or flags for clarification.
    """
    scores = {"customer": 0.0, "salesman": 0.0, "product": 0.0}

    customer_count = len(customer_matches)
    salesman_count = len(salesman_matches)
    product_count = len(product_matches)

    total_matches = customer_count + salesman_count + product_count

    if total_matches == 0:
        return ConfidenceResult(
            winner=None,
            confidence=0.0,
            scores=scores,
            needs_clarification=False,
            reason="no matches found"
        )

    # ── Ratio-based base scores ───────────────────────────────────────────
    # A column with 8 product matches and 1 customer match gets 0.89 vs 0.11,
    # not capped-equal at 0.3 vs 0.1 (old count-based approach).
    base_scores = {
        "customer": customer_count / total_matches,
        "salesman": salesman_count / total_matches,
        "product": product_count / total_matches,
    }

    # ── Equality signal for multi-column matches ───────────────────────────
    # When BOTH product AND customer have matches, add a small boost to prevent
    # auto-resolution - user should be asked to choose between categories.
    if customer_count > 0 and product_count > 0:
        equality_boost = 0.08
        base_scores["customer"] += equality_boost
        base_scores["product"] += equality_boost

    # ── Text signals from matched DB values ───────────────────────────────
    text_signals = _text_based_column_signals(
        keyword, customer_matches, salesman_matches, product_matches
    )

    # Honorific in query → personal name → salesman, not company → customer.
    # This is the one query-level check we keep because it's about the entity
    # type (person vs company), not about query phrasing.
    honorific_boost: Dict[str, float] = {"customer": 0.0, "salesman": 0.0, "product": 0.0}
    if _re.search(r'\b(mr|mrs|ms|dr|prof|sir|sheikh|haji|eng)\.?\s', query.lower()):
        honorific_boost["salesman"] = 0.3

    match_counts = {"customer": customer_count, "salesman": salesman_count, "product": product_count}
    for col in scores:
        if match_counts[col] > 0:
            scores[col] = (
                base_scores[col]
                + text_signals.get(col, 0.0)
                + honorific_boost.get(col, 0.0)
            )
        else:
            scores[col] = 0.0

    total_score = sum(scores.values())
    if total_score > 0:
        for col in scores:
            scores[col] = scores[col] / total_score

    winner_col = max(scores.items(), key=lambda x: x[1])
    winner = winner_col[0]
    confidence = winner_col[1]

    if confidence >= CONFIDENCE_THRESHOLD:
        return ConfidenceResult(
            winner=winner,
            confidence=confidence,
            scores=scores,
            needs_clarification=False,
            reason=f"auto-resolved: {winner} at {confidence:.2f}"
        )

    sorted_scores = sorted(scores.values(), reverse=True)
    if len(sorted_scores) >= 2:
        score_diff = sorted_scores[0] - sorted_scores[1]
        if score_diff < SCORE_TOLERANCE:
            return ConfidenceResult(
                winner=None,
                confidence=confidence,
                scores=scores,
                needs_clarification=True,
                reason=f"scores too close: {sorted_scores[0]:.2f} vs {sorted_scores[1]:.2f}"
            )

    return ConfidenceResult(
        winner=None,
        confidence=confidence,
        scores=scores,
        needs_clarification=True,
        reason=f"low confidence: {confidence:.2f} < {CONFIDENCE_THRESHOLD}"
    )


def get_clarification_phrase(
    keyword: str,
    scores: Dict[str, float],
    column_matches: Dict[str, List[str]],
) -> Tuple[str, str]:
    """Generate natural clarification phrasing."""
    q_parts = []
    ctx_parts = []

    for col in ["salesman", "customer", "product", "location"]:
        if col in scores and scores[col] > 0:
            matches = column_matches.get(col, [])
            count = len(matches)

            if col == "salesman":
                phrase = f"sales made by {keyword} (salesman)"
                if matches:
                    sample = matches[0].split()[0] if matches else keyword
                    phrase = f"sales by {sample}"
            elif col == "customer":
                phrase = f"sales to {keyword} (customer)"
                if matches:
                    sample = matches[0].split()[0] if matches else keyword
                    phrase = f"sales to {sample}"
            elif col == "location":
                phrase = f"sales in {keyword} (location)"
                if matches:
                    sample = matches[0].split()[0] if matches else keyword
                    phrase = f"sales in {sample}"
            else:
                phrase = f"{keyword} (product)"

            q_parts.append(phrase)
            ctx_parts.append(f"{col.title()}: {count} match{'es' if count != 1 else ''}")

    if len(q_parts) == 2:
        question = f"Do you want:\n• {q_parts[0]}\nor\n• {q_parts[1]}?"
    else:
        question = f"Which do you mean: {', '.join(q_parts)}?"

    context_text = ", ".join(ctx_parts)

    return question, context_text
