"""Zero-token DB-vs-documentation route clarification helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


DB_LABEL = "db_query"
PDF_LABEL = "pdf_query"


@dataclass(frozen=True)
class RouteEvidencePolicy:
    """Decision produced by the local embedding evidence cascade."""

    route: Optional[str]
    needs_adjudication: bool
    clarify_if_unresolved: bool
    reason: str
    best_source: Optional[str]
    best_source_score: float
    source_margin: float


def route_margin(scores: dict[str, float]) -> float:
    return abs(float(scores.get(DB_LABEL, -1.0)) - float(scores.get(PDF_LABEL, -1.0)))


def needs_route_clarification(
    scores: dict[str, float],
    *,
    min_score: float = 0.58,
    max_margin: float = 0.06,
) -> bool:
    """True when DB/PDF embeddings are both plausible and too close to guess."""
    db_score = float(scores.get(DB_LABEL, -1.0))
    pdf_score = float(scores.get(PDF_LABEL, -1.0))
    if db_score < min_score or pdf_score < min_score:
        return False
    return abs(db_score - pdf_score) < max_margin


def select_confident_route(
    scores: dict[str, float],
    *,
    min_score: float,
    min_margin: float,
) -> Optional[str]:
    """Select a source only when it clearly leads every competing route."""
    if not scores:
        return None

    ranked = sorted(
        ((label, float(score)) for label, score in scores.items()),
        key=lambda item: item[1],
        reverse=True,
    )
    winner, winner_score = ranked[0]
    if winner not in {DB_LABEL, PDF_LABEL} or winner_score < min_score:
        return None

    runner_up_score = ranked[1][1] if len(ranked) > 1 else -1.0
    if winner_score - runner_up_score < min_margin:
        return None
    return winner


def assess_route_evidence(
    scores: dict[str, float],
    *,
    candidate_min_score: float,
    auto_accept_score: float,
    min_margin: float,
) -> RouteEvidencePolicy:
    """Apply a generic high/medium/low-confidence source-routing cascade.

    Cosine similarity is ranking evidence, not a calibrated probability. Only
    a high, well-separated source winner is accepted locally. Any plausible
    source candidate below that standard is sent to semantic adjudication and
    falls back to user clarification if adjudication cannot resolve it.
    """
    clean_scores = {
        label: float(value)
        for label, value in (scores or {}).items()
    }
    db_score = clean_scores.get(DB_LABEL, -1.0)
    pdf_score = clean_scores.get(PDF_LABEL, -1.0)
    best_source, best_source_score = max(
        ((DB_LABEL, db_score), (PDF_LABEL, pdf_score)),
        key=lambda item: item[1],
    )
    source_margin = abs(db_score - pdf_score)

    route = select_confident_route(
        clean_scores,
        min_score=auto_accept_score,
        min_margin=min_margin,
    )
    if route:
        return RouteEvidencePolicy(
            route=route,
            needs_adjudication=False,
            clarify_if_unresolved=False,
            reason="high_confidence_embedding",
            best_source=best_source,
            best_source_score=best_source_score,
            source_margin=source_margin,
        )

    source_is_plausible = best_source_score >= candidate_min_score
    if source_is_plausible:
        reason = (
            "insufficient_source_separation"
            if source_margin < min_margin
            else "medium_confidence_embedding"
        )
        return RouteEvidencePolicy(
            route=None,
            needs_adjudication=True,
            clarify_if_unresolved=True,
            reason=reason,
            best_source=best_source,
            best_source_score=best_source_score,
            source_margin=source_margin,
        )

    return RouteEvidencePolicy(
        route=None,
        needs_adjudication=False,
        clarify_if_unresolved=False,
        reason="insufficient_source_evidence",
        best_source=best_source,
        best_source_score=best_source_score,
        source_margin=source_margin,
    )


def build_route_clarification(query: str, scores: dict[str, float]) -> dict:
    margin = route_margin(scores)
    question = (
        "Do you want actual ERP data records, or an explanation from the documentation?"
    )
    return {
        "type": "route_clarification",
        "original_query": query,
        "question": question,
        "scores": {
            "db_query": float(scores.get(DB_LABEL, 0.0)),
            "pdf_query": float(scores.get(PDF_LABEL, 0.0)),
            "margin": margin,
        },
        "field": "route",
        "allow_free_text": False,
        "input_locked": True,
        "disable_input_until_choice": True,
        "selection_required": True,
        "choice_input_mode": "buttons_only",
        "lock_reason": "Choose one of the route options before continuing the chat.",
        "options": [
            {
                "label": "ERP data records",
                "value": DB_LABEL,
                "description": "Use this for live records, lists, totals, balances, rankings, or reports from the database.",
            },
            {
                "label": "Documentation explanation",
                "value": PDF_LABEL,
                "description": "Use this for meaning, purpose, fields, screens, steps, or how the ERP feature works.",
            },
            {
                "label": "Cancel",
                "value": "cancel",
                "description": "Clear this choice and continue with a new question.",
            },
        ],
    }


def parse_route_choice(text: str) -> Optional[str]:
    """Map a short user clarification reply to db_query/pdf_query/new_query."""
    q = " ".join((text or "").strip().lower().split())
    if not q:
        return None

    cancel = {"cancel", "cancel option", "clear", "reset", "nevermind", "never mind", "ignore"}
    if q in cancel:
        return "cancel"

    db_terms = {
        DB_LABEL, "1", "one", "data", "db", "database", "erp data",
        "erp data records", "actual erp data", "i want erp data",
        "i want data", "records", "actual data", "live data", "sql",
        "report", "reports", "list", "lists", "rows", "invoice records",
        "show records",
    }
    pdf_terms = {
        PDF_LABEL, "2", "two", "pdf", "documentation",
        "documentation explanation", "document", "docs", "manual",
        "explanation", "explain", "meaning", "purpose", "how to",
        "steps", "guide", "screen", "fields", "feature",
    }
    if q in db_terms:
        return DB_LABEL
    if q in pdf_terms:
        return PDF_LABEL

    choice_reply_cues = (
        "i want", "i need", "choose", "select", "option", "go with",
        "use ", "erp data", "actual data", "data records",
        "documentation explanation", "documentation", DB_LABEL, PDF_LABEL,
    )
    if len(q.split()) >= 4 and not any(cue in q for cue in choice_reply_cues):
        return "new_query"

    if any(term in q for term in (
        "erp data", "data records", "actual erp", "actual data",
        "database", "live data", "records", "rows",
    )):
        return DB_LABEL
    if any(term in q for term in (
        "documentation explanation", "documentation", "manual",
        "explain", "explanation", "meaning", "purpose", "how to",
        "steps", "screen", "fields",
    )):
        return PDF_LABEL

    # A longer sentence without an option-selection cue is probably a new user
    # question, not a route choice.
    if len(q.split()) >= 4:
        return "new_query"
    return None
