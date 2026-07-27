"""Normalized query-frame resolver for continuous chat.

The frame is the conversation-level meaning of the current DB question. Follow-up
turns update this object instead of relying on raw text rewrites.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from pipeline.context_resolver import period_label_from_keyword
from pipeline.date_utils import detect_date_keyword, parse_explicit_date_keyword
from pipeline.structural_extractor import extract_structural
from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_structured_chat_completion,
    extract_json_object,
)
from utils.token_tracker import track_token_usage


_FRAME_ENUMS = {
    "metric_family": {
        "taxable_sales", "quantity", "financial", "tax_amount", "count", "identifier", "unknown",
    },
    "tax_mode": {"including_gst", "excluding_gst", "gst_amount"},
    "result_scope": {"all", "prior_result", "top_entity"},
    "sort": {"desc", "asc"},
    "conversion_status": {"converted", "not_converted"},
    "source_document": {"quotation", "inquiry", "sales_order", "invoice", "order"},
    "target_document": {"quotation", "inquiry", "sales_order", "invoice", "order"},
    "document_type": {
        "quotation", "inquiry", "sales_order", "invoice", "order",
        "sales_return", "delivery_note",
    },
}


@dataclass
class QueryFrame:
    intent: Optional[str] = None
    metric: Optional[str] = None
    metric_family: Optional[str] = None       # taxable_sales | quantity | financial | count | identifier | unknown
    dimension: Optional[str] = None
    limit: Optional[int] = None
    rank_position: Optional[int] = None
    period_keyword: Optional[str] = None
    comparison_period_keyword: Optional[str] = None
    tax_mode: Optional[str] = None          # including_gst | excluding_gst | gst_amount | None
    entities: Dict[str, str] = field(default_factory=dict)
    result_scope: Optional[str] = None      # all | prior_result | top_entity | None
    sort: Optional[str] = None              # desc | asc | None
    grain: Optional[str] = None             # daily | monthly | customer | product | None
    conversion_status: Optional[str] = None # converted | not_converted | None
    source_document: Optional[str] = None   # quotation | inquiry | sales_order | invoice | order | None
    target_document: Optional[str] = None   # quotation | inquiry | sales_order | invoice | order | None
    document_type: Optional[str] = None     # requested document/list type, e.g. sales_order

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["QueryFrame"]:
        if not isinstance(data, dict) or not data:
            return None
        known = {f for f in cls.__dataclass_fields__}
        payload = {k: v for k, v in data.items() if k in known}
        for int_key in ("limit", "rank_position"):
            if payload.get(int_key) is not None:
                try:
                    payload[int_key] = int(payload[int_key])
                    if payload[int_key] <= 0:
                        payload[int_key] = None
                except Exception:
                    payload[int_key] = None
        for key, allowed in _FRAME_ENUMS.items():
            value = payload.get(key)
            if value is None:
                continue
            normalized = str(value).strip().lower()
            payload[key] = normalized if normalized in allowed else None
        if isinstance(payload.get("entities"), dict):
            payload["entities"] = {
                str(key).strip(): str(value).strip()
                for key, value in payload["entities"].items()
                if str(key).strip() and value not in (None, "") and str(value).strip()
            }
        else:
            payload["entities"] = {}
        return cls(**payload)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameDelta:
    """Validated changes to apply to the active conversation frame."""

    set_slots: Dict[str, Any] = field(default_factory=dict)
    clear_slots: List[str] = field(default_factory=list)
    references: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    clarification_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameTransition:
    """Validated relationship between the current turn and active frame."""

    decision: str = "update"  # replace | update | reference | clarify
    dependency: str = "ambiguous"  # independent | slot_update | reference | ambiguous
    explicit_slots: List[str] = field(default_factory=list)
    inherited_slots: List[str] = field(default_factory=list)
    cleared_slots: List[str] = field(default_factory=list)
    references: List[Dict[str, Any]] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


SLOT_LIFECYCLE: Dict[str, str] = {
    "period_keyword": "conversation_sticky",
    "comparison_period_keyword": "request_scoped",
    "tax_mode": "metric_scoped",
    "entities": "reference_scoped",
    "result_scope": "request_scoped",
    "intent": "request_scoped",
    "metric": "request_scoped",
    "metric_family": "request_scoped",
    "dimension": "request_scoped",
    "limit": "request_scoped",
    "rank_position": "request_scoped",
    "sort": "request_scoped",
    "grain": "request_scoped",
    "conversion_status": "request_scoped",
    "source_document": "request_scoped",
    "target_document": "request_scoped",
    "document_type": "request_scoped",
}


def compact_frame(frame: Optional[Dict[str, Any] | QueryFrame]) -> Dict[str, Any]:
    if isinstance(frame, QueryFrame):
        frame = frame.to_dict()
    if isinstance(frame, dict):
        return {k: v for k, v in frame.items() if v not in (None, "", [], {})}
    return {}


_ALL_TIME_PAT = re.compile(
    r"\b(?:all[\s-]?time|overall|without\s+(?:a\s+)?date|no\s+date|any\s+time)\b",
    re.IGNORECASE,
)
_ENTITY_REFERENCE_PAT = re.compile(
    r"\b(?:his|her|their|its|it|that|this|those|these)\b",
    re.IGNORECASE,
)
_PLURAL_RESULT_REFERENCE_PAT = re.compile(
    r"\b(?:among|from|in|of)\s+(?:these|those)\b"
    r"|\b(?:they|them)\b",
    re.IGNORECASE,
)
_CONTEXT_REFERENCE_PAT = re.compile(
    r"\b(?:same|again|his|her|their|its|it|they|them|that|this|those|these)\b",
    re.IGNORECASE,
)
_TEMPORAL_REFERENCE_PHRASE_PAT = re.compile(
    r"\b(?:this|last|next)\s+(?:"
    r"days?|weeks?|months?|years?|quarters?|fiscal\s+years?"
    r")\b"
    r"|\b(?:today|yesterday|tomorrow)\b",
    re.IGNORECASE,
)

_ORDINAL_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}
_ORDINAL_RANK_PAT = re.compile(
    r"\b(?:(?P<word>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)|"
    r"(?P<num>\d+)(?:st|nd|rd|th))\b\s+"
    r"(?:top|highest|best|most|maximum|max|bottom|lowest|worst|least|minimum|min|rank(?:ed)?)\b",
    re.IGNORECASE,
)
_LIMIT_PHRASE_PATTERNS = (
    re.compile(r"\btop\s+(?P<n>\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:only|just)\s+(?P<n>\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:give|show|list|return|fetch)\s+(?:me\s+)?(?:only\s+)?(?P<n>\d+)\b", re.IGNORECASE),
    re.compile(r"\b(?:limit|limited\s+to|first)\s+(?P<n>\d+)\b", re.IGNORECASE),
)
_LOW_VALUE_PAT = re.compile(
    r"\b(?:low|lower|lowest|least|smallest|minimum|min|cheap|cheapest)\b"
    r"(?:\s+\w+){0,3}\s+\b(?:amount|total|value|sales|revenue|balance)\b"
    r"|\b(?:amount|total|value|sales|revenue|balance)\b"
    r"(?:\s+\w+){0,3}\s+\b(?:low|lower|lowest|least|smallest|minimum|min|cheap|cheapest)\b",
    re.IGNORECASE,
)
_HIGH_VALUE_PAT = re.compile(
    r"\b(?:high|higher|highest|most|largest|maximum|max|expensive|costliest)\b"
    r"(?:\s+\w+){0,3}\s+\b(?:amount|total|value|sales|revenue|balance)\b"
    r"|\b(?:amount|total|value|sales|revenue|balance)\b"
    r"(?:\s+\w+){0,3}\s+\b(?:high|higher|highest|most|largest|maximum|max|expensive|costliest)\b",
    re.IGNORECASE,
)


def _query_without_temporal_references(current_query: str) -> str:
    """Remove date phrases so "this month" is not treated as "this entity"."""
    return _TEMPORAL_REFERENCE_PHRASE_PAT.sub(" ", current_query or "")


def _query_has_context_reference(current_query: str) -> bool:
    text = _query_without_temporal_references(current_query)
    return bool(_CONTEXT_REFERENCE_PAT.search(text))


def _infer_rank_position(current_query: str) -> Optional[int]:
    """Extract ordinal ranking position from the current turn only."""
    match = _ORDINAL_RANK_PAT.search(current_query or "")
    if not match:
        return None
    if match.group("num"):
        try:
            value = int(match.group("num"))
            return value if value > 0 else None
        except Exception:
            return None
    return _ORDINAL_WORDS.get(str(match.group("word") or "").lower())


def infer_requested_limit(current_query: str) -> Optional[int]:
    """Extract explicit row-count requests without inventing a default cap."""
    for pattern in _LIMIT_PHRASE_PATTERNS:
        match = pattern.search(current_query or "")
        if not match:
            continue
        try:
            value = int(match.group("n"))
            if value > 0:
                return value
        except Exception:
            continue
    return None


def infer_requested_sort(current_query: str) -> Optional[str]:
    """Infer explicit low/high value ordering from business wording."""
    text = current_query or ""
    if _LOW_VALUE_PAT.search(text):
        return "asc"
    if _HIGH_VALUE_PAT.search(text):
        return "desc"
    return None


def _apply_rank_position_evidence(
    current_query: str,
    frame: Dict[str, Any],
    transition_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Preserve the semantic difference between top-N and Nth-ranked result."""
    rank_position = _infer_rank_position(current_query)
    if not rank_position:
        return frame
    out = dict(compact_frame(frame))
    out["rank_position"] = rank_position
    if out.get("limit") == rank_position:
        out.pop("limit", None)
    if transition_hint is not None:
        slots = transition_hint.setdefault("explicit_slots", [])
        if "rank_position" not in slots:
            slots.append("rank_position")
        if "limit" in slots and "limit" not in out:
            slots.remove("limit")
        clears = transition_hint.setdefault("clear_slots", [])
        if "limit" not in clears and "limit" not in out:
            clears.append("limit")
    return compact_frame(out)


def _query_mentions_value(current_query: str, value: Any) -> bool:
    """Return whether a normalized slot value is directly present in the turn."""
    raw = re.sub(r"[^a-z0-9]+", " ", str(value or "").strip().lower()).strip()
    if not raw:
        return False
    terms = {raw}
    if raw.endswith("s"):
        terms.add(raw[:-1])
    else:
        terms.add(f"{raw}s")
    text = f" {re.sub(r'[^a-z0-9]+', ' ', (current_query or '').lower())} "
    return any(f" {term} " in text for term in terms if term)


def _query_mentions_metric(current_query: str, metric: Any) -> bool:
    """Use semantic metric definitions to detect an explicit repeated metric."""
    raw = str(metric or "").strip().lower()
    if not raw:
        return False
    terms = {raw}
    try:
        from schema.semantic_layer import METRIC_DEFINITIONS
        if raw in METRIC_DEFINITIONS:
            terms.update(
                term for term, definition in METRIC_DEFINITIONS.items()
                if definition.get("family") == METRIC_DEFINITIONS[raw].get("family")
            )
    except Exception:
        pass
    return any(_query_mentions_value(current_query, term) for term in terms)


def _has_context_reference(current_query: str, references: Optional[List[Dict[str, Any]]] = None) -> bool:
    if references:
        return True
    return _query_has_context_reference(current_query)


def _slot_changed(previous: Dict[str, Any], proposed: Dict[str, Any], slot: str) -> bool:
    current = proposed.get(slot)
    return current not in (None, "", [], {}) and previous.get(slot) != current


def _query_mentions_entity_value(current_query: str, entities: Any) -> bool:
    if not isinstance(entities, dict):
        return False
    return any(_query_mentions_value(current_query, value) for value in entities.values())


def _derive_explicit_slots(
    *,
    current_query: str,
    proposed_frame: Optional[Dict[str, Any]],
    previous_frame: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Derive changed semantic-core slots without interpreting query wording."""
    proposed = compact_frame(proposed_frame)
    previous = compact_frame(previous_frame)
    if not proposed:
        return []
    slots: set[str] = set()
    for key in QueryFrame.__dataclass_fields__:
        pv = proposed.get(key)
        if pv in (None, "", [], {}):
            continue
        prv = previous.get(key)
        if prv == pv:
            if key == "metric" and _query_mentions_metric(current_query, pv):
                slots.add(key)
            elif key == "dimension" and _query_mentions_value(current_query, pv):
                slots.add(key)
            continue
        if key in QueryFrame.__dataclass_fields__:
            slots.add(key)
    if "metric" in slots and proposed.get("metric_family") not in (None, "", [], {}):
        slots.add("metric_family")
    return sorted(slots)


def _sanitize_explicit_slots(
    *,
    current_query: str,
    proposed_frame: Dict[str, Any],
    explicit_slots: List[str],
    previous_frame: Optional[Dict[str, Any]] = None,
    references: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Drop model-hinted slots that are not actually expressed by this turn."""
    explicit = set(explicit_slots)
    previous = compact_frame(previous_frame)
    if "entities" in explicit and not (
        _query_mentions_entity_value(current_query, proposed_frame.get("entities"))
        or _has_context_reference(current_query, references)
    ):
        explicit.remove("entities")
    if "metric" in explicit and not _query_mentions_metric(current_query, proposed_frame.get("metric")):
        explicit.remove("metric")
    if (
        "tax_mode" in explicit
        and _infer_tax_mode(current_query, "")
        and str(proposed_frame.get("metric_family") or "").lower() == "tax_amount"
        and str(proposed_frame.get("metric") or "").lower() in {"gst", "tax", "vat", "gst amount", "tax amount", "vat amount"}
    ):
        explicit.discard("metric")
        explicit.discard("metric_family")
    if (
        "metric_family" in explicit
        and "metric" not in explicit
        and previous.get("metric_family") == proposed_frame.get("metric_family")
    ):
        explicit.remove("metric_family")
    if (
        "intent" in explicit
        and previous.get("intent") == proposed_frame.get("intent")
        and not _query_mentions_value(current_query, proposed_frame.get("intent"))
    ):
        explicit.remove("intent")
    return sorted(explicit)


def _slot_update_is_independent_target_shift(
    *,
    previous: Dict[str, Any],
    proposed: Dict[str, Any],
    explicit_slots: List[str],
    current_query: str,
    references: List[Dict[str, Any]],
) -> bool:
    """Protect against stale inheritance when a turn pivots the analytical target.

    Slot updates are valid for modifier turns ("March", "before GST") and
    dependent turns ("what about pending payments"). They are unsafe when the
    current turn defines a new result target such as a different dimension and
    contains no reference to prior rows/entities.
    """
    explicit = set(explicit_slots)
    if _has_context_reference(current_query, references):
        return False

    dimension_shift = "dimension" in explicit and _slot_changed(previous, proposed, "dimension")
    grain_shift = "grain" in explicit and _slot_changed(previous, proposed, "grain")
    entity_shift = "entities" in explicit and _slot_changed(previous, proposed, "entities")
    metric_explicit = "metric" in explicit or _query_mentions_metric(current_query, proposed.get("metric"))
    target_explicit = bool(explicit & {"intent", "metric", "metric_family", "dimension", "grain"})
    scoped_explicit = bool(explicit & {"period_keyword", "limit", "rank_position", "sort", "intent"})

    if (dimension_shift or grain_shift) and (metric_explicit or scoped_explicit):
        return True
    if entity_shift and (metric_explicit or target_explicit):
        return True
    return False


def _independent_hint_lacks_scope_for_new_query(
    *,
    previous: Dict[str, Any],
    explicit_slots: List[str],
    current_query: str,
    references: List[Dict[str, Any]],
) -> bool:
    """A metric-only turn in an active DB chain depends on prior scope.

    Examples: after an invoice list, "What is the total amount?" changes the
    metric/intent but has no period, entity, dimension, or referenceable result
    target of its own. Treat it as an update to the active frame, not a fresh
    all-time query.
    """
    if not previous or _has_context_reference(current_query, references):
        return False
    explicit = set(explicit_slots)
    if not explicit:
        return False
    scoped = explicit & {"period_keyword", "entities", "dimension", "grain", "limit", "rank_position", "tax_mode"}
    if scoped:
        return False
    return bool(explicit <= {"intent", "metric", "metric_family", "sort", "result_scope"})


def _validate_explicit_slot_hints(
    *,
    current_query: str,
    proposed_frame: Dict[str, Any],
    hinted_slots: List[str],
    previous_frame: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Reject hint slots contradicted by deterministic current-turn evidence."""
    derived = set(_derive_explicit_slots(
        current_query=current_query,
        proposed_frame=proposed_frame,
        previous_frame=previous_frame,
    ))
    return sorted(set(hinted_slots) | derived)


def _complete_proposed_frame_from_query(
    *,
    current_query: str,
    proposed_frame: Dict[str, Any],
) -> Dict[str, Any]:
    """Fill high-confidence omitted slots from the current turn only."""
    frame = dict(compact_frame(proposed_frame))
    if _infer_tax_mode(current_query, "") and not _query_mentions_metric(current_query, frame.get("metric")):
        return compact_frame(frame)
    metric, family = _infer_metric_slot(current_query)
    if metric and frame.get("metric") in (None, "", [], {}):
        frame["metric"] = metric
        if family:
            frame["metric_family"] = family
    elif metric and frame.get("metric") == metric and family:
        frame["metric_family"] = family
    elif family and frame.get("metric_family") in (None, "", [], {}):
        frame["metric_family"] = family
    return compact_frame(frame)


def classify_frame_transition(
    *,
    previous_frame: Optional[Dict[str, Any]],
    current_query: str,
    proposed_frame: Optional[Dict[str, Any]],
    transition_hint: Optional[Dict[str, Any]] = None,
) -> FrameTransition:
    """Classify frame replacement/inheritance from structured slot evidence."""
    previous = compact_frame(previous_frame)
    proposed = _complete_proposed_frame_from_query(
        current_query=current_query,
        proposed_frame=compact_frame(proposed_frame),
    )
    hint = transition_hint if isinstance(transition_hint, dict) else {}
    dependency = str(hint.get("dependency") or "").strip().lower()
    if dependency not in {"independent", "slot_update", "reference", "ambiguous"}:
        dependency = "ambiguous"
    valid_slots = set(QueryFrame.__dataclass_fields__)
    explicit_slots = [
        str(slot) for slot in (hint.get("explicit_slots") or [])
        if str(slot) in valid_slots
    ]
    explicit_slots = _validate_explicit_slot_hints(
        current_query=current_query,
        proposed_frame=proposed,
        hinted_slots=explicit_slots,
        previous_frame=previous,
    )
    hinted_clears = sorted({
        str(slot) for slot in (
            hint.get("clear_slots")
            or hint.get("cleared_slots")
            or []
        )
        if str(slot) in valid_slots
    })
    typed_references = [
        {"kind": str(ref.get("kind"))}
        for ref in (hint.get("references") or [])
        if isinstance(ref, dict) and str(ref.get("kind")) in {"top_entity", "prior_result"}
    ]
    if typed_references and not _query_has_context_reference(current_query):
        typed_references = []
    if not typed_references:
        reference_text = _query_without_temporal_references(current_query)
        if _PLURAL_RESULT_REFERENCE_PAT.search(reference_text):
            typed_references.append({"kind": "prior_result"})
        elif _ENTITY_REFERENCE_PAT.search(reference_text):
            typed_references.append({"kind": "top_entity"})
    explicit_slots = _sanitize_explicit_slots(
        current_query=current_query,
        proposed_frame=proposed,
        explicit_slots=explicit_slots,
        previous_frame=previous,
        references=typed_references,
    )

    if dependency == "reference":
        return FrameTransition(
            decision="reference",
            dependency="reference",
            explicit_slots=explicit_slots,
            cleared_slots=hinted_clears,
            references=typed_references,
            reasons=["current turn references prior context"],
        )
    if dependency == "independent":
        if _independent_hint_lacks_scope_for_new_query(
            previous=previous,
            explicit_slots=explicit_slots,
            current_query=current_query,
            references=typed_references,
        ):
            return FrameTransition(
                decision="update",
                dependency="slot_update",
                explicit_slots=explicit_slots,
                references=typed_references,
                reasons=["current turn changes only metric/intent and needs prior scope"],
            )
        if explicit_slots or hinted_clears:
            return FrameTransition(
                decision="replace",
                dependency="independent",
                explicit_slots=explicit_slots,
                cleared_slots=hinted_clears,
                reasons=["structured resolver marked the turn independently executable"],
            )
        return FrameTransition(
            decision="clarify",
            dependency="ambiguous",
            explicit_slots=[],
            reasons=["independent transition has no explicit semantic slots"],
        )
    if dependency == "slot_update":
        if _slot_update_is_independent_target_shift(
            previous=previous,
            proposed=proposed,
            explicit_slots=explicit_slots,
            current_query=current_query,
            references=typed_references,
        ):
            return FrameTransition(
                decision="replace",
                dependency="independent",
                explicit_slots=explicit_slots,
                cleared_slots=hinted_clears,
                references=typed_references,
                reasons=[
                    "current turn changes the analytical target without a prior-context reference",
                ],
            )
        if explicit_slots or hinted_clears:
            return FrameTransition(
                decision="update",
                dependency="slot_update",
                explicit_slots=explicit_slots,
                cleared_slots=hinted_clears,
                references=typed_references,
                reasons=["structured resolver marked the turn as an intentional slot update"],
            )
        return FrameTransition(
            decision="clarify",
            dependency="ambiguous",
            explicit_slots=[],
            reasons=["slot update has no explicit changed slots"],
        )

    explicit = set(explicit_slots)
    core = explicit & {"metric", "metric_family", "entities", "dimension", "grain", "intent"}
    changed_core = any(previous.get(slot) != proposed.get(slot) for slot in core)
    scoped = bool(explicit & {"period_keyword", "entities", "dimension", "grain", "limit", "rank_position"})
    if core and (scoped or changed_core):
        return FrameTransition(
            decision="replace",
            dependency="independent",
            explicit_slots=explicit_slots,
            reasons=["current turn explicitly defines an executable semantic core"],
        )
    if explicit and explicit <= {"period_keyword", "tax_mode", "result_scope", "sort", "limit", "rank_position"}:
        return FrameTransition(
            decision="update",
            dependency="slot_update",
            explicit_slots=explicit_slots,
            references=typed_references,
            reasons=["current turn only changes modifier slots"],
        )
    return FrameTransition(
        decision="clarify",
        dependency="ambiguous",
        explicit_slots=explicit_slots,
        reasons=["current turn does not prove replacement or inheritance"],
    )


def _canonical_replacement_frame(
    *,
    current_query: str,
    previous_frame: Optional[Dict[str, Any]],
    proposed_frame: Optional[Dict[str, Any]],
    explicit_slots: List[str],
    clear_slots: Optional[List[str]] = None,
) -> tuple[Dict[str, Any], List[str], List[str]]:
    """Build a fresh frame using explicit slots plus approved sticky slots."""
    previous = compact_frame(previous_frame)
    proposed = compact_frame(proposed_frame)
    explicit = set(explicit_slots)
    explicitly_cleared = set(clear_slots or [])
    frame = seed_query_frame_from_query(
        query=current_query,
        date_keyword=proposed.get("period_keyword") if "period_keyword" in explicit else None,
    )
    for key in explicit:
        value = proposed.get(key)
        if value not in (None, "", [], {}):
            frame[key] = value
    if "entities" in explicit and frame.get("entities"):
        if not frame.get("limit") and frame.get("intent") not in {"top", "bottom"}:
            frame.pop("dimension", None)
            frame.pop("sort", None)
    inherited: List[str] = []
    # Replacement means the current turn defines a fresh analytical target.
    # Do not carry sticky slots such as period_keyword across this boundary;
    # those belong to modifier/reference continuations handled by delta updates.
    frame["result_scope"] = "all"
    compact = compact_frame(frame)
    cleared = sorted(set(key for key in previous if key not in compact) | explicitly_cleared)
    return compact, inherited, cleared


def _metric_family(frame: Dict[str, Any]) -> str:
    """Resolve metric capability from the structured frame/semantic layer."""
    family = str(frame.get("metric_family") or "").strip().lower()
    if family:
        return family
    metric = str(frame.get("metric") or "").strip().lower()
    try:
        from schema.semantic_layer import METRIC_DEFINITIONS
        definition = METRIC_DEFINITIONS.get(metric) or {}
        return str(definition.get("family") or "unknown").strip().lower()
    except Exception:
        return "unknown"


def _metric_definition_family(metric: Any) -> str:
    raw = str(metric or "").strip().lower()
    if not raw:
        return ""
    try:
        from schema.semantic_layer import METRIC_DEFINITIONS
        definition = METRIC_DEFINITIONS.get(raw) or {}
        return str(definition.get("family") or "unknown").strip().lower()
    except Exception:
        return "unknown"


def _prune_incompatible_inherited_slots(
    *,
    frame: Dict[str, Any],
    explicit_slots: List[str],
) -> List[str]:
    """Remove inherited modifiers that are invalid for the resolved metric."""
    explicit = set(explicit_slots)
    cleared: List[str] = []
    if (
        frame.get("metric")
        and frame.get("metric_family")
        and "metric_family" in explicit
        and "metric" not in explicit
    ):
        metric_family = _metric_definition_family(frame.get("metric"))
        requested_family = str(frame.get("metric_family") or "").strip().lower()
        if metric_family not in {"", requested_family}:
            frame.pop("metric", None)
            cleared.append("metric")
    if (
        frame.get("tax_mode")
        and "tax_mode" not in explicit
        and _metric_family(frame) != "taxable_sales"
    ):
        frame.pop("tax_mode", None)
        cleared.append("tax_mode")
    return cleared


def _transition_type_for(
    *,
    action: str,
    transition: Optional[FrameTransition],
    bindings: Optional[List[Dict[str, Any]]] = None,
    had_previous_frame: bool = False,
) -> str:
    """Return the single dialogue-state transition label for this turn."""
    if action == "reset":
        return "reset"
    if action == "clarify":
        return "ambiguous"
    if action == "new_query":
        return "new_topic" if had_previous_frame else "new_query"
    refs = bindings or []
    if any(ref.get("kind") == "prior_result" for ref in refs):
        return "prior_result_reference"
    if any(ref.get("kind") == "top_entity" for ref in refs):
        return "top_entity_reference"
    dependency = (transition.dependency if transition else "") or ""
    if dependency == "reference":
        return "prior_result_reference"
    if dependency == "slot_update":
        return "modifier_update"
    return "modifier_update" if action == "modify_previous" else "ambiguous"


def build_frame_delta(
    *,
    previous_frame: Optional[Dict[str, Any]],
    proposed_frame: Optional[Dict[str, Any]],
    current_query: str,
    confidence: float = 0.0,
    structured_transition: Optional[FrameTransition] = None,
) -> FrameDelta:
    """Build a typed frame delta from a model proposal.

    The proposal is treated as evidence about changed slots, not as permission
    to replace the active frame. Omitted slots remain active until explicitly
    cleared.
    """
    previous = compact_frame(previous_frame)
    proposed = compact_frame(proposed_frame)
    allowed_set_slots: Optional[set[str]] = None
    if structured_transition is not None:
        allowed_set_slots = set(structured_transition.explicit_slots)
    set_slots: Dict[str, Any] = {}
    for key, value in proposed.items():
        if allowed_set_slots is not None and key not in allowed_set_slots:
            continue
        if value not in (None, "", [], {}) and previous.get(key) != value:
            set_slots[key] = value

    clear_slots: List[str] = []
    references: List[Dict[str, Any]] = []
    if structured_transition is not None:
        clear_slots.extend(structured_transition.cleared_slots)
        references.extend(structured_transition.references)
        if any(ref.get("kind") == "prior_result" for ref in references):
            set_slots["result_scope"] = "prior_result"
    else:
        # Backward-compatible syntax fallback. The primary frame-v2 path
        # supplies typed transition operations and does not use this branch.
        reference_text = _query_without_temporal_references(current_query)
        if _ALL_TIME_PAT.search(current_query or ""):
            clear_slots.append("period_keyword")
        if _PLURAL_RESULT_REFERENCE_PAT.search(reference_text):
            references.append({"kind": "prior_result", "raw": current_query})
            set_slots["result_scope"] = "prior_result"
        elif _ENTITY_REFERENCE_PAT.search(reference_text):
            references.append({"kind": "top_entity", "raw": current_query})

    return FrameDelta(
        set_slots=set_slots,
        clear_slots=clear_slots,
        references=references,
        confidence=max(0.0, min(1.0, float(confidence or 0.0))),
    )


def apply_frame_delta(
    previous_frame: Optional[Dict[str, Any]],
    delta: FrameDelta,
) -> Dict[str, Any]:
    """Apply a validated delta without erasing omitted active slots."""
    frame = dict(compact_frame(previous_frame))
    for key in delta.clear_slots:
        frame.pop(key, None)
    for key, value in delta.set_slots.items():
        if key == "entities" and isinstance(value, dict):
            entities = dict(frame.get("entities") or {})
            entities.update({k: v for k, v in value.items() if v not in (None, "")})
            frame["entities"] = entities
        elif value not in (None, "", [], {}):
            frame[key] = value
    return compact_frame(frame)


def resolve_typed_references(
    *,
    delta: FrameDelta,
    frame: Dict[str, Any],
    top_entity: Optional[Dict[str, Any]],
    prior_rows: Optional[List[Dict[str, Any]]] = None,
) -> tuple[Dict[str, Any], Optional[str], List[Dict[str, Any]]]:
    """Bind references to typed anchors or return a clarification reason."""
    resolved = dict(frame)
    bindings: List[Dict[str, Any]] = []
    for reference in delta.references:
        if reference.get("kind") == "prior_result":
            if not prior_rows:
                return resolved, "I no longer have the referenced result list. Which records do you mean?", bindings
            resolved["result_scope"] = "prior_result"
            bindings.append({"kind": "prior_result", "row_count": len(prior_rows)})
            continue

        top = top_entity if isinstance(top_entity, dict) else {}
        name = str(top.get("name") or "").strip()
        entity_type = str(top.get("type") or "").strip().lower().rstrip("s")
        if not name or entity_type not in {"customer", "product", "salesman", "location"}:
            return resolved, "Which customer, product, or salesperson do you mean?", bindings

        metric = str(resolved.get("metric") or "").lower()
        if metric in {"invoice", "invoices", "payments", "payment"} and entity_type == "product":
            return (
                resolved,
                f"Do you mean invoices for product {name}, or invoices for a customer from the previous result?",
                bindings,
            )

        entities = dict(resolved.get("entities") or {})
        entities[entity_type] = name
        resolved["entities"] = entities
        resolved["result_scope"] = "top_entity"
        bindings.append({"kind": "top_entity", "type": entity_type, "name": name})
    return compact_frame(resolved), None, bindings


def reduce_frame_v2(
    *,
    previous_frame: Optional[Dict[str, Any]],
    proposed_frame: Optional[Dict[str, Any]],
    current_query: str,
    confidence: float,
    top_entity: Optional[Dict[str, Any]],
    prior_rows: Optional[List[Dict[str, Any]]] = None,
    explicit_reset: bool = False,
    transition_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve the current DB turn into a canonical frame-v2 decision."""
    if explicit_reset:
        return {
            "action": "reset",
            "frame": {},
            "delta": FrameDelta(clear_slots=list(QueryFrame.__dataclass_fields__)).to_dict(),
            "reference_bindings": [],
            "clarification_reason": None,
            "confidence": 1.0,
            "transition_type": "reset",
            "transition_confidence": 1.0,
            "transition_authority": "frame_v2",
            "topic_shifted": bool(compact_frame(previous_frame)),
        }

    had_previous_frame = bool(compact_frame(previous_frame))
    has_transition_hint = transition_hint is not None
    transition_hint = dict(transition_hint or {})
    proposed_frame = _apply_rank_position_evidence(
        current_query,
        compact_frame(proposed_frame),
        transition_hint,
    )
    transition = classify_frame_transition(
        previous_frame=previous_frame,
        current_query=current_query,
        proposed_frame=proposed_frame,
        transition_hint=transition_hint,
    )
    if transition.decision == "replace":
        frame, inherited_slots, cleared_slots = _canonical_replacement_frame(
            current_query=current_query,
            previous_frame=previous_frame,
            proposed_frame=proposed_frame,
            explicit_slots=transition.explicit_slots,
            clear_slots=transition.cleared_slots,
        )
        transition.inherited_slots = inherited_slots
        transition.cleared_slots = cleared_slots
        return {
            "action": "new_query",
            "frame": frame,
            "delta": FrameDelta(
                set_slots=frame,
                clear_slots=cleared_slots,
                confidence=max(0.0, min(1.0, float(confidence or 0.0))),
            ).to_dict(),
            "reference_bindings": [],
            "clarification_reason": None,
            "confidence": max(0.0, min(1.0, float(confidence or 0.0))),
            "standalone_query": frame_to_query(frame),
            "rationale": "; ".join(transition.reasons),
            "transition": transition.to_dict(),
            "transition_type": _transition_type_for(
                action="new_query",
                transition=transition,
                had_previous_frame=had_previous_frame,
            ),
            "transition_confidence": max(0.0, min(1.0, float(confidence or 0.0))),
            "transition_authority": "frame_v2",
            "topic_shifted": had_previous_frame,
        }
    if transition.decision == "clarify" and compact_frame(previous_frame):
        return {
            "action": "clarify",
            "frame": compact_frame(previous_frame),
            "delta": FrameDelta(
                confidence=max(0.0, min(1.0, float(confidence or 0.0))),
                clarification_reason=(
                    "Should I apply this to the previous request, or start a new request?"
                ),
            ).to_dict(),
            "reference_bindings": [],
            "clarification_reason": (
                "Should I apply this to the previous request, or start a new request?"
            ),
            "confidence": max(0.0, min(1.0, float(confidence or 0.0))),
            "standalone_query": frame_to_query(compact_frame(previous_frame)),
            "rationale": "; ".join(transition.reasons),
            "transition": transition.to_dict(),
            "transition_type": "ambiguous",
            "transition_confidence": max(0.0, min(1.0, float(confidence or 0.0))),
            "transition_authority": "frame_v2",
            "topic_shifted": False,
        }

    delta = build_frame_delta(
        previous_frame=previous_frame,
        proposed_frame=proposed_frame,
        current_query=current_query,
        confidence=confidence,
        structured_transition=transition if has_transition_hint else None,
    )
    for slot in transition.cleared_slots:
        if slot not in delta.clear_slots:
            delta.clear_slots.append(slot)
    frame = apply_frame_delta(previous_frame, delta)
    compatibility_clears = _prune_incompatible_inherited_slots(
        frame=frame,
        explicit_slots=transition.explicit_slots,
    )
    for slot in compatibility_clears:
        if slot not in delta.clear_slots:
            delta.clear_slots.append(slot)
    transition.cleared_slots = sorted(set(delta.clear_slots))
    transition.inherited_slots = sorted(
        key for key in compact_frame(previous_frame)
        if key in frame and key not in set(transition.explicit_slots)
    )
    frame, clarification, bindings = resolve_typed_references(
        delta=delta,
        frame=frame,
        top_entity=top_entity,
        prior_rows=prior_rows,
    )
    if compact_frame(previous_frame) and delta.confidence < 0.55 and not clarification:
        clarification = (
            "I am not fully sure which parts of the previous request should carry forward. "
            "Please confirm the metric, entity, or period you want."
        )
    action = "clarify" if clarification else ("modify_previous" if compact_frame(previous_frame) else "new_query")
    transition_type = _transition_type_for(
        action=action,
        transition=transition,
        bindings=bindings,
        had_previous_frame=had_previous_frame,
    )
    return {
        "action": action,
        "frame": frame,
        "delta": delta.to_dict(),
        "reference_bindings": bindings,
        "clarification_reason": clarification,
        "confidence": delta.confidence,
        "standalone_query": frame_to_query(frame),
        "rationale": "frame-v2 slot delta reducer",
        "transition": transition.to_dict(),
        "transition_type": transition_type,
        "transition_confidence": delta.confidence,
        "transition_authority": "frame_v2",
        "topic_shifted": action == "new_query" and had_previous_frame,
    }


_MONTH_ALIASES = frozenset({
    "january", "jan",
    "february", "feb",
    "march", "mar",
    "april", "apr",
    "may",
    "june", "jun",
    "july", "jul",
    "august", "aug",
    "september", "sep",
    "october", "oct",
    "november", "nov",
    "december", "dec",
})

_DATE_SLOT_PAT = re.compile(
    r"\b(?:in|for|of|during)?\s*"
    r"(?:today|yesterday|"
    r"this\s+(?:weeks?|months?|years?|quarters?|fiscal\s+years?)|"
    r"last\s+(?:weeks?|months?|years?|quarters?|fiscal\s+years?)|"
    r"next\s+(?:weeks?|months?|years?|quarters?)|"
    r"last\s+\d+\s+(?:days?|weeks?|months?|years?)|"
    r"q[1-4](?:\s+\d{4})?|"
    r"january|jan|february|feb|march|mar|april|apr|may|june|jun|"
    r"july|jul|august|aug|september|sep|october|oct|november|nov|"
    r"december|dec)(?:\s+\d{4})?\b",
    re.IGNORECASE,
)


def _keyword_from_date_phrase(phrase: str) -> Optional[str]:
    text = re.sub(r"^(?:in|for|of|during)\s+", "", phrase or "", flags=re.IGNORECASE).strip()
    if not text:
        return None
    keyword = detect_date_keyword(text)
    if keyword == "EXPLICIT":
        return parse_explicit_date_keyword(text)
    if keyword:
        return _normalize_period_keyword(keyword)
    return parse_explicit_date_keyword(text)


def _extract_comparison_period_keywords(
    query: str,
    raw_date_keyword: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Return the base and comparison periods explicitly named in an A-vs-B query."""
    if not query or not _COMPARE_SLOT_PAT.search(query):
        return None, None

    keywords: List[str] = []
    for match in _DATE_SLOT_PAT.finditer(query):
        keyword = _keyword_from_date_phrase(match.group(0))
        if keyword and keyword not in keywords:
            keywords.append(keyword)

    if len(keywords) >= 2:
        return keywords[0], keywords[1]
    if len(keywords) == 1:
        return None, keywords[0]

    normalized = _normalize_period_keyword(raw_date_keyword)
    return None, normalized

_TAX_SLOT_PAT = re.compile(
    r"\b(?:before|without|excluding|exclude|after|with|including|include)\s+(?:gst|tax|vat)\b"
    r"|\b(?:gst|tax|vat)\s+amount\b",
    re.IGNORECASE,
)
_SCOPE_SLOT_PAT = re.compile(
    r"\b(?:among|from|in|of)\s+(?:this|that|these|those)\b"
    r"|\bof\s+(?:the\s+)?(?:top|first|second|third|last)\b",
    re.IGNORECASE,
)
_COMPARE_SLOT_PAT = re.compile(
    r"\b(?:compare|compared|comparison|vs\.?|versus|against)\b",
    re.IGNORECASE,
)
_SLOT_FILLER_PAT = re.compile(
    r"\b(?:same|again|show|give|get|list|me|the|this|that|these|those|for|in|of|and|now|ok|okay)\b",
    re.IGNORECASE,
)
_DIMENSION_CONNECTOR_PAT = re.compile(
    r"\b(?:based|basis|wise|group|grouped|grouping|breakdown|split|segmented|segment|"
    r"summarize|summarise|summary|by|on|per|according|across)\b",
    re.IGNORECASE,
)

_DIMENSION_SLOT_TERMS: Dict[str, tuple[str, ...]] = {
    "customer": ("customer", "customers", "client", "clients"),
    "product": ("product", "products", "item", "items"),
    "salesman": ("salesman", "salesmen", "salesperson", "salespeople"),
    "location": ("location", "locations", "region", "regions", "city", "cities"),
}

_DOCUMENT_SLOT_TERMS: Dict[str, tuple[str, ...]] = {
    "sales_order": (
        "sales order", "sales orders", "sale order", "sale orders",
        "salesorder", "salesorders", "saleorder", "saleorders",
    ),
    "sales_return": ("sales return", "sales returns", "sale return", "sale returns", "credit note", "credit notes"),
    "delivery_note": ("delivery note", "delivery notes", "dn", "dispatch note", "dispatch notes"),
    "quotation": ("quotation", "quotations", "quote", "quotes"),
    "inquiry": ("inquiry", "inquiries", "enquiry", "enquiries"),
    "invoice": ("invoice", "invoices", "bill", "bills"),
    "order": ("order", "orders"),
}


def _normalize_term_list(values) -> tuple[str, ...]:
    out: list[str] = []
    seen = set()
    for value in values or ():
        cleaned = re.sub(r"\s+", " ", str(value or "").strip().lower())
        if cleaned and cleaned not in seen:
            out.append(cleaned)
            seen.add(cleaned)
    return tuple(out)


def configure_business_ontology(schema_registry) -> None:
    """Extend frame vocabulary from metadata-derived business ontology.

    The defaults remain as fallbacks, but production wording should come from
    metadata aliases/roles so new ERP concepts can be added without editing this
    reducer.
    """
    if not schema_registry or not hasattr(schema_registry, "get_business_ontology"):
        return
    try:
        ontology = schema_registry.get_business_ontology() or {}
    except Exception as exc:
        log.warning("[QueryFrame] business ontology unavailable: %s", exc)
        return

    for key, terms in (ontology.get("dimensions") or {}).items():
        existing = list(_DIMENSION_SLOT_TERMS.get(key, ()))
        merged = _normalize_term_list(existing + list(terms or []))
        if merged:
            _DIMENSION_SLOT_TERMS[key] = merged

    valid_docs = _FRAME_ENUMS["document_type"]
    for key, terms in (ontology.get("documents") or {}).items():
        if key not in valid_docs:
            continue
        existing = list(_DOCUMENT_SLOT_TERMS.get(key, ()))
        merged = _normalize_term_list(existing + list(terms or []))
        if merged:
            _DOCUMENT_SLOT_TERMS[key] = merged
    log.info(
        "[QueryFrame] business ontology configured: dimensions=%s documents=%s",
        {k: len(v) for k, v in _DIMENSION_SLOT_TERMS.items()},
        {k: len(v) for k, v in _DOCUMENT_SLOT_TERMS.items()},
    )


def _strip_dimension_terms(query: str) -> str:
    """Remove recognized dimension words, leaving possible entity/metric residue."""
    text = query or ""
    for terms in _DIMENSION_SLOT_TERMS.values():
        for term in terms:
            text = re.sub(rf"\b{re.escape(term)}\b", " ", text, flags=re.IGNORECASE)
    return text


def _infer_document_slot(query: str) -> Optional[str]:
    """Infer ERP document intent before metric intent.

    Multi-word document names such as "sales order" must not be split into the
    sales metric plus an unrelated order filter.
    """
    for canonical, terms in sorted(
        _DOCUMENT_SLOT_TERMS.items(),
        key=lambda item: max(len(term) for term in item[1]),
        reverse=True,
    ):
        if any(_query_mentions_value(query, term) for term in terms):
            return canonical
    return None


def _strip_document_terms(query: str, document_type: Optional[str] = None) -> str:
    text = query or ""
    items = (
        [(document_type, _DOCUMENT_SLOT_TERMS.get(document_type, ()))]
        if document_type
        else list(_DOCUMENT_SLOT_TERMS.items())
    )
    for _canonical, terms in items:
        for term in sorted(terms or (), key=len, reverse=True):
            text = re.sub(rf"\b{re.escape(term)}\b", " ", text, flags=re.IGNORECASE)
    return text


def _normalize_period_keyword(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    raw = str(value).strip()
    if raw.upper().startswith("EXPLICIT_M"):
        return raw.upper()
    low = raw.lower()
    if low in _MONTH_ALIASES:
        return parse_explicit_date_keyword(raw) or raw
    return raw


def _infer_tax_mode(query: str, sql: str) -> Optional[str]:
    text = f"{query or ''} {sql or ''}".lower()
    if any(term in text for term in ("before gst", "without gst", "excluding gst", "exclude gst")):
        return "excluding_gst"
    if any(term in text for term in ("after gst", "with gst", "including gst", "include gst")):
        return "including_gst"
    if "gst amount" in text or "tax amount" in text:
        return "gst_amount"
    return None


def _infer_metric_slot(query: str) -> tuple[Optional[str], Optional[str]]:
    text = query or ""
    try:
        from schema.semantic_layer import METRIC_DEFINITIONS
        for term in sorted(METRIC_DEFINITIONS, key=len, reverse=True):
            if _query_mentions_value(text, term):
                definition = METRIC_DEFINITIONS.get(term) or {}
                return term, str(definition.get("family") or "").strip().lower() or None
    except Exception:
        pass
    return None, None


def _infer_dimension_slot(query: str) -> Optional[str]:
    text = query or ""
    for canonical, terms in _DIMENSION_SLOT_TERMS.items():
        if any(_query_mentions_value(text, term) for term in terms):
            return canonical
    return None


def resolve_frame_delta_locally(
    *,
    current_query: str,
    previous_frame: Optional[Dict[str, Any]],
    raw_date_keyword: Optional[str],
) -> Dict[str, Any]:
    """Apply simple slot-only changes without an LLM call.

    This handles stable conversational operations such as changing the period,
    toggling GST mode, or scoping to the previous result set. If the turn has
    leftover business content after removing those slots, callers should use the
    LLM delta resolver.
    """
    prev = compact_frame(previous_frame)
    if not prev:
        return {}

    query = current_query or ""
    frame = dict(prev)
    changed = False

    normalized_date = _normalize_period_keyword(raw_date_keyword)
    primary_period, comparison_period = _extract_comparison_period_keywords(query, raw_date_keyword)
    is_comparison_turn = bool((normalized_date or comparison_period) and _COMPARE_SLOT_PAT.search(query))
    if primary_period and comparison_period:
        frame["period_keyword"] = primary_period
        frame["comparison_period_keyword"] = comparison_period
        changed = True
    elif normalized_date and is_comparison_turn:
        frame["comparison_period_keyword"] = comparison_period or normalized_date
        changed = True
    elif normalized_date:
        frame["period_keyword"] = normalized_date
        changed = True

    tax_mode = _infer_tax_mode(query, "")
    explicit_slots: set[str] = set()
    if primary_period and comparison_period:
        explicit_slots.update({"period_keyword", "comparison_period_keyword"})
    elif normalized_date and is_comparison_turn:
        explicit_slots.add("comparison_period_keyword")
    elif normalized_date:
        explicit_slots.add("period_keyword")
    if tax_mode:
        frame["tax_mode"] = tax_mode
        explicit_slots.add("tax_mode")
        changed = True

    if _SCOPE_SLOT_PAT.search(query):
        frame["result_scope"] = "prior_result"
        explicit_slots.add("result_scope")
        changed = True

    dimension = _infer_dimension_slot(query)
    if dimension:
        frame["dimension"] = dimension
        frame.pop("entities", None)
        explicit_slots.add("dimension")
        changed = True

    residue = _DATE_SLOT_PAT.sub(" ", query)
    residue = _COMPARE_SLOT_PAT.sub(" ", residue)
    if is_comparison_turn:
        residue = re.sub(r"\bwith\b", " ", residue, flags=re.IGNORECASE)
    residue = _TAX_SLOT_PAT.sub(" ", residue)
    residue = _SCOPE_SLOT_PAT.sub(" ", residue)
    residue = _strip_dimension_terms(residue)
    residue = _DIMENSION_CONNECTOR_PAT.sub(" ", residue)
    residue = _SLOT_FILLER_PAT.sub(" ", residue)
    residue = re.sub(r"[^A-Za-z0-9]+", " ", residue).strip()
    if not changed or residue:
        return {}

    standalone = frame_to_query(frame)
    return {
        "action": "modify_previous",
        "frame": compact_frame(frame),
        "standalone_query": standalone,
        "confidence": 1.0,
        "rationale": "local slot-only frame delta",
        "transition": {
            "dependency": "slot_update",
            "explicit_slots": sorted(explicit_slots),
            "clear_slots": ["entities"] if dimension else [],
            "references": [],
        },
    }


def seed_query_frame_from_turn(
    *,
    query: str,
    sql: Optional[str],
    date_keyword: Optional[str],
    resolved_entities: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a best-effort frame from the already-successful executed turn.

    This avoids a separate first-turn LLM call. The LLM delta resolver is still
    used for later follow-up turns where slot changes are ambiguous.
    """
    structural = extract_structural(sql)
    group_by = structural.get("group_by") or []
    top_n = structural.get("top_n")
    normalized_period = _normalize_period_keyword(date_keyword)
    if normalized_period == "EXPLICIT":
        normalized_period = parse_explicit_date_keyword(query) or normalized_period
    frame = QueryFrame(
        intent="top" if top_n else None,
        limit=top_n,
        period_keyword=normalized_period,
        tax_mode=_infer_tax_mode(query, sql or ""),
        entities={},
        result_scope="all",
        sort="desc" if " desc" in (structural.get("order_by") or "").lower() else None,
        grain=None,
    ).to_dict()

    entities: Dict[str, str] = {}
    for key, val in (resolved_entities or {}).items():
        if not val:
            continue
        if isinstance(val, str):
            entities[str(key)] = val
        elif isinstance(val, list) and val and isinstance(val[0], str):
            entities[str(key)] = val[0]
    if entities:
        frame["entities"] = entities

    return compact_frame(frame)


def seed_query_frame_from_query(
    *,
    query: str,
    date_keyword: Optional[str] = None,
) -> Dict[str, Any]:
    """Seed a first-turn frame before SQL generation.

    Only deterministic, high-confidence slots are included. This gives the
    pre-execution semantic contract enough information to protect fresh DB
    questions without relying on the generated SQL to define user intent.
    """
    text = query or ""
    low = text.lower()
    limit = infer_requested_limit(text)
    rank_position = _infer_rank_position(text)
    if rank_position and limit == rank_position:
        limit = None

    intent = None
    sort = infer_requested_sort(text)
    if re.search(r"\b(?:top|highest|best|most|maximum|max)\b", low):
        intent = "top"
        sort = sort or "desc"
    elif re.search(r"\b(?:bottom|lowest|worst|least|minimum|min)\b", low):
        intent = "bottom"
        sort = sort or "asc"

    document_type = _infer_document_slot(text)
    metric_text = _strip_document_terms(text, document_type)
    metric, metric_family = _infer_metric_slot(metric_text)
    if document_type and not metric:
        metric = _document_label(document_type, plural=True)
        metric_family = "identifier"
    if not metric and metric_family == "identifier":
        metric, metric_family = _infer_metric_slot(metric_text)
    frame = QueryFrame(
        intent=intent or ("list" if document_type else None),
        metric=metric,
        metric_family=metric_family,
        dimension=_infer_dimension_slot(text),
        limit=limit,
        rank_position=rank_position,
        period_keyword=_normalize_period_keyword(date_keyword),
        tax_mode=_infer_tax_mode(text, ""),
        result_scope="all",
        sort=sort,
        document_type=document_type,
    )
    if frame.intent in {"top", "bottom"} and frame.dimension and not frame.metric:
        frame.metric = "sales"
        frame.metric_family = "taxable_sales"
    return compact_frame(frame)


def frame_to_query(frame: Dict[str, Any]) -> str:
    """Render a normalized frame back to a plain-English SQL-generation query."""
    if not frame:
        return ""

    parts: list[str] = []
    limit = frame.get("limit")
    rank_position = frame.get("rank_position")
    dimension = frame.get("dimension")
    metric = frame.get("metric")
    conversion_status = frame.get("conversion_status")
    source_document = frame.get("source_document")
    target_document = frame.get("target_document")
    document_type = frame.get("document_type")
    if conversion_status and source_document:
        source_label = _document_label(source_document, plural=True)
        if conversion_status == "not_converted":
            if target_document:
                parts.append(
                    f"{source_label} not converted to {_document_label(target_document, plural=True)}"
                )
            else:
                parts.append(f"{source_label} not converted")
        elif target_document:
            parts.append(
                f"{source_label} converted to {_document_label(target_document, plural=True)}"
            )
        else:
            parts.append(f"{source_label} converted")
        metric = None
    elif document_type:
        parts.append(_document_label(document_type, plural=True))
        metric = None

    if not metric:
        intent_text = str(frame.get("intent") or "").lower()
        if (
            frame.get("metric_family") == "identifier"
            or intent_text == "list"
            or intent_text == "conversion_status"
            or conversion_status
            or (
                frame.get("metric_family") in (None, "", "unknown")
                and not frame.get("tax_mode")
                and not intent_text.startswith(("top", "bottom"))
            )
        ):
            metric = "records"
        else:
            metric = "sales"
    intent = frame.get("intent") or ""

    if rank_position:
        parts.append(f"rank {rank_position}")
    elif limit:
        parts.append(f"top {limit}")
    elif intent.startswith("top"):
        parts.append("top")
    elif intent.startswith("bottom"):
        parts.append("bottom")
    if conversion_status and source_document:
        pass
    elif document_type:
        pass
    elif dimension:
        parts.append(str(dimension))
    elif intent and not limit:
        parts.append(str(intent).replace("_", " "))
    suppress_records = bool((conversion_status and source_document) or document_type)
    if metric and metric not in " ".join(parts).lower():
        if metric == "records" and str(intent).lower() == "list":
            if not suppress_records:
                parts.append(str(metric))
        elif metric == "records" and suppress_records:
            pass
        else:
            parts.append(f"by {metric}" if parts else str(metric))

    for col, name in (frame.get("entities") or {}).items():
        if name:
            parts.append(f"for {col} {name}")

    period = period_label_from_keyword(frame.get("period_keyword"))
    if period:
        parts.append(f"for {period}")

    comparison_period = period_label_from_keyword(frame.get("comparison_period_keyword"))
    if comparison_period:
        parts.append(f"compared with {comparison_period}")

    tax_mode = frame.get("tax_mode")
    if tax_mode == "excluding_gst":
        parts.append("before GST")
    elif tax_mode == "including_gst":
        parts.append("after GST")
    elif tax_mode == "gst_amount":
        parts.append("GST amount")

    return " ".join(str(p).strip() for p in parts if str(p).strip()).strip()


def _document_label(value: Any, *, plural: bool = False) -> str:
    doc = str(value or "").strip().lower().replace("_", " ")
    labels = {
        "quotation": ("quotation", "quotations"),
        "quote": ("quotation", "quotations"),
        "inquiry": ("inquiry", "inquiries"),
        "enquiry": ("inquiry", "inquiries"),
        "invoice": ("invoice", "invoices"),
        "order": ("order", "orders"),
        "sales order": ("sales order", "sales orders"),
    }
    singular, plural_label = labels.get(doc, (doc, f"{doc}s" if doc else "records"))
    return plural_label if plural else singular


_FRAME_SYSTEM_PROMPT = """\
You resolve ERP chat turns into a normalized query frame.

Return ONLY valid JSON:
{
  "action": "new_query" | "modify_previous" | "reset" | "clarify",
    "frame": {
    "intent": string|null,
    "metric": string|null,
    "metric_family": "taxable_sales"|"quantity"|"financial"|"tax_amount"|"count"|"identifier"|"unknown"|null,
    "dimension": string|null,
    "limit": number|null,
    "rank_position": number|null,
    "period_keyword": string|null,
    "comparison_period_keyword": string|null,
    "tax_mode": "including_gst"|"excluding_gst"|"gst_amount"|null,
    "entities": {"customer"?: string, "product"?: string, "salesman"?: string, "location"?: string},
    "result_scope": "all"|"prior_result"|"top_entity"|null,
    "sort": "desc"|"asc"|null,
    "grain": string|null,
    "conversion_status": "converted"|"not_converted"|null,
    "source_document": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|null,
    "target_document": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|null,
    "document_type": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|"sales_return"|"delivery_note"|null
  },
  "transition": {
    "dependency": "independent" | "slot_update" | "reference" | "ambiguous",
    "explicit_slots": ["metric", "period_keyword", "entities"],
    "clear_slots": ["tax_mode"],
    "references": [{"kind": "top_entity" | "prior_result"}]
  },
  "standalone_query": string|null,
  "confidence": number,
  "rationale": string
}

Rules:
- If CURRENT_QUERY only changes a slot from PREVIOUS_FRAME, use modify_previous.
- Use rank_position for ordinal ranking requests such as second top, 3rd highest, fifth lowest. Do not encode those as limit.
- transition.dependency=independent when CURRENT_QUERY is executable without PREVIOUS_FRAME.
- transition.dependency=slot_update when CURRENT_QUERY intentionally changes or adds slots while keeping the prior subject.
- transition.dependency=reference when CURRENT_QUERY refers to prior entities/results.
- transition.dependency=ambiguous when inheritance versus replacement cannot be determined safely.
- explicit_slots contains only slots directly expressed by CURRENT_QUERY, never inherited slots.
- clear_slots contains slots the current turn explicitly removes, such as clearing a period for an all-time request.
- references contains typed prior anchors required by the current turn. Use top_entity for a singular ranked/entity anchor and prior_result for a referenced result set.
- metric_family describes the current requested metric's semantic capability and is never copied from PREVIOUS_FRAME.
- Independently executable turns use new_query. Emit only slots expressed by CURRENT_QUERY.
- A request can be related to the prior business domain and still be independent. Use slot_update/reference only when its answer intentionally depends on prior-frame meaning.
- If CURRENT_QUERY changes the analytical target/dimension/entity and also states its own metric or period without a reference word, classify it as independent.
- If CURRENT_QUERY names a new entity and also states a complete request target, classify it as independent. Use slot_update only when the turn is correcting a prior slot while keeping the prior target.
- The deterministic reducer, not you, applies lifecycle inheritance such as a sticky period. Do not copy omitted slots from PREVIOUS_FRAME into an independent proposal.
- Date-only turns update period_keyword only.
- Comparison turns preserve period_keyword and set comparison_period_keyword to the compared period.
- Tax-only turns update tax_mode only. "before/without/excluding GST" = excluding_gst. "after/with/including GST" = including_gst.
- "among these", "from these", "in this list", "their", "they", and "them" mean result_scope=prior_result.
- Conversion turns must preserve polarity structurally: "converted" sets conversion_status=converted; "not converted", "pending conversion", or "unconverted" sets conversion_status=not_converted.
- For conversion turns, set source_document and target_document when known from the current turn or previous frame. Example: prior quotations + "which were not converted into invoices" -> source_document=quotation, target_document=invoice, conversion_status=not_converted.
- For plain document/list/count turns, set document_type. Example: "show sales orders created in March" -> document_type=sales_order, metric_family=identifier. Do not treat the word "sales" inside "sales order" or "sales return" as the sales amount metric.
- "not X, Y" replaces the relevant entity with Y.
- Use reset only for explicit cancel/forget/ignore/restart instructions.
- Use clarify whenever dependency or reference binding is ambiguous or type-incompatible, including when a previous frame exists. Never guess between plausible anchors.
- Preserve the user's latest slot values exactly; do not keep stale period/entity/tax values when changed.
- standalone_query must be a natural-language question generated from the final frame, not SQL.
""" + UNTRUSTED_DATA_RULES

_FRAME_ROUTER_SYSTEM_PROMPT = """\
You are the merged FrameRouter for an ERP chatbot.

Resolve the user's message into BOTH:
1. chat intent
2. normalized DB query frame, when the message is or may be an ERP data request

Return ONLY valid JSON:
{
  "intent": "db_query" | "pdf_query" | "greeting" | "farewell" | "thanks" | "chitchat" | "non_erp" | "vague" | "meta_followup" | "schema_query",
  "immediate_response": "GREETING" | "FAREWELL" | "THANKS" | "NON_ERP" | null,
  "is_multi_step": true|false,
  "action": "new_query" | "modify_previous" | "reset" | "clarify",
    "frame": {
    "intent": string|null,
    "metric": string|null,
    "metric_family": "taxable_sales"|"quantity"|"financial"|"tax_amount"|"count"|"identifier"|"unknown"|null,
    "dimension": string|null,
    "limit": number|null,
    "rank_position": number|null,
    "period_keyword": string|null,
    "comparison_period_keyword": string|null,
    "tax_mode": "including_gst"|"excluding_gst"|"gst_amount"|null,
    "entities": {"customer"?: string, "product"?: string, "salesman"?: string, "location"?: string},
    "result_scope": "all"|"prior_result"|"top_entity"|null,
    "sort": "desc"|"asc"|null,
    "grain": string|null,
    "conversion_status": "converted"|"not_converted"|null,
    "source_document": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|null,
    "target_document": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|null,
    "document_type": "quotation"|"inquiry"|"sales_order"|"invoice"|"order"|"sales_return"|"delivery_note"|null
  },
  "transition": {
    "dependency": "independent" | "slot_update" | "reference" | "ambiguous",
    "explicit_slots": ["metric", "period_keyword", "entities"],
    "clear_slots": ["tax_mode"],
    "references": [{"kind": "top_entity" | "prior_result"}]
  },
  "standalone_query": string|null,
  "confidence": number,
  "rationale": string
}

Intent rules:
- db_query: user wants ERP rows, numbers, reports, lists, rankings, totals, charts, invoices, quotations, payments, stock, sales, or business-data comparisons.
- pdf_query: user asks how to use the application: steps, menu paths, buttons, fields, screens, setup, configuration, guide.
- schema_query: user asks about internal database structure, tables, columns, metadata, schema, fields, storage, or DDL.
- meta_followup: user asks about the prior answer, not for a fresh data fetch.
- If uncertain between DB data and PDF/help, choose db_query. A failed SQL path is safer than a fabricated help answer.
- is_multi_step=true only when the user asks for multiple independent fetches or a true dependent workflow. Terse follow-ups that depend on prior context are still single_sql and should set is_multi_step=false.

Frame rules:
- For non-db intents, action=new_query and frame={} unless the current message is a DB continuation despite a misleading wording.
- If PREVIOUS_FRAME is present and CURRENT_QUERY changes only a slot, use modify_previous.
- Use rank_position for ordinal ranking requests such as second top, 3rd highest, fifth lowest. Do not encode those as limit.
- transition.dependency=independent when CURRENT_QUERY is executable without PREVIOUS_FRAME.
- transition.dependency=slot_update when CURRENT_QUERY intentionally changes or adds slots while keeping the prior subject.
- transition.dependency=reference when CURRENT_QUERY refers to prior entities/results.
- transition.dependency=ambiguous when inheritance versus replacement cannot be determined safely.
- explicit_slots contains only slots directly expressed by CURRENT_QUERY, never inherited slots.
- clear_slots contains slots the current turn explicitly removes, such as clearing a period for an all-time request.
- references contains typed prior anchors required by the current turn. Use top_entity for a singular ranked/entity anchor and prior_result for a referenced result set.
- The deterministic reducer applies lifecycle inheritance such as sticky period. Do not copy omitted slots into an independent proposal.
- If CURRENT_QUERY changes the analytical target/dimension/entity and also states its own metric or period without a reference word, classify it as independent.
- If CURRENT_QUERY names a new entity and also states a complete request target, classify it as independent.
- Date-only turns update period_keyword only.
- Comparison turns preserve period_keyword and set comparison_period_keyword to the compared period.
- Tax-only turns update tax_mode only. "before/without/excluding GST" = excluding_gst. "after/with/including GST" = including_gst.
- "among these", "from these", "in this list", "their", "they", and "them" mean result_scope=prior_result.
- Conversion turns must preserve polarity structurally: "converted" sets conversion_status=converted; "not converted", "pending conversion", or "unconverted" sets conversion_status=not_converted.
- For conversion turns, set source_document and target_document when known from CURRENT_QUERY or PREVIOUS_FRAME. Example: prior quotations + "which were not converted into invoices" -> source_document=quotation, target_document=invoice, conversion_status=not_converted.
- For plain document/list/count turns, set document_type. Example: "show sales orders created in March" -> document_type=sales_order, metric_family=identifier. Do not treat the word "sales" inside "sales order" or "sales return" as the sales amount metric.
- Use reset only for explicit cancel/forget/ignore/restart instructions.
- Use clarify whenever dependency or reference binding is ambiguous or type-incompatible.
- standalone_query must be a natural-language question generated from the final frame, not SQL.
""" + UNTRUSTED_DATA_RULES


def _parse_json(raw: str) -> Dict[str, Any]:
    return extract_json_object(raw)


def _merge_modify_frame(
    previous: Dict[str, Any],
    delta: Dict[str, Any],
    clear_fields: Optional[set] = None,
) -> Dict[str, Any]:
    """Overlay non-empty changed slots onto the prior frame.

    The LLM prompt asks for the final frame, but production models occasionally
    emit only the delta. Treat modify_previous as a slot update so a terse turn
    like "january" cannot accidentally erase metric/dimension/limit context.

    Keys listed in ``clear_fields`` are removed from the merged frame even
    when the delta skips them (e.g. LLM explicitly set ``"limit": null``).
    """
    merged = dict(compact_frame(previous))
    for key in (clear_fields or set()):
        merged.pop(key, None)
    for key, value in (delta or {}).items():
        if key == "entities":
            if isinstance(value, dict) and value:
                entities = dict(merged.get("entities") or {})
                entities.update({k: v for k, v in value.items() if v not in (None, "")})
                if entities:
                    merged["entities"] = entities
            continue
        if value in (None, "", [], {}):
            continue
        merged[key] = value
    return compact_frame(merged)


def normalize_frame_delta(
    *,
    current_query: str,
    previous_frame: Optional[Dict[str, Any]],
    prior_question: Optional[str],
    raw_date_keyword: Optional[str],
    groq_client,
    model: str,
) -> Dict[str, Any]:
    """Use the LLM as a slot-delta resolver, then validate the JSON shape."""
    prev = compact_frame(previous_frame)
    user = json.dumps(
        {
            "previous_frame": prev or None,
            "prior_question": prior_question,
            "current_query": current_query,
            "raw_date_keyword": raw_date_keyword,
        },
        ensure_ascii=False,
    )
    try:
        call_kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": _FRAME_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 420,
            "response_format": {"type": "json_object"},
        }
        resp = create_structured_chat_completion(
            groq_client,
            call_kwargs,
            caller="QUERY FRAME DELTA",
        )
        raw = resp.choices[0].message.content or ""
        track_token_usage(
            getattr(resp.usage, "prompt_tokens", 0),
            getattr(resp.usage, "completion_tokens", 0),
            caller="query_frame_delta",
        )
        log.info("[QueryFrame] %s", raw[:180])
    except Exception as exc:
        log.warning("[QueryFrame] resolver failed: %s", exc)
        return {}

    parsed = _parse_json(raw)
    action = (parsed.get("action") or "").strip().lower()
    if action not in {"new_query", "modify_previous", "reset", "clarify"}:
        action = "new_query"

    raw_frame = parsed.get("frame") if isinstance(parsed.get("frame"), dict) else {}
    transition_hint = parsed.get("transition") if isinstance(parsed.get("transition"), dict) else {}
    # Track which keys the LLM explicitly set to null so _merge_modify_frame
    # can clear them from the prior frame (e.g. "limit": null for "full report").
    _explicit_nulls = {k for k, v in raw_frame.items() if v is None}
    frame = QueryFrame.from_dict(raw_frame)
    frame_dict = frame.to_dict() if frame else {}
    frame_dict = _apply_rank_position_evidence(current_query, frame_dict, transition_hint)
    if frame_dict.get("period_keyword"):
        frame_dict["period_keyword"] = _normalize_period_keyword(frame_dict.get("period_keyword"))
    if frame_dict.get("comparison_period_keyword"):
        frame_dict["comparison_period_keyword"] = _normalize_period_keyword(
            frame_dict.get("comparison_period_keyword")
        )
    explicit_primary_period, explicit_comparison_period = _extract_comparison_period_keywords(
        current_query,
        raw_date_keyword,
    )
    if explicit_primary_period and explicit_comparison_period:
        frame_dict["period_keyword"] = explicit_primary_period
        frame_dict["comparison_period_keyword"] = explicit_comparison_period
        trans_slots = transition_hint.setdefault("explicit_slots", [])
        for slot in ("period_keyword", "comparison_period_keyword"):
            if slot not in trans_slots:
                trans_slots.append(slot)
    if (
        prev
        and raw_date_keyword
        and _COMPARE_SLOT_PAT.search(current_query or "")
        and prev.get("period_keyword")
        and frame_dict.get("period_keyword") == _normalize_period_keyword(raw_date_keyword)
    ):
        frame_dict["comparison_period_keyword"] = frame_dict.pop("period_keyword")
        frame_dict["period_keyword"] = prev.get("period_keyword")
        trans_slots = transition_hint.setdefault("explicit_slots", [])
        if "comparison_period_keyword" not in trans_slots:
            trans_slots.append("comparison_period_keyword")
        if "period_keyword" in trans_slots:
            trans_slots.remove("period_keyword")
    transition = classify_frame_transition(
        previous_frame=prev,
        current_query=current_query,
        proposed_frame=frame_dict,
        transition_hint=transition_hint,
    )
    if prev and action != "reset":
        if transition.decision == "replace":
            action = "new_query"
            frame_dict, inherited_slots, cleared_slots = _canonical_replacement_frame(
                current_query=current_query,
                previous_frame=prev,
                proposed_frame=frame_dict,
                explicit_slots=transition.explicit_slots,
                clear_slots=transition.cleared_slots,
            )
            transition.inherited_slots = inherited_slots
            transition.cleared_slots = cleared_slots
        elif transition.decision in {"update", "reference"}:
            action = "modify_previous"
        else:
            action = "clarify"
    if action == "modify_previous" and not prev:
        action = "clarify"
    if action == "modify_previous":
        clear_fields = _explicit_nulls | set(transition.cleared_slots)
        if transition.decision == "reference":
            clear_fields.discard("period_keyword")
        frame_dict = _merge_modify_frame(
            prev,
            frame_dict,
            clear_fields=clear_fields,
        )
        compatibility_clears = _prune_incompatible_inherited_slots(
            frame=frame_dict,
            explicit_slots=transition.explicit_slots,
        )
        transition.cleared_slots = sorted(set(_explicit_nulls) | set(compatibility_clears))
        transition.inherited_slots = sorted(
            key for key in prev
            if key in frame_dict and key not in set(transition.explicit_slots)
        )
    standalone = (parsed.get("standalone_query") or "").strip() or frame_to_query(frame_dict)
    if action == "modify_previous" and frame_dict:
        standalone = frame_to_query(frame_dict) or standalone
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    return {
        "action": action,
        "frame": frame_dict,
        "standalone_query": standalone,
        "confidence": max(0.0, min(1.0, confidence)),
        "rationale": "; ".join(transition.reasons) or str(parsed.get("rationale") or "")[:200],
        "transition": transition.to_dict(),
    }


def normalize_frame_router(
    *,
    current_query: str,
    previous_frame: Optional[Dict[str, Any]],
    prior_question: Optional[str],
    raw_date_keyword: Optional[str],
    groq_client,
    model: str,
) -> Dict[str, Any]:
    """Resolve intent and frame in one LLM call, then validate the frame."""
    prev = compact_frame(previous_frame)
    user = json.dumps(
        {
            "previous_frame": prev or None,
            "prior_question": prior_question,
            "current_query": current_query,
            "raw_date_keyword": raw_date_keyword,
        },
        ensure_ascii=False,
    )
    try:
        call_kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": _FRAME_ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": 520,
            "response_format": {"type": "json_object"},
        }
        resp = create_structured_chat_completion(
            groq_client,
            call_kwargs,
            caller="FRAME ROUTER",
        )
        raw = resp.choices[0].message.content or ""
        track_token_usage(
            getattr(resp.usage, "prompt_tokens", 0),
            getattr(resp.usage, "completion_tokens", 0),
            caller="frame_router",
        )
        log.info("[FrameRouter] %s", raw[:180])
    except Exception as exc:
        log.warning("[FrameRouter] resolver failed: %s", exc)
        return {}

    parsed = _parse_json(raw)
    intent = str(parsed.get("intent") or "db_query").strip().lower()
    valid_intents = {
        "db_query", "pdf_query", "greeting", "farewell", "thanks", "chitchat",
        "non_erp", "vague", "meta_followup", "schema_query",
    }
    if intent not in valid_intents:
        intent = "db_query"

    raw_frame = parsed.get("frame") if isinstance(parsed.get("frame"), dict) else {}
    transition_hint = parsed.get("transition") if isinstance(parsed.get("transition"), dict) else {}
    _explicit_nulls = {k for k, v in raw_frame.items() if v is None}
    frame = QueryFrame.from_dict(raw_frame)
    frame_dict = frame.to_dict() if frame else {}
    frame_dict = _apply_rank_position_evidence(current_query, frame_dict, transition_hint)
    if frame_dict.get("period_keyword"):
        frame_dict["period_keyword"] = _normalize_period_keyword(frame_dict.get("period_keyword"))
    if frame_dict.get("comparison_period_keyword"):
        frame_dict["comparison_period_keyword"] = _normalize_period_keyword(
            frame_dict.get("comparison_period_keyword")
        )
    explicit_primary_period, explicit_comparison_period = _extract_comparison_period_keywords(
        current_query,
        raw_date_keyword,
    )
    if explicit_primary_period and explicit_comparison_period:
        frame_dict["period_keyword"] = explicit_primary_period
        frame_dict["comparison_period_keyword"] = explicit_comparison_period
        trans_slots = transition_hint.setdefault("explicit_slots", [])
        for slot in ("period_keyword", "comparison_period_keyword"):
            if slot not in trans_slots:
                trans_slots.append(slot)
    if (
        prev
        and raw_date_keyword
        and _COMPARE_SLOT_PAT.search(current_query or "")
        and prev.get("period_keyword")
        and frame_dict.get("period_keyword") == _normalize_period_keyword(raw_date_keyword)
    ):
        frame_dict["comparison_period_keyword"] = frame_dict.pop("period_keyword")
        frame_dict["period_keyword"] = prev.get("period_keyword")
        trans_slots = transition_hint.setdefault("explicit_slots", [])
        if "comparison_period_keyword" not in trans_slots:
            trans_slots.append("comparison_period_keyword")
        if "period_keyword" in trans_slots:
            trans_slots.remove("period_keyword")

    action = str(parsed.get("action") or "new_query").strip().lower()
    if action not in {"new_query", "modify_previous", "reset", "clarify"}:
        action = "new_query"
    transition = classify_frame_transition(
        previous_frame=prev,
        current_query=current_query,
        proposed_frame=frame_dict,
        transition_hint=transition_hint,
    )
    if prev and action != "reset":
        if transition.decision == "replace":
            action = "new_query"
            frame_dict, inherited_slots, cleared_slots = _canonical_replacement_frame(
                current_query=current_query,
                previous_frame=prev,
                proposed_frame=frame_dict,
                explicit_slots=transition.explicit_slots,
                clear_slots=transition.cleared_slots,
            )
            transition.inherited_slots = inherited_slots
            transition.cleared_slots = cleared_slots
        elif transition.decision in {"update", "reference"}:
            action = "modify_previous"
        else:
            action = "clarify"
    if action == "modify_previous" and not prev:
        action = "clarify"
    if action == "modify_previous":
        clear_fields = _explicit_nulls | set(transition.cleared_slots)
        if transition.decision == "reference":
            clear_fields.discard("period_keyword")
        frame_dict = _merge_modify_frame(
            prev,
            frame_dict,
            clear_fields=clear_fields,
        )
        compatibility_clears = _prune_incompatible_inherited_slots(
            frame=frame_dict,
            explicit_slots=transition.explicit_slots,
        )
        transition.cleared_slots = sorted(set(_explicit_nulls) | set(compatibility_clears))
        transition.inherited_slots = sorted(
            key for key in prev
            if key in frame_dict and key not in set(transition.explicit_slots)
        )

    standalone = (parsed.get("standalone_query") or "").strip() or frame_to_query(frame_dict)
    if action == "modify_previous" and frame_dict:
        standalone = frame_to_query(frame_dict) or standalone
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except Exception:
        confidence = 0.0

    return {
        "intent": intent,
        "immediate_response": parsed.get("immediate_response"),
        "is_multi_step": bool(parsed.get("is_multi_step", False)),
        "action": action,
        "frame": frame_dict,
        "standalone_query": standalone,
        "confidence": max(0.0, min(1.0, confidence)),
        "rationale": "; ".join(transition.reasons) or str(parsed.get("rationale") or "")[:200],
        "transition": transition.to_dict(),
    }
