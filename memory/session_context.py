"""
Structured per-conversation state — the "business memory layer" (Phase 1.5).

Replaces the loose collection of `last_*` attributes on `ConversationSession` with
typed, atomic slots. The Context Resolver (PR 2) reads exclusively from these
slots; the existing loose attributes stay populated in parallel for one release
(dual-write) so nothing breaks during migration.

Slot summary:
- active_period       : the in-scope date range (explicit or inherited)
- active_customer     : the in-scope customer entity
- active_product      : the in-scope product entity
- active_salesman     : the in-scope salesman entity
- active_metric       : "sales"/"collections"/"pending"/... — what's being measured
- active_module       : "invoice"/"ledger"/"returns"/... — which business module
- top_entity          : top-ranked item from prior result, for deictic resolution
- last_result_shape   : shape of prior result, drives planner fast-path decisions
- history             : ring buffer of last N turns (questions + minimal results)
- rolling_summary     : compressed older-turn narrative

All slots are independently nullable. The resolver treats `None` as "not in
scope" and decides inheritance vs reset accordingly.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Deque, Dict, List, Optional

# Ring-buffer cap for per-turn history. Three turns is what `query_chain` on the
# legacy ConversationSession already tracks; keeping parity avoids surprises.
HISTORY_MAX = 3


@dataclass
class PeriodSlot:
    """In-scope date range. `source` distinguishes user-specified from inherited."""
    keyword: Optional[str] = None           # e.g. "EXPLICIT_M1_2026", "THIS_MONTH"
    from_date: Optional[str] = None         # ISO yyyy-mm-dd
    to_date: Optional[str] = None           # ISO yyyy-mm-dd (exclusive upper)
    source: str = "explicit"                # "explicit" | "inherited"


@dataclass
class EntitySlot:
    """In-scope named entity (customer / product / salesman)."""
    raw: Optional[str] = None               # what the user typed
    resolved_id: Optional[str] = None       # canonical id from DB
    resolved_name: Optional[str] = None     # canonical name from DB
    confidence: float = 0.0                 # 0..1 — how sure we are about the resolution


@dataclass
class TopEntitySlot:
    """Top-ranked entity from the prior result set. Resolves "the top one"/"he"."""
    name: Optional[str] = None
    rank: int = 1
    type: Optional[str] = None              # "customer" | "product" | "salesman" | ...
    id_col: Optional[str] = None
    id_val: Optional[str] = None


@dataclass
class ResultShape:
    """Lightweight summary of the prior result. Drives planner fast-path."""
    row_count: int = 0
    columns: List[str] = field(default_factory=list)
    has_dates: bool = False
    has_amounts: bool = False
    group_keys: List[str] = field(default_factory=list)


@dataclass
class TurnRecord:
    """One row in the history ring buffer."""
    question: str = ""
    standalone_query: str = ""
    intent: Optional[str] = None
    sql: Optional[str] = None
    row_count: int = 0
    top_entity_name: Optional[str] = None


@dataclass
class SessionContext:
    """Single source of truth for in-scope conversation state.

    Resolver-only consumers should read from here. Legacy code paths continue to
    read from the loose `ConversationSession.last_*` attributes during dual-write
    (PR 1 → PR 4); after the resolver is rolled out and stable, those attributes
    will be removed in a follow-up cleanup.
    """
    active_period: Optional[PeriodSlot] = None
    active_customer: Optional[EntitySlot] = None
    active_product: Optional[EntitySlot] = None
    active_salesman: Optional[EntitySlot] = None
    active_metric: Optional[str] = None
    active_module: Optional[str] = None
    top_entity: Optional[TopEntitySlot] = None
    last_result_shape: Optional[ResultShape] = None
    history: Deque[TurnRecord] = field(default_factory=lambda: deque(maxlen=HISTORY_MAX))
    rolling_summary: Optional[str] = None
    base_question: Optional[str] = None
    base_sql: Optional[str] = None
    base_intent: Optional[str] = None
    base_structural: Dict[str, Any] = field(default_factory=dict)
    base_result_summary: Optional[str] = None
    last_standalone_query: Optional[str] = None
    last_resolved_entities: Dict[str, Any] = field(default_factory=dict)
    last_date_keyword: Optional[str] = None
    last_result_rows_compact: List[Dict[str, Any]] = field(default_factory=list)
    query_chain: List[Dict[str, Any]] = field(default_factory=list)
    query_frame: Dict[str, Any] = field(default_factory=dict)
    query_frame_action: Optional[str] = None
    query_frame_confidence: float = 0.0
    query_frame_rationale: Optional[str] = None
    pending_frame_delta: Dict[str, Any] = field(default_factory=dict)
    pdf_context: Dict[str, Any] = field(default_factory=dict)
    pending_clarification: Optional[Dict[str, Any]] = None
    pending_agent_clarification: Optional[Dict[str, Any]] = None
    pending_pdf_clarification: Optional[Dict[str, Any]] = None
    pending_route_clarification: Optional[Dict[str, Any]] = None
    pending_product_refinement: Optional[Dict[str, Any]] = None

    # ---- mutation helpers ----------------------------------------------------

    def clear(self) -> None:
        """Wipe all in-scope slots. Called on resolver reset detection."""
        self.active_period = None
        self.active_customer = None
        self.active_product = None
        self.active_salesman = None
        self.active_metric = None
        self.active_module = None
        self.top_entity = None
        self.last_result_shape = None
        # history + rolling_summary are intentionally preserved — reset wipes
        # in-scope slots, not the conversation record.

    def push_turn(self, turn: TurnRecord) -> None:
        """Append a turn to the ring buffer (oldest evicted at HISTORY_MAX)."""
        self.history.append(turn)

    # ---- serialization -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe snapshot for persistence in tblMessageLog.LogData."""
        return {
            "active_period": asdict(self.active_period) if self.active_period else None,
            "active_customer": asdict(self.active_customer) if self.active_customer else None,
            "active_product": asdict(self.active_product) if self.active_product else None,
            "active_salesman": asdict(self.active_salesman) if self.active_salesman else None,
            "active_metric": self.active_metric,
            "active_module": self.active_module,
            "top_entity": asdict(self.top_entity) if self.top_entity else None,
            "last_result_shape": asdict(self.last_result_shape) if self.last_result_shape else None,
            "history": [asdict(t) for t in self.history],
            "rolling_summary": self.rolling_summary,
            "base_question": self.base_question,
            "base_sql": self.base_sql,
            "base_intent": self.base_intent,
            "base_structural": _json_safe(self.base_structural),
            "base_result_summary": self.base_result_summary,
            "last_standalone_query": self.last_standalone_query,
            "last_resolved_entities": _json_safe(self.last_resolved_entities),
            "last_date_keyword": self.last_date_keyword,
            "last_result_rows_compact": _json_safe(self.last_result_rows_compact),
            "query_chain": _json_safe(self.query_chain[-HISTORY_MAX:]),
            "query_frame": _json_safe(self.query_frame),
            "query_frame_action": self.query_frame_action,
            "query_frame_confidence": self.query_frame_confidence,
            "query_frame_rationale": self.query_frame_rationale,
            "pending_frame_delta": _json_safe(self.pending_frame_delta),
            "pdf_context": _json_safe(self.pdf_context),
            "pending_clarification": _json_safe(self.pending_clarification),
            "pending_agent_clarification": _json_safe(self.pending_agent_clarification),
            "pending_pdf_clarification": _json_safe(self.pending_pdf_clarification),
            "pending_route_clarification": _json_safe(self.pending_route_clarification),
            "pending_product_refinement": _json_safe(self.pending_product_refinement),
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SessionContext":
        """Inverse of `to_dict`. Tolerates missing/extra keys (forward-compat)."""
        if not data:
            return cls()

        def _build(slot_cls, payload):
            if not payload:
                return None
            # Filter unknown keys — keeps us safe if the on-disk schema is older
            # or newer than the running code.
            known = {f for f in slot_cls.__dataclass_fields__}
            return slot_cls(**{k: v for k, v in payload.items() if k in known})

        ctx = cls(
            active_period=_build(PeriodSlot, data.get("active_period")),
            active_customer=_build(EntitySlot, data.get("active_customer")),
            active_product=_build(EntitySlot, data.get("active_product")),
            active_salesman=_build(EntitySlot, data.get("active_salesman")),
            active_metric=data.get("active_metric"),
            active_module=data.get("active_module"),
            top_entity=_build(TopEntitySlot, data.get("top_entity")),
            last_result_shape=_build(ResultShape, data.get("last_result_shape")),
            rolling_summary=data.get("rolling_summary"),
            base_question=data.get("base_question"),
            base_sql=data.get("base_sql"),
            base_intent=data.get("base_intent"),
            base_structural=data.get("base_structural") or {},
            base_result_summary=data.get("base_result_summary"),
            last_standalone_query=data.get("last_standalone_query"),
            last_resolved_entities=data.get("last_resolved_entities") or {},
            last_date_keyword=data.get("last_date_keyword"),
            last_result_rows_compact=data.get("last_result_rows_compact") or [],
            query_chain=(data.get("query_chain") or [])[-HISTORY_MAX:],
            query_frame=data.get("query_frame") or {},
            query_frame_action=data.get("query_frame_action"),
            query_frame_confidence=float(data.get("query_frame_confidence") or 0.0),
            query_frame_rationale=data.get("query_frame_rationale"),
            pending_frame_delta=data.get("pending_frame_delta") or {},
            pdf_context=data.get("pdf_context") or {},
            pending_clarification=data.get("pending_clarification"),
            pending_agent_clarification=data.get("pending_agent_clarification"),
            pending_pdf_clarification=data.get("pending_pdf_clarification"),
            pending_route_clarification=data.get("pending_route_clarification"),
            pending_product_refinement=data.get("pending_product_refinement"),
        )
        for raw in (data.get("history") or [])[-HISTORY_MAX:]:
            ctx.push_turn(_build(TurnRecord, raw))
        return ctx


def _json_safe(value: Any) -> Any:
    """Best-effort JSON-safe conversion for persisted conversation state."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [_json_safe(v) for v in value]
    return str(value)


# ---- helpers for dual-write from legacy ConversationSession attributes -------

def sync_from_legacy(ctx: SessionContext, session: Any) -> None:
    """Mirror the loose `ConversationSession.last_*` attributes onto `ctx`.

    Called at the end of each turn (after legacy fields are updated) so the new
    typed slots stay in lock-step until consumers migrate. This is the dual-
    write half of the migration: legacy code keeps writing where it always did,
    we just shadow those writes here.
    """
    # Period — prefer explicit keyword, fall back to raw from/to.
    last_kw = getattr(session, "last_date_keyword", None)
    last_from = getattr(session, "last_date_from", None)
    last_to = getattr(session, "last_date_to", None)
    if last_kw or last_from or last_to:
        ctx.active_period = PeriodSlot(
            keyword=last_kw,
            from_date=last_from,
            to_date=last_to,
            source="explicit",
        )
    else:
        ctx.active_period = None

    # Entities — legacy stores raw strings; resolution data lives in
    # `last_resolved_entities`. Map both sides into the typed slot.
    resolved = getattr(session, "last_resolved_entities", {}) or {}

    def _entity(raw_attr, key):
        raw = getattr(session, raw_attr, None)
        if not raw:
            return None
        return EntitySlot(
            raw=raw,
            resolved_name=resolved.get(key) if isinstance(resolved.get(key), str) else None,
            resolved_id=None,
            confidence=1.0 if resolved.get(key) else 0.5,
        )

    ctx.active_customer = _entity("last_customer", "customer")
    ctx.active_product = _entity("last_product", "product")
    ctx.active_salesman = _entity("last_salesman", "salesman") if hasattr(session, "last_salesman") else None

    # Metric / module live on entity_slots in legacy state.
    slots = getattr(session, "entity_slots", {}) or {}
    ctx.active_metric = slots.get("metric")
    ctx.active_module = slots.get("table")  # legacy uses "table" for module

    # Top entity from prior result.
    te = getattr(session, "last_result_top_entity", None)
    if isinstance(te, dict) and te.get("name"):
        ctx.top_entity = TopEntitySlot(
            name=te.get("name"),
            rank=int(te.get("rank") or 1),
            type=te.get("type"),
            id_col=te.get("id_col"),
            id_val=te.get("id_val"),
        )
    else:
        ctx.top_entity = None

    # Rolling summary mirrors legacy directly.
    ctx.rolling_summary = getattr(session, "rolling_summary", None) or None
    ctx.base_question = getattr(session, "base_question", None)
    ctx.base_sql = getattr(session, "base_sql", None)
    ctx.base_intent = getattr(session, "base_intent", None)
    ctx.base_structural = getattr(session, "base_structural", {}) or {}
    ctx.base_result_summary = getattr(session, "base_result_summary", None)
    ctx.last_standalone_query = getattr(session, "last_standalone_query", None)
    ctx.last_resolved_entities = getattr(session, "last_resolved_entities", {}) or {}
    ctx.last_date_keyword = getattr(session, "last_date_keyword", None)
    ctx.last_result_rows_compact = getattr(session, "last_result_rows_compact", []) or []
    last_shape = getattr(session, "last_result_shape", None)
    if isinstance(last_shape, dict):
        ctx.last_result_shape = _build(ResultShape, last_shape)
    else:
        ctx.last_result_shape = None
    qchain = (getattr(session, "query_chain", []) or [])[-HISTORY_MAX:]
    ctx.query_chain = qchain
    ctx.history = deque(
        [
            TurnRecord(
                question=turn.get("question", "") if isinstance(turn, dict) else "",
                standalone_query=turn.get("question", "") if isinstance(turn, dict) else "",
                intent=turn.get("intent") if isinstance(turn, dict) else None,
                sql=turn.get("sql_shape") if isinstance(turn, dict) else None,
                row_count=0,
                top_entity_name=(turn.get("top_entity") or {}).get("name") if isinstance(turn, dict) and isinstance(turn.get("top_entity"), dict) else None,
            )
            for turn in qchain
        ],
        maxlen=HISTORY_MAX,
    )
    ctx.query_frame = getattr(session, "query_frame", {}) or {}
    ctx.query_frame_action = getattr(session, "query_frame_action", None)
    try:
        ctx.query_frame_confidence = float(getattr(session, "query_frame_confidence", 0.0) or 0.0)
    except Exception:
        ctx.query_frame_confidence = 0.0
    ctx.query_frame_rationale = getattr(session, "query_frame_rationale", None)
    pending_agent_delta = getattr(session, "pending_agent_clarification", None)
    ctx.pending_frame_delta = (
        pending_agent_delta.get("pending_frame_delta") or {}
        if isinstance(pending_agent_delta, dict) else {}
    )
    ctx.pdf_context = {
        "last_intent": getattr(session, "last_intent", None),
        "last_pdf_query": getattr(session, "last_pdf_query", None),
        "last_pdf_section": getattr(session, "last_pdf_section", None),
        "last_pdf_topic": getattr(session, "last_pdf_topic", None),
        "pdf_chat_history": getattr(session, "pdf_chat_history", []) or [],
        "pdf_conversation_memory": getattr(session, "pdf_conversation_memory", {}) or {},
    }
    ctx.pending_clarification = _json_safe(getattr(session, "pending_clarification", None))
    pending_agent = getattr(session, "pending_agent_clarification", None)
    ctx.pending_agent_clarification = _json_safe(pending_agent if isinstance(pending_agent, dict) else None)
    ctx.pending_pdf_clarification = _json_safe(getattr(session, "pending_pdf_clarification", None))
    ctx.pending_route_clarification = _json_safe(getattr(session, "pending_route_clarification", None))
    ctx.pending_product_refinement = _json_safe(getattr(session, "pending_product_refinement", None))


def hydrate_legacy_from_context(session: Any) -> None:
    """Populate legacy fields from SessionContext after restoring a conversation."""
    ctx: SessionContext = getattr(session, "context", None)
    if not ctx:
        return
    session.rolling_summary = ctx.rolling_summary
    session.base_question = ctx.base_question
    session.base_sql = ctx.base_sql
    session.base_intent = ctx.base_intent
    session.base_structural = ctx.base_structural or {}
    session.base_result_summary = ctx.base_result_summary
    session.last_standalone_query = ctx.last_standalone_query
    session.last_resolved_entities = ctx.last_resolved_entities or {}
    session.last_date_keyword = ctx.last_date_keyword
    session.last_result_rows_compact = ctx.last_result_rows_compact or []
    session.last_result_shape = asdict(ctx.last_result_shape) if ctx.last_result_shape else None
    session.query_chain = ctx.query_chain or []
    session.query_frame = ctx.query_frame or {}
    session.query_frame_action = ctx.query_frame_action
    session.query_frame_confidence = ctx.query_frame_confidence
    session.query_frame_rationale = ctx.query_frame_rationale
    if hasattr(session, "entity_slots"):
        session.entity_slots["metric"] = ctx.active_metric
        session.entity_slots["table"] = ctx.active_module

    session.last_date_from = ctx.active_period.from_date if ctx.active_period else None
    session.last_date_to = ctx.active_period.to_date if ctx.active_period else None
    session.last_customer = ctx.active_customer.raw if ctx.active_customer and ctx.active_customer.raw else None
    session.last_product = ctx.active_product.raw if ctx.active_product and ctx.active_product.raw else None
    session.last_salesman = ctx.active_salesman.raw if ctx.active_salesman and ctx.active_salesman.raw else None
    if ctx.top_entity and ctx.top_entity.name:
        session.last_result_top_entity = {
            "name": ctx.top_entity.name,
            "rank": ctx.top_entity.rank,
            "type": ctx.top_entity.type,
            "id_col": ctx.top_entity.id_col,
            "id_val": ctx.top_entity.id_val,
        }
    else:
        session.last_result_top_entity = None

    pdf = ctx.pdf_context or {}
    if pdf:
        session.last_intent = pdf.get("last_intent") or getattr(session, "last_intent", None)
        session.last_pdf_query = pdf.get("last_pdf_query") or getattr(session, "last_pdf_query", None)
        session.last_pdf_section = pdf.get("last_pdf_section") or getattr(session, "last_pdf_section", None)
        session.last_pdf_topic = pdf.get("last_pdf_topic") or getattr(session, "last_pdf_topic", None)
        session.pdf_chat_history = pdf.get("pdf_chat_history") or getattr(session, "pdf_chat_history", []) or []
        session.pdf_conversation_memory = (
            pdf.get("pdf_conversation_memory")
            or getattr(session, "pdf_conversation_memory", {})
            or {}
        )
    else:
        session.last_pdf_query = None
        session.last_pdf_section = None
        session.last_pdf_topic = None
        session.pdf_chat_history = []
        session.pdf_conversation_memory = {}

    session.pending_agent_clarification = ctx.pending_agent_clarification or False
    session.pending_pdf_clarification = ctx.pending_pdf_clarification
    session.pending_route_clarification = ctx.pending_route_clarification
    session.pending_product_refinement = ctx.pending_product_refinement
