import uuid
import re
from datetime import datetime
from dataclasses import asdict, is_dataclass
from typing import Optional, Dict, List, Any
from config import (
    PDF_MEMORY_MAX_DOCUMENTS,
    PDF_MEMORY_MAX_TOPICS_PER_DOCUMENT,
    PDF_MEMORY_MAX_TURNS_PER_DOCUMENT,
    PDF_MEMORY_TRAIL_MAX,
    PDF_RECENT_HISTORY_MAX,
    SESSION_MAX_AGE_HOURS,
)

from memory.session_context import SessionContext, sync_from_legacy, hydrate_legacy_from_context
from utils.logger import log


# Entity column names for tracking last_customer / last_product across turns.
# Populated via configure() at app startup from metadata.json column_roles.
_customer_col: Optional[str] = None
_product_col: Optional[str] = None


def configure(schema_registry) -> None:
    """Load entity column names from schema_registry. Call once at startup."""
    global _customer_col, _product_col
    if not schema_registry:
        return
    # Scan ALL tables â€” the first table may not define every entity type.
    for roles in schema_registry.column_roles.values():
        entity_cols = roles.get("entity_columns", {})
        if not _customer_col:
            _customer_col = entity_cols.get("customer")
        if not _product_col:
            _product_col = entity_cols.get("product")
        if _customer_col and _product_col:
            break


class ConversationSession:
    """Full state for a single conversation."""

    def __init__(self, conversation_id: str):
        self.conversation_id = conversation_id
        self.last_plan: Optional[Any] = None
        self.last_entities: Optional[Any] = None
        self.last_customer: Optional[str] = None
        self.last_product: Optional[str] = None
        self.last_salesman: Optional[str] = None
        self.last_date_from: Optional[str] = None
        self.last_date_to: Optional[str] = None
        self.last_sql: Optional[str] = None
        self.last_question: Optional[str] = None
        self.last_standalone_query: Optional[str] = None   # Rewritten standalone form of last query (follow-up aware)
        self.last_params: list = []
        self.last_table: Optional[str] = None
        self.last_rows: Optional[list] = None
        self.last_parsed_slim: str = ""
        self.message_history: List[Dict] = []
        self.pending_clarification: Optional[Any] = None
        self.last_intent: Optional[str] = None
        self.last_pdf_query: Optional[str] = None
        self.last_pdf_section: Optional[str] = None
        self.last_pdf_topic: Optional[str] = None
        self.pdf_chat_history: List[Dict] = []
        self.pdf_conversation_memory: Dict[str, Any] = {}
        self.pending_pdf_clarification: Optional[dict] = None
        self.pending_route_clarification: Optional[dict] = None
        self.pending_product_refinement: Optional[Dict] = None  # {"original_query": str, "search_ref": str, "count": int}
        self.created_at = datetime.now()
        self.last_access = datetime.now()

        # Agent memory
        self.last_agent_trace: List[Dict] = []
        self.last_resolved_entities: Dict[str, str] = {}
        self.query_history: List[Dict] = []
        self.last_schema_tables: List[str] = []
        self.last_result_top_entity: Optional[Dict] = None   # {"name": str, "rank": int, "type": str, "id_col": str, "id_val": str}
        self.last_result_shape: Optional[Dict[str, Any]] = None
        self.query_chain: List[Dict] = []                  # Last 3 turns: [{q, sql, result_summary, top_entity}, ...]
        self.query_frame: Dict[str, Any] = {}
        self.last_date_keyword: Optional[str] = None       # Last turn's detect_date_keyword output (e.g. "EXPLICIT_M1_2026")
        self.last_result_rows_compact: List[Dict] = []     # Top 10 rows of prior result, key cols only â€” for "in this"/"among those" resolution
        self.query_frame_action: Optional[str] = None
        self.query_frame_confidence: float = 0.0
        self.query_frame_rationale: Optional[str] = None

        # Follow-up anchor: the most recent NON-follow-up turn. The chained
        # follow-up rewriter and structural-hints layer both anchor to this
        # so multi-step continuations ("top salesman" â†’ "last month" â†’
        # "this week") preserve the original intent.
        self.base_question: Optional[str] = None
        self.base_sql: Optional[str] = None
        self.base_intent: Optional[str] = None
        self.base_structural: Dict[str, Any] = {}
        self.base_result_summary: Optional[str] = None  # compact "col=val, ..." for followup rewriting

        # LangGraph agent graph state: set to True when the graph interrupted
        # for entity clarification; cleared once the user's reply is processed.
        self.pending_agent_clarification: bool = False

        # ---- Structured Session Context (Phase 1.5 â€” PR 1) ----
        # Typed business-memory layer. Dual-written from the loose `last_*`
        # attributes above via `sync_context()`. The backend Context Resolver
        # (PR 2+) reads exclusively from here. Until that ships, this slot is
        # populated but not yet consumed in routing decisions.
        self.context: SessionContext = SessionContext()

        # ---- Conversation summary / active slots ----
        # Rolling natural-language summary of older turns. Kept for future
        # context compaction and any LLM call that needs broader chat history.
        self.rolling_summary: str = ""
        # Entity slots â€” single source of truth for "what's currently in scope".
        # Keys: customer, product, salesman, date_from, date_to, metric, table,
        # intent_history (list of last N intents), pdf_context, last_topic.
        # Slots are updated on every successful turn and consulted on every new turn.
        self.entity_slots: Dict[str, Any] = {
            "customer": None, "product": None, "salesman": None,
            "date_from": None, "date_to": None, "metric": None,
            "table": None, "intent_history": [], "pdf_context": None,
            "last_topic": None,
        }

    def add_message(self, role: str, content: str, metadata: dict = None):
        self.message_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {},
        })
        self.last_access = datetime.now()

    def get_formatted_history(self, max_messages: int = 10) -> str:
        recent = self.message_history[-max_messages:]
        lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    # ---- Structured Session Context dual-write (PR 1) ----
    def sync_context(self) -> None:
        """Mirror loose `last_*` attributes onto the typed `SessionContext`.

        Call after the legacy attributes are updated at the end of a turn. The
        resolver (PR 2+) reads from `self.context` only; until then this method
        is a no-op consumer-side but keeps the typed snapshot ready for
        persistence and tests.
        """
        try:
            sync_from_legacy(self.context, self)
        except Exception as exc:  # pragma: no cover â€” never break a turn on dual-write
            log.warning("session.sync_context failed: %s", exc)

    def hydrate_from_context(self) -> None:
        """Restore legacy runtime fields from the typed context snapshot."""
        try:
            hydrate_legacy_from_context(self)
        except Exception as exc:
            log.warning("session.hydrate_from_context failed: %s", exc)

    # ---- Active slot helpers ----
    def update_entity_slots(self, **updates) -> None:
        """Update entity_slots with provided non-None values. Tracks last 5 intents."""
        for k, v in updates.items():
            if v is None:
                continue
            if k == "intent":
                hist = self.entity_slots.setdefault("intent_history", [])
                hist.append(v)
                if len(hist) > 5:
                    self.entity_slots["intent_history"] = hist[-5:]
            elif k in ("metric", "table") and self.context is not None:
                self.entity_slots[k] = v
                if k == "metric":
                    self.context.active_metric = v
                else:
                    self.context.active_module = v
            else:
                self.entity_slots[k] = v
        self.last_access = datetime.now()

    def build_llm_context(self, max_turns: int = 8, max_chars: int = 4000) -> str:
        """
        Build a compact, token-budgeted conversation context block for LLM prompts.

        Returns a multi-section string with:
          - rolling_summary (if present) â€” older turns compressed
          - last N message-history turns (recent verbatim)
          - active entity_slots (what's currently in scope)
          - top-entity anchor from last result (for follow-up resolution)

        Consumed by graph/router/formatter LLM calls that need full-conversation
        awareness without sending the entire message history.
        """
        parts: List[str] = []

        if self.rolling_summary:
            parts.append("Earlier conversation (summary):\n" + self.rolling_summary.strip())

        recent = self.message_history[-max_turns:]
        if recent:
            lines = []
            for msg in recent:
                role = "User" if msg["role"] == "user" else "Assistant"
                content = (msg.get("content") or "").strip()
                if not content:
                    continue
                # Trim very long single messages so one mega-turn can't dominate context.
                if len(content) > 600:
                    content = content[:600] + "â€¦"
                lines.append(f"{role}: {content}")
            if lines:
                parts.append("Recent turns:\n" + "\n".join(lines))

        active_slots = {k: v for k, v in self.entity_slots.items()
                        if v not in (None, "", [], {})}
        if active_slots:
            slot_lines = []
            for k, v in active_slots.items():
                if isinstance(v, list):
                    v = ", ".join(str(x) for x in v[-3:])
                slot_lines.append(f"- {k}: {v}")
            parts.append("Active context slots:\n" + "\n".join(slot_lines))

        if self.last_result_top_entity:
            te = self.last_result_top_entity
            parts.append(
                f"Top entity from last result: {te.get('type')}={te.get('name')} "
                f"(rank #{te.get('rank', 1)})"
            )

        if self.last_result_shape:
            shape = self.last_result_shape
            shape_bits = []
            for key in ("row_count", "column_count", "has_dates", "has_amounts"):
                val = shape.get(key)
                if val not in (None, "", [], {}):
                    shape_bits.append(f"{key}={val}")
            group_keys = shape.get("group_keys") or []
            if group_keys:
                shape_bits.append("group_keys=" + ", ".join(str(k) for k in group_keys[:5]))
            if shape_bits:
                parts.append("Last result shape:\n- " + "\n- ".join(shape_bits))

        if self.last_result_rows_compact:
            compact_lines = []
            for row in self.last_result_rows_compact[:5]:
                if not isinstance(row, dict):
                    continue
                bits = []
                for key, val in row.items():
                    if val in (None, "", [], {}):
                        continue
                    bits.append(f"{key}={val}")
                if bits:
                    compact_lines.append("- " + ", ".join(bits[:8]))
            if compact_lines:
                parts.append("Compact prior result rows:\n" + "\n".join(compact_lines))

        active_context_bits = []
        if self.context and getattr(self.context, "active_period", None):
            ap = self.context.active_period
            period_bits = []
            if getattr(ap, "keyword", None):
                period_bits.append(f"keyword={ap.keyword}")
            if getattr(ap, "from_date", None):
                period_bits.append(f"from={ap.from_date}")
            if getattr(ap, "to_date", None):
                period_bits.append(f"to={ap.to_date}")
            if getattr(ap, "source", None):
                period_bits.append(f"source={ap.source}")
            if period_bits:
                active_context_bits.append("period: " + ", ".join(period_bits))
        for label, slot in (
            ("customer", getattr(self.context, "active_customer", None)),
            ("product", getattr(self.context, "active_product", None)),
            ("salesman", getattr(self.context, "active_salesman", None)),
        ):
            if slot and getattr(slot, "raw", None):
                bit_parts = [f"raw={slot.raw}"]
                if getattr(slot, "resolved_name", None):
                    bit_parts.append(f"resolved={slot.resolved_name}")
                if getattr(slot, "confidence", None) not in (None, ""):
                    bit_parts.append(f"confidence={getattr(slot, 'confidence', 0.0):.2f}")
                active_context_bits.append(f"{label}: " + ", ".join(bit_parts))
        if getattr(self.context, "active_metric", None):
            active_context_bits.append(f"metric: {self.context.active_metric}")
        if getattr(self.context, "active_module", None):
            active_context_bits.append(f"module: {self.context.active_module}")
        if active_context_bits:
            parts.append("Structured business context:\n" + "\n".join(f"- {bit}" for bit in active_context_bits))

        anchor_bits = []
        if self.base_question:
            anchor_bits.append(f"base_question: {self.base_question}")
        if self.last_standalone_query:
            anchor_bits.append(f"last_standalone_query: {self.last_standalone_query}")
        if anchor_bits:
            parts.append("Conversation anchor:\n" + "\n".join(f"- {bit}" for bit in anchor_bits))

        if self.query_frame:
            frame_lines = []
            for key in ("intent", "metric", "dimension", "limit", "period_keyword", "tax_mode", "result_scope", "sort", "grain"):
                val = self.query_frame.get(key)
                if val not in (None, "", [], {}):
                    frame_lines.append(f"- {key}: {val}")
            entities = self.query_frame.get("entities") or {}
            if entities:
                frame_lines.append("- entities: " + ", ".join(f"{k}={v}" for k, v in entities.items() if v))
            if frame_lines:
                parts.append("Normalized query frame:\n" + "\n".join(frame_lines))

        if self.query_frame_action or self.query_frame_rationale:
            qf_bits = []
            if self.query_frame_action:
                qf_bits.append(f"action: {self.query_frame_action}")
            qf_bits.append(f"confidence: {self.query_frame_confidence:.2f}")
            if self.query_frame_rationale:
                qf_bits.append(f"rationale: {self.query_frame_rationale}")
            parts.append("Latest frame decision:\n" + "\n".join(f"- {bit}" for bit in qf_bits))

        ctx = "\n\n".join(parts)
        if len(ctx) > max_chars:
            # Drop oldest sections first by keeping the tail.
            ctx = "â€¦(truncated)â€¦\n" + ctx[-max_chars:]
        return ctx

    def should_refresh_summary(self, every_n_turns: int = 6) -> bool:
        """True when total turns exceeds the refresh threshold AND we have older
        turns beyond the window currently injected verbatim."""
        return len(self.message_history) >= every_n_turns * 2

    def set_rolling_summary(self, summary: str) -> None:
        self.rolling_summary = (summary or "").strip()
        self.last_access = datetime.now()

    def add_pdf_exchange(self, question: str, answer_summary: str,
                         section: Optional[str] = None, topic: Optional[str] = None,
                         images: Optional[List[Dict[str, Any]]] = None):
        """Append recent PDF history and update bounded structured memory."""
        resolved_section = str(section or self.last_pdf_section or "").strip()
        resolved_topic = str(topic or self.last_pdf_topic or "").strip()
        exchange = {"q": question, "a": answer_summary}
        if resolved_section:
            exchange["section"] = resolved_section
        if resolved_topic:
            exchange["topic"] = resolved_topic
        seen_image_hashes = []
        for previous in self.pdf_chat_history:
            if not isinstance(previous, dict):
                continue
            previous_hashes = (
                previous.get("seen_image_hashes")
                or previous.get("image_hashes")
                or []
            )
            if not isinstance(previous_hashes, list):
                continue
            for identity in previous_hashes:
                identity = str(identity or "").strip()
                if identity and identity not in seen_image_hashes:
                    seen_image_hashes.append(identity)
        for image in images or []:
            if not isinstance(image, dict):
                continue
            identity = str(image.get("content_hash") or image.get("path") or "").strip()
            if identity and identity not in seen_image_hashes:
                seen_image_hashes.append(identity)
        if seen_image_hashes:
            # Carry the cumulative set forward so history truncation does not
            # make an old screenshot appear new again in a long conversation.
            exchange["seen_image_hashes"] = seen_image_hashes[-64:]
        self.pdf_chat_history.append(exchange)
        recent_limit = max(1, PDF_RECENT_HISTORY_MAX)
        if len(self.pdf_chat_history) > recent_limit:
            self.pdf_chat_history = self.pdf_chat_history[-recent_limit:]
        self._update_pdf_conversation_memory(exchange)
        if resolved_section:
            self.last_pdf_section = resolved_section
        if resolved_topic:
            self.last_pdf_topic = resolved_topic
        self.last_access = datetime.now()

    @staticmethod
    def _compact_pdf_memory_text(value: Any, max_chars: int) -> str:
        text = " ".join(str(value or "").split())
        if len(text) <= max_chars:
            return text
        shortened = text[:max_chars].rsplit(" ", 1)[0].strip()
        return (shortened or text[:max_chars]).rstrip() + "..."

    def _update_pdf_conversation_memory(self, exchange: Dict[str, Any]) -> None:
        """Fold a PDF turn into bounded module/topic-aware conversation state."""
        memory = self.pdf_conversation_memory if isinstance(self.pdf_conversation_memory, dict) else {}
        try:
            total_turns = max(0, int(memory.get("total_turns") or 0)) + 1
        except (TypeError, ValueError):
            total_turns = 1

        title = self._compact_pdf_memory_text(exchange.get("section"), 160)
        topic = self._compact_pdf_memory_text(exchange.get("topic"), 100)
        question = self._compact_pdf_memory_text(exchange.get("q"), 240)
        answer = self._compact_pdf_memory_text(exchange.get("a"), 320)

        documents = [
            dict(item) for item in (memory.get("documents") or [])
            if isinstance(item, dict) and str(item.get("title") or "").strip()
        ]
        title_key = title.casefold()
        document = next(
            (item for item in documents if str(item.get("title") or "").strip().casefold() == title_key),
            None,
        ) if title_key else None

        if document is None and title:
            document = {
                "title": title,
                "topics": [],
                "first_seen_turn": total_turns,
                "last_seen_turn": total_turns,
                "turn_count": 0,
                "turns": [],
            }
            documents.append(document)

        if document is not None:
            topics = [
                str(value).strip() for value in (document.get("topics") or [])
                if str(value or "").strip()
            ]
            if topic and topic.casefold() not in {value.casefold() for value in topics}:
                topics.append(topic)
            document["topics"] = topics[-max(1, PDF_MEMORY_MAX_TOPICS_PER_DOCUMENT):]
            document["last_seen_turn"] = total_turns
            try:
                document["turn_count"] = max(0, int(document.get("turn_count") or 0)) + 1
            except (TypeError, ValueError):
                document["turn_count"] = 1
            document["last_question"] = question
            document["answer_summary"] = answer

            compact_turn = {"turn": total_turns, "question": question, "answer_summary": answer}
            if topic:
                compact_turn["topic"] = topic
            turns = [dict(item) for item in (document.get("turns") or []) if isinstance(item, dict)]
            turns.append(compact_turn)
            document["turns"] = turns[-max(1, PDF_MEMORY_MAX_TURNS_PER_DOCUMENT):]

        documents.sort(key=lambda item: int(item.get("last_seen_turn") or 0))
        documents = documents[-max(1, PDF_MEMORY_MAX_DOCUMENTS):]

        trail = [dict(item) for item in (memory.get("document_trail") or []) if isinstance(item, dict)]
        if title:
            trail_entry = {"turn": total_turns, "title": title}
            if topic:
                trail_entry["topic"] = topic
            previous = trail[-1] if trail else {}
            if (
                str(previous.get("title") or "").casefold() != title.casefold()
                or str(previous.get("topic") or "").casefold() != topic.casefold()
            ):
                trail.append(trail_entry)
        trail = trail[-max(1, PDF_MEMORY_TRAIL_MAX):]

        self.pdf_conversation_memory = {
            "version": 1,
            "total_turns": total_turns,
            "active_document": title,
            "active_topic": topic,
            "document_trail": trail,
            "documents": documents,
        }

    def clear_pdf_context(self, clear_memory: bool = False) -> None:
        """Clear active PDF anchors, optionally erasing long-term PDF memory."""
        self.last_pdf_query = None
        self.last_pdf_section = None
        self.last_pdf_topic = None
        self.pdf_chat_history = []
        if clear_memory:
            self.pdf_conversation_memory = {}

    def get_pdf_context_string(self, max_pairs: int = 3) -> str:
        """Format pdf_chat_history compactly for query rewriting (NOT LLM injection)."""
        pairs = self.pdf_chat_history[-max_pairs:]
        if not pairs:
            return ""
        lines = []
        for p in pairs:
            lines.append(f"Q: {p['q']}\nA: {p['a']}")
        return "\n".join(lines)

    def set_slim_state(self, slim_json: str) -> None:
        """Store compact previous parsed state for next query's context injection."""
        self.last_parsed_slim = slim_json

    def extract_top_entity(
        self, rows: list, plan, question: str = "",
        query_frame: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict]:
        """Extract top-ranked entity from query result for follow-up pronoun resolution.

        Handles:
        - Results with an explicit Rank/# column → extract #1 row
        - TOP N queries (detected from plan.structural) → extract first row
        - Plain listing without ranking → extract first row as the "top" item

        Returns a dict with keys:
          name, rank, type, id_col, id_val, source
        where ``source`` is one of:
          "query_explicit"   — entity name appeared in the user's question
          "query_aggregate"  — entity is the top of a ranked / TOP-N result
          "result_incidental"— entity appeared in results but was NOT the query subject

        Only query_explicit and query_aggregate entities should be used as
        context anchors for future turns. result_incidental entities must never
        be inherited — the caller is responsible for filtering on source.

        Returns None if no meaningful entity can be extracted.
        """
        if not rows:
            return None

        row = rows[0]
        columns = list(row.keys())
        rank = None

        # Check for explicit rank column (#1, #2, etc.)
        rank_col = next((c for c in columns if "rank" in c.lower() or c.lower() in ("rn", "rownum")), None)
        if rank_col:
            rank = row.get(rank_col)
            if rank is not None:
                try:
                    rank = int(float(rank))
                except (ValueError, TypeError):
                    rank = None

        # Detect entity type from plan.structural or columns
        entity_type = None
        entity_col = None
        entity_val = None

        # Check plan.structural for group_by field
        structural = getattr(plan, "structural", {}) if plan else {}
        group_by = structural.get("group_by", [])
        if isinstance(group_by, list) and group_by:
            group_col = group_by[0]
        elif isinstance(group_by, str) and group_by:
            group_col = group_by
        else:
            group_col = None

        # Try to match group_by column to entity column types
        if group_col and _customer_col and group_col.lower() == _customer_col.lower():
            entity_type = "customer"
            entity_col = _customer_col
            entity_val = row.get(entity_col) or row.get("Customer Name")
        elif group_col and _product_col and group_col.lower() == _product_col.lower():
            entity_type = "product"
            entity_col = _product_col
            entity_val = row.get(entity_col) or row.get("Product Name")
        elif group_col and "salesman" in group_col.lower():
            entity_type = "salesman"
            entity_col = group_col
            entity_val = row.get(entity_col)
        elif group_col and "location" in group_col.lower():
            entity_type = "location"
            entity_col = group_col
            entity_val = row.get(entity_col)

        # Fallback: scan columns for known entity types
        if not entity_type:
            _cust_lower = _customer_col.lower() if _customer_col else "customer name"
            for col in columns:
                col_norm = re.sub(r"[^a-z0-9]", "", col.lower())
                customer_norm = re.sub(r"[^a-z0-9]", "", _cust_lower)
                if col.lower() in (_cust_lower, "customer name", "customer") or col_norm in (customer_norm, "customername", "customer"):
                    val = row.get(col)
                    if val:
                        entity_type = "customer"
                        entity_col = col
                        entity_val = val
                        break
            if not entity_type:
                _prod_lower = _product_col.lower() if _product_col else "product name"
                for col in columns:
                    col_norm = re.sub(r"[^a-z0-9]", "", col.lower())
                    prod_norm = re.sub(r"[^a-z0-9]", "", _prod_lower)
                    if col.lower() in (_prod_lower, "product name", "product") or col_norm in (prod_norm, "productname", "product"):
                        val = row.get(col)
                        if val:
                            entity_type = "product"
                            entity_col = col
                            entity_val = val
                            break

        if not entity_val:
            return None

        # â”€â”€ Source classification â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Determines how authoritative this entity is as a context anchor.
        # Only query_explicit and query_aggregate survive into last_result_top_entity;
        # result_incidental is tagged but callers must not store it as a context anchor.
        # Uses the structured query_frame (intent, dimension, entities) instead of
        # keyword-matching the question text — this handles any ranking wording
        # (top, bottom, lowest, highest, minimum, etc.) without static keyword lists.
        source = "result_incidental"
        if rank_col and rank is not None:
            # Explicit rank column present → ordered/TOP-N result
            source = "query_aggregate"
        elif query_frame:
            intent = query_frame.get("intent")
            dimension = query_frame.get("dimension")
            if intent in ("top", "bottom") and dimension:
                source = "query_aggregate"
            elif dimension and not query_frame.get("entities"):
                source = "query_aggregate"
        if source == "result_incidental" and question:
            _q_lower = question.lower()
            _entity_lower = str(entity_val).strip().lower()
            if _entity_lower and len(_entity_lower) >= 3 and _entity_lower in _q_lower:
                source = "query_explicit"
        return {
            "name": str(entity_val).strip(),
            "rank": rank or 1,
            "type": entity_type or "unknown",
            "id_col": entity_col or "",
            "id_val": str(entity_val).strip(),
            "source": source,
        }

    def update_from_result(self, plan, entities, sql, params, rows,
                           *, question: Optional[str] = None,
                           is_followup: bool = False,
                           structural: Optional[Dict] = None):
        """Update session state after a successful query.

        When `is_followup` is False, also refreshes the base_* anchor used by
        chained-follow-up rewriting and structural-hints injection.
        """
        self.last_plan = plan
        self.last_entities = entities
        self.last_sql = sql
        self.last_params = params
        self.last_access = datetime.now()

        if plan and hasattr(plan, "view"):
            self.last_table = plan.view

        _DYNAMIC_DATE_OPS = frozenset({
            "DATE_TODAY", "DATE_THIS_MONTH", "DATE_LAST_MONTH",
            "DATE_THIS_YEAR", "DATE_LAST_YEAR", "DATE_THIS_WEEK", "DATE_LAST_WEEK",
        })
        if plan and hasattr(plan, "filters"):
            for f in plan.filters:
                op = getattr(f, "operator", None)
                val = getattr(f, "value", None)
                if op == "DATE_BETWEEN" and isinstance(val, tuple) and len(val) == 2:
                    self.last_date_from = val[0].isoformat() if hasattr(val[0], "isoformat") else str(val[0])
                    self.last_date_to   = val[1].isoformat() if hasattr(val[1], "isoformat") else str(val[1])
                    break
                elif op == "DATE_EQ" and val is not None:
                    d = val.isoformat() if hasattr(val, "isoformat") else str(val)
                    self.last_date_from = d
                    self.last_date_to   = d
                    break
                elif op in _DYNAMIC_DATE_OPS:
                    # Store sentinel so context injection recreates the same dynamic filter
                    keyword = op[len("DATE_"):]   # e.g. "DATE_THIS_MONTH" â†’ "THIS_MONTH"
                    self.last_date_from = f"DYNAMIC:{keyword}"
                    self.last_date_to   = None
                    break

        if rows:
            self.last_rows = rows[:5]
            self.last_result_shape = {
                "row_count": len(rows),
                "columns": list(rows[0].keys()) if rows and hasattr(rows[0], "keys") else [],
                "has_dates": bool(self.last_date_from or self.last_date_to),
                "has_amounts": any(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    for r in rows[:3] for v in (r.values() if isinstance(r, dict) else [])
                ),
                "group_keys": [k for k in (list(rows[0].keys()) if rows and hasattr(rows[0], "keys") else [])[:3]],
            }
            row = rows[0]
            if _customer_col and row.get(_customer_col):
                self.last_customer = row[_customer_col]
            if _product_col and row.get(_product_col):
                self.last_product = row[_product_col]

            # Extract and store top-ranked entity for pronoun resolution.
            # Only store when the entity was genuinely the query's subject
            # (query_explicit / query_aggregate). result_incidental entities
            # â€” those that merely appeared in filter/list results â€” are NOT
            # stored so they can never leak into future context.
            top_entity = self.extract_top_entity(rows, plan, question=question or "")
            if top_entity and top_entity.get("source") != "result_incidental":
                self.last_result_top_entity = top_entity
                log.debug(
                    "[Session] Top entity: [%d] %s='%s' (source=%s)",
                    top_entity["rank"], top_entity["type"], top_entity["name"],
                    top_entity["source"],
                )
            elif top_entity:
                log.debug(
                    "[Session] Skipping result_incidental entity '%s' â€” not stored as context anchor",
                    top_entity["name"],
                )
            else:
                top_entity = None  # normalise for query_chain below

            # Build query chain entry (max 3 turns)
            columns_list = rows[0].keys() if rows else []
            _result_summary = ", ".join(
                f"{k}={v}" for k, v in list(rows[0].items())[:4]
            ) if rows else ""
            chain_entry = {
                "question": question or self.last_question,
                "sql_shape": sql[:400] if sql else "",
                "result_summary": _result_summary,
                "top_entity": top_entity,
            }
            self.query_chain.append(chain_entry)
            if len(self.query_chain) > 3:
                self.query_chain = self.query_chain[-3:]
            log.debug("[Session] Query chain: %d entries", len(self.query_chain))

        # Refresh the follow-up anchor only on non-follow-up turns. Chained
        # follow-ups must keep pointing at the original intent, not the most
        # recent modification.
        if not is_followup and sql:
            self.base_question = question or self.last_question
            self.base_sql = sql
            self.base_intent = getattr(plan, "intent", None) if plan else None
            self.base_structural = structural or {}


class SessionManager:
    """Manages all conversation sessions in memory."""

    def __init__(self, max_age_hours: int = SESSION_MAX_AGE_HOURS):
        self.sessions: Dict[str, ConversationSession] = {}
        self.max_age_hours = max_age_hours

    def get_or_create(self, conversation_id: str = None) -> tuple:
        """Return (conversation_id, session). Creates new if needed."""
        if not conversation_id:
            conversation_id = str(uuid.uuid4())

        if conversation_id in self.sessions:
            session = self.sessions[conversation_id]
            session.last_access = datetime.now()
            return conversation_id, session

        session = ConversationSession(conversation_id)
        self.sessions[conversation_id] = session
        log.debug("Created new session %s", conversation_id[:8])
        return conversation_id, session

    def has_context(self, conversation_id: str) -> bool:
        if not conversation_id or conversation_id not in self.sessions:
            return False
        s = self.sessions[conversation_id]
        return any([
            s.last_table is not None,
            s.last_customer is not None,
            s.last_product is not None,
            s.last_salesman is not None,
            s.last_intent is not None,
            bool(s.base_question),
            bool(s.last_standalone_query),
            bool(s.rolling_summary),
            bool(s.last_resolved_entities),
            bool(s.last_result_top_entity),
            bool(s.last_result_shape),
            bool(s.query_chain),
            bool(getattr(s.context, "history", None)),
            bool(s.query_frame),
            bool(s.pdf_conversation_memory),
            bool(getattr(s.context, "active_metric", None)),
            bool(getattr(s.context, "active_module", None)),
            bool(getattr(s.context, "active_period", None)),
        ])

    def get_context(self, conversation_id: str) -> Optional[Dict]:
        if not conversation_id or conversation_id not in self.sessions:
            return None
        s = self.sessions[conversation_id]
        # Peek the most recent bot message so follow-up replies can carry the
        # prior turn's context forward (used by the answer-generation LLM).
        # Accept both "bot" (what _save_and_respond uses) and "assistant" for
        # robustness against future renaming.
        last_bot_message = next(
            (m["content"] for m in reversed(s.message_history)
             if m.get("role") in ("bot", "assistant")),
            None,
        )
        recent_turns = []
        for m in s.message_history[-4:]:
            role = m.get("role")
            content = (m.get("content") or "").strip()
            if not content:
                continue
            recent_turns.append({
                "role": role,
                "content": content[:400],
            })
        return {
            "last_table": s.last_table,
            "last_customer": s.last_customer,
            "last_product": s.last_product,
            "last_salesman": s.last_salesman,
            "last_date_from": s.last_date_from,
            "last_date_to": s.last_date_to,
            "last_sql": s.last_sql,
            "last_question": s.last_question,
            "last_standalone_query": s.last_standalone_query,
            "last_bot_message": last_bot_message,
            "last_plan": s.last_plan,
            "last_entities": s.last_entities,
            "last_rows": s.last_rows,
            "last_parsed_slim": s.last_parsed_slim,
            "rolling_summary": s.rolling_summary,
            "base_question": s.base_question,
            "base_sql": s.base_sql,
            "base_intent": s.base_intent,
            "base_structural": s.base_structural,
            "last_result_top_entity": s.last_result_top_entity,
            "last_result_shape": _jsonish(s.last_result_shape),
            "query_chain": s.query_chain,
            "query_frame": s.query_frame,
            "query_frame_action": s.query_frame_action,
            "query_frame_confidence": s.query_frame_confidence,
            "query_frame_rationale": s.query_frame_rationale,
            "active_period": _jsonish(getattr(s.context, "active_period", None)),
            "active_customer": _jsonish(getattr(s.context, "active_customer", None)),
            "active_product": _jsonish(getattr(s.context, "active_product", None)),
            "active_salesman": _jsonish(getattr(s.context, "active_salesman", None)),
            "active_metric": getattr(s.context, "active_metric", None),
            "active_module": getattr(s.context, "active_module", None),
            "pending_clarification": _jsonish(s.pending_clarification),
            "pending_agent_clarification": _jsonish(s.pending_agent_clarification),
            "pending_pdf_clarification": _jsonish(s.pending_pdf_clarification),
            "pending_route_clarification": _jsonish(getattr(s, "pending_route_clarification", None)),
            "pending_product_refinement": _jsonish(s.pending_product_refinement),
            "session_context": _jsonish(getattr(s, "context", None)),
            "history": _jsonish(getattr(s.context, "history", [])),
            "last_date_keyword": s.last_date_keyword,
            "last_result_rows_compact": s.last_result_rows_compact,
            "recent_turns": recent_turns,
            # PDF context â€” used by classify_query / _classify_query_micro to
            # distinguish PDF follow-ups from genuine new DB queries.
            "last_intent": s.last_intent,
            "last_pdf_query": s.last_pdf_query,
            "last_pdf_section": s.last_pdf_section,
            "last_pdf_topic": s.last_pdf_topic,
            "pdf_chat_history": s.pdf_chat_history,
            "pdf_conversation_memory": s.pdf_conversation_memory,
        }


    def resolve_pronouns(self, query: str, conversation_id: str) -> str:
        """Replace pronouns with last known entity from session.

        Resolves to the entity type that was the subject of the prior turn.
        Uses last_result_top_entity to determine the correct type (customer,
        product, salesman, etc.) instead of always defaulting to last_customer.
        Falls back to any available resolved entity if no top entity exists.
        """
        if not conversation_id or conversation_id not in self.sessions:
            return query
        s = self.sessions[conversation_id]

        entity_map = {}
        resolved = s.last_resolved_entities or {}
        for key in ("customer", "product", "salesman", "location"):
            val = resolved.get(key) or ""
            if isinstance(val, str) and val.strip():
                entity_map[key] = val.strip()

        if s.last_customer:
            entity_map.setdefault("customer", s.last_customer)
        if s.last_product:
            entity_map.setdefault("product", s.last_product)
        if s.last_salesman:
            entity_map.setdefault("salesman", s.last_salesman)

        subject_type = None
        subject_name = None
        if s.last_result_top_entity and isinstance(s.last_result_top_entity, dict):
            subject_type = (s.last_result_top_entity.get("type") or "").lower().rstrip("s")
            subject_name = s.last_result_top_entity.get("name") or ""

        replacement = None
        if subject_name:
            replacement = subject_name
        elif subject_type and subject_type in entity_map:
            replacement = entity_map[subject_type]
        elif len(entity_map) == 1:
            replacement = next(iter(entity_map.values()))
        elif entity_map:
            log.debug("PRONOUN RESOLVER skipped ambiguous candidates: %s", list(entity_map.keys()))

        if not replacement:
            return query

        import re
        # Only resolve SINGULAR pronouns here — "his", "her", "he", "she" refer
        # unambiguously to a single prior entity.  Plural group pronouns
        # ("their", "them", "they") are intentionally NOT replaced because they
        # refer to the prior result SET, not a single entity.  Replacing them
        # with a single name (e.g. "their" → "PRO PRESTIGE") discards the
        # group semantics that the downstream LLM needs to interpret correctly.
        # The router still detects these via IMPLICIT_FOLLOWUP_PAT and fires
        # the deterministic CONTINUATION shortcut — the LLM resolves them
        # in context using the structured PRIOR_TURN block.
        pronouns = [
            r"\bthat customer\b", r"\bthat client\b",
            r"\bthis customer\b", r"\bthis client\b",
            r"\bhis\b", r"\bher\b", r"\bhe\b", r"\bshe\b",
        ]
        for pattern in pronouns:
            if re.search(pattern, query, re.IGNORECASE):
                resolved = re.sub(pattern, replacement, query, flags=re.IGNORECASE)
                log.debug("PRONOUN RESOLVED: '%s' -> '%s'", query, resolved)
                return resolved
        return query

    def cleanup_old_sessions(self):
        """Remove expired sessions from memory."""
        now = datetime.now()
        expired = [
            sid for sid, s in self.sessions.items()
            if (now - s.last_access).total_seconds() > self.max_age_hours * 3600
        ]
        for sid in expired:
            del self.sessions[sid]
        if expired:
            log.info("Cleaned up %d expired in-memory sessions", len(expired))


def _jsonish(value: Any) -> Any:
    """Best-effort JSON-friendly conversion for public context payloads."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _jsonish(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonish(v) for v in value]
    return str(value)
