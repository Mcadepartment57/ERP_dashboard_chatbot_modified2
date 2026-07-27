"""
Schema Linker: Dynamically select relevant tables and columns for a given user query.

For 30+ tables, we cannot stuff the entire schema into the LLM prompt.
This module scores tables by relevance to the query and returns the top 2-5
tables formatted as DDL.

Techniques: keyword matching, synonym matching, sample value matching,
and table description matching — inspired by DIN-SQL and C3 approaches.
"""

import re
from typing import Any, List, Tuple, Optional

from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_short_chat_completion,
)
from schema.schema_registry import SchemaRegistry, TableInfo
from schema.semantic_layer import SemanticLayer
import config


# Tokens to ignore during matching (too generic)
_STOP_WORDS = frozenset({
    "show", "me", "the", "a", "an", "of", "for", "in", "and", "or", "to",
    "what", "is", "are", "how", "many", "much", "which", "give", "get",
    "find", "list", "all", "by", "from", "with", "total", "please",
    "can", "you", "i", "want", "need", "see", "display", "tell",
    "this", "that", "these", "those", "it", "its",
})

# View routing hints: boost the correct invoice view based on query keywords.
# V_InvoiceHeader = header-level (totals, balances, conversion tracking)
# V_InvoiceDetail = line-level (products, quantities, deliveries)
_HEADER_KEYWORDS = frozenset({
    "total", "sales", "revenue", "amount", "net", "gross",
    "discount",
    "vat", "tax", "conversion", "convert", "converted",
    "invoice count", "invoices",
    "salesman", "customer",
})
_DETAIL_KEYWORDS = frozenset({
    "product", "item", "quantity", "qty", "units",
    "delivery", "delivered", "dispatch", "location",
    "category", "sku", "rate", "price",
})

# Sales-return view routing. "return"/"returned"/"sales return" triggers the
# dedicated V_SLRETURN_* views; the extra DETAIL hints (product/qty/etc.)
# steer between header and detail when the user pairs "return" with a
# product/quantity term.
_RETURN_KEYWORDS = frozenset({
    "return", "returned", "returns", "sales return", "sales returns",
    "credit note", "credit notes",
})
_RETURN_DETAIL_HINTS = frozenset({
    "product", "item", "quantity", "qty", "units", "sku",
    "returned qty", "return qty", "return quantity",
    "returned item", "returned product", "return rate",
})

# Anti-routing: vw_ledger is a GL/journal view — only include when the query
# explicitly mentions ledger/journal/GL/voucher concepts. Without this guard
# it scores very high on sales queries because many of its columns contain
# "Sales" in their names, crowding out correct invoice views.
_LEDGER_KEYWORDS = frozenset({
    "ledger", "journal", "gl ", "general ledger", "voucher",
    "entry", "entries", "posting",
})

# Max tables to include in prompt
MAX_TABLES = 5

# Minimum score for a table to be considered relevant
MIN_SCORE_THRESHOLD = 5


class SchemaLinker:
    """
    Per-query dynamic schema selection.

    Scores each table against the user query and returns the most relevant
    tables, formatted as DDL for the LLM prompt.

    Phase 1 Update: Now uses SemanticLayer for business term scoring
    and column business_alias for enhanced matching.
    """

    def __init__(
        self,
        registry: SchemaRegistry,
        groq_client=None,
        semantic_layer: SemanticLayer = None,
        vector_index=None,
    ):
        self.registry = registry
        self.groq_client = groq_client
        self.semantic_layer = semantic_layer
        # PR 3: optional SchemaVectorIndex for hybrid keyword + cosine scoring.
        # When None or when config.SCHEMA_VECTOR_HYBRID_ENABLED=False, scoring
        # falls back to the byte-identical keyword-only path.
        self.vector_index = vector_index

    def link(
        self,
        query: str,
        max_tables: Optional[int] = None,
        compact: bool = True,
        *,
        query_frame: Optional[dict[str, Any]] = None,
        last_result_top_entity: Optional[dict[str, Any]] = None,
        recent_turns: Optional[list] = None,
    ) -> Tuple[List[TableInfo], str]:
        """
        Select relevant tables for the query and return DDL.

        Returns:
            (selected_tables, ddl_string)
        """
        # PR 3: when hybrid is enabled, cap at the configured smaller value
        # (default 3 — sharpens the head of the distribution after vector
        # blending) and fall back to the legacy MAX_TABLES when the flag is
        # off so the keyword-only path is unaffected.
        if max_tables is None:
            if getattr(config, "SCHEMA_VECTOR_HYBRID_ENABLED", False):
                max_tables = getattr(config, "SCHEMA_MAX_TABLES", MAX_TABLES)
            else:
                max_tables = MAX_TABLES

        scored = self._score_tables(
            query,
            query_frame=query_frame,
            last_result_top_entity=last_result_top_entity,
            recent_turns=recent_turns,
        )

        # Sort by score descending, then by priority descending
        scored.sort(key=lambda x: (x[1], x[0].priority), reverse=True)

        # Select tables above threshold
        selected = []
        for table, score in scored:
            if score >= MIN_SCORE_THRESHOLD and len(selected) < max_tables:
                selected.append(table)
                log.debug("Schema link: %s score=%d", table.name, score)

        # If no tables scored high enough, try LLM fallback then priority fallback
        if not selected:
            selected = self._llm_fallback(query, max_tables)
            if not selected:
                log.info("Schema linker: no tables above threshold, including top %d by priority", max_tables)
                all_tables = sorted(
                    self.registry.tables.values(),
                    key=lambda t: t.priority,
                    reverse=True,
                )
                selected = all_tables[:max_tables]

        # Also include related tables (for potential JOINs)
        selected = self._add_related_tables(selected, max_tables)

        # Select relevant columns per table to reduce prompt tokens
        ddl_parts = []
        for table in selected:
            # Compact mode: tight column budget — Phase 2 token-opt.
            # max_cols reduced from 18→14: saves ~60-100 DDL tokens per table
            # without quality loss because _select_relevant_columns already
            # ranks by query relevance and only mandatory + scoring columns
            # reach the cap in practice.
            if compact:
                relevant_cols = self._select_relevant_columns(table, query, min_cols=6, max_cols=14)
            else:
                relevant_cols = self._select_relevant_columns(table, query)
            ddl_parts.append(
                self.registry.format_table_ddl(table, highlight_columns=relevant_cols, compact=compact)
            )
        ddl = "\n\n".join(ddl_parts)

        relationships = self.registry.format_relationships_text(selected)
        if relationships:
            ddl = ddl + "\n\n" + relationships

        return selected, ddl

    def _select_relevant_columns(
        self, table: TableInfo, query: str, min_cols: int = 10, max_cols: int = 25
    ) -> List[str]:
        """
        Select the most relevant columns for a query from a table.

        Strategy:
        1. Always include MANDATORY columns (primary keys, dates, main metrics, dimensions)
        2. Score remaining columns by synonym/keyword relevance
        3. Include any column scoring > 0
        4. Enforce min/max bounds

        Returns list of column names to include in DDL.
        """
        tokens = self._tokenize(query)
        query_lower = query.lower()

        # Mandatory columns from metadata.json column_roles (not hardcoded)
        important = self.registry.get_important_columns(table.name)
        mandatory = {c.lower() for c in important}

        # Dimension columns (Customer Name, Salesman, Product Name, etc.) are
        # always mandatory — they are the GROUP BY targets for "top N by X" queries.
        dimensions = self.registry.get_dimension_columns(table.name)
        for col_name in dimensions:
            mandatory.add(col_name.lower())

        # Metric columns: net_total and gross_total are always mandatory aggregation
        # targets. Balance is only included when the query explicitly asks for it
        # (outstanding/balance/receivable) — otherwise it leaks into GROUP BY.
        _balance_keywords = {"balance", "outstanding", "receivable", "unpaid", "overdue", "owe"}
        query_wants_balance = any(kw in query_lower for kw in _balance_keywords)
        metrics = self.registry.get_metric_columns(table.name)
        if metrics:
            for metric_key, col_name in metrics.items():
                if metric_key == "balance" and not query_wants_balance:
                    continue  # Skip Customer Balance unless explicitly needed
                mandatory.add(col_name.lower())

        # Score each column
        col_scores = []
        for col in table.columns:
            is_mandatory = col.name.lower() in mandatory
            score = self._score_column(col, tokens, query_lower)
            col_scores.append((col.name, score, is_mandatory))

        # PR 7: blend column-level vector scores with keyword scores.
        if (
            self.vector_index is not None
            and self.vector_index.has_column_index()
        ):
            try:
                col_cos = self.vector_index.query_columns(
                    query, top_k=len(table.columns) * 2,
                )
                kw_w = getattr(config, "SCHEMA_VECTOR_KW_WEIGHT", 0.6)
                cos_w = getattr(config, "SCHEMA_VECTOR_COS_WEIGHT", 0.4)
                blended = []
                for col_name, score, is_mandatory in col_scores:
                    cos = col_cos.get(f"{table.name}.{col_name}", 0.0)
                    blended_score = int(kw_w * score + cos_w * cos * 100)
                    blended.append((col_name, blended_score, is_mandatory))
                col_scores = blended
            except Exception as exc:
                log.warning(
                    "SchemaLinker: column vector blend failed for %s: %s",
                    table.name, exc,
                )

        # Columns to suppress unless the query explicitly asks for them.
        # The "balance" metric column leaks into column selection when "customer"
        # token matches "Customer Balance" via camel-case scoring — only include
        # when query explicitly asks for balance.
        balance_col_lower = metrics.get("balance", "").lower() if metrics else ""
        _suppress = set()
        if balance_col_lower and not query_wants_balance:
            _suppress.add(balance_col_lower)

        # Build the selected set: mandatory first, then by score
        selected = set()
        remaining = []

        for name, score, is_mandatory in col_scores:
            if name.lower() in _suppress:
                remaining.append((name, score))
                continue
            if is_mandatory:
                selected.add(name)
            elif score > 0:
                selected.add(name)
            else:
                remaining.append((name, score))

        # If under minimum, add remaining columns by their order in the table
        if len(selected) < min_cols:
            for name, _ in remaining:
                if len(selected) >= min_cols:
                    break
                selected.add(name)

        # If over max, keep mandatory + top-scored non-mandatory
        if len(selected) > max_cols:
            mandatory_names = {name for name, _, is_m in col_scores if is_m}
            scored_non_mandatory = sorted(
                [(name, score) for name, score, is_m in col_scores if not is_m and name in selected],
                key=lambda x: x[1],
                reverse=True,
            )
            selected = set(mandatory_names)
            for name, _ in scored_non_mandatory:
                if len(selected) >= max_cols:
                    break
                selected.add(name)

        log.debug("Column selection: %d of %d columns for query '%s'",
                  len(selected), len(table.columns), query[:60])

        return list(selected)

    def _score_tables(
        self,
        query: str,
        *,
        query_frame: Optional[dict[str, Any]] = None,
        last_result_top_entity: Optional[dict[str, Any]] = None,
        recent_turns: Optional[list] = None,
    ) -> List[Tuple[TableInfo, int]]:
        """Score each table against the query."""
        tokens = self._tokenize(query)
        query_lower = query.lower()
        frame = query_frame or {}
        top_entity = last_result_top_entity or {}
        recent_text = self._recent_turn_text(recent_turns)

        # PR 3: precompute cosine scores once per query (the index memoises
        # internally, so a stale flip-on doesn't double-encode). Returns an
        # empty dict when the index is absent or the flag is off — the blend
        # below then has cos=0.0 and the final score equals the keyword score.
        cos_scores: dict = {}
        if (
            self.vector_index is not None
            and getattr(config, "SCHEMA_VECTOR_HYBRID_ENABLED", False)
        ):
            try:
                cos_scores = self.vector_index.query(query, top_k=len(self.registry.tables))
            except Exception as exc:
                log.warning("SchemaLinker: vector_index.query failed: %s — falling back", exc)
                cos_scores = {}

        scored = []
        for table_name, table in self.registry.tables.items():
            score = 0

            # 1. Table name match
            if table_name.lower() in query_lower:
                score += 10

            # 2. Table synonym match
            for syn in table.table_synonyms:
                if syn.lower() in query_lower:
                    score += 8
                    break

            # 3. Table description keyword match
            desc_lower = table.description.lower()
            for token in tokens:
                if token in desc_lower:
                    score += 2

            # 4. Column-level matching
            for col in table.columns:
                col_score = self._score_column(col, tokens, query_lower)
                score += col_score

            # 5. Phase 1: Business terms from SemanticLayer
            # Boost tables that have business terms matching the query
            if self.semantic_layer and config.SCHEMA_AUTO_ANNOTATE:
                term_bonus = self.semantic_layer.score_query_for_table(query, table_name)
                score += term_bonus

            # 6. Phase 1: Table business_purpose keyword match
            if table.business_purpose:
                purpose_lower = table.business_purpose.lower()
                for token in tokens:
                    if token in purpose_lower:
                        score += 3
                        break

            # ── PR 3: hybrid keyword + cosine blend ─────────────────────────
            # Applied BEFORE the hard rules below so the +50 routing bonuses,
            # the V_SLRETURN_* zero-out, and the vw_ledger zero-out continue
            # to dominate the final score (those encode correctness, not
            # preference). Cosine is scaled by 100 to put it in the same
            # numeric range as keyword scores; the configured weights default
            # to 0.6 keyword + 0.4 cosine.
            if cos_scores:
                cos = cos_scores.get(table_name, 0.0)
                kw_w = getattr(config, "SCHEMA_VECTOR_KW_WEIGHT", 0.6)
                cos_w = getattr(config, "SCHEMA_VECTOR_COS_WEIGHT", 0.4)
                # int() truncation is intentional — keyword scores are ints
                # throughout this scorer and sort stability depends on ties
                # breaking the same way they always did.
                score = int(kw_w * score + cos_w * cos * 100)

            # 7. Invoice view routing bonus — steer header vs detail selection.
            # Bonus is intentionally large (50) so it dominates over incidental
            # column-name matches in unrelated views (e.g. vw_ledger has many
            # "Sales*" column names that accumulate high raw scores).
            if table_name == "V_InvoiceHeader":
                if any(kw in query_lower for kw in _HEADER_KEYWORDS):
                    score += 50
            elif table_name.lower() == "v_invoicedetail":
                if any(kw in query_lower for kw in _DETAIL_KEYWORDS):
                    score += 50

            # 8. Sales-return view routing — if the query mentions return/credit
            # note, boost the dedicated return views over V_InvoiceHeader's
            # [Return Invoice No] flag. Product/qty hints steer to the detail view.
            # Anti-routing: zero out return views when no return keywords present —
            # they score spuriously on sales/location queries via incidental column matches.
            has_return_kw = any(kw in query_lower for kw in _RETURN_KEYWORDS)
            if table_name in ("V_SLRETURN_HEAD", "V_SLRETURN_DET"):
                if not has_return_kw:
                    score = 0  # Exclude return views when no return intent
                elif table_name == "V_SLRETURN_HEAD":
                    score += 20
                elif table_name == "V_SLRETURN_DET":
                    score += 15
                    if any(kw in query_lower for kw in _RETURN_DETAIL_HINTS):
                        score += 10

            # 9. Anti-routing: vw_ledger scores spuriously high on sales queries
            # because many of its columns contain "Sales" in their names.
            # Only include it when the query explicitly mentions GL/journal concepts.
            if table_name.lower() == "vw_ledger":
                has_ledger_kw = any(kw in query_lower for kw in _LEDGER_KEYWORDS)
                if not has_ledger_kw:
                    score = 0  # Exclude ledger view for non-ledger queries

            # 10. V_CustomerJournalTransactions routing — boost for balance/journal keywords.
            #     This view is denormalised: [Customer Balance] repeats per customer on every
            #     transaction row. The schema metadata warns against SUM() — use MAX() instead.
            if table_name == "V_CustomerJournalTransactions":
                _BALANCE_JOURNAL_KEYWORDS = frozenset({
                    "balance", "outstanding", "receivable", "overdue", "journal",
                    "voucher", "debit", "credit", "ledger", "account balance",
                    "customer balance", "net amount", "due", "payable",
                })
                if any(kw in query_lower for kw in _BALANCE_JOURNAL_KEYWORDS):
                    score += 50

            # 11. Continuity hints from the active conversation frame.
            # Keep the boosts intentionally small so they only break ties or
            # help short follow-ups; they should never override a clear query
            # signal from the current turn.
            score += self._contextual_table_boost(
                table,
                query_lower=query_lower,
                query_frame=frame,
                last_result_top_entity=top_entity,
                recent_text=recent_text,
            )

            scored.append((table, score))

        return scored

    @staticmethod
    def _recent_turn_text(recent_turns: Optional[list]) -> str:
        if not recent_turns:
            return ""
        parts: list[str] = []
        for turn in recent_turns[-4:]:
            if not isinstance(turn, dict):
                continue
            content = (turn.get("content") or turn.get("message") or "").strip()
            if content:
                parts.append(content)
        return " ".join(parts).lower()

    @staticmethod
    def _normalise_type(value: Any) -> str:
        return re.sub(r"[^a-z]+", "", str(value or "").lower()).rstrip("s")

    def _contextual_table_boost(
        self,
        table: TableInfo,
        *,
        query_lower: str,
        query_frame: Optional[dict[str, Any]] = None,
        last_result_top_entity: Optional[dict[str, Any]] = None,
        recent_text: str = "",
    ) -> int:
        bonus = 0
        table_name = table.name.lower()
        frame = query_frame or {}
        recent_lower = recent_text.lower() if recent_text else ""
        top_type = self._normalise_type((last_result_top_entity or {}).get("type"))
        frame_dimension = self._normalise_type(frame.get("dimension"))
        frame_metric = self._normalise_type(frame.get("metric"))
        frame_grain = self._normalise_type(frame.get("grain"))
        frame_tax = self._normalise_type(frame.get("tax_mode"))
        frame_scope = self._normalise_type(frame.get("result_scope"))
        frame_entities = frame.get("entities") if isinstance(frame.get("entities"), dict) else {}
        has_product_entity = bool(str(frame_entities.get("product") or "").strip())

        if frame_dimension:
            dimension_boosts = {
                "customer": ("customer", "client", "account", "buyer", "party"),
                "salesman": ("salesman", "salesperson", "salesrep", "sales executive"),
                "product": ("product", "item", "goods", "material", "sku"),
                "location": ("location", "region", "city", "branch", "area", "zone"),
            }
            dim_terms = dimension_boosts.get(frame_dimension, ())
            if any(term in recent_lower for term in dim_terms):
                bonus += 4
            if frame_dimension in ("customer", "salesman") and table_name == "v_invoiceheader":
                bonus += 3
            if frame_dimension in ("product", "location") and table_name == "v_invoicedetail":
                bonus += 3

        if has_product_entity:
            # A product entity is a hard routing signal: product names/codes live
            # on invoice detail, while generic words like "sales" otherwise pull
            # strongly toward the header view.
            if table_name == "v_invoicedetail":
                bonus += 60
            elif table_name == "v_invoiceheader":
                bonus -= 12

        if frame_metric:
            if frame_metric in ("sales", "revenue", "amount", "discount", "invoice", "invoices", "quotation", "quotations"):
                if table_name == "v_invoiceheader":
                    bonus += 3
            if frame_metric in ("product", "item"):
                if table_name == "v_invoicedetail":
                    bonus += 3

        if frame_tax in ("includinggst", "excludinggst", "gstamount", "vatamount"):
            if table_name == "v_invoiceheader":
                bonus += 3

        if frame_scope == "priorresult":
            if table_name == "v_invoiceheader":
                bonus += 2
            if table_name == "v_invoicedetail":
                bonus += 2

        if top_type in ("customer", "salesman"):
            if table_name == "v_invoiceheader":
                bonus += 4
        elif top_type in ("product", "location", "item"):
            if table_name == "v_invoicedetail":
                bonus += 4
        elif top_type in ("invoice", "quotation"):
            if table_name == "v_invoiceheader":
                bonus += 4

        if recent_lower:
            if any(term in recent_lower for term in ("customer", "salesman", "salesperson", "invoice", "sales")):
                if table_name == "v_invoiceheader":
                    bonus += 2
            if any(term in recent_lower for term in ("product", "item", "quantity", "qty", "delivery", "dispatch")):
                if table_name == "v_invoicedetail":
                    bonus += 2
            if any(term in recent_lower for term in ("ledger", "journal", "voucher", "debit", "credit", "balance", "receivable", "outstanding")):
                if table_name == "vw_ledger":
                    bonus += 6
                if table_name == "v_customerjournaltransactions":
                    bonus += 6
            if any(term in recent_lower for term in ("return", "credit note")):
                if table_name in ("v_slreturn_head", "v_slreturn_det"):
                    bonus += 5

        if "invoice" in query_lower or "sales" in query_lower or "revenue" in query_lower:
            if top_type in ("customer", "salesman") and table_name == "v_invoiceheader":
                bonus += 2

        return bonus

    def _score_column(self, col, tokens: List[str], query_lower: str) -> int:
        """Score a column against query tokens."""
        score = 0
        col_name_lower = col.name.lower()

        # Column name exact match in query
        if col_name_lower in query_lower:
            score += 10

        # Column name token match (e.g., "customer" matches "CustomerName")
        col_parts = self._split_camel_case(col.name)
        for token in tokens:
            if token in col_parts:
                score += 6

        # Synonym match
        for syn in col.synonyms:
            syn_lower = syn.lower()
            if syn_lower in query_lower:
                score += 8
                break  # One synonym match is enough per column

        # Phase 1: Business alias match
        # business_alias contains terms like "revenue", "sales amount", "invoice value"
        if col.business_alias:
            for alias in col.business_alias:
                alias_lower = alias.lower()
                if alias_lower in query_lower:
                    score += 12  # High priority — semantic match
                    break

        # Phase 1: Semantic meaning keyword match
        # semantic_meaning is a plain-English explanation of the column
        if col.semantic_meaning:
            sem_lower = col.semantic_meaning.lower()
            for token in tokens:
                if len(token) > 3 and token in sem_lower:
                    score += 4
                    break

        # Description keyword match
        if col.description:
            desc_lower = col.description.lower()
            for token in tokens:
                if len(token) > 3 and token in desc_lower:
                    score += 2
                    break  # One description match per column

        # Sample value match (partial)
        # Guard: sample_values from metadata may contain non-string entries
        # (e.g. integers for flag columns like Void). str() makes this robust.
        for val in col.sample_values:
            try:
                if str(val).lower() in query_lower:
                    score += 5
                    break
            except Exception:
                pass

        return score

    def _llm_fallback(self, query: str, max_tables: int) -> List[TableInfo]:
        """Ask LLM to select relevant tables when keyword scoring is inconclusive."""
        if not self.groq_client:
            return []

        # Build compact table summary for the LLM
        table_summaries = []
        for name, table in self.registry.tables.items():
            cols_preview = ", ".join(c.name for c in table.columns[:8])
            table_summaries.append(
                f"- {name}: {table.description[:120]}  Columns: {cols_preview}"
            )
        tables_text = "\n".join(table_summaries)

        system_prompt = (
            "You are a SQL schema expert. Given a user question and a list of available database views, "
            f"return ONLY the names of the most relevant views (1 to {max_tables}) as a comma-separated list. "
            "No explanations, no SQL, just view names."
            + UNTRUSTED_DATA_RULES
        )
        user_prompt = f"Question: {query}\n\nAvailable views:\n{tables_text}\n\nRelevant views:"

        try:
            from config import LLM_MODEL
            resp = create_short_chat_completion(
                self.groq_client,
                {
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": 100,
                    "temperature": 0.0,
                },
                caller="SCHEMA LINKER FALLBACK",
            )
            raw = resp.choices[0].message.content.strip()
            from utils.token_tracker import track_response_usage
            track_response_usage(
                resp,
                system_prompt + user_prompt,
                raw,
                caller="schema_linker_fallback",
            )
            names = [n.strip() for n in raw.split(",")]
            selected = []
            for n in names:
                table = self.registry.get_table(n)
                if table and len(selected) < max_tables:
                    selected.append(table)
            if selected:
                log.info("Schema linker LLM fallback selected: %s",
                         [t.name for t in selected])
                return selected
        except Exception as exc:
            log.warning("Schema linker LLM fallback failed: %s", exc)

        return []

    def _add_related_tables(self, selected: List[TableInfo], max_tables: int) -> List[TableInfo]:
        """Add tables related to selected tables via FK relationships."""
        selected_names = {t.name for t in selected}
        to_add = []

        for table in selected:
            related = self.registry.get_related_tables(table.name)
            for rel_name in related:
                if rel_name not in selected_names and len(selected) + len(to_add) < max_tables:
                    rel_table = self.registry.get_table(rel_name)
                    if rel_table:
                        to_add.append(rel_table)
                        selected_names.add(rel_name)

        return selected + to_add

    @staticmethod
    def _tokenize(query: str) -> List[str]:
        """Tokenize query into meaningful lowercase words.

        Also adds simple singular forms for common plurals so that
        'customers' matches 'customer', 'products' matches 'product', etc.
        """
        words = re.findall(r"[a-zA-Z]+", query.lower())
        filtered = [w for w in words if w not in _STOP_WORDS and len(w) > 1]
        # Add singular form for words ending in 's' or 'es' to match camel-case parts
        expanded = list(filtered)
        for w in filtered:
            if w.endswith("ies") and len(w) > 4:
                expanded.append(w[:-3] + "y")   # companies -> company
            elif w.endswith("es") and len(w) > 3:
                expanded.append(w[:-2])           # deliveries handled above; others
            elif w.endswith("s") and len(w) > 3:
                expanded.append(w[:-1])           # customers -> customer
        return list(dict.fromkeys(expanded))  # deduplicate preserving order

    @staticmethod
    def _split_camel_case(name: str) -> List[str]:
        """Split CamelCase OR space-separated names into lowercase parts.
        'CustomerName' → ['customer', 'name'], 'Customer Name' → ['customer', 'name']."""
        parts = re.findall(r"[A-Z][a-z]+|[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)", name)
        return [p.lower() for p in parts]
