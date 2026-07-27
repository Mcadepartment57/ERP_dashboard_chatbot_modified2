"""
Query Slot Extractor — replaces the binary entity-intent gate.

A single LLM call that returns:
  - has_named_entity: whether the query contains a proper name to fuzzy-match
  - named_refs: the actual name strings (fed to the fuzzy matcher instead of
    raw query tokens, so "email", "gmail", "farzu" never reach the matcher)
  - structured_filters: exact-value filters (email, phone, doc-ID) that bypass
    fuzzy matching and are injected directly into the SQL generator as exact-
    equality predicates.

Both code paths (pipeline and agent) import from here.
"""

import json
import re
from dataclasses import dataclass, field
from typing import List, Optional

from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_structured_chat_completion,
    extract_json_object,
)
from utils.token_tracker import track_response_usage


@dataclass
class StructuredFilter:
    field_hint: str   # natural-language field type: "email", "mobile", "invoice number", …
    value: str        # literal value to filter on


@dataclass
class QuerySlots:
    has_named_entity: bool = False
    named_refs: List[str] = field(default_factory=list)
    structured_filters: List[StructuredFilter] = field(default_factory=list)


# Byte-identical across requests → Groq prefix cache hits.
_SLOT_SYSTEM_PROMPT = """\
You analyse ERP sales queries and extract two categories of references.

Category A — Named entity references: proper names to fuzzy-match against a customer, product, salesman, or location database. Company names, person names, product names only.
Examples of named_refs: "prestige", "mr ahmed", "iron rod 10mm", "inspired interiors"

Category B — Structured filter values: typed literals for exact-match filtering.
Emails, phone/mobile numbers, document IDs (invoice/order/quotation numbers), customer codes, product codes.
Examples: email "TRIOBIZDEVELOPER@GMAIL.COM", mobile "9984848553", invoice "INV-2024-001", code "C-001"

Return ONLY valid JSON (no prose, no code fences):
{"has_named_entity": bool, "named_refs": [str], "structured_filters": [{"field_hint": str, "value": str}]}

field_hint must be a plain English field type: "email", "mobile", "phone", "invoice number", "customer code", "product code", "fax", etc.

Set has_named_entity=false and named_refs=[] for:
- Generic/category queries: "top 10 customers", "all products", "5 invoices"
- Condition queries: "out of stock", "expired", "available", "slow moving", "pending", "cancelled"
- Aggregation/ranking: "best salesman", "highest revenue", "total sales"
Set has_named_entity=true ONLY when a recognisable proper name or code is present in the query.""" + UNTRUSTED_DATA_RULES


def extract_query_slots(query: str, groq_client, model: str) -> QuerySlots:
    """Extract named entity refs and structured filter values from the query.

    Replaces the binary _has_entity_name_mention gate. Falls back to the
    old behaviour (has_named_entity=True, no structured filters, no named_refs)
    on any error so the regex tokenizer still runs as a safety net.
    """
    try:
        call_kwargs = {
            "model": model,
            "messages": [
                {"role": "system", "content": _SLOT_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            "max_tokens": 150,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
        }
        resp = create_structured_chat_completion(
            groq_client,
            call_kwargs,
            caller="QUERY SLOT EXTRACTOR",
        )
        raw = (resp.choices[0].message.content or "").strip()
        try:
            track_response_usage(
                resp,
                _SLOT_SYSTEM_PROMPT + query,
                raw,
                caller="query_slot_extractor",
            )
        except Exception:
            pass

        data = extract_json_object(raw)
        if not data:
            raise ValueError("query slot extractor returned no valid JSON object")

        filters = [
            StructuredFilter(
                field_hint=str(f.get("field_hint", "")).strip(),
                value=str(f.get("value", "")).strip(),
            )
            for f in (data.get("structured_filters") or [])
            if f.get("value") and str(f.get("value", "")).strip()
        ]

        slots = QuerySlots(
            has_named_entity=bool(data.get("has_named_entity", False)),
            named_refs=[
                r.strip() for r in (data.get("named_refs") or [])
                if isinstance(r, str) and r.strip()
            ],
            structured_filters=filters,
        )
        log.info(
            "QUERY SLOTS: has_entity=%s named=%s filters=%s",
            slots.has_named_entity,
            slots.named_refs,
            [(f.field_hint, f.value) for f in slots.structured_filters],
        )
        return slots

    except Exception as exc:
        log.warning(
            "QUERY SLOTS: extraction failed (%s) — falling back to regex tokenizer", exc
        )
        # Fail-open: has_named_entity=True with empty named_refs so the caller
        # falls through to the regex tokenizer (legacy path).
        return QuerySlots(has_named_entity=True, named_refs=[], structured_filters=[])


def inject_exact_filters(
    resolved: dict,
    filters: List[StructuredFilter],
    entity_extractor,
) -> None:
    """Resolve field hints to column names and write into resolved['_exact_filters'].

    Uses entity_extractor.resolve_field_hint() which looks up the column name
    via the synonym_index already built from metadata.json at startup.
    If the column cannot be resolved, the raw field_hint is passed through so
    the NL2SQL LLM can still attempt a best-effort match.
    """
    if not filters:
        return
    exact: list = resolved.setdefault("_exact_filters", [])
    for f in filters:
        col = entity_extractor.resolve_field_hint(f.field_hint)
        if col:
            exact.append({"col": col, "value": f.value, "op": "="})
            log.info("ENTITY: structured filter resolved → [%s] = '%s'", col, f.value)
        else:
            exact.append({"col": f.field_hint, "value": f.value, "op": "="})
            log.warning(
                "ENTITY: field_hint '%s' not found in schema synonyms — passing through",
                f.field_hint,
            )
