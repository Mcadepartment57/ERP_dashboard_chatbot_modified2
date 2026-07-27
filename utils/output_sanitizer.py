"""
Output sanitizer — strips internal database identifiers from user-facing text.

Defense-in-depth (Layer 4): even if intent classification fails or the LLM
hallucinates internal names into a response, no internal view/table/column
identifier reaches the user. Replaces known internal views with friendly
business categories, strips ODBC/SQL Server driver artifacts from error
messages, and redacts unknown V_* identifiers.

This is the LAST line of defense. Always run it on any string that will be
shown to a user (chat responses, error messages, presenter output).
"""

from __future__ import annotations

import re
from typing import Dict

# ── Map known internal view names → friendly business category labels ───────
# Keep this list in sync with the views actually used by the SQL author.
_VIEW_MAP = {
    "V_InvoiceHeader":   "Sales Invoices",
    "V_InvoiceDetail":   "Sales Invoices",
    "V_QuotationHeader": "Quotations",
    "V_QuotationDetail": "Quotations",
    "V_InquiryHeader":   "Enquiries",
    "V_InquiryDetail":   "Enquiries",
    "V_SLRETURN_HEAD":   "Sales Returns",
    "V_SLRETURN_DET":    "Sales Returns",
    "V_CustomerJournalTransactions": "Customer Accounts",
    "vw_ledger": "Ledger",
}

# Case-insensitive alternation of all known views. Longer names first so
# "V_InvoiceHeader" wins over a hypothetical "V_Invoice" prefix.
_KNOWN_VIEWS_RE = re.compile(
    r"\b(" + "|".join(sorted(map(re.escape, _VIEW_MAP.keys()), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Qualified column reference: View.Column or View.[Column Name] — always
# scrub these entirely, since they leak BOTH the view AND the column.
# Match before standalone view replacement.
_QUALIFIED_COL_RE = re.compile(
    r"\b(?:V|vw)_[A-Za-z][A-Za-z0-9_]*\.\[[^\]]+\]|\b(?:V|vw)_[A-Za-z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*",
    re.IGNORECASE,
)

# Generic fallback — any V_* identifier not in the map.
_GENERIC_VIEW_RE = re.compile(r"\b(?:V|vw)_[A-Za-z][A-Za-z0-9_]*\b", re.IGNORECASE)

_COLUMN_LABELS: Dict[str, str] = {}
_BRACKETED_COLUMNS_RE = None
_QUOTED_COLUMNS_RE = None
_INTERNAL_STYLE_COLUMNS_RE = None

# ODBC driver echo, e.g. "[Microsoft][ODBC Driver 17 for SQL Server][SQL Server]"
_ODBC_PREFIX_RE = re.compile(
    r"\[Microsoft\]\[ODBC[^\]]*\](?:\[SQL Server[^\]]*\])?\s*",
    re.IGNORECASE,
)

# SQLSTATE-style codes: ('42000', ...) or (8120) or (SQLExecDirectW).
# Keep this anchored to error-code syntax; normal ERP identifiers such as
# quotation/invoice numbers can also be 5 digits and must remain visible.
_SQLSTATE_RE = re.compile(
    r"\(\s*'?\d{4,5}'?\s*\)|\(\s*'?\d{4,5}'?\s*,|\(SQLExec[A-Za-z]*\)",
)

# "SQL execution failed:" prefix — strip it; the friendly message is enough
_SQL_EXEC_PREFIX_RE = re.compile(
    r"SQL execution failed:\s*", re.IGNORECASE
)


def configure(schema_registry) -> None:
    """Load internal column identifiers from metadata for final output scrubbing."""
    global _COLUMN_LABELS, _BRACKETED_COLUMNS_RE, _QUOTED_COLUMNS_RE, _INTERNAL_STYLE_COLUMNS_RE

    labels: Dict[str, str] = {}
    if not schema_registry:
        return
    try:
        for col_name in getattr(schema_registry, "column_index", {}) or {}:
            if col_name and len(str(col_name).strip()) > 1:
                labels[str(col_name).strip()] = "data field"
        for table_name in getattr(schema_registry, "column_roles", {}) or {}:
            display = schema_registry.get_display_labels(table_name) or {}
            for col, label in display.items():
                if col:
                    labels[str(col).strip()] = str(label).strip() or "data field"
    except Exception:
        labels = {}

    _COLUMN_LABELS = labels
    if labels:
        names = sorted((re.escape(k) for k in labels), key=len, reverse=True)
        _BRACKETED_COLUMNS_RE = re.compile(r"\[(" + "|".join(names) + r")\]", re.IGNORECASE)
        _QUOTED_COLUMNS_RE = re.compile(r"'(" + "|".join(names) + r")'", re.IGNORECASE)
        internal_names = [
            re.escape(k)
            for k in labels
            if " " not in k and re.search(r"[a-z][A-Z]|\d|_", k)
        ]
        _INTERNAL_STYLE_COLUMNS_RE = (
            re.compile(r"\b(" + "|".join(sorted(internal_names, key=len, reverse=True)) + r")\b")
            if internal_names else None
        )
    else:
        _BRACKETED_COLUMNS_RE = None
        _QUOTED_COLUMNS_RE = None
        _INTERNAL_STYLE_COLUMNS_RE = None


def _normalize_view_key(name: str) -> str:
    """Return canonical-case view name for lookup in _VIEW_MAP."""
    lower = name.lower()
    for key in _VIEW_MAP:
        if key.lower() == lower:
            return key
    return name


def _friendly_column_label(name: str) -> str:
    if name in _COLUMN_LABELS and _COLUMN_LABELS[name] != "data field":
        return _COLUMN_LABELS[name]
    lower = name.lower()
    best = "data field"
    for key, label in _COLUMN_LABELS.items():
        if key.lower() == lower:
            if label and label != "data field":
                return label
            best = label or best
    return best


def sanitize_text(text: str) -> str:
    """
    Scrub internal DB identifiers and SQL-driver artifacts from user-facing text.

    Order of operations matters:
      1. Strip ODBC driver prefixes (always noise).
      2. Strip SQLSTATE / error codes.
      3. Strip "SQL execution failed:" prefix.
      4. Replace qualified column refs (V_X.[Col]) with "internal data".
      5. Replace known view names with their friendly category.
      6. Replace any remaining V_* identifier with "internal data".

    Idempotent — safe to call multiple times. Returns input unchanged for
    non-string / empty input.
    """
    if not text or not isinstance(text, str):
        return text

    out = text

    # 1. ODBC driver prefixes
    out = _ODBC_PREFIX_RE.sub("", out)

    # 2. SQLSTATE / error codes
    out = _SQLSTATE_RE.sub("", out)

    # 3. "SQL execution failed:" prefix
    out = _SQL_EXEC_PREFIX_RE.sub("", out)

    # 4. Qualified column references — fully redact
    out = _QUALIFIED_COL_RE.sub("internal data", out)

    if _BRACKETED_COLUMNS_RE is not None:
        out = _BRACKETED_COLUMNS_RE.sub(lambda m: _friendly_column_label(m.group(1)), out)

    if _QUOTED_COLUMNS_RE is not None:
        out = _QUOTED_COLUMNS_RE.sub(lambda m: _friendly_column_label(m.group(1)), out)

    if _INTERNAL_STYLE_COLUMNS_RE is not None:
        out = _INTERNAL_STYLE_COLUMNS_RE.sub(lambda m: _friendly_column_label(m.group(1)), out)

    # 5. Known views → friendly category
    def _replace_known(m: "re.Match[str]") -> str:
        key = _normalize_view_key(m.group(1))
        return _VIEW_MAP.get(key, "internal data")

    out = _KNOWN_VIEWS_RE.sub(_replace_known, out)

    # 6. Unknown V_* identifiers
    out = _GENERIC_VIEW_RE.sub("internal data", out)

    # Cleanup: collapse repeated whitespace introduced by removals
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)

    return out


def sanitize_payload(payload: dict, key: str = "final_response") -> dict:
    """
    Sanitize a specific string field in a dict in place.

    Convenience wrapper for presenter-style return values. Returns the same
    dict (with the field replaced) so it can be used inline:

        return sanitize_payload({"final_response": msg, ...})
    """
    if isinstance(payload, dict) and key in payload:
        payload[key] = sanitize_text(payload[key])
    return payload
