"""
SQL Round-Trip Safety — validation and safe emission for sqlglot AST round-trips.

Every parse → transform → tree.sql() cycle can silently produce invalid T-SQL.
This module provides:

  - ``safe_emit(tree)``:  Emit a tree, validate the output is parseable, and
    fall back to a simpler strategy or the original SQL if the result is broken.

  - ``is_valid_sql(sql)``:  Quick parseability check (≈0.5 ms).

  - ``emit_with_fallback(tree, fallback_sql)``:  Emit with an explicit fallback
    string when the emitted SQL is unparseable.

Usage:
    from pipeline.sql_roundtrip import safe_emit

    try:
        tree = sqlglot.parse_one(sql, dialect="tsql")
        # ... modify tree ...
        final_sql = safe_emit(tree, fallback_sql=sql)
    except Exception:
        final_sql = sql
"""

from __future__ import annotations

from typing import Optional

import sqlglot

from utils.logger import log

# ---------------------------------------------------------------------------
# Quick parseability check
# ---------------------------------------------------------------------------

def is_valid_sql(sql: str, dialect: str = "tsql") -> bool:
    """Return True if *sql* is parseable and read-only SELECT/CTE-shaped."""
    if not sql or not sql.strip():
        return False
    try:
        statements = sqlglot.parse(sql, dialect=dialect)
        return bool(statements) and all(
            stmt is not None and stmt.__class__.__name__ in {"Select", "Union", "Intersect", "Except"}
            for stmt in statements
        )
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Safe emission
# ---------------------------------------------------------------------------

def safe_emit(
    tree,
    dialect: str = "tsql",
    fallback_sql: Optional[str] = None,
    label: str = "",
) -> str:
    """Emit *tree* to SQL, validate the result is parseable, and return it.

    If the emitted SQL is not parseable a warning is logged and *fallback_sql*
    is returned instead (when provided) or the raw (broken) emission is
    returned with a warning.

    Args:
        tree: sqlglot AST node to emit.
        dialect: sqlglot dialect string (default ``"tsql"``).
        fallback_sql: SQL to return when the emitted result is unparseable.
        label: Short label for log messages (e.g. ``"auto_fix_sql"``).

    Returns:
        Validated SQL string.
    """
    try:
        emitted = tree.sql(dialect=dialect)
    except Exception as exc:
        log.warning(
            "[RoundTrip:%s] tree.sql() raised: %s — using fallback",
            label or "?", exc,
        )
        if fallback_sql and is_valid_sql(fallback_sql, dialect=dialect):
            return fallback_sql
        return ""

    if not emitted or not emitted.strip():
        log.warning("[RoundTrip:%s] tree.sql() returned empty — using fallback", label or "?")
        if fallback_sql and is_valid_sql(fallback_sql, dialect=dialect):
            return fallback_sql
        return ""

    if is_valid_sql(emitted, dialect=dialect):
        return emitted

    # Emitted SQL is broken — report and fall back
    preview = emitted[:120].replace("\n", " ")
    log.warning(
        "[RoundTrip:%s] emitted SQL is unparseable (%.0f chars): %s... — using fallback",
        label or "?",
        len(emitted),
        preview,
    )
    if fallback_sql and is_valid_sql(fallback_sql, dialect=dialect):
        return fallback_sql
    return ""


def emit_with_fallback(
    tree,
    fallback_sql: str,
    dialect: str = "tsql",
    label: str = "",
) -> str:
    """Call ``safe_emit`` with a mandatory fallback string.

    Syntactic sugar so callers don't have to spell ``fallback_sql=…``
    every time.
    """
    return safe_emit(tree, dialect=dialect, fallback_sql=fallback_sql, label=label)
