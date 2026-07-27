"""
SQL Construct Preserver — preserves fragile SQL constructs across AST transformations.

Many sqlglot re-emission round-trips (parse → transform → tree.sql()) silently
mangle valid T-SQL constructs such as WITH (NOLOCK) table hints inside subqueries.
Instead of patching each sqlglot emitter defect one-by-one, this module extracts
those constructs BEFORE any AST processing and re-inserts them AFTER all transforms.

Extensible via the SQLConstruct base class — add a new handler for any construct
that sqlglot handles badly.

Usage:
    preserver = SQLPreserver()
    clean_sql, artifacts = preserver.preserve(original_sql)
    # ... pass clean_sql through sqlglot parse/transform/emit ...
    final_sql = preserver.restore(emitted_sql, artifacts)
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from utils.logger import log

# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class SQLConstruct(ABC):
    """Base class for a fragile SQL construct that needs preservation.

    Subclasses implement extract/restore to remove the construct before
    AST processing and re-insert it afterward.
    """

    @abstractmethod
    def extract(self, sql: str) -> Tuple[str, List]:
        """Remove this construct from the SQL string.

        Returns:
            (cleaned_sql, artifacts) where artifacts is any serialisable
            Python object that restore() can use to put the construct back.
        """
        ...

    @abstractmethod
    def restore(self, sql: str, artifacts: List) -> str:
        """Re-insert the construct into SQL that has been through AST transforms.

        Returns the final SQL string.
        """
        ...


# ---------------------------------------------------------------------------
# Concrete handler — WITH (NOLOCK) table hints
# ---------------------------------------------------------------------------

class NOLOCKHandler(SQLConstruct):
    """Preserve/restore WITH (NOLOCK) table hints.

    sqlglot's TSQL emitter (tree.sql(dialect="tsql")) mangles these when they
    appear inside subqueries/derived tables, producing syntax error 319.

    Strategy — track which tables had WITH (NOLOCK) at the top level of the
    query (depth == 0 in parenthesis counting), strip ALL hints before AST
    processing, then re-add them to the same tables in the transformed output.

    This is superior to regex-based re-ordering (the previous _fix_nolock_before_alias
    approach) because:
      - It handles arbitrary subquery nesting
      - It works regardless of alias placement (before or after the hint)
      - It survives sqlglot re-formatting (alias normalisation, etc.)
    """

    _NOLOCK_RE = re.compile(r'WITH\s*\(\s*NOLOCK\s*\)', re.IGNORECASE)

    def extract(self, sql: str) -> Tuple[str, List]:
        """Remove all WITH (NOLOCK) hints, recording top-level table positions.

        Returns (cleaned_sql, artifacts_list) where each artifact records the
        table name and column position of a top-level hint so restore() can
        find the same table in the transformed SQL.
        """
        sql_lower = sql.lower()
        artifacts: List[dict] = []

        # Find all WITH (NOLOCK) occurrences and classify by depth
        for m in self._NOLOCK_RE.finditer(sql):
            before = sql[: m.start()]
            depth = before.count("(") - before.count(")")
            is_top_level = depth == 0

            # Extract the table name that precedes this hint
            table_name = self._extract_preceding_table(sql, m.start())

            artifacts.append({
                "table": table_name,
                "is_top_level": is_top_level,
                "hint": m.group(0),
            })

        # Strip ALL WITH (NOLOCK) from the SQL
        cleaned = self._NOLOCK_RE.sub("", sql)
        # Clean up double spaces left behind
        cleaned = re.sub(r"  +", " ", cleaned).strip()

        if artifacts:
            n_top = sum(1 for a in artifacts if a["is_top_level"])
            n_sub = len(artifacts) - n_top
            log.info(
                "[Preserver] extracted %d WITH (NOLOCK) hints (%d top-level, %d subquery)",
                len(artifacts), n_top, n_sub,
            )

        return cleaned, artifacts

    def restore(self, sql: str, artifacts: List) -> str:
        """Re-add WITH (NOLOCK) to top-level table references.

        Skips subquery hints (depth > 0) — sqlglot may have restructured
        subqueries, making position-based restoration unreliable.  Top-level
        tables are found by name in the final SQL.
        """
        if not artifacts:
            return sql

        top_level = [a for a in artifacts if a["is_top_level"] and a["table"]]
        if not top_level:
            return sql

        # Keywords that can follow a table reference — we must NOT consume
        # them as aliases.  The negative lookahead prevents the optional
        # alias group from matching SQL keywords.
        _NON_ALIAS = (
            r"WHERE|ON|ORDER|GROUP|HAVING|LIMIT|INNER|LEFT|RIGHT|CROSS|"
            r"OUTER|JOIN|UNION|EXCEPT|INTERSECT|INTO|FROM|SET|WITH|FOR|"
            r"OPTION|RETURN|FETCH|OFFSET"
        )

        result = sql
        for artifact in top_level:
            table = artifact["table"]
            hint = artifact["hint"]

            # Match FROM/JOIN + table + optional alias (bracketed or bare).
            # The negative lookahead prevents consuming SQL keywords as aliases.
            # Bracketed aliases like [H] are matched by \[[^\]]+\].
            # Bare aliases like H are matched by [a-zA-Z_][a-zA-Z0-9_]*.
            pattern = re.compile(
                r"\b(FROM|JOIN)\s+"
                + re.escape(table)
                + r"(?:\s+(?:AS\s+)?(?!"
                + _NON_ALIAS
                + r"\b)(\[[^\]]+\]|[a-zA-Z_][a-zA-Z0-9_]*))?",
                re.IGNORECASE,
            )

            def _inject_hint(m: re.Match) -> str:
                prefix = m.group(0)
                end_pos = m.end()
                after = result[end_pos:].lstrip()
                if after.upper().startswith("WITH ("):
                    return prefix
                return f"{prefix} {hint}"

            new_result, count = pattern.subn(_inject_hint, result)
            if count:
                result = new_result
                log.info(
                    "[Preserver] restored %s hint for table %s",
                    hint, table,
                )

        return result

    @staticmethod
    def _extract_preceding_table(sql: str, pos: int) -> Optional[str]:
        """Look backwards from *pos* to find the table name that the hint
        annotates.

        The SQL fragment before the hint looks like::
            ... FROM V_InvoiceHeader h WITH (NOLOCK)
            ... JOIN [V_InvoiceDetail] WITH (NOLOCK)
            ... JOIN [dbo].[V_InvoiceHeader] T1 WITH (NOLOCK)

        We capture the full table reference (including schema prefix)
        immediately before the hint — the LAST FROM/JOIN occurrence
        closest to the hint position.
        """
        before = sql[:pos].rstrip()
        matches = list(re.finditer(
            r"""\b(FROM|JOIN)\s+
                (
                    (?:\[[^\]]+\]\.)*   # optional schema prefix
                    \[[^\]]+\]          # table name in brackets
                    |
                    [a-zA-Z_][a-zA-Z0-9_]*  # bare table name (no brackets)
                )
                (?:\s+(?:AS\s+)?[a-zA-Z_][a-zA-Z0-9_]*)?  # optional alias
            """,
            before,
            re.IGNORECASE | re.VERBOSE,
        ))
        if matches:
            return matches[-1].group(2)
        return None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class SQLPreserver:
    """Orchestrates preservation of all registered SQL constructs.

    Usage:
        preserver = SQLPreserver()
        clean_sql, artifacts = preserver.preserve(sql)
        # ... AST processing ...
        final_sql = preserver.restore(emitted_sql, artifacts)
    """

    def __init__(self, handlers: Optional[List[SQLConstruct]] = None):
        self._handlers = handlers or [NOLOCKHandler()]

    def preserve(self, sql: str) -> Tuple[str, Dict[str, List]]:
        """Extract all registered constructs, returning clean SQL + artifacts keyed by handler name."""
        if not sql or not sql.strip():
            return sql, {}

        artifacts: Dict[str, List] = {}
        current = sql

        for handler in self._handlers:
            try:
                cleaned, handler_artifacts = handler.extract(current)
                if handler_artifacts:
                    artifacts[type(handler).__name__] = handler_artifacts
                current = cleaned
            except Exception as exc:
                log.warning(
                    "[Preserver] extract failed for %s: %s — continuing",
                    type(handler).__name__, exc,
                )
                # Continue with current SQL — best-effort preservation

        return current, artifacts

    def restore(self, sql: str, artifacts: Dict[str, List]) -> str:
        """Re-insert all registered constructs from artifacts.

        Calls restore in reverse order (LIFO) so nested constructs are
        restored outside-in.
        """
        if not sql or not artifacts:
            return sql

        current = sql

        for handler in reversed(self._handlers):
            key = type(handler).__name__
            handler_artifacts = artifacts.get(key)
            if not handler_artifacts:
                continue
            try:
                current = handler.restore(current, handler_artifacts)
            except Exception as exc:
                log.warning(
                    "[Preserver] restore failed for %s: %s — continuing",
                    type(handler).__name__, exc,
                )

        return current
