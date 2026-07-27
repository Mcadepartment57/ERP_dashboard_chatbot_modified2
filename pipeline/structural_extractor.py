"""Deterministic regex helper that pulls structural shape from a SQL query.

Used by the follow-up handling layer so chained continuations
("show top salesman" → "last month" → "this week") can preserve the
original TOP N / GROUP BY / ORDER BY / aggregation intent of the base query
even when the LLM is given only a bare time-period modifier.
"""

import re
from typing import Any, Dict, List, Optional


_TOP_RE = re.compile(r"\bTOP\s+(\d+)\b", re.IGNORECASE)
_GROUP_BY_RE = re.compile(r"GROUP\s+BY\s+(.+?)(?:\s+ORDER\s+BY|\s+HAVING|\s*$)",
                          re.IGNORECASE | re.DOTALL)
_ORDER_BY_RE = re.compile(r"ORDER\s+BY\s+(.+?)(?:\s*$)", re.IGNORECASE | re.DOTALL)
_AGG_RE = re.compile(r"\b(?:SUM|COUNT|AVG|MIN|MAX)\s*\(", re.IGNORECASE)


def _strip_table_prefix(col: str) -> str:
    """`h.[Salesman]` / `h.Salesman` → `Salesman`. Removes brackets."""
    col = col.strip().strip(",")
    if "." in col:
        col = col.split(".", 1)[1]
    return col.strip().strip("[]")


def _split_columns(clause: str) -> List[str]:
    """Split a comma-separated column list, ignoring commas inside parentheses."""
    out: List[str] = []
    depth = 0
    buf: List[str] = []
    for ch in clause:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            piece = "".join(buf).strip()
            if piece:
                out.append(piece)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def extract_structural(sql: Optional[str]) -> Dict[str, Any]:
    """Pull TOP N, GROUP BY columns, ORDER BY clause, and aggregate-fn presence.

    Returns an empty dict for falsy input. All keys are always present in the
    return value so callers can rely on `.get()` without defaults.
    """
    if not sql:
        return {}

    top_match = _TOP_RE.search(sql)
    top_n: Optional[int] = int(top_match.group(1)) if top_match else None

    gb_match = _GROUP_BY_RE.search(sql)
    group_by: List[str] = []
    if gb_match:
        group_by = [_strip_table_prefix(c) for c in _split_columns(gb_match.group(1))]
        group_by = [c for c in group_by if c]

    ob_match = _ORDER_BY_RE.search(sql)
    order_by: Optional[str] = ob_match.group(1).strip() if ob_match else None

    has_aggregate = bool(_AGG_RE.search(sql))

    return {
        "top_n": top_n,
        "group_by": group_by,
        "order_by": order_by,
        "has_aggregate": has_aggregate,
    }
