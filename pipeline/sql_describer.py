"""
SQL → canonical English description.

Walks a SELECT clause with sqlglot and emits a plain-English description of
each aggregate expression. The description is then embedded and compared
against the user's natural-language query (see pipeline/semantic_guard.py)
to detect polarity / direction / scope mismatches without keyword lists.

Examples:
    SUM([Net Total])                       → "sum of net total"
    SUM([Net Total] - [VAT Amount])        → "sum of net total minus vat amount"
    COUNT(DISTINCT [Customer Code])        → "count of distinct customer code"
    AVG([Quantity])                        → "average of quantity"

Non-aggregate columns are ignored. Failures fall back to a best-effort
regex extraction so the critic never crashes on exotic SQL.
"""

from __future__ import annotations

import re
from typing import List

from utils.logger import log

try:
    import sqlglot
    from sqlglot import exp
    _HAVE_SQLGLOT = True
except Exception:  # pragma: no cover — sqlglot is in requirements
    _HAVE_SQLGLOT = False


# Renames the AST function-node class name into a friendly English verb.
_AGG_VERB = {
    "Sum":   "sum of",
    "Count": "count of",
    "Avg":   "average of",
    "Min":   "minimum of",
    "Max":   "maximum of",
}

# Operator → English word (for arithmetic inside aggregates).
_OP_WORD = {
    "Sub":  "minus",
    "Add":  "plus",
    "Mul":  "times",
    "Div":  "divided by",
}


def _humanize_identifier(name: str) -> str:
    """`[Net Total]` → 'net total'; `Customer Code` → 'customer code'."""
    if not name:
        return ""
    s = name.strip().strip("[]\"`")
    # CamelCase → spaced.
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    # snake_case → spaced.
    s = s.replace("_", " ")
    return s.strip().lower()


def _describe_expr(node) -> str:
    """Recursively turn a sqlglot expression node into readable English."""
    if node is None:
        return ""

    # Identifier / column reference.
    if isinstance(node, exp.Column):
        return _humanize_identifier(node.name or "")
    if isinstance(node, exp.Identifier):
        return _humanize_identifier(node.name or node.this or "")
    if isinstance(node, exp.Literal):
        return str(node.this)

    # CAST(value AS type) — peel off the wrapper and describe `value` (= node.this).
    if isinstance(node, (exp.Cast, exp.TryCast)):
        return _describe_expr(node.this)

    # T-SQL CONVERT(type, value) — sqlglot puts the DataType in `this` and the
    # actual value in `expression`. Peel to the value.
    if isinstance(node, exp.Convert):
        value = node.args.get("expression") or getattr(node, "expression", None)
        return _describe_expr(value) if value is not None else _describe_expr(node.this)

    # Anonymous CONVERT/CAST that sqlglot did not classify — best-effort: the
    # value is whichever argument is NOT a DataType.
    if isinstance(node, exp.Anonymous) and (node.name or "").upper() in ("CONVERT", "CAST"):
        for arg in getattr(node, "expressions", None) or []:
            if not isinstance(arg, exp.DataType):
                return _describe_expr(arg)
        return _describe_expr(getattr(node, "this", None))

    # Skip DataType identifiers entirely (DECIMAL(18,2) carries no semantic value).
    if isinstance(node, exp.DataType):
        return ""

    # Arithmetic binary op.
    op_name = type(node).__name__
    if op_name in _OP_WORD and hasattr(node, "left") and hasattr(node, "right"):
        return f"{_describe_expr(node.left)} {_OP_WORD[op_name]} {_describe_expr(node.right)}"

    # Aggregate functions live in exp.AggFunc subclasses (Sum, Count, Avg, Min, Max…).
    if op_name in _AGG_VERB:
        verb = _AGG_VERB[op_name]
        inner = getattr(node, "this", None)
        # COUNT(DISTINCT col) wraps the column in an exp.Distinct node OR
        # carries a `distinct` flag, depending on the sqlglot version.
        prefix = ""
        if isinstance(inner, exp.Distinct):
            prefix = "distinct "
            exprs = inner.args.get("expressions") or []
            inner = exprs[0] if exprs else None
        elif bool(getattr(node, "args", {}).get("distinct")):
            prefix = "distinct "
        return f"{verb} {prefix}{_describe_expr(inner)}".strip()

    # Parens / wrappers — fall through to inner.
    if hasattr(node, "this") and node.this is not None and not isinstance(node.this, str):
        inner = _describe_expr(node.this)
        if inner:
            return inner

    # Fallback: render the SQL fragment and lower-case it.
    try:
        return _humanize_identifier(node.sql())
    except Exception:
        return ""


def describe_aggregates(sql: str) -> List[str]:
    """Return a list of canonical English descriptions, one per SELECT aggregate.

    Robust against parse failures — returns an empty list rather than raising.
    """
    if not sql or not _HAVE_SQLGLOT:
        return _fallback_describe(sql)

    try:
        # SQL Server dialect — matches what the NL2SQL generator emits.
        tree = sqlglot.parse_one(sql, read="tsql")
    except Exception as exc:
        log.debug("[SqlDescriber] parse failed: %s — using regex fallback", exc)
        return _fallback_describe(sql)

    descriptions: List[str] = []
    for select in tree.find_all(exp.Select):
        for projection in select.expressions or []:
            # Strip the SELECT alias to focus on the expression itself.
            target = projection.this if isinstance(projection, exp.Alias) else projection
            # Only describe aggregate expressions — bare columns are noise.
            if _contains_aggregate(target):
                desc = _describe_expr(target).strip()
                if desc and desc not in descriptions:
                    descriptions.append(desc)
    return descriptions


def _contains_aggregate(node) -> bool:
    """True if the node or any descendant is one of the recognised aggregates."""
    if node is None:
        return False
    for sub in node.walk():
        n = sub[0] if isinstance(sub, tuple) else sub
        if type(n).__name__ in _AGG_VERB:
            return True
    return False


# ---------------------------------------------------------------------------
# Regex fallback — used when sqlglot is unavailable or fails to parse.
# Intentionally narrow: catches the SUM(...) / COUNT(...) / AVG(...) shapes
# that show up in this codebase. Better than nothing for the critic check.
# ---------------------------------------------------------------------------
_AGG_PAT = re.compile(
    r"\b(SUM|COUNT|AVG|MIN|MAX)\s*\(\s*(?:DISTINCT\s+)?(.+?)\)",
    re.IGNORECASE | re.DOTALL,
)
_FALLBACK_VERB = {
    "SUM": "sum of", "COUNT": "count of", "AVG": "average of",
    "MIN": "minimum of", "MAX": "maximum of",
}


def _fallback_describe(sql: str) -> List[str]:
    if not sql:
        return []
    out: List[str] = []
    for m in _AGG_PAT.finditer(sql):
        verb = _FALLBACK_VERB[m.group(1).upper()]
        body = m.group(2)
        # Strip CONVERT(...,x) wrappers.
        body = re.sub(r"CONVERT\s*\([^,]+,\s*", "", body, flags=re.IGNORECASE)
        body = body.replace(")", "")
        # Convert "[Net Total] - [VAT Amount]" → "net total minus vat amount".
        body = re.sub(r"\s*-\s*", " minus ", body)
        body = re.sub(r"\s*\+\s*", " plus ", body)
        body = re.sub(r"\s*\*\s*", " times ", body)
        body = re.sub(r"\s*/\s*", " divided by ", body)
        body = re.sub(r"[\[\]\"`]", "", body)
        body = re.sub(r"\s+", " ", body).strip().lower()
        desc = f"{verb} {body}".strip()
        if desc and desc not in out:
            out.append(desc)
    return out
