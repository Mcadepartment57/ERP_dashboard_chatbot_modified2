"""Metadata-driven SQL date-column introspection helpers."""
from __future__ import annotations

import re
from typing import Any


def normalize_sql_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name or "").strip().strip("[]").lower())


def schema_date_column_names(schema_registry: Any = None) -> set[str]:
    """Return date-capable column names from metadata, normalized for matching."""
    names: set[str] = set()
    if not schema_registry:
        return names

    def add(value):
        if isinstance(value, str) and value.strip():
            names.add(normalize_sql_name(value))
        elif isinstance(value, dict):
            for item in value.values():
                add(item)
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                add(item)

    try:
        for table_name, roles in (getattr(schema_registry, "column_roles", {}) or {}).items():
            add((roles or {}).get("date_column"))
            add((roles or {}).get("date_column_resolver"))
            try:
                add(schema_registry.get_date_column(table_name))
            except Exception:
                pass
    except Exception:
        pass

    try:
        for table_name in getattr(schema_registry, "tables", {}) or {}:
            for column in schema_registry.get_columns_for_table(table_name) or []:
                col_name = getattr(column, "name", "") or ""
                dtype = str(getattr(column, "dtype", "") or "").lower()
                if "date" in dtype or "time" in dtype:
                    add(col_name)
    except Exception:
        pass
    return names


def sql_column_names(sql: str) -> set[str]:
    """Extract referenced column names from SQL using sqlglot with regex fallback."""
    names: set[str] = set()
    if not sql:
        return names
    try:
        import sqlglot
        from sqlglot import exp

        for tree in sqlglot.parse(sql, dialect="tsql"):
            if tree is None:
                continue
            for column in tree.find_all(exp.Column):
                names.add(normalize_sql_name(column.name))
    except Exception:
        pass
    for bracketed in re.findall(r"\[([^\]]+)\]", sql or ""):
        names.add(normalize_sql_name(bracketed))
    return names


def date_columns_in_sql(sql: str, schema_registry: Any = None) -> set[str]:
    """Return date columns referenced by SQL, metadata-first with date-like fallback."""
    sql_columns = sql_column_names(sql)
    if not sql_columns:
        return set()
    schema_dates = schema_date_column_names(schema_registry)
    matched = sql_columns & schema_dates
    if matched:
        return matched
    return {name for name in sql_columns if "date" in name or name.endswith("time")}


def sql_has_period_filter(sql: str, schema_registry: Any = None) -> bool:
    """True when SQL has a range/comparison against a recognized date column."""
    if not date_columns_in_sql(sql, schema_registry):
        return False
    s = (sql or "").upper()
    return any(op in s for op in (">=", "<=", "BETWEEN", " > ", " < "))


def sql_has_date_context(sql: str, schema_registry: Any = None) -> bool:
    """True when SQL contains date functions or a recognized date column."""
    s = (sql or "").upper()
    if any(token in s for token in ("DATEFROMPARTS", "DATEADD", "DATEDIFF", "GETDATE", "EOMONTH", "MONTH(", "YEAR(")):
        return True
    return bool(date_columns_in_sql(sql, schema_registry))
