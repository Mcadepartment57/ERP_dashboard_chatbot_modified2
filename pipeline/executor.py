import re
import pyodbc
import sqlglot
from datetime import datetime, date
from decimal import Decimal

from utils.logger import log
from db_pool import get_connection


# Date column for the date-fix regex below — populated via configure().
_date_col: str = ""


def configure(schema_registry) -> None:
    """Load date column name from schema_registry. Call once at startup."""
    global _date_col
    if schema_registry:
        _date_col = (
            schema_registry.get_date_column("V_InvoiceHeader")
            or schema_registry.get_date_column("V_InvoiceDetail")
            or schema_registry.get_date_column()
            or ""
        )


def _ensure_read_only_batch(sql: str) -> None:
    try:
        statements = sqlglot.parse(sql, dialect="tsql")
    except Exception as exc:
        raise ValueError(f"SQL syntax error: {exc}")
    if not statements:
        raise ValueError("Empty SQL batch")
    allowed = {"Select", "Union", "Intersect", "Except"}
    for idx, stmt in enumerate(statements, start=1):
        if stmt.__class__.__name__ not in allowed:
            raise ValueError(f"Only SELECT/CTE queries are supported (statement {idx})")


def execute_sql(sql: str, params: list = None) -> dict:
    """
    Execute a SELECT query against SQL Server via pyodbc.
    Returns {"rows": [dict, ...]} or raises RuntimeError.
    """
    params = params or []

    if not sql or not sql.strip():
        raise ValueError("Empty SQL provided")
    # CTE queries (DENSE_RANK etc.) start with WITH; both forms are read-only SELECT queries.
    first_word = sql.strip().upper().split()[0]
    if first_word not in ("SELECT", "WITH"):
        raise ValueError("Only SELECT queries are supported")
    _ensure_read_only_batch(sql)

    # Clean placeholder params
    if params == ["?"] or params == [""]:
        params = []

    # If SQL uses GETDATE() in SELECT (no WHERE params needed), clear params
    if "GETDATE" in sql.upper() and sql.count("?") == 0:
        params = []

    # If no placeholders, clear params
    if params and not sql.count("?"):
        log.debug("DEBUG: No parameter placeholders found, clearing parameters")
        params = []

    # Pad/truncate params to match placeholder count
    placeholder_cnt = sql.count("?")
    if placeholder_cnt == 0:
        params = []
    elif len(params) != placeholder_cnt:
        params = (params + [None] * placeholder_cnt)[:placeholder_cnt]

    # Type-safe param conversion
    safe_params = []
    for val in params:
        if val is None:
            safe_params.append(None)
        elif isinstance(val, (int, float, Decimal)):
            safe_params.append(val)
        elif isinstance(val, (date, datetime)):
            safe_params.append(val)
        elif isinstance(val, str):
            # Try numeric conversion
            stripped = val.strip()
            if stripped.replace(".", "", 1).replace("-", "", 1).isdigit():
                try:
                    safe_params.append(float(stripped) if "." in stripped else int(stripped))
                    continue
                except ValueError:
                    pass
            safe_params.append(val)
        else:
            safe_params.append(str(val))
    params = safe_params

    # Replace leftover ? with NULL
    while sql.count("?") > len(params):
        sql = sql.replace("?", "NULL", 1)

    # DATEADD fix: remove time component. Skip if executor not configured
    # with a date column (configure() is called from app startup).
    if _date_col and "DATEADD(DAY, -1, GETDATE())" in sql.upper():
        _dc = re.escape(_date_col)
        sql = re.sub(
            rf"{_dc}\s*=\s*DATEADD\s*\(\s*DAY\s*,\s*-1\s*,\s*GETDATE\s*\(\s*\)\s*\)",
            f"CAST({_date_col} AS DATE) = CAST(DATEADD(DAY, -1, GETDATE()) AS DATE)",
            sql,
            flags=re.IGNORECASE,
        )

    # Execute
    conn = None
    try:
        log.debug(f"DEBUG: Executing SQL:\n{sql}\nParams: {params}")
        from config import QUERY_TIMEOUT_SECONDS
        conn = get_connection(purpose="reporting")
        conn.timeout = QUERY_TIMEOUT_SECONDS
        cursor = conn.cursor()
        cursor.execute(sql, params)

        # Loop through ALL result sets (the LLM may generate multiple
        # SELECT statements as a batch). Each set gets a _result_set
        # discriminator so the formatter can display them as sections.
        all_rows = []
        all_columns = []
        result_set_idx = 0
        while True:
            if cursor.description:
                columns = [desc[0] for desc in cursor.description]
                if not all_columns:
                    all_columns = columns
                batch = cursor.fetchall()
                for row in batch:
                    row_dict = dict(zip(columns, row))
                    row_dict["_result_set"] = result_set_idx
                    all_rows.append(row_dict)
                result_set_idx += 1
            if not cursor.nextset():
                break

        data = {"rows": all_rows, "columns": all_columns}
        if result_set_idx > 1:
            data["result_set_count"] = result_set_idx
            log.info("Query returned %d rows across %d result sets",
                      len(all_rows), result_set_idx)
        else:
            log.debug(f"DEBUG: Query returned {len(all_rows)} row(s)")
        return data

    except pyodbc.Error as db_err:
        log.debug(f"DEBUG: pyodbc error: {db_err}")
        log.debug(f"DEBUG: SQL: {sql}")
        log.debug(f"DEBUG: Params: {params}")
        raise RuntimeError(f"SQL execution failed: {db_err}")
    except Exception as e:
        log.debug(f"DEBUG: Unexpected error: {e}")
        raise RuntimeError(f"SQL execution failed: {e}")
    finally:
        if conn:
            conn.close()
