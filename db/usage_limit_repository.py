"""
Company-based token quota repository.
Table: tblusage_limit (company_id, user_id, limit_value, usage, ...)

The quota is company-wide: company_id = companycode from tblcompany, user_id = ''.

DDL (run once):
    CREATE TABLE tblusage_limit (
        id              INT          IDENTITY(1,1) PRIMARY KEY,
        company_id      VARCHAR(50)  NOT NULL DEFAULT '',
        user_id         VARCHAR(50)  NOT NULL DEFAULT '',
        limit_value     INT          NULL,
        usage           INT          NOT NULL DEFAULT 0,
        created_at      DATETIME     NOT NULL DEFAULT GETDATE(),
        last_usage_date DATETIME     NULL,
        last_reset_date DATETIME     NULL,
        CONSTRAINT uq_usage_limit UNIQUE (company_id, user_id)
    );

Insert one row per company:
    INSERT INTO tblusage_limit (company_id, user_id, limit_value)
    VALUES ((SELECT TOP 1 companycode FROM tblcompany), '', 1000);

Optional production audit columns (the code auto-detects them when present):
    ALTER TABLE tblusage_limit ADD
        last_provider      VARCHAR(50)  NULL,
        last_model         VARCHAR(100) NULL,
        last_request_id    VARCHAR(100) NULL,
        last_actor_user_id VARCHAR(100) NULL;
"""
from db_pool import get_cursor
from utils.logger import log, log_json
from config import QUOTA_FAIL_CLOSED, QUOTA_MIN_BUFFER, QUOTA_MISSING_ROW_POLICY

_cached_company_code: str | None = None
_cached_usage_columns: set[str] | None = None


def get_company_code() -> str:
    """
    Return companycode from tblcompany (cached after first call).
    Returns '' on error so quota falls through to unlimited.
    """
    global _cached_company_code
    if _cached_company_code is not None:
        return _cached_company_code
    try:
        with get_cursor() as cursor:
            cursor.execute("SELECT TOP 1 companycode FROM tblcompany")
            row = cursor.fetchone()
        if row and row[0]:
            _cached_company_code = str(row[0]).strip()
            log.info("QUOTA: company_code resolved → %r", _cached_company_code)
            return _cached_company_code
    except Exception as e:
        log.error("usage_limit: get_company_code failed: %s", e)
    return ''


def check_limit(user_id: str, company_id: str = '') -> dict:
    """
    Returns: {allowed, remaining, blocked}
    - No row         → allow (unlimited), remaining=None
    - limit_value IS NULL → allow (unlimited), remaining=None
    - usage >= limit_value → blocked=True
    - Fail open on DB error
    """
    try:
        with get_cursor() as cursor:
            # No NOLOCK — must read committed data for accurate enforcement
            cursor.execute(
                "SELECT limit_value, usage "
                "FROM   tblusage_limit "
                "WHERE  company_id = ? AND user_id = ?",
                company_id, user_id,
            )
            row = cursor.fetchone()

        if not row:
            if QUOTA_MISSING_ROW_POLICY == "block":
                log.warning(
                    "QUOTA check_limit: no row found (company=%r user=%r) -> blocked by policy",
                    company_id,
                    user_id,
                )
                return {"allowed": False, "remaining": 0, "blocked": True, "reason": "quota_row_missing"}
            log.info("QUOTA check_limit: no row found (company=%r user=%r) → unlimited", company_id, user_id)
            return {"allowed": True, "remaining": None, "blocked": False}

        limit_value, usage = row[0], row[1]
        log.info("QUOTA check_limit: company=%r user=%r limit=%s usage=%s", company_id, user_id, limit_value, usage)

        if limit_value is None:
            return {"allowed": True, "remaining": None, "blocked": False}

        remaining = limit_value - usage
        # Block when already over OR when remaining < safety buffer
        if remaining <= QUOTA_MIN_BUFFER:
            return {"allowed": False, "remaining": max(0, remaining), "blocked": True}

        return {"allowed": True, "remaining": remaining, "blocked": False}

    except Exception as e:
        log.error("usage_limit: check_limit failed (company=%s): %s", company_id, e)
        if QUOTA_FAIL_CLOSED:
            return {"allowed": False, "remaining": 0, "blocked": True, "reason": "quota_check_failed"}
        return {"allowed": True, "remaining": None, "blocked": False}


def _usage_limit_columns() -> set[str]:
    """Return columns present in tblusage_limit so deployments can opt into richer audit columns."""
    global _cached_usage_columns
    if _cached_usage_columns is not None:
        return _cached_usage_columns
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT LOWER(COLUMN_NAME) "
                "FROM INFORMATION_SCHEMA.COLUMNS "
                "WHERE TABLE_NAME = 'tblusage_limit'"
            )
            _cached_usage_columns = {str(row[0]).lower() for row in cursor.fetchall()}
    except Exception as exc:
        log.warning("usage_limit: column introspection failed: %s", exc)
        _cached_usage_columns = set()
    return _cached_usage_columns


def add_usage(
    user_id: str,
    tokens: int,
    company_id: str = '',
    *,
    provider: str = '',
    model: str = '',
    request_id: str = '',
    actor_user_id: str = '',
) -> dict:
    """
    Increment usage by `tokens`.

    ``recorded`` explicitly tells callers whether the UPDATE committed. This
    lets request-level reconciliation retry transient failures instead of
    treating an unsuccessful write as charged usage.
    """
    try:
        columns = _usage_limit_columns()
        set_parts = ["usage = usage + ?", "last_usage_date = GETDATE()"]
        params = [tokens]

        optional_values = {
            "last_provider": provider,
            "last_model": model,
            "last_request_id": request_id,
            "last_actor_user_id": actor_user_id,
        }
        for col, value in optional_values.items():
            if col in columns and value not in (None, ""):
                set_parts.append(f"{col} = ?")
                params.append(str(value)[:255])

        params.extend([company_id, user_id])

        with get_cursor(commit=True) as cursor:
            cursor.execute(
                "UPDATE tblusage_limit "
                f"SET    {', '.join(set_parts)} "
                "OUTPUT INSERTED.limit_value, INSERTED.usage "
                "WHERE  company_id = ? AND user_id = ?",
                *params,
            )
            row = cursor.fetchone()

        if not row:
            log.info(
                "usage_limit: no quota row matched company=%r quota_user=%r actor_user=%r",
                company_id, user_id, actor_user_id,
            )
            return {"remaining": None, "blocked": False, "recorded": False}

        limit_value, usage = row[0], row[1]

        if limit_value is None:
            result = {
                "remaining": None,
                "blocked": False,
                "recorded": True,
            }
            log_json(
                "quota_usage_added",
                company_id=company_id,
                quota_user_id=user_id,
                actor_user_id=actor_user_id,
                provider=provider,
                model=model,
                request_id=request_id,
                tokens=tokens,
                remaining=None,
                blocked=False,
            )
            return result

        remaining = limit_value - usage
        result = {
            "remaining": max(0, remaining),
            "blocked": remaining < 0,
            "recorded": True,
        }
        log_json(
            "quota_usage_added",
            company_id=company_id,
            quota_user_id=user_id,
            actor_user_id=actor_user_id,
            provider=provider,
            model=model,
            request_id=request_id,
            tokens=tokens,
            remaining=result["remaining"],
            blocked=result["blocked"],
        )
        return result

    except Exception as e:
        log.error("usage_limit: add_usage failed (company=%s user=%s tokens=%d): %s", company_id, user_id, tokens, e)
        if QUOTA_FAIL_CLOSED:
            return {
                "remaining": 0,
                "blocked": True,
                "recorded": False,
                "reason": "quota_charge_failed",
            }
        return {
            "remaining": None,
            "blocked": False,
            "recorded": False,
            "reason": "quota_charge_failed",
        }


def reset_all_usage() -> int:
    """
    Reset usage=0 for ALL rows and stamp last_reset_date.
    Called by APScheduler on the configured schedule.
    Returns the number of rows updated.
    """
    with get_cursor(commit=True) as cursor:
        cursor.execute(
            "UPDATE tblusage_limit "
            "SET    usage           = 0, "
            "       last_reset_date = GETDATE()"
        )
        count = cursor.rowcount
    log.info("usage_limit: reset %d row(s)", count)
    return count
