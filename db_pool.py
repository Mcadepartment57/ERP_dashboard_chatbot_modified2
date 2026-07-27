"""
Centralized database connection pool using pyodbc's built-in pooling.
All modules should use get_connection() from here instead of creating their own connections.
"""
import pyodbc
from contextlib import contextmanager
from utils.logger import log
from config import (
    SQL_SERVER_CONNECTION_STRING,
    SQL_SERVER_REPORTING_CONNECTION_STRING,
    DB_POOL_TIMEOUT,
)

# Enable pyodbc's built-in connection pooling
pyodbc.pooling = True


class PoolExhaustedError(Exception):
    """Raised when the connection pool is exhausted and no connection is available."""
    pass


def get_connection(timeout: int = DB_POOL_TIMEOUT, purpose: str = "app") -> pyodbc.Connection:
    """
    Get a connection from the pool. Caller must close it when done.
    
    Args:
        timeout: Seconds to wait for a connection before raising PoolExhaustedError.
        
    Raises:
        PoolExhaustedError: If no connection is available within the timeout.
    """
    try:
        conn_str = (
            SQL_SERVER_REPORTING_CONNECTION_STRING
            if str(purpose or "").lower() in {"reporting", "readonly", "read_only"}
            else SQL_SERVER_CONNECTION_STRING
        )
        return pyodbc.connect(conn_str, timeout=timeout)
    except pyodbc.Error as e:
        error_str = str(e).lower()
        if "timeout" in error_str or "expired" in error_str:
            log.warning("Connection pool exhausted, timeout waiting for connection")
            raise PoolExhaustedError(
                "The system is currently handling many requests. Please try again in a few seconds."
            )
        raise


@contextmanager
def get_cursor(commit: bool = False, purpose: str = "app"):
    """
    Context manager for a database cursor.
    - commit=False (default): read-only queries, no commit
    - commit=True: write operations, auto-commit on success, rollback on error
    """
    conn = get_connection(purpose=purpose)
    cursor = conn.cursor()
    try:
        yield cursor
        if commit:
            conn.commit()
    except Exception as e:
        if commit:
            conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()
