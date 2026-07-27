"""
Error Mapper: Classifies raw SQL/ODBC errors into user-friendly messages.

Maps technical database errors (pyodbc, SQL Server) to actionable,
non-technical messages for end users.  Never expose raw ODBC codes,
driver names, or SQL syntax to the UI.
"""

import re
from dataclasses import dataclass, field
from typing import List, Tuple

from utils.logger import log
from utils.output_sanitizer import sanitize_text


@dataclass
class ClassifiedError:
    category: str
    raw_message: str
    user_message: str
    suggestions: List[str] = field(default_factory=list)
    is_retryable: bool = False


# ── Error pattern registry ──
# Each entry: (category, compiled_regex, user_message, suggestions, is_retryable)
# Order matters — first match wins.

_ERROR_PATTERNS: List[Tuple[str, re.Pattern, str, List[str], bool]] = [
    # Pool exhaustion
    (
        "POOL_EXHAUSTED",
        re.compile(r"pool exhausted|too many connections|system is currently handling many requests", re.I),
        "The system is currently handling many requests. Please try again in a few seconds.",
        ["Wait a few seconds and retry", "Try again when the system is less busy"],
        True,
    ),
    # Connection / infrastructure
    (
        "CONNECTION",
        re.compile(r"communication link|08S01|08001|connection .*(fail|timeout|refused|reset)", re.I),
        "I'm having trouble connecting to the database. Please try again in a moment.",
        ["Wait a few seconds and retry", "Contact your administrator if the issue persists"],
        False,
    ),
    # Query timeout
    (
        "TIMEOUT",
        re.compile(r"query timeout|HYT00|execution timeout|timed?\s*out", re.I),
        "That query is taking too long to process. Try narrowing your request — for example, add a specific date range or customer name.",
        ["Add a date range (e.g., 'this month', 'last 30 days')", "Ask about a specific customer or product", "Break into simpler questions"],
        False,
    ),
    # Invalid table / view
    (
        "INVALID_TABLE",
        re.compile(r"42S02|invalid object name|object.*not found", re.I),
        "I couldn't find the right data source for that question. Could you try rephrasing?",
        ["Try rephrasing with different terms", "Ask about sales, invoices, quotations, or customers"],
        True,
    ),
    # Invalid column
    (
        "INVALID_COLUMN",
        re.compile(r"invalid column|unknown column|column.*not found|multi-part identifier.*not.*bound|\b207\b", re.I),
        "Some data fields referenced in the query don't match the database. Please try asking in a different way.",
        ["Use different wording for the data you need", "Specify exactly what information you want"],
        True,
    ),
    # Ambiguous column
    (
        "AMBIGUOUS_COLUMN",
        re.compile(r"ambiguous column|\b209\b", re.I),
        "The query referenced an unclear field name. Try being more specific about what data you need.",
        ["Specify the table or context for the field", "Rephrase your question"],
        True,
    ),
    # Data type conversion
    (
        "CONVERSION",
        re.compile(r"conversion failed|cannot convert|type mismatch|\b245\b|\b241\b|operand type clash", re.I),
        "There was a data type mismatch in the query. If you're asking about dates, try specifying them clearly (e.g., 'January 2024' or 'last month').",
        ["Specify dates clearly (e.g., 'this month', 'January 2024')", "Try rephrasing your question"],
        True,
    ),
    # Division by zero
    (
        "DIVISION_BY_ZERO",
        re.compile(r"divide by zero|\b8134\b", re.I),
        "The calculation resulted in a division by zero. Try a different metric or time range.",
        ["Try a different time range with more data", "Ask about a different metric"],
        False,
    ),
    # Permission denied
    (
        "PERMISSION",
        re.compile(r"permission|denied|not authorized|\b229\b", re.I),
        "Access to that data is restricted. Please contact your administrator.",
        ["Contact your administrator for access"],
        False,
    ),
    # Syntax error
    (
        "SYNTAX",
        re.compile(r"incorrect syntax|syntax error|unexpected token|\b102\b", re.I),
        "There was an issue building the query. Could you rephrase your question?",
        ["Try simpler wording", "Break your question into smaller parts"],
        True,
    ),
    # GROUP BY error (from SQL Server)
    (
        "GROUP_BY",
        re.compile(r"not contained in.*aggregate|group by|8120", re.I),
        "There was a grouping issue in the query. Please try rephrasing.",
        ["Try rephrasing your question", "Specify exactly what you want to group by"],
        True,
    ),
    # Subquery / multiple values
    (
        "SUBQUERY",
        re.compile(r"subquery returned more than|scalar expression", re.I),
        "The query produced unexpected multiple results. Try being more specific.",
        ["Narrow your question to a specific item", "Add a date range or customer name"],
        True,
    ),
]

# Patterns that indicate the error message is already user-friendly (no ODBC codes)
_ALREADY_FRIENDLY = re.compile(
    r"^(I couldn't|I wasn't|Something went wrong|No data found|"
    r"Query failed to execute|Could not|Please try|"
    r"I'm having trouble|Access to that|There was)",
    re.I,
)


def classify_error(raw_error: str) -> ClassifiedError:
    """
    Classify a raw SQL/ODBC error string into a user-friendly category.

    Returns a ClassifiedError with category, user message, suggestions,
    and whether the error is worth retrying with LLM correction.
    """
    if not raw_error:
        return ClassifiedError(
            category="GENERIC",
            raw_message="",
            user_message="I hit a temporary issue while handling that request. Please try again.",
            suggestions=["Try rephrasing your question"],
            is_retryable=False,
        )

    error_str = str(raw_error)

    for category, pattern, user_msg, suggestions, retryable in _ERROR_PATTERNS:
        if pattern.search(error_str):
            log.debug("Error classified as %s: %s", category, error_str[:120])
            return ClassifiedError(
                category=category,
                raw_message=error_str,
                user_message=user_msg,
                suggestions=list(suggestions),
                is_retryable=retryable,
            )

    # Fallback
    log.debug("Error classified as GENERIC: %s", error_str[:120])
    return ClassifiedError(
        category="GENERIC",
        raw_message=error_str,
        user_message="I couldn't finish that query cleanly. Try adding the metric, date range, or entity.",
        suggestions=["Add the metric, date range, or entity", "Break the request into smaller parts"],
        is_retryable=True,
    )


def format_user_error(raw_error: str) -> str:
    """Convenience: classify and return just the user-facing message."""
    if not raw_error:
        return "I hit a temporary issue while handling that request. Please try again."

    # If the message is already user-friendly, pass it through
    if _ALREADY_FRIENDLY.match(raw_error.strip()):
        return sanitize_text(raw_error)

    return sanitize_text(classify_error(raw_error).user_message)


def format_pipeline_error(raw_error: str) -> str:
    """
    For pipeline errors that may already be partially friendly.

    Checks if error is already user-friendly; if so, passes through.
    Otherwise classifies and returns friendly message.
    """
    return format_user_error(raw_error)
