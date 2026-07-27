import json
import logging
import re
import sys


_SECRET_PATTERNS = (
    # ODBC / connection string secrets.
    (re.compile(r"(?i)(\bPWD\s*=\s*)[^;,\s]+"), r"\1***"),
    (re.compile(r"(?i)(\bPassword\s*=\s*)[^;,\s]+"), r"\1***"),
    # JSON / key-value style secrets.
    (re.compile(r"(?i)(api[_-]?key['\"]?\s*[:=]\s*['\"]?)[^'\"\s,}]+"), r"\1***"),
    (re.compile(r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?Bearer\s+)[^'\"\s,}]+"), r"\1***"),
    (re.compile(r"(?i)(SQL_SERVER_PWD\s*=\s*)[^;\s]+"), r"\1***"),
    # Common provider key prefixes.
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,})\b"), "***"),
    (re.compile(r"\b(gsk_[A-Za-z0-9_\-]{12,})\b"), "***"),
)


def redact_sensitive(value) -> str:
    """Return a log-safe string with common secrets redacted."""
    text = str(value)
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        return redact_sensitive(rendered)


def setup_logger(name: str = "erp") -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger  # Prevent duplicate handlers

    logger.setLevel(logging.INFO)

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)

    formatter = RedactingFormatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    handler.setFormatter(formatter)

    logger.addHandler(handler)
    logger.propagate = False

    return logger


log = setup_logger()

_SUPPRESSED_TRACE_EVENTS = {
    "agent_node_start",
    "agent_node_end",
}


def log_json(event: str, **fields) -> None:
    """Emit one structured JSON log line for production tracing."""
    if event in _SUPPRESSED_TRACE_EVENTS:
        return
    payload = {"event": event}
    payload.update(fields)
    try:
        log.info("TRACE_JSON %s", json.dumps(payload, default=str, ensure_ascii=False))
    except Exception:
        log.info("TRACE_JSON %s", redact_sensitive(payload))
