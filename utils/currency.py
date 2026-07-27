"""
Company currency resolver.

Reads tblCompany.Country once (cached) and maps it to the display currency
symbol used in chatbot replies:
    India        → Rs
    Saudi Arabia → SAR

Anything else (or a DB failure) falls back to the default symbol so amounts
are never rendered without a currency.
"""
from db_pool import get_cursor
from utils.logger import log

_DEFAULT_CURRENCY = "Rs"

_COUNTRY_CURRENCY = {
    "india":        "Rs",
    "saudi arabia": "SAR",
}

_cached_currency: str | None = None


def get_company_currency() -> str:
    """Return the currency symbol for the company's country (cached)."""
    global _cached_currency
    if _cached_currency is not None:
        return _cached_currency
    try:
        with get_cursor() as cursor:
            cursor.execute("SELECT TOP 1 Country FROM tblCompany")
            row = cursor.fetchone()
        if row and row[0]:
            country = str(row[0]).strip().lower()
            _cached_currency = _COUNTRY_CURRENCY.get(country, _DEFAULT_CURRENCY)
            log.info("CURRENCY: country=%r → symbol=%r", country, _cached_currency)
            return _cached_currency
    except Exception as e:
        log.error("currency: get_company_currency failed: %s", e)
    _cached_currency = _DEFAULT_CURRENCY
    return _cached_currency
