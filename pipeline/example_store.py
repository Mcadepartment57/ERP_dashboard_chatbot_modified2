"""
Example Store — stripped to active components only.

sql_examples.json has been removed; few-shot examples are no longer used.
This module is kept because two things are still imported by other files:
  - RANKING_PATTERNS  (nl2sql_pipeline.py — gates entity extraction)
  - ExampleStore.detect_category  (app.py, agents/presenter.py — intent logging)
"""

import re
from typing import List, Dict


# Ranking patterns reused by nl2sql_pipeline to gate entity extraction on ranking queries.
RANKING_PATTERNS = [
    r"\btop\b(?!\s+of\b)", r"\bbottom\s+\d+", r"\bhighest\b", r"\blowest\b",
    r"\bbest\b", r"\bworst\b", r"\bmost\b", r"\bleast\b",
    r"\b(?:1st|2nd|3rd|\d+th)\b", r"\bfirst\b", r"\bsecond\b", r"\bthird\b",
    r"\branking\b", r"\bno\s*1\b",
]

# Category detection patterns (order matters — first match wins)
_CATEGORY_PATTERNS = {
    "comparison": [
        r"\bcompare\b", r"\bvs\.?\b", r"\bversus\b", r"\bagainst\b",
        r"\bdifference\b", r"\bcompared\b",
    ],
    "trend": [
        r"\btrend\b", r"\bmonthly\b", r"\bweekly\b", r"\bdaily\b",
        r"\bover time\b", r"\bmonth by month\b", r"\bweek by week\b",
        r"\bday by day\b", r"\bgrowth\b",
    ],
    "ranking": RANKING_PATTERNS,
    "lookup": [
        r"\bdetails?\s+of\b", r"\binfo(?:rmation)?\s+(?:of|about|for)\b",
        r"\bbalance\s+(?:of|for)\b", r"\binvoice\s+\d+",
        r"\boutstanding\b", r"\breceivable\b", r"\bpending\b",
    ],
    "listing": [
        r"\blist\b", r"\bshow\s+(?:all|me)\b", r"\bdisplay\b",
        r"\binvoices?\s+(?:of|for)\b", r"\bproducts?\s+(?:of|for|sold)\b",
    ],
    "filtering": [
        r"\babove\b", r"\bbelow\b", r"\bgreater\b", r"\bless\b",
        r"\bbetween\b", r"\bfrom\b.*\bto\b", r"\bwhere\b",
        r"\bin\s+\w+", r"\bmore\s+than\b", r"\bless\s+than\b",
    ],
    "aggregation": [
        r"\btotal\b", r"\bsum\b", r"\baverage\b", r"\bavg\b",
        r"\bcount\b", r"\bhow\s+many\b", r"\bsales\b", r"\brevenue\b",
        r"\bamount\b",
    ],
}


class ExampleStore:
    """
    Stub ExampleStore — few-shot examples removed (no sql_examples.json).
    Kept for interface compatibility; select_examples always returns [].
    detect_category is still used for intent logging in app.py and presenter.py.
    """

    def __init__(self, examples_path: str = None, embedding_model=None):
        self.examples: List[Dict] = []
        self.by_category: Dict[str, List[Dict]] = {}

    def select_examples(
        self,
        query: str,
        selected_tables: List[str] = None,
        max_examples: int = 5,
    ) -> List[Dict]:
        return []

    def format_examples(self, examples: List[Dict]) -> str:
        return ""

    def detect_category(self, query: str) -> str:
        """Detect the query category using regex patterns."""
        query_lower = query.lower()
        for category, patterns in _CATEGORY_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    return category
        return "aggregation"
