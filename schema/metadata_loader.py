import hashlib
import json
import os
from typing import Dict, List, Any, Optional
from config import METADATA_FILE, SCHEMA_FINGERPRINT_FILE


def load_metadata() -> List[Dict[str, Any]]:
    """Load metadata.json and return the list of table metadata entries."""
    if not os.path.exists(METADATA_FILE):
        raise FileNotFoundError(
            f"{METADATA_FILE} not found. Run index_schema.py first."
        )
    with open(METADATA_FILE, "r") as f:
        return json.load(f)


def build_semantic_column_map(all_metadata: List[Dict]) -> Dict[str, Dict[str, List[str]]]:
    """
    Build semantic category -> columns mapping for each table.
    Categories: date, amount, balance, quantity, id, name, status, month, year, day

    Extended (Phase 1): also classifies aggregatable vs never-aggregate columns
    based on dtype and naming patterns. The result feeds into SchemaRegistry and
    index_schema.py for auto-annotation of new tables.
    """
    semantic_categories = {
        "date": ["date", "time", "created", "modified", "updated", "due", "start", "end"],
        "amount": ["amount", "total", "price", "cost", "value", "sum", "grand", "net", "gross"],
        "balance": [
            "balance", "due", "outstanding", "owed", "receivable", "payable",
            "pending", "unpaid", "remaining", "arrears", "dues",
        ],
        "quantity": ["qty", "quantity", "count", "number", "num"],
        "month": ["month", "mon"],
        "year": ["year", "yr"],
        "day": ["day"],
        "id": [
            "id", "key", "code", "number", "invoiceno", "invoice",
            "bill", "order", "supplierinvoiceno",
        ],
        "name": ["name", "title", "description", "desc"],
        "status": ["status", "state", "flag"],
    }

    print("Building semantic column mappings...")
    semantic_map: Dict[str, Dict[str, List[str]]] = {}

    for entry in all_metadata:
        table = entry["table"].upper()
        semantic_map[table] = {}

        # Handle both old string format and new dict format for columns
        raw_cols = entry.get("columns", [])
        col_entries = []
        for c in raw_cols:
            if isinstance(c, str):
                name = c.split(" (")[0].strip()
                dtype = c.split("(")[-1].rstrip(")").strip() if "(" in c else "unknown"
                col_entries.append({"name": name, "dtype": dtype})
            elif isinstance(c, dict):
                col_entries.append({"name": c.get("name", ""), "dtype": c.get("dtype", "unknown")})

        columns = [e["name"] for e in col_entries]
        column_types = {e["name"]: e["dtype"].upper() for e in col_entries}

        for category, indicators in semantic_categories.items():
            semantic_map[table][category] = []
            for col in columns:
                col_lower = col.lower()
                col_type = column_types.get(col, "").upper()

                if any(ind in col_lower for ind in indicators):
                    semantic_map[table][category].append(col)
                    continue
                if category == "date" and any(
                    dt in col_type for dt in ["DATE", "DATETIME", "TIMESTAMP"]
                ):
                    semantic_map[table][category].append(col)
                    continue
                if category == "amount" and any(
                    mt in col_type for mt in ["MONEY", "DECIMAL", "NUMERIC", "FLOAT"]
                ):
                    if any(w in col_lower for w in ["amount", "total", "price", "cost", "value"]):
                        semantic_map[table][category].append(col)

    return semantic_map


def infer_aggregatable_columns(col_name: str, col_dtype: str) -> bool:
    """
    Phase 1 helper: deterministically decide if SUM/AVG makes business sense
    for a column based on its name and dtype.

    Returns True for monetary, quantity, and percentage columns.
    Returns False for ID/code/name columns even if they are numeric.
    """
    dtype_upper = col_dtype.upper()
    name_lower = col_name.lower()

    # Never aggregate these — they are identifiers or labels
    never_agg_patterns = [
        "id", "no", "code", "key", "number", "ref", "flag",
        "name", "desc", "type", "status", "phone", "email",
        "address", "postal", "zip",
    ]
    if any(name_lower.endswith(p) or name_lower == p for p in never_agg_patterns):
        return False

    # Aggregatable if numeric dtype AND has an amount/quantity semantic
    numeric_types = {"MONEY", "DECIMAL", "NUMERIC", "FLOAT", "INT", "BIGINT"}
    agg_signals = [
        "amount", "total", "price", "cost", "value", "sum", "net", "gross",
        "qty", "quantity", "count", "balance", "due", "outstanding",
        "tax", "vat", "discount", "rate", "revenue", "profit",
    ]
    if any(dt in dtype_upper for dt in numeric_types):
        if any(sig in name_lower for sig in agg_signals):
            return True

    return False


def infer_primary_filter(col_name: str, col_dtype: str) -> bool:
    """
    Phase 1 helper: decide if this column is commonly used in WHERE clauses.
    """
    name_lower = col_name.lower()
    filter_signals = [
        "date", "name", "code", "type", "status", "flag",
        "customer", "salesman", "product", "location", "region",
    ]
    return any(sig in name_lower for sig in filter_signals)


# ── Phase 6: Schema Fingerprinting ────────────────────────────────────────────

def compute_schema_hash(cursor) -> str:
    """
    Compute an MD5 hash of the current SQL Server INFORMATION_SCHEMA.COLUMNS
    for all views. Used to detect schema changes since the last run of index_schema.py.

    Returns a hex digest string. Call this at startup and compare to stored hash.
    """
    try:
        cursor.execute("""
            SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, CHARACTER_MAXIMUM_LENGTH,
                   IS_NULLABLE, ORDINAL_POSITION
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_NAME IN (
                SELECT TABLE_NAME FROM INFORMATION_SCHEMA.TABLES WHERE TABLE_TYPE = 'VIEW'
            )
            ORDER BY TABLE_NAME, ORDINAL_POSITION
        """)
        rows = cursor.fetchall()
        # Build a stable string representation
        content = "|".join(
            f"{r[0]}.{r[1]}.{r[2]}" for r in rows
        )
        return hashlib.md5(content.encode("utf-8")).hexdigest()
    except Exception as exc:
        print(f"[schema_hash] Warning: could not compute hash: {exc}")
        return ""


def load_stored_schema_hash() -> Optional[str]:
    """Load the previously stored schema hash from SCHEMA_FINGERPRINT_FILE."""
    try:
        if os.path.exists(SCHEMA_FINGERPRINT_FILE):
            with open(SCHEMA_FINGERPRINT_FILE, "r") as f:
                data = json.load(f)
            return data.get("hash")
    except Exception:
        pass
    return None


def save_schema_hash(hash_value: str) -> None:
    """Persist the current schema hash to SCHEMA_FINGERPRINT_FILE."""
    try:
        os.makedirs(os.path.dirname(SCHEMA_FINGERPRINT_FILE), exist_ok=True)
        with open(SCHEMA_FINGERPRINT_FILE, "w") as f:
            json.dump({"hash": hash_value, "updated_at": __import__("datetime").datetime.utcnow().isoformat()}, f, indent=2)
    except Exception as exc:
        print(f"[schema_hash] Warning: could not save hash: {exc}")


def schema_has_changed(cursor) -> bool:
    """
    Phase 6: Compare current DB schema hash to stored hash.
    Returns True if schema has changed (or if no stored hash exists).
    Triggers a silent background run of index_schema.py when True.
    """
    current = compute_schema_hash(cursor)
    if not current:
        return False  # Can't compute hash — assume no change
    stored = load_stored_schema_hash()
    return current != stored
