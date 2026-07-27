"""
One-time utility: connect to SQL Server, read schema info, and generate metadata.json.
Run this script whenever your DB schema changes (new columns/views added).

Phase 1 Update: Now generates enriched metadata with:
- business_purpose, grain, common_queries, business_terms (table-level)
- semantic_meaning, business_alias, is_aggregatable, is_primary_filter, example_values (column-level)

Usage: python index_schema.py
"""
import pyodbc
import json
import os
from difflib import get_close_matches
from typing import Dict, List, Any, Optional

from config import SQL_SERVER_CONNECTION_STRING, SCHEMA_AUTO_ANNOTATE, SCHEMA_ANNOTATION_MODEL

# Try to import for LLM-based annotation
try:
    from openai import OpenAI
    _LLM_AVAILABLE = True
except ImportError:
    _LLM_AVAILABLE = False

# Define BUSINESS_DICT with updated descriptions and master table
BUSINESS_DICT = {
    "vw_AgedReceivable": {
        "description": "View storing aged receivable data",
        "columns": {
            "CustomerCode": "Unique code for the customer",
            "CustomerName": "Name of the customer",
            "ReceiptNo": "Receipt number",
            "ReceiptDate": "Date of receipt",
            "ReceiptAmount": "Amount received",
            "Total": "Total amount"
        },
        "synonyms": {
            "CustomerCode": ["customer id", "client code"],
            "CustomerName": ["customer name", "client name"],
            "ReceiptNo": ["receipt number", "invoice number"],
            "ReceiptDate": ["receipt date", "payment date"],
            "ReceiptAmount": ["amount received", "payment amount"],
            "Total": ["total amount", "grand total"]
        },
        "table_synonyms": ["aged receivables", "outstanding payments"],
        "priority": 200
    },
    "vw_DocReminder": {
        "description": "View storing document reminder details",
        "columns": {
            "CustomerCode": "Unique code for the customer",
            "CustomerName": "Name of the customer",
            "ReceiptNo": "Receipt number",
            "ReceiptDate": "Date of receipt",
            "ReceiptAmount": "Amount received",
            "Total": "Total amount"
        },
        "synonyms": {
            "CustomerCode": ["customer id", "client code"],
            "CustomerName": ["customer name", "client name"],
            "ReceiptNo": ["receipt number", "invoice number"],
            "ReceiptDate": ["receipt date", "payment date"],
            "ReceiptAmount": ["amount received", "payment amount"],
            "Total": ["total amount", "grand total"]
        },
        "table_synonyms": ["document reminders", "payment reminders"],
        "priority": 180
    },
    "vw_Ledger": {
        "description": "View storing ledger transaction details",
        "columns": {},
        "synonyms": {},
        "table_synonyms": ["ledger", "accounts ledger"],
        "priority": 180
    },
    "V_SLIN01": {
        "description": "View storing sales transaction details",
        "columns": {},
        "synonyms": {},
        "table_synonyms": ["SLIN01", "transaction log", "sales"],
        "priority": 180
    },
    "vw_TaskReminder": {
        "description": "View storing task reminder details",
        "columns": {},
        "synonyms": {},
        "table_synonyms": ["task reminders", "task alerts"],
        "priority": 180
    },
    "vw_TotalCollection": {
        "description": "View storing total collection data",
        "columns": {},
        "synonyms": {},
        "table_synonyms": ["total collections", "payment totals"],
        "priority": 180
    },
    "View_1": {
        "description": "View storing additional data",
        "columns": {},
        "synonyms": {},
        "table_synonyms": ["view1", "additional view"],
        "priority": 180
    }
}


def get_table_columns(cursor, table_name: str) -> List[str]:
    """Fetch column names and data types for a given table."""
    try:
        cursor.execute("""
            SELECT COLUMN_NAME, DATA_TYPE
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_NAME = ?
        """, (table_name,))
        columns = [f"{row.COLUMN_NAME} ({row.DATA_TYPE})" for row in cursor.fetchall()]
        if not columns:
            print(f"Warning: No columns found for table {table_name}")
        return columns
    except Exception as e:
        print(f"Error fetching columns for {table_name}: {str(e)}")
        return []


def generate_synonyms(column: str, table: str, data_type: str = "") -> List[str]:
    """Generate synonyms for a column based on its name and data type."""
    if table == "V_InvoiceHeader":
        tax_synonyms = {
            "GST Percentage": ["gst percent", "gst rate", "cgst", "sgst", "igst"],
            "GST Amount": ["gst", "gst amount", "gst value", "gst tax", "cgst amount", "sgst amount"],
            "VAT Percentage": ["vat percent", "vat percentage", "vat rate"],
            "VAT Amount": ["vat", "vat amount", "vat value", "vat tax"],
        }
        if column in tax_synonyms:
            return tax_synonyms[column]

    base_synonyms = {
        "CustomerCode": ["customer id", "client code", "partner id"],
        "CustomerName": ["customer name", "client name", "company name"],
        "ReceiptNo": ["receipt number", "invoice number", "bill number"],
        "ReceiptDate": ["receipt date", "payment date", "issue date"],
        "ReceiptAmount": ["amount received", "payment amount", "total paid"],
        "Total": ["total amount", "grand total", "sum"]
    }
    type_synonyms = {
        "varchar": ["text", "string"],
        "nvarchar": ["text", "string"],
        "int": ["number", "id", "count"],
        "bigint": ["number", "id", "count"],
        "decimal": ["amount", "total", "price"],
        "numeric": ["amount", "total", "price"],
        "date": ["date", "day"],
        "datetime": ["date", "time", "timestamp"],
        "timestamp": ["date", "time", "timestamp"]
    }
    table_specific = BUSINESS_DICT.get(table, {}).get("synonyms", {})
    synonyms = table_specific.get(column, base_synonyms.get(column, []))
    if not synonyms and data_type:
        data_type = data_type.lower()
        synonyms = type_synonyms.get(data_type, [])
        col_lower = column.lower()
        if "id" in col_lower or "code" in col_lower or "key" in col_lower:
            synonyms.extend(["identifier", "key", "id"])
        if "name" in col_lower or "desc" in col_lower:
            synonyms.extend(["name", "description"])
        if "date" in col_lower or "time" in col_lower:
            synonyms.extend(["date", "timestamp"])
        if "amount" in col_lower or "total" in col_lower:
            synonyms.extend(["amount", "total"])
    return list(set(synonyms))


def get_table_synonyms(table: str) -> List[str]:
    """Get synonyms for a table, with fallback for non-BUSINESS_DICT tables."""
    table_synonyms = BUSINESS_DICT.get(table, {}).get("table_synonyms", [])
    if not table_synonyms:
        table_lower = table.lower()
        table_synonyms = [table_lower]
        if "agedreceivable" in table_lower:
            table_synonyms.extend(["aged receivables", "outstanding payments"])
        if "docreminder" in table_lower:
            table_synonyms.extend(["document reminders", "payment reminders"])
        if "ledger" in table_lower:
            table_synonyms.extend(["ledger", "accounts ledger"])
        if "slin01" in table_lower:
            table_synonyms.extend(["SLIN01", "transaction log"])
        if "taskreminder" in table_lower:
            table_synonyms.extend(["task reminders", "task alerts"])
        if "totalcollection" in table_lower:
            table_synonyms.extend(["total collections", "payment totals"])
    return list(set(table_synonyms))


def get_column_descriptions(table: str) -> Dict[str, str]:
    """Get column descriptions, with fallback for non-BUSINESS_DICT tables."""
    descriptions = dict(BUSINESS_DICT.get(table, {}).get("columns", {}))
    if table == "V_InvoiceHeader":
        descriptions.update({
            "GST Percentage": "GST percentage for Indian companies. Country-conditioned varchar field; empty for non-India. Use CONVERT with NULLIF for numeric operations.",
            "GST Amount": "GST amount for Indian companies. Country-conditioned varchar field; empty for non-India. Use CONVERT with NULLIF for arithmetic or aggregation.",
            "VAT Percentage": "VAT percentage for non-Indian companies. Country-conditioned varchar field; empty for India. Use CONVERT with NULLIF for numeric operations.",
            "VAT Amount": "VAT amount for non-Indian companies. Country-conditioned varchar field; empty for India. Use CONVERT with NULLIF for arithmetic or aggregation.",
        })
    if not descriptions:
        columns = BUSINESS_DICT.get(table, {}).get("columns", {})
        descriptions = {col: f"Column {col} in {table}" for col in columns}
    return descriptions


def get_table_description(table: str) -> str:
    """Get table description, with fallback for non-BUSINESS_DICT tables."""
    description = BUSINESS_DICT.get(table, {}).get("description", f"View {table}")
    if description == f"View {table}":
        table_lower = table.lower()
        if "agedreceivable" in table_lower:
            description = "Stores aged receivable data"
        elif "docreminder" in table_lower:
            description = "Stores document reminder details"
        elif "ledger" in table_lower:
            description = "Stores ledger transaction details"
        elif "slin01" in table_lower:
            description = "Stores SLIN01 transaction details"
        elif "taskreminder" in table_lower:
            description = "Stores task reminder details"
        elif "totalcollection" in table_lower:
            description = "Stores total collection data"
    return description


# ============================================================================
# PHASE 1 ENRICHMENT FUNCTIONS
# ============================================================================

def infer_aggregatable(col_name: str, dtype: str) -> bool:
    """Determine if a column can be aggregated (SUM/AVG makes sense for numeric, GROUP BY for date/time)."""
    col_lower = col_name.lower()
    dtype_upper = dtype.upper()

    # Country-conditioned invoice tax fields are varchar in the view but are
    # numerically aggregatable through CONVERT with NULLIF.
    if col_lower in {"gst amount", "vat amount"}:
        return True

    # Date/time columns can be used in GROUP BY - treat as aggregatable (not NEVER)
    date_time_types = {"DATE", "DATETIME", "DATETIME2", "TIME", "TIMESTAMP"}
    if any(dt in dtype_upper for dt in date_time_types):
        return True  # Date columns can be aggregated (COUNT, GROUP BY)

    # ID/Code columns should NEVER be aggregated (use word boundaries to avoid false matches)
    never_agg_suffixes = ["_id", "_no", "_code", "_key", "_ref", "id", "code", "key", "ref",
                         "_name", "_desc", "phone", "email", "address", "postal", "zip"]
    for suffix in never_agg_suffixes:
        if col_lower.endswith(suffix) or col_lower == suffix:
            return False

    numeric_types = {"MONEY", "DECIMAL", "NUMERIC", "FLOAT", "INT", "BIGINT"}
    agg_signals = ["amount", "total", "price", "cost", "value", "sum", "net", "gross",
                   "qty", "quantity", "count", "balance", "due", "outstanding",
                   "tax", "vat", "discount", "rate", "revenue", "profit"]

    if any(dt in dtype_upper for dt in numeric_types):
        if any(sig in col_lower for sig in agg_signals):
            return True
    return False


def infer_primary_filter(col_name: str) -> bool:
    """Determine if a column is commonly used in WHERE clauses."""
    col_lower = col_name.lower()
    filter_signals = ["date", "name", "code", "type", "status", "flag",
                     "customer", "salesman", "product", "location", "region"]
    return any(sig in col_lower for sig in filter_signals)


def generate_grain(table: str) -> str:
    """Infer the row grain from table name."""
    table_lower = table.lower()
    if "header" in table_lower:
        return "One row per document header"
    if "detail" in table_lower:
        return "One row per line item"
    if "aged" in table_lower:
        return "One row per customer-period combination"
    if "ledger" in table_lower:
        return "One row per transaction"
    return "One row per record"


def generate_business_purpose(table: str, description: str) -> str:
    """Generate business_purpose from table description."""
    desc = description or ""
    if table == "V_InvoiceHeader":
        return (
            "Contains finalized sales invoices. One row per invoice. "
            "India populates GST fields and leaves VAT fields empty; non-India "
            "populates VAT fields and leaves GST fields empty. Tax fields are "
            "varchar and require CONVERT with NULLIF for arithmetic."
        )
    if "invoice" in table.lower():
        return "Contains finalized sales invoices. One row per invoice."
    if "quotation" in table.lower():
        return "Contains sales quotations proposals. One row per quotation."
    if "inquiry" in table.lower():
        return "Contains sales inquiries/leads. One row per inquiry."
    if "return" in table.lower():
        return "Contains sales return/credit note records. One row per return."
    if "detail" in table.lower():
        return "Contains line-item details for documents. One row per line."
    if "aged" in table.lower():
        return "Contains aged receivable/payable analysis by period."
    if desc:
        return desc[:100] + "..." if len(desc) > 100 else desc
    return f"View containing {table.lower().replace('v_', '').replace('vw_', '')} data."


def get_common_queries(table: str) -> List[str]:
    """Generate common query types for this table."""
    table_lower = table.lower()
    if "invoice" in table_lower:
        return ["total revenue", "customer balance", "sales by period", "pending invoices"]
    if "quotation" in table_lower:
        return ["pending quotations", "conversion rate", "quotation value"]
    if "inquiry" in table_lower:
        return ["total inquiries", "inquiry conversion", "lead sources"]
    if "return" in table_lower:
        return ["return amounts", "return reasons", "credit notes"]
    if "detail" in table_lower:
        return ["product sales", "quantity sold", "line item analysis"]
    return ["list records", "count records", "filter by status"]


# Metric disambiguation rules — preserved from manual metadata edits
KNOWN_METRIC_DISAMBIGUATION = {
    "V_SLRETURN_HEAD": {
        "total": {"context": "sales return amount (reversed sale)", "prefer_when": ["return", "returned", "refund", "credit note"]},
        "amount": {"context": "sales return amount", "prefer_when": ["return", "refund"]},
        "price": {"context": "sales return amount", "prefer_when": ["return"]},
    },
    "V_InquiryHeader": {
        "total": {"context": "inquiry-stage estimate (no commitment)", "prefer_when": ["inquiry", "enquiry", "lead", "request"]},
        "amount": {"context": "inquiry-stage estimate", "prefer_when": ["inquiry", "enquiry", "lead"]},
        "price": {"context": "inquiry-stage estimate", "prefer_when": ["inquiry", "enquiry"]},
    },
    "V_QuotationHeader": {
        "total": {"context": "quoted (proposed) amount, not yet invoiced", "prefer_when": ["quotation", "quote", "proposal", "quoted"]},
        "amount": {"context": "quoted (proposed) amount", "prefer_when": ["quotation", "quote", "proposal"]},
        "price": {"context": "quoted price", "prefer_when": ["quotation", "quote"]},
    },
    "V_InvoiceHeader": {
        "total": {"context": "final invoiced/billed amount", "prefer_when": ["invoice", "billing", "billed", "sales", "revenue", "sold"]},
        "amount": {"context": "final invoiced amount", "prefer_when": ["invoice", "billed", "revenue", "sales"]},
        "price": {"context": "final invoiced amount", "prefer_when": ["invoice", "billed"]},
        "gst": {"context": "GST tax amount/percentage for Indian invoices", "prefer_when": ["gst", "cgst", "sgst", "igst", "india", "indian"]},
        "vat": {"context": "VAT tax amount/percentage for non-Indian invoices", "prefer_when": ["vat", "value added tax", "europe", "uk", "uae"]},
    },
    "V_CustomerJournalTransactions": {
        "balance": {"context": "customer account balance — use MAX() not SUM() because [Customer Balance] repeats per row", "prefer_when": ["balance", "outstanding", "customer balance", "due", "receivable"]},
        "amount": {"context": "debit or credit line amount — use SUM() for per-row amounts", "prefer_when": ["debit", "credit", "journal", "voucher", "transaction"]},
    },
}


# Known business terms for ERP system
KNOWN_BUSINESS_TERMS = {
    "V_InvoiceHeader": {
        "outstanding": "[Pending Amount]",
        "overdue": "[Due Date] < GETDATE() AND [Pending Amount] > 0",
        "revenue": "SUM([Net Total])",
        "gst": "[GST Amount]",
        "gst amount": "[GST Amount]",
        "gst rate": "[GST Percentage]",
        "vat": "[VAT Amount]",
        "vat amount": "[VAT Amount]",
        "vat rate": "[VAT Percentage]",
        "sales excluding gst": "SUM(CONVERT(DECIMAL(18,2), [Net Total]) - COALESCE(CONVERT(DECIMAL(18,2), NULLIF([GST Amount], '')), 0))",
        "sales excluding vat": "SUM(CONVERT(DECIMAL(18,2), [Net Total]) - COALESCE(CONVERT(DECIMAL(18,2), NULLIF([VAT Amount], '')), 0))",
    },
    "V_InvoiceDetail": {
        "product revenue": "SUM([Invoice Line Net Total])",
        "quantity sold": "SUM([Invoice Qty])",
    },
    "V_CustomerJournalTransactions": {
        "balance": "MAX([Customer Balance])",
        "customer balance": "MAX([Customer Balance])",
        "outstanding": "MAX([Customer Balance])",
        "debit balance": "MAX([Debit Balance])",
        "credit balance": "MAX([Credit Balance])",
        "debit amount": "SUM([Debit Amount])",
        "credit amount": "SUM([Credit Amount])",
        "net movement": "SUM([Debit Amount]) - SUM([Credit Amount])",
    },
}


def get_business_terms(table: str) -> Dict[str, str]:
    """Get business term definitions for this table."""
    return KNOWN_BUSINESS_TERMS.get(table, {})


# ============================================================================
# BACKWARD COMPATIBILITY: Generate column_roles structure
# ============================================================================

def find_column_by_keywords(columns: List[str], keywords: List[str]) -> str:
    """Find a column name that matches keywords in priority order (first keyword wins across all columns)."""
    for kw in keywords:
        kw_lower = kw.lower()
        for col in columns:
            if kw_lower in col.lower():
                return col
    return ""


def generate_column_roles(table: str, columns: List[str]) -> Dict[str, Any]:
    """Generate column_roles structure for backward compatibility."""
    col_names = [c.split(' (')[0] for c in columns]
    
    # Find entity columns
    entity_columns = {
        "customer": find_column_by_keywords(col_names, ["customer name", "customer"]),
        "product": find_column_by_keywords(col_names, ["product name"]),
        "salesman": find_column_by_keywords(col_names, ["salesman"]),
        "location": find_column_by_keywords(col_names, ["location name"]),
    }
    # Remove empty entries
    entity_columns = {k: v for k, v in entity_columns.items() if v}
    
    # Find date column
    date_column = find_column_by_keywords(col_names, ["date", "datetime"])
    
    # Find primary key
    primary_key = find_column_by_keywords(col_names, ["invoice no", "no", "id", "code"])
    
    # Find dimension columns (for grouping/display)
    dimension_columns = [
        find_column_by_keywords(col_names, ["customer name"]),
        find_column_by_keywords(col_names, ["product name"]),
        find_column_by_keywords(col_names, ["salesman"]),
        find_column_by_keywords(col_names, ["location name"]),
    ]
    dimension_columns = [c for c in dimension_columns if c]
    
    # Find important columns (always include in DDL)
    important_columns = [
        find_column_by_keywords(col_names, ["invoice no", "no"]),
        find_column_by_keywords(col_names, ["date"]),
    ]
    important_columns = [c for c in important_columns if c]
    if not important_columns:
        important_columns = col_names[:5]
    
    # Find metric columns (for aggregations)
    metric_columns = {
        "net_total": find_column_by_keywords(col_names, ["net total", "net amount"]),
        "gross_total": find_column_by_keywords(col_names, ["gross total"]),
        "quantity": find_column_by_keywords(col_names, ["qty", "quantity"]),
        "balance": find_column_by_keywords(col_names, ["customer balance", "balance"]),
        "gst_percentage": find_column_by_keywords(col_names, ["gst percentage"]),
        "gst_amount": find_column_by_keywords(col_names, ["gst amount"]),
        "vat_percentage": find_column_by_keywords(col_names, ["vat percentage"]),
        "vat_amount": find_column_by_keywords(col_names, ["vat amount"]),
    }
    metric_columns = {k: v for k, v in metric_columns.items() if v}
    
    # Find filter columns
    filter_columns = {
        "customer_type": find_column_by_keywords(col_names, ["customer type"]),
        "status": find_column_by_keywords(col_names, ["status"]),
    }
    filter_columns = {k: v for k, v in filter_columns.items() if v}
    
    return {
        "entity_columns": entity_columns,
        "date_column": date_column,
        "primary_key": primary_key,
        "dimension_columns": dimension_columns,
        "important_columns": important_columns,
        "metric_columns": metric_columns,
        "filter_columns": filter_columns,
    }


def extract_business_alias(col_name: str) -> List[str]:
    """Extract business aliases from column name."""
    col_lower = col_name.lower()
    aliases = []

    alias_map = {
        "net total": ["revenue", "sales amount", "invoice value", "total sales"],
        "gross total": ["gross revenue", "total before discount"],
        "customer name": ["client", "buyer", "account"],
        "salesman": ["salesperson", "sales rep", "executive"],
        "invoice date": ["transaction date", "billing date"],
        "product name": ["item", "product", "sku name"],
        "quantity": ["qty", "units", "count"],
        "discount": ["rebate", "reduction"],
        "vat amount": ["tax", "gst"],
    }

    for key, alises in alias_map.items():
        if key in col_lower:
            aliases.extend(alises)

    return list(set(aliases))


# Columns whose example values must never be stored in metadata.json (PII)
_PII_COLUMN_PATTERNS = frozenset({
    "email", "e-mail", "mail", "mobile", "telephone", "phone",
    "pincode", "pin", "zip", "fax", "address", "contact",
})


def _is_pii_column(col_name: str) -> bool:
    col_lower = col_name.lower()
    return any(p in col_lower for p in _PII_COLUMN_PATTERNS)


def get_example_values(cursor, table: str, column: str, max_values: int = 5) -> List[str]:
    """Sample distinct values from a column. Returns [] for PII columns."""
    if _is_pii_column(column):
        return []
    try:
        # Escape column name for SQL
        safe_col = f"[{column}]" if " " in column else column
        query = f"SELECT DISTINCT TOP {max_values} {safe_col} FROM {table} WHERE {safe_col} IS NOT NULL AND {safe_col} != '' ORDER BY {safe_col}"
        cursor.execute(query)
        values = []
        for row in cursor.fetchall():
            val = str(row[0])[:50]  # Truncate long values
            if val and val != 'None':
                values.append(val)
        return values
    except Exception as e:
        return []


def get_relationships(cursor) -> List[Dict[str, str]]:
    """Fetch foreign key relationships from the database and add heuristic-based relationships."""
    try:
        cursor.execute("""
            SELECT
                tp.name AS parent_table,
                cp.name AS parent_column,
                tr.name AS child_table,
                cr.name AS child_column
            FROM sys.foreign_keys fk
            INNER JOIN sys.tables tp ON fk.parent_object_id = tp.object_id
            INNER JOIN sys.tables tr ON fk.referenced_object_id = tr.object_id
            INNER JOIN sys.foreign_key_columns fkc ON fkc.constraint_object_id = fk.object_id
            INNER JOIN sys.columns cp ON fkc.parent_column_id = cp.column_id AND cp.object_id = tp.object_id
            INNER JOIN sys.columns cr ON fkc.referenced_column_id = cr.column_id AND cr.object_id = tr.object_id
        """)
        relationships = [
            {
                "parent_table": row.parent_table,
                "parent_column": row.parent_column,
                "child_table": row.child_table,
                "child_column": row.child_column
            }
            for row in cursor.fetchall()
        ]
    except Exception as e:
        print(f"Error fetching foreign key relationships: {str(e)}")
        relationships = []

    # Add heuristic-based relationships
    all_tables = get_all_tables(cursor)
    table_columns = {}
    for table in all_tables:
        columns = get_table_columns(cursor, table)
        table_columns[table] = [col.split(' (')[0] for col in columns]

    master_table = "vw_AgedReceivable"
    related_tables = ["vw_DocReminder", "vw_TotalCollection"]

    heuristic_relationships = []
    for table in related_tables:
        if table in table_columns:
            for col in table_columns[table]:
                if col in ["CustomerCode", "CustomerID"] and "CustomerCode" in table_columns.get(master_table, []):
                    heuristic_relationships.append({
                        "parent_table": master_table,
                        "parent_column": "CustomerCode",
                        "child_table": table,
                        "child_column": col
                    })

    # Combine and deduplicate
    all_relationships = relationships + heuristic_relationships
    unique_relationships = []
    seen = set()
    for rel in all_relationships:
        rel_tuple = (rel["parent_table"], rel["parent_column"], rel["child_table"], rel["child_column"])
        if rel_tuple not in seen:
            seen.add(rel_tuple)
            unique_relationships.append(rel)

    print(f"Generated {len(unique_relationships)} relationships")
    return unique_relationships


# Views present in the DB but not used by the chatbot — excluded from metadata
EXCLUDE_VIEWS = {
    "View_1",
    "vw_AgedReceivable",
    "vw_DocReminder",
    "vw_ledger",
    "vw_TaskReminder",
    "vw_TotalCollection",
}


def get_all_tables(cursor) -> List[str]:
    """Fetch view names from the database, excluding unused views."""
    try:
        cursor.execute("""
            SELECT TABLE_NAME
            FROM INFORMATION_SCHEMA.TABLES
            WHERE TABLE_TYPE = 'VIEW'
        """)
        return [row.TABLE_NAME for row in cursor.fetchall() if row.TABLE_NAME not in EXCLUDE_VIEWS]
    except Exception as e:
        print(f"Error fetching view names: {str(e)}")
        return []


def generate_metadata():
    """Generate metadata for all views in the database and save to metadata.json."""
    try:
        conn = pyodbc.connect(SQL_SERVER_CONNECTION_STRING)
        cursor = conn.cursor()
        print("Successfully connected to SQL Server")
    except pyodbc.OperationalError as e:
        print(f"Failed to connect to SQL Server: {str(e)}")
        raise

    tables = get_all_tables(cursor)
    if not tables:
        cursor.close()
        conn.close()
        raise ValueError("No views found in the database")

    metadata = []

    for table in tables:
        columns = get_table_columns(cursor, table)
        if not columns:
            print(f"Skipping view {table}: No columns found")
            continue

        searchable_columns = [
            col.split(' (')[0] for col in columns
            if any(dt in col.lower() for dt in ['varchar', 'nvarchar', 'char', 'text', 'int', 'bigint', 'decimal', 'numeric'])
        ]

        relationships = get_relationships(cursor)
        table_relationships = [
            f"{r['child_table']}.{r['child_column']} -> {r['parent_table']}.{r['parent_column']}"
            for r in relationships
            if r['parent_table'] == table or r['child_table'] == table
        ]

        priority = 80
        table_lower = table.lower()
        if table in BUSINESS_DICT:
            priority = BUSINESS_DICT[table].get("priority", priority)
        else:
            if "agedreceivable" in table_lower:
                priority += 100
            if "docreminder" in table_lower:
                priority += 100
            if "ledger" in table_lower:
                priority += 90
            if "slin01" in table_lower:
                priority += 90
            if "taskreminder" in table_lower:
                priority += 90
            if "totalcollection" in table_lower:
                priority += 100

        synonyms = {}
        for col in columns:
            col_name = col.split(' (')[0]
            data_type = col.split('(')[-1].rstrip(')') if '(' in col else ""
            synonyms[col_name] = generate_synonyms(col_name, table, data_type)

        entry = {
            "table": table,
            "description": get_table_description(table),
            "columns": columns,
            "column_descriptions": get_column_descriptions(table),
            "synonyms": synonyms,
            "table_synonyms": get_table_synonyms(table),
            "searchable_columns": searchable_columns,
            "relationships": table_relationships,
            "priority": priority,
            "display_columns": [col.split(' (')[0] for col in columns[:5]],
            # BACKWARD COMPATIBILITY: column_roles for entity_extractor, schema_linker, etc.
            "column_roles": generate_column_roles(table, columns),
            # PHASE 1: NEW ENRICHMENT FIELDS
            "business_purpose": generate_business_purpose(table, get_table_description(table)),
            "grain": generate_grain(table),
            "common_queries": get_common_queries(table),
            "business_terms": get_business_terms(table),
        }

        # Add column-level metadata
        column_metadata = {}
        for col in columns:
            col_name = col.split(' (')[0]
            data_type = col.split('(')[-1].rstrip(')') if '(' in col else ""

            # Get sample values from database
            example_vals = []
            try:
                example_vals = get_example_values(cursor, table, col_name)
            except:
                pass

            column_metadata[col_name] = {
                "semantic_meaning": get_column_descriptions(table).get(col_name, f"Column {col_name}"),
                "business_alias": extract_business_alias(col_name),
                "is_aggregatable": infer_aggregatable(col_name, data_type),
                "is_primary_filter": infer_primary_filter(col_name),
                "is_display_column": col_name in [c.split(' (')[0] for c in columns[:5]],
                "never_aggregate": not infer_aggregatable(col_name, data_type),
                "example_values": example_vals,
            }

        entry["column_metadata"] = column_metadata

        # Attach manually curated metric disambiguation rules if defined for this table
        metric_disambig = KNOWN_METRIC_DISAMBIGUATION.get(table)
        if metric_disambig:
            entry["metric_disambiguation"] = metric_disambig

        metadata.append(entry)

    cursor.close()
    conn.close()

    with open('metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"metadata.json generated with {len(metadata)} table(s)")
    return metadata


def generate_relationships_file():
    """Generate relationships.json file."""
    try:
        conn = pyodbc.connect(SQL_SERVER_CONNECTION_STRING)
        cursor = conn.cursor()
        print("Successfully connected to SQL Server for relationships")
    except pyodbc.OperationalError as e:
        print(f"Failed to connect to SQL Server for relationships: {str(e)}")
        raise

    relationships = get_relationships(cursor)

    with open('relationships.json', 'w') as f:
        json.dump(relationships, f, indent=2)

    cursor.close()
    conn.close()
    print(f"relationships.json saved with {len(relationships)} relationships")


if __name__ == "__main__":
    try:
        metadata = generate_metadata()
        generate_relationships_file()
        print("Done. metadata.json and relationships.json generated successfully.")
    except Exception as e:
        print(f"Script failed: {str(e)}")
