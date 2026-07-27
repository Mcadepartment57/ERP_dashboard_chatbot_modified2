"""
NL2SQL Generator: Core engine that generates T-SQL from natural language.

Uses dynamic schema (DDL), few-shot examples, resolved entities,
and conversation context to produce accurate SQL queries.

Inspired by DIN-SQL, DAIL-SQL, and C3 approaches.
"""

import json
import re
from datetime import date as _date_cls
from typing import Optional, Dict, List, Tuple

from config import FISCAL_YEAR_START_MONTH as _FISCAL_MONTH

from utils.logger import log
from utils.token_tracker import count_tokens, update_token_counts
from config import (
    LLM_MODEL,
    SQL_AUTHOR_FEWSHOT_K,
    SQL_AUTHOR_MAX_KNOWN_VALUES,
    NL2SQL_COT_ENABLED,
    PROMPT_CACHE_ENABLED,
    SQL_USE_NOLOCK,
)
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_reasoning_chat_completion,
    create_structured_chat_completion,
    extract_json_object,
)


# Session-level kill switch for prompt cache markers. Flipped to False on the
# first provider error that mentions cache_control / content type, so we don't
# keep retrying a payload shape the provider rejects.
_PROMPT_CACHE_SUPPORTED = True


def _build_system_messages(system_prompt: str) -> list:
    """Wrap the system prompt with cache_control markers when supported.

    Returns the inner list to place under messages[0]['content']. When caching
    is disabled or the provider previously rejected the marker, returns the
    plain string form (which providers normalize to a single text block).
    """
    global _PROMPT_CACHE_SUPPORTED
    if PROMPT_CACHE_ENABLED and _PROMPT_CACHE_SUPPORTED:
        return [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
    return system_prompt


def _looks_like_cache_marker_error(exc: BaseException) -> bool:
    """Detect provider 400s caused by the cache_control field."""
    msg = (str(exc) or "").lower()
    return ("cache_control" in msg) or ("content" in msg and "type" in msg and "400" in msg)


def _disable_prompt_cache(reason: str) -> None:
    global _PROMPT_CACHE_SUPPORTED
    if _PROMPT_CACHE_SUPPORTED:
        log.warning("[NL2SQL] disabling prompt cache for this session: %s", reason)
        _PROMPT_CACHE_SUPPORTED = False


def _approx_tokens(text: str) -> int:
    """Approximate prompt section tokens for observability logs."""
    return count_tokens(text or "", model=LLM_MODEL or "gpt-3.5-turbo")


def _extract_prompt_section(prompt: str, heading: str) -> str:
    """Extract a double-newline-delimited user-prompt section by heading."""
    if not prompt or heading not in prompt:
        return ""
    start = prompt.find(heading)
    if start < 0:
        return ""
    next_sep = prompt.find("\n\n", start + len(heading))
    if next_sep < 0:
        return prompt[start:]
    return prompt[start:next_sep]


def _log_prompt_budget(
    caller: str,
    system_prompt: str,
    user_prompt: str,
    *,
    schema_ddl: str = "",
    examples_text: str = "",
) -> None:
    """Log prompt token budget by major assembly section."""
    context_section = _extract_prompt_section(user_prompt, "Context (follow-up):")
    frame_section = _extract_prompt_section(user_prompt, "Normalized query frame")
    entity_section = "\n".join(
        section for section in (
            _extract_prompt_section(user_prompt, "Entity values"),
            _extract_prompt_section(user_prompt, "Brand/keyword filter"),
        )
        if section
    )
    section_counts = {
        "system": _approx_tokens(system_prompt),
        "schema_ddl": _approx_tokens(schema_ddl),
        "examples": _approx_tokens(examples_text),
        "entities": _approx_tokens(entity_section),
        "frame": _approx_tokens(frame_section),
        "followup_context": _approx_tokens(context_section),
        "user_total": _approx_tokens(user_prompt),
    }
    log.info(
        "[NL2SQL] prompt budget caller=%s system=%d schema_ddl=%d examples=%d "
        "entities=%d frame=%d followup_context=%d user_total=%d total=%d",
        caller,
        section_counts["system"],
        section_counts["schema_ddl"],
        section_counts["examples"],
        section_counts["entities"],
        section_counts["frame"],
        section_counts["followup_context"],
        section_counts["user_total"],
        section_counts["system"] + section_counts["user_total"],
    )

from schema.schema_registry import SchemaRegistry, TableInfo
from schema.semantic_layer import get_metric_reference_block
from pipeline.schema_linker import SchemaLinker
from pipeline.example_store import ExampleStore


# ---------------------------------------------------------------------------
# Modular rule blocks — only injected when query keywords indicate relevance.
# Optimized: de-duplicated, prose compressed, merged where co-fired.
# Today: {date} is injected in the USER prompt (not here) so the system prompt
# is byte-identical across requests → enables Groq automatic prefix caching.
# ---------------------------------------------------------------------------

_CONVERSION_KEYWORDS = (
    "inquiry", "enquiry", "enquiries", "inquiries",
    "quotation", "quotations", "quote",
    "conversion", "convert", "converted",
    "sales order", "sale order", "salesorder", "salesorders", "saleorder", "saleorders",
    "order to invoice", "order-to-invoice",
)
_DOCUMENT_KEYWORDS = (
    "invoice", "invoices",
    "quotation", "quotations", "quote", "quotes",
    "inquiry", "inquiries", "enquiry", "enquiries",
    "sales order", "sales orders", "sale order", "sale orders",
    "salesorder", "salesorders", "saleorder", "saleorders",
    "sales return", "sales returns", "credit note", "credit notes",
    "delivery note", "delivery notes",
)
_PENDING_KEYWORDS = (
    "pending", "outstanding", "unpaid", "not converted",
    "unapproved", "overdue", "due",
)
_DELIVERY_KEYWORDS = (
    "delivery", "delivered", "deliveries", "dispatch",
    "dispatched", " dn ", "delivery note",
)
_RETURNS_KEYWORDS = ("return", "returned", "sales return")
_INVOICE_KEYWORDS = (
    "invoice", "invoices", "invoiced", "sale", "sales", "revenue",
    "gross", "net total", "billed", "billing", "vat", "discount",
)
_TAX_KEYWORDS = (
    "gst", "vat", "tax", "before gst", "after gst", "excluding gst",
    "including gst", "without gst", "with gst", "before vat", "after vat",
    "excluding vat", "including vat", "without vat", "with vat",
)
# Triggers the extended DATE block (fiscal year, explicit Qn YYYY, between-months, last N months)
_COMPLEX_DATE_KEYWORDS = (
    " q1 ", " q2 ", " q3 ", " q4 ", "quarter",
    "fiscal", "ytd", "fytd", "year to date",
    "between", " last 3 month", " last 6 month", " last 12 month",
    " last 2 month", " last 3 month", " last 4 month",
    " last 9 month", "last 3 weeks", "last 6 weeks",
)
_BALANCE_JOURNAL_KEYWORDS = (
    "balance", "outstanding", "receivable", "overdue", "journal",
    "voucher", "debit", "credit", "ledger", "customer balance",
    "account balance", "net amount", "due", "payable",
)

def _select_rule_modules(
    query: str,
    query_frame: Optional[Dict] = None,
    selected_tables: Optional[List] = None,
) -> Dict[str, bool]:
    """Select modules from structured semantics, with lexical fallback."""
    q = f" {query.lower()} "
    frame = query_frame if isinstance(query_frame, dict) else {}
    semantic_text = " ".join(
        str(frame.get(key) or "").lower()
        for key in ("intent", "metric", "metric_family", "dimension", "grain", "period_keyword", "document_type")
    )
    table_names = {
        str(getattr(table, "name", table)).strip().lower()
        for table in (selected_tables or [])
        if str(getattr(table, "name", table)).strip()
    }

    def _table_has(*parts: str) -> bool:
        return any(any(part in name for part in parts) for name in table_names)

    structured = {
        "conversion": _table_has("inquiry", "quotation"),
        "document": bool(frame.get("document_type")),
        "pending": (
            frame.get("metric_family") == "financial"
            and any(term in semantic_text for term in ("pending", "outstanding", "overdue", "balance", "receivable"))
        ),
        "complex_date": (
            str(frame.get("grain") or "").lower() in {"quarterly", "fiscal", "weekly"}
            or any(term in str(frame.get("period_keyword") or "").upper() for term in ("Q1", "Q2", "Q3", "Q4", "FISCAL", "YTD"))
        ),
        "delivery": _table_has("delivery"),
        "returns": _table_has("return"),
        "invoice": _table_has("invoice"),
        "counting": frame.get("metric_family") == "count" or str(frame.get("metric") or "").lower() == "count",
        "balance_journal": _table_has("journal") or (
            frame.get("metric_family") == "financial"
            and any(term in semantic_text for term in ("balance", "receivable", "payable", "ledger", "journal"))
        ),
        "tax": (
            frame.get("metric_family") == "tax_amount"
            or bool(frame.get("tax_mode"))
            or str(frame.get("metric") or "").strip().lower() in {"tax", "gst", "vat"}
        ),
    }
    lexical = {
        "conversion": any(k in q for k in _CONVERSION_KEYWORDS),
        "document": any(k in q for k in _DOCUMENT_KEYWORDS),
        "pending": any(k in q for k in _PENDING_KEYWORDS),
        "complex_date": any(k in q for k in _COMPLEX_DATE_KEYWORDS),
        "delivery": any(k in q for k in _DELIVERY_KEYWORDS),
        "returns": any(k in q for k in _RETURNS_KEYWORDS),
        "invoice": any(k in q for k in _INVOICE_KEYWORDS),
        "counting": any(k in query.lower() for k in _COUNT_KEYWORDS),
        "balance_journal": any(k in q for k in _BALANCE_JOURNAL_KEYWORDS),
        "tax": any(k in q for k in _TAX_KEYWORDS),
    }
    return {key: bool(structured[key] or lexical[key]) for key in structured}


def _needs_cot(query: str) -> bool:
    """Enable CoT only for complex queries; skip for simple single-aggregation lookups.

    Complex = multi-table joins, comparisons, trends, conversion/pending/return/delivery flows.
    Simple = 'total sales this month', 'top 5 customers', 'sales of X in January' → no CoT overhead.
    """
    q = f" {query.lower()} "
    complex_signals = (
        " vs ", " compare ", "trend", "monthly", "weekly", "breakdown",
        "conversion", "converted ", "quotation", "inquiry", "enquiry",
        "pending ", "outstanding ", " return", "delivery",
        "fiscal", "ytd", " between ",
        "2nd ", "3rd ", "nth ", " rank",
    )
    return any(k in q for k in complex_signals)


# Always-on: compact invoice routing rules (grain + hard rules + dimension routing).
# ~60% smaller than the previous merged block — counting rules split out below.
_INVOICE_ROUTING_BLOCK = (
    "\nINVOICE VIEWS ROUTING (choose the right view before writing SQL):\n"
    "  V_InvoiceHeader (1 row/invoice) -> general revenue/sales totals: SUM([Net Total],[Gross Total]); [Customer Name], Salesman\n"
    "  v_invoicedetail (1 row/line item) -> product/qty/location sales: [Product Name], [Invoice Qty], [Invoice Line Net Total], [Location Name], [Transaction Type]\n"
    "HARD RULE - NEVER SUM([Net Total]) from v_invoicedetail: it inflates 3-5x. Use [Invoice Line Net Total] for product/location line-level sales.\n"
    "HARD RULE - NEVER JOIN header+detail just for general totals: it multiplies [Net Total] by line count.\n"
    "ROUTING:\n"
    "  sales/revenue/customer/salesman totals -> SUM([Net Total]) FROM V_InvoiceHeader\n"
    "  sales/revenue for product named X -> SUM([Invoice Line Net Total]) FROM v_invoicedetail WHERE [Product Name] LIKE '%X%'\n"
    "  location/branch breakdown -> SUM([Invoice Line Net Total]) FROM v_invoicedetail GROUP BY [Location Name]\n"
    "  product breakdown -> SUM([Invoice Line Net Total]) FROM v_invoicedetail GROUP BY [Product Name]\n"
    "  customer+product combined -> JOIN V_InvoiceHeader h + v_invoicedetail d ON h.[Invoice No]=d.[Invoice No]\n"
    "  v_invoicedetail: filter [Transaction Type]='Trading' for product/qty/location queries\n"
)

_TAX_RULES_BLOCK = (
    "\nGST/VAT RULES:\n"
    "GST/VAT COLUMN ALIASES (the DB uses VAT terminology; GST and VAT mean the same thing):\n"
    "  KEY FACT: [Net Total] is the FINAL BILLED AMOUNT — it ALREADY INCLUDES GST/VAT.\n"
    "  Therefore the correct EXPRESSIONS (choose SUM vs raw based on query shape):\n"
    "  'after GST' / 'including GST' / 'with GST' / 'inclusive of GST' / 'total with tax'\n"
    "      → [Net Total]                                                         -- Net Total already includes tax; no arithmetic needed\n"
    "      → Wrap in SUM(...) only for total/aggregate queries.\n"
    "  'before GST' / 'excluding GST' / 'ex-GST' / 'ex GST' / 'without GST' / 'net of GST'\n"
    "  'before VAT' / 'excluding VAT' / 'ex-VAT' / 'without VAT' / 'net of VAT'\n"
    "      → India: CONVERT(DECIMAL(18,2),[Net Total]) - COALESCE(CONVERT(DECIMAL(18,2),NULLIF([GST Amount],'')),0)\n"
    "      → Wrap in SUM(...) only for total/aggregate queries; for per-row output use the expression directly.\n"
    "      → Non-India: use [VAT Amount] instead of [GST Amount]\n"
    "  'GST amount' / 'VAT amount' / 'tax amount'\n"
    "      → India: COALESCE(CONVERT(DECIMAL(18,2),NULLIF([GST Amount],'')),0)\n"
    "      → Wrap in SUM(...) only for total/aggregate queries; for per-row output use the expression directly.\n"
    "      → Non-India: use [VAT Amount] instead of [GST Amount]\n"
    "  'GST percentage' / 'VAT percentage' / 'GST rate' / 'tax rate' → [VAT Percentage]\n"
    "  NOTE: [GST Amount] and [VAT Amount] are country-conditioned varchar fields. Use CONVERT(DECIMAL(18,2),NULLIF(column,'')) and COALESCE for arithmetic; TRY_CONVERT is unsupported by this SQL Server.\n"
)

# Counting rules — only injected when query contains COUNT/how-many keywords.
_COUNTING_BLOCK = (
    "\nCOUNTING RULE: ERP uses ''/0/NULL as 'no value'. Exclude all in COUNT(DISTINCT):\n"
    "- nvarchar *No/*Id cols: WHERE col IS NOT NULL AND col<>'' AND col<>'0'\n"
    "- numeric  *No/*Id cols: WHERE col IS NOT NULL AND col<>0\n"
    "- ([Delivery Note No] is numeric; all other conversion/inquiry/quotation ID cols are nvarchar)\n"
    "\nCOUNT SUBJECT RULE: 'how many <entity> <verb> <document>' counts the ENTITY, not the document.\n"
    "- 'how many salesmen generated enquiries'  → COUNT(DISTINCT Salesman) FROM V_InquiryHeader WHERE Salesman IS NOT NULL AND Salesman <> ''\n"
    "- 'how many customers placed orders/invoices' → COUNT(DISTINCT [Customer Name]) FROM V_InvoiceHeader WHERE [Customer Name] IS NOT NULL AND [Customer Name] <> ''\n"
    "- 'how many products were sold' → COUNT(DISTINCT [Product Name]) FROM v_invoicedetail WHERE [Product Name] IS NOT NULL AND [Product Name] <> ''\n"
    "- Only COUNT(DISTINCT [Inquiry No]/[Invoice No]) when the SUBJECT IS the document ('how many enquiries', 'how many invoices').\n"
)

_COUNT_KEYWORDS = (
    "how many", "count", "number of", "total number",
    "how much", "how often",
)

_CONVERSION_BLOCK = (
    "\nCONVERSION TRACKING (Inquiry→Quotation→SalesOrder→Invoice):\n"
    "- FOUR views (view name IS the document type — no [Document Type]/[Document No] cols):\n"
    "  V_InquiryHeader   : ONE row/inquiry.   [Inquiry No] nvarchar, [Document Date], [Delivery Date], [Net Total], [Gross Total], [Customer Name], [Customer Code], Salesman, Site.\n"
    "  V_InquiryDetail   : one row/inquiry line. [Inquiry No] nvarchar, [Document Date], [Quantity], [Rate], [Inquiry Line Net Total], [Product Name], [Product Code], [Product Type], [Units]. JOIN: d.[Inquiry No]=h.[Inquiry No].\n"
    "  V_QuotationHeader : ONE row/quotation. [Quotation No] nvarchar, [Converted Inquiry No] nvarchar, [Document Date], [Delivery Date], [Net Total], [Gross Total], [Customer Name], Salesman, Site. [Converted Inquiry No]<>''⇒from inquiry; ''⇒direct.\n"
    "  V_QuotationDetail : one row/quotation line. [Quotation No] nvarchar, [Document Date], [Quantity], [Rate], [Quotation Line Net Total], [Product Name], [Product Code], [Product Type], [Units]. JOIN: d.[Quotation No]=h.[Quotation No].\n"
    "  V_InvoiceHeader conversion cols (all nvarchar): [Inquiry No],[Quotation No],[Sales Order No],[Ordered Inquiry No],[Ordered Quotation No]. ''=not from that source.\n"
    "- NULLIF pattern: nvarchar id cols → NULLIF(col,'') so COUNT(DISTINCT) ignores NULLs.\n"
    "- Inquiry count                → COUNT(DISTINCT [Inquiry No]) FROM V_InquiryHeader\n"
    "- Quotation count              → COUNT(DISTINCT [Quotation No]) FROM V_QuotationHeader\n"
    "- Inquiry→Quotation conversion → COUNT(NULLIF([Converted Inquiry No],'')) FROM V_QuotationHeader (no DISTINCT needed — one row per quotation)\n"
    "- Quotation→Invoice            → COUNT(DISTINCT NULLIF([Quotation No],'')) FROM V_InvoiceHeader\n"
    "- Inquiry→Invoice (direct)     → COUNT(DISTINCT NULLIF([Inquiry No],'')) FROM V_InvoiceHeader\n"
    "- Inquiry→Invoice conversion REPORT → Use V_InvoiceHeader ONLY (no join to V_InquiryHeader needed):\n"
    "    SELECT COUNT(DISTINCT [Invoice No]) AS TotalInvoices,\n"
    "           COUNT(DISTINCT NULLIF([Inquiry No],'')) AS InvoicesFromInquiry,\n"
    "           CAST(COUNT(DISTINCT NULLIF([Inquiry No],'')) AS FLOAT)*100/NULLIF(COUNT(DISTINCT [Invoice No]),0) AS ConversionPct\n"
    "    FROM V_InvoiceHeader\n"
    "    -- ConversionPct = % of invoices that originated from an inquiry\n"
    "- Order→Invoice                → COUNT(DISTINCT NULLIF([Sales Order No],'')) FROM V_InvoiceHeader\n"
    "- Inquiry→SalesOrder           → COUNT(DISTINCT NULLIF([Ordered Inquiry No],'')) FROM V_InvoiceHeader\n"
    "- Quotation→SalesOrder         → COUNT(DISTINCT NULLIF([Ordered Quotation No],'')) FROM V_InvoiceHeader\n"
    "- Converted listings (quotation→INVOICE, direct, no sales order step) → INNER JOIN V_QuotationHeader q + V_InvoiceHeader i ON i.[Quotation No]=q.[Quotation No] WHERE i.[Quotation No]<>''. SELECT: q.[Quotation No],q.[Document Date],q.[Customer Name],q.[Net Total] AS QuotationAmount,i.[Invoice No],i.[Invoice Date],i.[Net Total] AS InvoiceAmount. Not-converted→LEFT JOIN+i.[Invoice No] IS NULL.\n"
    "- Converted listings (quotation→SALES ORDER, 'quotations converted to orders') → INNER JOIN V_QuotationHeader q + V_InvoiceHeader i ON i.[Ordered Quotation No]=q.[Quotation No] WHERE i.[Ordered Quotation No]<>''. SELECT: q.[Quotation No],q.[Document Date],q.[Customer Name],q.[Net Total] AS QuotationAmount,i.[Invoice No],i.[Invoice Date],i.[Net Total] AS InvoiceAmount. NEVER use i.[Quotation No] for this path.\n"
    "- Converted listings (inquiry→SALES ORDER, 'inquiries converted to orders') → INNER JOIN V_InquiryHeader inq + V_InvoiceHeader i ON i.[Ordered Inquiry No]=inq.[Inquiry No] WHERE i.[Ordered Inquiry No]<>''. SELECT: inq.[Inquiry No],inq.[Document Date],inq.[Customer Name],inq.[Net Total] AS InquiryAmount,i.[Invoice No],i.[Invoice Date],i.[Net Total] AS InvoiceAmount.\n"
    "- Inquiry↔Quotation join: ONLY LEFT JOIN V_InquiryHeader inq + V_QuotationHeader q ON q.[Converted Inquiry No]=inq.[Inquiry No] when inquiry-only cols needed. V_QuotationHeader already has [Converted Inquiry No] and [Customer Name] — do NOT join just to echo inquiry number.\n"
    "- Converted (inquiry→QUOTATION) → V_QuotationHeader ONLY, SELECT [Converted Inquiry No] AS InquiryNo,[Quotation No],[Document Date],[Customer Name],[Net Total] WHERE [Converted Inquiry No]<>''. NEVER INNER JOIN V_InquiryHeader.\n"
    "- Converted (quotation→SALES ORDER) → INNER JOIN V_QuotationHeader q + V_InvoiceHeader i ON i.[Ordered Quotation No]=q.[Quotation No]. Filter i.[Ordered Quotation No]<>''. NEVER join on i.[Quotation No].\n"
    "- Converted (inquiry→SALES ORDER) → INNER JOIN V_InquiryHeader inq + V_InvoiceHeader i ON i.[Ordered Inquiry No]=inq.[Inquiry No]. Filter i.[Ordered Inquiry No]<>''.\n"
    "- Use <> '' (not IS NOT NULL, not <> 0) to test nvarchar id presence. Bracket column names with spaces.\n"
    "- Product-level details: INNER JOIN *Header/*Detail pair on [Inquiry No] or [Quotation No] (no CAST).\n"
)

_DOCUMENT_IDENTIFIER_BLOCK = (
    "\nDOCUMENT IDENTIFIER RULES:\n"
    "- If the user asks for documents created/done/listed (invoices, quotations, inquiries/enquiries, sales orders, sales returns, delivery notes), the subject is the document ID, NOT sales amount.\n"
    "- If the wording is 'show/list/give me <document> numbers/records/details', return row-level details: SELECT DISTINCT the document *No column plus useful display columns such as date, customer, and amount. Do NOT return only COUNT.\n"
    "- Use COUNT(DISTINCT document *No) only when the user explicitly asks 'how many', 'count', 'number of', or 'total number'.\n"
    "- Use the document's *No column as the main SELECT/COUNT column and exclude blank/0 IDs. Do not SUM([Net Total]) unless the user explicitly asks for amount/value/sales total.\n"
    "- Plain sales orders live as [Sales Order No] in V_InvoiceHeader. For 'sales orders created/done in <period>' select/count DISTINCT NULLIF([Sales Order No],'') and filter [Sales Order No]<>'' with the invoice date period.\n"
    "- Plain invoices use V_InvoiceHeader.[Invoice No] with [Invoice Date]. Plain quotations use V_QuotationHeader.[Quotation No] with [Document Date]. Plain inquiries/enquiries use V_InquiryHeader.[Inquiry No] with [Document Date].\n"
    "- Keep conversion linkage separate: quotation/inquiry converted to SALES ORDER uses [Ordered Quotation No]/[Ordered Inquiry No], not [Sales Order No].\n"
)

_CUSTOMER_JOURNAL_BLOCK = (
    "\nCUSTOMER BALANCE / JOURNAL TRANSACTIONS (V_CustomerJournalTransactions):\n"
    "  V_CustomerJournalTransactions (1 row/journal line) → customer balances + transaction detail combined.\n"
    "  CRITICAL: [Customer Balance] is REPEATED on every transaction row of the same customer.\n"
    "    Never SUM([Customer Balance]) — this inflates the balance by the number of journal lines.\n"
    "    CORRECT: SELECT [Customer Code], [Customer Name], MAX([Customer Balance]) AS Balance\n"
    "      FROM V_CustomerJournalTransactions GROUP BY [Customer Code], [Customer Name]\n"
    "  For transaction queries: SELECT [Voucher No], [Voucher Date], [Debit Amount], [Credit Amount]\n"
    "  For net movement: SUM([Debit Amount]) - SUM([Credit Amount]) GROUP BY [Customer Code]\n"
    "  Date column: [Voucher Date] (NOT [Invoice Date] — that column does not exist on this view)\n"
)

_PENDING_BLOCK = (
    "\nPENDING PATTERNS (pattern → SQL):\n"
    "payment/outstanding/unpaid/pending → V_InvoiceHeader WHERE [Pending Amount]>0\n"
    "enquiries pending quotation    → V_InquiryHeader WHERE [Inquiry No] NOT IN (SELECT [Converted Inquiry No] FROM V_QuotationHeader WHERE [Converted Inquiry No]<>'')\n"
    "enquiries pending sales order  → V_InquiryHeader inq LEFT JOIN V_InvoiceHeader i ON inq.[Inquiry No]=i.[Ordered Inquiry No] AND i.[Ordered Inquiry No]<>'' WHERE i.[Invoice No] IS NULL\n"
    "enquiries pending invoice      → V_InquiryHeader inq LEFT JOIN V_InvoiceHeader i ON inq.[Inquiry No]=i.[Inquiry No] AND i.[Inquiry No]<>'' WHERE i.[Invoice No] IS NULL\n"
    "quotations pending sales order → V_QuotationHeader q LEFT JOIN V_InvoiceHeader i ON i.[Ordered Quotation No]=q.[Quotation No] AND i.[Ordered Quotation No]<>'' WHERE i.[Invoice No] IS NULL\n"
    "quotations pending invoice     → V_QuotationHeader q LEFT JOIN V_InvoiceHeader i ON i.[Quotation No]=q.[Quotation No] AND i.[Quotation No]<>'' WHERE i.[Invoice No] IS NULL\n"
    "invoices pending delivery      → v_invoicedetail WHERE [Delivery Note No] IS NULL OR [Delivery Note No]=0\n"
    "DN pending invoice             → v_invoicedetail WHERE [Delivery Note No]<>0 AND COALESCE([Delivery Qty],0)-COALESCE([Delivery Invoice Qty],0)>0\n"
    "pending sales orders           → NOT answerable (sales orders only appear in V_InvoiceHeader once invoiced — tell user)\n"
)

_DELIVERY_BLOCK = (
    "\nDELIVERY (v_invoicedetail):\n"
    "- [Delivery Date] NOT on v_invoicedetail — it is on V_InquiryHeader/V_QuotationHeader (promised delivery date). For 'delivery date of product/customer' → SELECT [Delivery Date] FROM V_QuotationHeader directly; never join v_invoicedetail for this.\n"
    "- 'how many deliveries'/'invoices delivered' → COUNT(DISTINCT [Delivery Note No]) FROM v_invoicedetail WHERE [Delivery Note No] IS NOT NULL AND [Delivery Note No]<>0. Never COUNT([Invoice No]) for delivery counts.\n"
    "- [Delivery Note No] NUMERIC: NULL or 0=no DN. NEVER compare to '' or '0' (numeric column — causes conversion error).\n"
    "- [Delivery Qty]: qty on DN. [Delivery Invoice Qty]: already invoiced. Pending=[Delivery Qty]-[Delivery Invoice Qty].\n"
    "- [Delivery Return Qty]: returned qty. [Delivery Rate]/Total/NetTotal: line values. COALESCE([Delivery Qty],0) when aggregating.\n"
)

_RETURNS_BLOCK = (
    "\nSALES RETURNS:\n"
    "- V_SLRETURN_HEAD (one row/return): [Sales Return No] nvarchar,[Document Date],[Invoice No] nvarchar,[Customer Name],[Customer Code],[Net Total],[Gross Total],Discount,[VAT Amount],Salesman,[Location Name],Status.\n"
    "- V_SLRETURN_DET  (one row/line):   [Sales Return No] nvarchar,[Document Date],[Invoice No] nvarchar,[Product Name],[Product Code],[Product Type],Units,[Return Qty],[Return Rate],[Return Total],[Return Net Total],[VAT Amount],[Location Name]. JOIN: d.[Sales Return No]=h.[Sales Return No].\n"
    "- ALL return queries (amounts, returned invoices list, customers with returns, counts) → V_SLRETURN_HEAD or V_SLRETURN_DET. NEVER use V_InvoiceHeader for return data.\n"
    "- return amount/value/total → SUM([Net Total]) FROM V_SLRETURN_HEAD\n"
    "- returned qty/products/top returned → V_SLRETURN_DET, SUM([Return Net Total]) (never [Return Qty]*[Return Rate])\n"
    "- count of returns → COUNT(DISTINCT [Sales Return No]) FROM V_SLRETURN_HEAD\n"
    "- Date on both return views: [Document Date] (NOT [Invoice Date])\n"
    "- Invoice↔Return join (numeric vs nvarchar): r.[Invoice No]=CAST(i.[Invoice No] AS NVARCHAR(20))\n"
)

_JOIN_BLOCK = (
    "\nJOIN PATTERNS (inquiry/quotation/invoice) — choose the right join column:\n"
    "- Quotation→Invoice (direct, no sales order): INNER JOIN V_QuotationHeader q + V_InvoiceHeader i ON i.[Quotation No]=q.[Quotation No] WHERE i.[Quotation No]<>''\n"
    "- Quotation→SalesOrder ('converted to orders'): INNER JOIN V_QuotationHeader q + V_InvoiceHeader i ON i.[Ordered Quotation No]=q.[Quotation No] WHERE i.[Ordered Quotation No]<>''\n"
    "- Inquiry→SalesOrder ('converted to orders'): INNER JOIN V_InquiryHeader inq + V_InvoiceHeader i ON i.[Ordered Inquiry No]=inq.[Inquiry No] WHERE i.[Ordered Inquiry No]<>''\n"
    "- Inquiry→Quotation: LEFT JOIN V_InquiryHeader inq + V_QuotationHeader q ON q.[Converted Inquiry No]=inq.[Inquiry No]\n"
    "- INNER JOIN V_QuotationHeader q + V_QuotationDetail qd ON qd.[Quotation No]=q.[Quotation No]\n"
    "- INNER JOIN V_InquiryHeader inq + V_InquiryDetail id ON id.[Inquiry No]=inq.[Inquiry No]\n"
    "- INNER=matched rows, LEFT=include unmatched. Prefix ambiguous cols with alias.\n"
    "- nvarchar id cols: use <> '' (never IS NOT NULL / <> 0)\n"
)


def _build_system_prompt(date_col: str = "[Invoice Date]",
                         balance_col: str = "[Net Balance]",
                         multi_table: bool = False,
                         query: Optional[str] = None,
                         query_frame: Optional[Dict] = None,
                         selected_tables: Optional[List] = None,
                         use_cot: bool = False,
                         business_terms: dict = None,
                         fiscal_month: int = _FISCAL_MONTH) -> str:
    """Build the NL2SQL system prompt with T-SQL rules.

    The system prompt contains NO dynamic content (Today: injected in user prompt)
    so the prefix is byte-identical across requests, enabling Groq prefix caching.

    Args:
        date_col: Date column name from metadata.json column_roles.
        balance_col: Balance column name from metadata.json column_roles.
        multi_table: When True, inject the JOIN block even without conversion keywords.
        query: User query used only as a compatibility fallback for module selection.
        query_frame: Structured semantic frame for module selection.
        selected_tables: Schema-linked tables for module selection.
        use_cot: When True, request a concise structured SQL plan.
        business_terms: Dict of term -> SQL expression from metadata.json.
    """
    c = date_col  # short alias for date patterns

    # Optional concise planning output. Do not request or log private chain-of-thought.
    cot_instruction = ""
    if use_cot:
        cot_instruction = (
            "STRUCTURED SQL PLAN:\n"
            "Output your final answer as JSON with exactly these fields:\n"
            '{"reasoning": "one-sentence decision summary", "tables_needed": ["view1", "view2"], "sql": "YOUR SQL HERE"}\n'
            "The 'sql' field must contain ONLY the T-SQL query. No markdown fences.\n\n"
        )

    read_consistency_rule = (
        "2. WITH (NOLOCK) is deployment-approved. Place it after an alias, e.g. "
        "'FROM V_InvoiceHeader h WITH (NOLOCK)'.\n"
        if SQL_USE_NOLOCK
        else "2. Do not use WITH (NOLOCK); reporting correctness is required.\n"
    )

    prompt = (
        f"T-SQL generator for ERP (SQL Server). For each question, produce exactly one read-only "
        f"relational statement starting with SELECT or WITH, with SELECT as the outer statement. "
        f"No markdown/comments.\n\n"
        f"{cot_instruction}"
        f"RULES:\n"
        f"1. SELECT only. No INSERT/UPDATE/DELETE/DROP/EXEC\n"
        f"{read_consistency_rule}"
        f"3. TOP N (not LIMIT), only when user asks\n"
        f"4. Alias all aggregates descriptively\n"
        f"5. With aggregates: every non-aggregated col in GROUP BY. Pure total/count → return only the aggregate\n"
        f"5b. GROUP BY must use actual column names — NEVER use column aliases.\n"
        f"    Example: GROUP BY [Product Name], [Location Name] (NOT GROUP BY ProductName, LocationName)\n"
        f"6. Top N by X → GROUP BY + ORDER BY DESC + TOP N\n"
        f"6b. Superlatives always → TOP 1: highest/lowest/most/least/best/worst/minimum/maximum/fewest/largest/smallest. ORDER BY DESC for highest/most/best/largest; ORDER BY ASC for lowest/least/worst/minimum/smallest/fewest.\n"
        f"7. Nth top (2nd/3rd/etc.) uses DENSE_RANK() in a CTE or inline subquery.\n"
        f"8. Balance/outstanding/pending → WHERE {balance_col} > 0. CRITICAL: For [Customer Balance] from V_CustomerJournalTransactions, use MAX() not SUM() because the balance repeats on every row.\n"
        f"9. Use only schema columns. Check 'AKA' hints for synonyms\n"
        f"10. Include entity name cols in SELECT when filtering by them\n"
        f"11. Entity values section → use EXACTLY as shown in WHERE. NEVER read the Question text for entity values — they are already in the Entity section above.\n"
        f"12. Never alter resolved entity values. Never invent or guess a table or column; use only schema-provided names.\n"
        f"13. Period comparisons (this month vs last month) → UNION ALL with labeled [Result Type]. "
        f"Multi-month range (march and april, jan to june) → single WHERE spanning both months (NOT UNION ALL).\n"
        f"14. [Customer Type]/[Product Type]=classification (2-3 values). 'by customer'/'top N customers'→GROUP BY [Customer Name]; "
        f"'by product'/'top N products'→GROUP BY [Product Name]. NEVER GROUP BY/filter Type cols unless user explicitly mentions them.\n"
        f"15. Multi-value lists: [Product Name]/[Customer Name] IN (...). Never collapse to a *Type col.\n"
        f"16. Use ONLY view/table names from the schema DDL. Never invent names (V_SLQU002, V_SL*, etc.).\n"
        f"17. OBSOLETE cols — NEVER use: [Document Type], [Document No], CAST([Document No] AS VARCHAR(20)) joins.\n"
        f"18. If [Product Code] is in the Entity section → use [Product Code] = 'code' in WHERE (do NOT use [Product Name] from Question text).\n"
        f"19. Multi-part requests must remain one relational statement. Use a CTE, subquery, join, "
        f"or UNION ALL only when needed to answer all requested parts.\n"
        f"20. ORDER BY in subquery/UNION member only valid with TOP N or OFFSET. Otherwise outermost query only.\n"
        f"21. 'Previous result values' / 'Prior-turn result rows' sections (when present) exist ONLY to resolve "
        f"deictic references like 'in this list' / 'among those' / 'of the top N' in the current Question. "
        f"NEVER copy a value from those sections into a literal WHERE clause (col = 'X', col IN (X, Y), or a "
        f"subquery built around a row's primary-key value such as [Invoice No], [Order No], [Customer Code]). "
        f"If the current Question does not contain an explicit 'in this/that/these/those' or 'of the top N' "
        f"phrase, ignore prior-row values entirely — they are context, not filter candidates.\n"
        f"{UNTRUSTED_DATA_RULES}\n"
        # Compact date block — col is a placeholder for {c}; always injected.
        f"DATE PATTERNS (col={c}; use half-open ranges col>=start AND col<end):\n"
        f"today/yest  | CAST(col AS DATE)=CAST(GETDATE() AS DATE) / DATEADD(DAY,-1,...)\n"
        f"this month  | col>=DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1) AND col<DATEADD(MONTH,1,DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1))\n"
        f"last month  | col>=DATEFROMPARTS(YEAR(DATEADD(M,-1,GETDATE())),MONTH(DATEADD(M,-1,GETDATE())),1) AND col<DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1)\n"
        f"this year   | col>=DATEFROMPARTS(YEAR(GETDATE()),1,1) AND col<DATEFROMPARTS(YEAR(GETDATE())+1,1,1)\n"
        f"last year   | col>=DATEFROMPARTS(YEAR(GETDATE())-1,1,1) AND col<DATEFROMPARTS(YEAR(GETDATE()),1,1)\n"
        f"this/last qtr| QS=DATEFROMPARTS(YEAR(GETDATE()),((DATEPART(QUARTER,GETDATE())-1)*3)+1,1); this: col>=QS AND col<DATEADD(QUARTER,1,QS); last: col>=DATEADD(QUARTER,-1,QS) AND col<QS\n"
        f"last N days | col>=DATEADD(DAY,-N,CAST(GETDATE() AS DATE))\n"
        f"YTD         | col>=DATEFROMPARTS(YEAR(GETDATE()),1,1) AND CAST(col AS DATE)<=CAST(GETDATE() AS DATE) — NEVER YEAR(col)=YEAR(GETDATE()) alone (includes future months)\n"
        f"no period   | NO default date — write SQL without any date filter (return all-time data); month YYYY→col>=DATEFROMPARTS(Y,M,1) AND col<DATEFROMPARTS(Y,M+1,1)\n"
        f"weekly trend| DATEDIFF(WEEK,DATEADD(MONTH,DATEDIFF(MONTH,0,col),0),col)+1 AS WeekNo\n"
        f"monthly trend| DATEFROMPARTS(YEAR(col),MONTH(col),1) AS MonthStart; "
        f"GROUP BY DATEFROMPARTS(YEAR(col),MONTH(col),1) ORDER BY MonthStart\n"
    )

    # Business terms from metadata.json (term definitions for domain knowledge)
    if business_terms:
        terms_lines = []
        for term, expr in business_terms.items():
            terms_lines.append(f"- {term} → {expr}")
        if terms_lines:
            terms_block = "\nBUSINESS TERM DEFINITIONS (from metadata.json):\n" + "\n".join(terms_lines) + "\n"
            prompt += terms_block
            log.debug("BUSINESS TERMS block added to prompt: %d terms", len(business_terms))

    if query is not None:
        mods = _select_rule_modules(
            query,
            query_frame=query_frame,
            selected_tables=selected_tables,
        )
        frame = query_frame if isinstance(query_frame, dict) else {}
        if mods["invoice"] or mods["tax"]:
            prompt += _INVOICE_ROUTING_BLOCK
        if mods["tax"]:
            prompt += _TAX_RULES_BLOCK
        prompt += get_metric_reference_block(
            metric_family=frame.get("metric_family"),
            metric=frame.get("metric"),
            include_tax=mods["tax"],
        )
        if mods["counting"]:
            prompt += _COUNTING_BLOCK
        if mods["document"]:
            prompt += _DOCUMENT_IDENTIFIER_BLOCK
        if mods["conversion"] or multi_table:
            prompt += _JOIN_BLOCK
        if mods["conversion"]:
            prompt += _CONVERSION_BLOCK
        if mods["pending"]:
            prompt += _PENDING_BLOCK
        if mods["delivery"]:
            prompt += _DELIVERY_BLOCK
        if mods["returns"]:
            prompt += _RETURNS_BLOCK
        if mods["balance_journal"]:
            prompt += _CUSTOMER_JOURNAL_BLOCK
        if mods["complex_date"]:
            prompt += _build_extended_date_block(c, fiscal_month)
    else:
        # Called without a query (e.g. regenerate) — inject all blocks
        prompt += _INVOICE_ROUTING_BLOCK
        prompt += _TAX_RULES_BLOCK
        prompt += get_metric_reference_block()
        prompt += _COUNTING_BLOCK
        prompt += _DOCUMENT_IDENTIFIER_BLOCK
        prompt += _JOIN_BLOCK
        prompt += _CONVERSION_BLOCK
        prompt += _PENDING_BLOCK
        prompt += _DELIVERY_BLOCK
        prompt += _RETURNS_BLOCK
        prompt += _build_extended_date_block(c, fiscal_month)

    return prompt


def _build_extended_date_block(date_col: str, fiscal_month: int) -> str:
    """Extended date patterns: quarterly, fiscal year, between-months, last N months.
    Only injected when the query contains quarter/fiscal/ytd/between keywords.
    """
    fm = fiscal_month
    return (
        f"\nEXTENDED DATE PATTERNS (col={date_col}):\n"
        f"Qn YYYY | col>=DATEFROMPARTS(YYYY,(n-1)*3+1,1) AND col<DATEFROMPARTS(YYYY,n*3+1,1) [Q4: col<DATEFROMPARTS(YYYY+1,1,1)]\n"
        f"  e.g. Q2 2025→col>=DATEFROMPARTS(2025,4,1) AND col<DATEFROMPARTS(2025,7,1)\n"
        f"fiscal YTD  | fsy=(MONTH(GETDATE())>={fm} ? YEAR(GETDATE()) : YEAR(GETDATE())-1); col>=DATEFROMPARTS(fsy,{fm},1) AND CAST(col AS DATE)<=CAST(GETDATE() AS DATE)\n"
        f"last fiscal | col>=DATEFROMPARTS(fsy-1,{fm},1) AND col<DATEFROMPARTS(fsy,{fm},1)  [fiscal month={fm}]\n"
        f"between M1–M2 YYYY | col>=DATEFROMPARTS(YYYY,M1,1) AND col<DATEFROMPARTS(YYYY,M2+1,1)\n"
        f"last N months | col>=DATEADD(MONTH,-N,DATEFROMPARTS(YEAR(GETDATE()),MONTH(GETDATE()),1)) AND col<DATEADD(DAY,1,CAST(GETDATE() AS DATE))\n"
    )


class NL2SQLGenerator:
    """
    Generates T-SQL from natural language using LLM with dynamic schema context.
    """

    def __init__(
        self,
        groq_client,
        schema_registry: SchemaRegistry,
        schema_linker: SchemaLinker,
        example_store: ExampleStore,
    ):
        self.groq_client = groq_client
        self.schema_registry = schema_registry
        self.schema_linker = schema_linker
        self.example_store = example_store

    def generate(
        self,
        query: str,
        resolved_entities: Dict[str, str] = None,
        session_context: Dict = None,
        max_tokens: int = 500,
    ) -> Tuple[str, List[TableInfo]]:
        """
        Generate T-SQL for a natural language query.

        Args:
            query: User's natural language question
            resolved_entities: Pre-resolved entity names {"CustomerName": "Prestige Construction LLC"}
            session_context: Previous conversation context for follow-ups
                             {"last_question": str, "last_sql": str, "last_entities": dict}
            max_tokens: Max tokens for LLM response

        Returns:
            (sql_string, selected_tables)
        """
        today = _date_cls.today().isoformat()
        link_hints = {
            "query_frame": (session_context or {}).get("query_frame"),
            "last_result_top_entity": (session_context or {}).get("last_result_top_entity"),
            "recent_turns": (session_context or {}).get("recent_turns"),
        }

        # Step 1: Schema linking — select relevant tables
        selected_tables, schema_ddl = self.schema_linker.link(query, **link_hints)
        selected_table_names = [t.name for t in selected_tables]

        # Step 2: Select few-shot examples
        examples = self.example_store.select_examples(
            query, selected_table_names, max_examples=SQL_AUTHOR_FEWSHOT_K
        )
        examples_text = self.example_store.format_examples(examples)

        # Step 3: Build prompt (use dynamic column names from metadata.json)
        date_col = (
            self.schema_registry.get_date_column("V_InvoiceHeader")
            or self.schema_registry.get_date_column("V_InvoiceDetail")
            or self.schema_registry.get_date_column()
            or "[Invoice Date]"
        )
        metrics = self.schema_registry.get_metric_columns()
        balance_col = self.schema_registry.get_merged_metric_columns().get("balance", "[Net Balance]")
        business_terms = self.schema_registry.get_business_terms()
        if business_terms:
            log.debug("BUSINESS TERMS loaded: %s", list(business_terms.keys()))
        multi_table = len(selected_tables) > 1
        # When enabled, request a structured SQL plan with a one-sentence
        # decision summary for every single-query NL2SQL call. This is a safe
        # reasoning summary for diagnostics, not user-visible chain-of-thought.
        use_cot = NL2SQL_COT_ENABLED
        system_prompt = _build_system_prompt(date_col=date_col, balance_col=balance_col,
                                             multi_table=multi_table, query=query,
                                             query_frame=link_hints.get("query_frame"),
                                             selected_tables=selected_tables,
                                             use_cot=use_cot, business_terms=business_terms,
                                             fiscal_month=_FISCAL_MONTH)
        user_prompt = self._build_user_prompt(
            query, schema_ddl, resolved_entities, examples_text, session_context, today=today
        )
        _log_prompt_budget(
            "nl2sql_generator",
            system_prompt,
            user_prompt,
            schema_ddl=schema_ddl,
            examples_text=examples_text,
        )

        # Step 4: LLM call
        log.info("NL2SQL generating for: %s (CoT=%s)", query[:100], use_cot)
        raw_output = self._call_llm(system_prompt, user_prompt, max_tokens)

        # Phase 2: Parse CoT JSON output with fallback to raw SQL
        sql, reasoning = self._parse_cot_output(raw_output, use_cot)

        if use_cot and not sql:
            log.warning("NL2SQL CoT parse produced no SQL — regenerating without CoT")
            sql = self.regenerate(
                query,
                schema_ddl,
                error_hint="CoT parse failed or returned non-SQL output",
                max_tokens=max_tokens,
            )
            if not sql:
                raise ValueError("CoT parse failed and regeneration returned empty SQL")

        # Step 5: Clean the output
        sql = self._clean_sql(sql)

        if not sql:
            log.warning("NL2SQL cleanup removed non-SQL output — regenerating from scratch")
            sql = self.regenerate(
                query,
                schema_ddl,
                error_hint="LLM output did not cleanly resolve to SQL",
                max_tokens=max_tokens,
            )
            if not sql:
                raise ValueError("NL2SQL cleanup and regeneration returned empty SQL")
            sql = self._clean_sql(sql)
            if not sql:
                raise ValueError("NL2SQL regeneration returned non-SQL output")

        log.info("NL2SQL generated SQL: %s | reasoning: %s", sql[:2000], reasoning if reasoning else "N/A")
        return sql, selected_tables, reasoning

    def generate_batch(
        self,
        queries: List[str],
        resolved_entities: Dict[str, str] = None,
        session_context: Dict = None,
        max_tokens: int = 900,
    ) -> List[Dict]:
        """Generate SQL for N independent parallel questions in a single LLM call.

        Returns a list of {"sql": str, "reasoning": Optional[str],
        "tables": List[TableInfo]} dicts, one per input query, in order.
        Raises on any structural failure (bad JSON, wrong array length, empty
        SQL); the caller falls back to per-query ``generate()``.
        """
        if not queries:
            raise ValueError("generate_batch called with no queries")

        today = _date_cls.today().isoformat()
        link_hints = {
            "query_frame": (session_context or {}).get("query_frame"),
            "last_result_top_entity": (session_context or {}).get("last_result_top_entity"),
            "recent_turns": (session_context or {}).get("recent_turns"),
        }


        # Per-query schema linking — keep each step's preferred table list for
        # the caller's bookkeeping; then build one merged DDL for the prompt.
        per_query_tables: List[List[TableInfo]] = []
        merged_table_names: List[str] = []
        merged_tables: List[TableInfo] = []
        for q in queries:
            sel, _ = self.schema_linker.link(q, **link_hints)
            per_query_tables.append(sel)
            for t in sel:
                if t.name not in merged_table_names:
                    merged_table_names.append(t.name)
                    merged_tables.append(t)

        combined_query = " ; ".join(queries)

        # Re-link on the concatenated query to get the union DDL that the
        # linker's own scoring would have produced. Fall back to the manual
        # union if the linker returns fewer tables than we gathered above.
        selected_tables, schema_ddl = self.schema_linker.link(combined_query, **link_hints)
        if {t.name for t in selected_tables} != set(merged_table_names):
            # Use the manually-unioned table list; rebuild DDL with it.
            ddl_parts = []
            for t in merged_tables:
                cols = self.schema_linker._select_relevant_columns(
                    t, combined_query, min_cols=6, max_cols=18,
                )
                ddl_parts.append(
                    self.schema_registry.format_table_ddl(
                        t, highlight_columns=cols, compact=True,
                    )
                )
            schema_ddl = "\n\n".join(ddl_parts)
            selected_tables = merged_tables

        selected_table_names = [t.name for t in selected_tables]
        examples = self.example_store.select_examples(
            combined_query, selected_table_names, max_examples=SQL_AUTHOR_FEWSHOT_K,
        )
        examples_text = self.example_store.format_examples(examples)

        date_col = (
            self.schema_registry.get_date_column("V_InvoiceHeader")
            or self.schema_registry.get_date_column("V_InvoiceDetail")
            or self.schema_registry.get_date_column()
            or "[Invoice Date]"
        )
        metrics = self.schema_registry.get_metric_columns()
        balance_col = self.schema_registry.get_merged_metric_columns().get("balance", "[Net Balance]")
        business_terms = self.schema_registry.get_business_terms()
        multi_table = len(selected_tables) > 1

        # Batch mode disables CoT so the output format is a clean JSON array,
        # not N nested reasoning blocks. Per-step reasoning isn't surfaced
        # to the user anyway — it only lives in logs.
        system_prompt = _build_system_prompt(
            date_col=date_col, balance_col=balance_col,
            multi_table=multi_table, query=combined_query,
            query_frame=link_hints.get("query_frame"),
            selected_tables=selected_tables,
            use_cot=False, business_terms=business_terms,
            fiscal_month=_FISCAL_MONTH,
        )

        # Build the user prompt body once (schema + entities + examples).
        # We strip the trailing "Question: <combined>" line that
        # ``_build_user_prompt`` appends and replace it with a numbered batch.
        base_prompt = self._build_user_prompt(
            combined_query, schema_ddl, resolved_entities, examples_text,
            session_context, today=today,
        )
        base_no_question = re.sub(r"\n*Question:\s.*$", "", base_prompt, flags=re.DOTALL).rstrip()

        numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(queries))
        batch_block = (
            f"Generate ONE SQL Server SELECT per question. The questions are "
            f"independent of each other.\n\n"
            f"Questions:\n{numbered}\n\n"
            f"Return ONLY a JSON object of this exact shape (no markdown, no prose):\n"
            f'{{"results": [{{"sql": "<SELECT ...>"}}, ...]}}\n'
            f"There must be exactly {len(queries)} entries in the results array, "
            f"in the same order as the questions above."
        )
        user_prompt = f"{base_no_question}\n\n{batch_block}"
        _log_prompt_budget(
            "nl2sql_generator_batch",
            system_prompt,
            user_prompt,
            schema_ddl=schema_ddl,
            examples_text=examples_text,
        )

        log.info("NL2SQL BATCH generating for %d queries", len(queries))

        from utils.token_tracker import track_token_usage

        def _do_batch_call(system_content):
            return create_structured_chat_completion(
                self.groq_client,
                {
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                },
                caller="NL2SQL BATCH GENERATOR",
                reasoning_effort="medium",
            )

        try:
            resp = _do_batch_call(_build_system_messages(system_prompt))
        except Exception as exc:
            if _PROMPT_CACHE_SUPPORTED and _looks_like_cache_marker_error(exc):
                _disable_prompt_cache(f"{type(exc).__name__}: {str(exc)[:120]}")
                resp = _do_batch_call(system_prompt)
            else:
                raise
        raw = (resp.choices[0].message.content or "").strip()
        if hasattr(resp, "usage") and resp.usage:
            track_token_usage(
                resp.usage.prompt_tokens, resp.usage.completion_tokens,
                caller="nl2sql_generator_batch",
            )
        else:
            update_token_counts(
                system_prompt + user_prompt, raw,
                caller="nl2sql_generator_batch",
            )

        text = raw
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
            text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        obj_match = re.search(r"\{.*\}", text, re.DOTALL)
        if not obj_match:
            raise ValueError(f"batch response missing JSON object: {raw[:200]}")
        parsed = json.loads(obj_match.group(0))
        results = parsed.get("results") if isinstance(parsed, dict) else None
        if not isinstance(results, list) or len(results) != len(queries):
            raise ValueError(
                f"batch returned {len(results) if isinstance(results, list) else 'non-list'} "
                f"entries, expected {len(queries)}"
            )

        out: List[Dict] = []
        for i, entry in enumerate(results):
            if not isinstance(entry, dict):
                raise ValueError(f"batch entry {i} not an object")
            sql = self._clean_sql(entry.get("sql", "") or "")
            if not sql:
                raise ValueError(f"batch entry {i} has empty sql")
            out.append({
                "sql": sql,
                "reasoning": (entry.get("reasoning") or None),
                "tables": per_query_tables[i],
            })

        log.info("[NL2SQL] batch → %d SQLs in 1 call", len(out))
        return out

    # Error keywords that indicate column/table naming issues (lightweight column list suffices)
    _SCHEMA_ERROR_KEYWORDS = [
        "invalid column", "unknown column", "unknown table",
        "not found", "ambiguous column", "multi-part identifier",
    ]

    def _tables_referenced_in(self, sql: str) -> List[TableInfo]:
        """Return TableInfo objects for view/table names that appear in `sql`.

        Plain substring check against registered table names — no regex. Lets
        the correction prompt include column hints only for the tables the
        failed SQL actually touches, instead of the entire catalog.
        """
        if not sql:
            return []
        sql_upper = sql.upper()
        return [
            t for t in self.schema_registry.tables.values()
            if t.name.upper() in sql_upper
        ]

    # Error keywords that indicate structural rewrite (full DDL required)
    _STRUCTURAL_ERROR_KEYWORDS = [
        "dense_rank", "row_number", "rank position", "rewrite",
        "restructure", "cte", "union",
    ]

    @staticmethod
    def _simplify_error(error: str) -> str:
        """Strip verbose ODBC / SQL Server boilerplate from error messages."""
        cleaned = re.sub(
            r"\[Microsoft\]\[ODBC Driver \d+ for SQL Server\]\[SQL Server\]",
            "", error,
        )
        cleaned = re.sub(r"\s*\(\d+\)\s*\(SQLExecDirectW\)", "", cleaned)
        cleaned = re.sub(r"\s*\(\d+\)$", "", cleaned)
        cleaned = re.sub(r"^'?\d+'?,?\s*", "", cleaned)
        # Strip outer RuntimeError / pyodbc.Error wrapper
        cleaned = re.sub(r"^SQL execution failed:\s*", "", cleaned)
        cleaned = re.sub(r"^\(['\"]\d+['\"],\s*['\"]", "", cleaned)
        cleaned = re.sub(r"['\"]\)$", "", cleaned)
        return cleaned.strip()

    def correct(
        self,
        original_sql: str,
        errors: List[str],
        query: str,
        schema_ddl: str,
        max_tokens: int = 500,
        force_schema: bool = False,
    ) -> str:
        """
        Ask the LLM to correct invalid SQL based on validation errors.

        Args:
            force_schema: When True, always include full DDL (for structural rewrites).

        Returns corrected SQL string.
        """
        # Simplify verbose SQL Server / ODBC error messages
        simplified_errors = [self._simplify_error(e) for e in errors]

        system_prompt = (
            "You are a SQL Server expert.\n\n"
            "Return ONLY a valid SQL SELECT query.\n"
            "Do NOT include explanations, comments, or any text before or after SQL.\n"
            "The output MUST start with SELECT or WITH."
        )

        # Three-tier schema inclusion to optimize tokens:
        # 1. Full DDL: structural rewrites (ordinal, CTE, UNION) or force_schema
        # 2. Column list only: column/table name errors (lightweight, saves ~250 tokens)
        # 3. No schema: pure syntax fixes
        errors_lower = " ".join(err.lower() for err in errors)

        needs_full_schema = force_schema or any(
            kw in errors_lower for kw in self._STRUCTURAL_ERROR_KEYWORDS
        )
        needs_column_hint = (not needs_full_schema) and any(
            kw in errors_lower for kw in self._SCHEMA_ERROR_KEYWORDS
        )

        correction_prompt = "Fix this SQL Server query.\n\n"
        if needs_full_schema and schema_ddl:
            correction_prompt += f"Schema:\n{schema_ddl}\n\n"
        elif needs_column_hint:
            referenced = self._tables_referenced_in(original_sql)
            col_list = self.schema_registry.format_column_list(
                tables=referenced or None
            )
            correction_prompt += f"{col_list}\n\n"
        correction_prompt += (
            f"Original question: {query}\n\n"
            f"SQL:\n{original_sql}\n\n"
            f"Error:\n" + "\n".join(f"- {e}" for e in simplified_errors) + "\n\n"
            f"Return ONLY the corrected SELECT query."
        )
        _log_prompt_budget(
            "nl2sql_correct",
            system_prompt,
            correction_prompt,
            schema_ddl=schema_ddl if needs_full_schema else "",
        )

        raw = self._call_llm(system_prompt, correction_prompt, max_tokens)
        sql = self._clean_sql(raw)

        # Safety net: if _clean_sql result doesn't look like SQL, try extracting
        if sql and not sql.strip().upper().startswith(("SELECT", "WITH")):
            extracted = self._extract_sql(raw)
            if extracted:
                sql = self._clean_sql(extracted)

        return sql

    def regenerate(
        self,
        query: str,
        schema_ddl: str,
        error_hint: str = "",
        max_tokens: int = 400,
    ) -> str:
        """
        Regenerate SQL from scratch when initial generation or correction failed.
        Uses a more explicit prompt with full schema context.

        Args:
            error_hint: Previous failure context so LLM avoids same mistake.
        """
        today = _date_cls.today().isoformat()
        date_col = self.schema_registry.get_date_column() or "[Invoice Date]"
        metrics = self.schema_registry.get_metric_columns()
        balance_col = self.schema_registry.get_merged_metric_columns().get("balance", "[Net Balance]")
        system_prompt = _build_system_prompt(date_col=date_col, balance_col=balance_col,
                                             multi_table=True, fiscal_month=_FISCAL_MONTH)

        regenerate_prompt = (
            f"You MUST generate a SQL query for this question. Do NOT return empty.\n\n"
            f"Today's date: {today}\n\n"
            f"Database Schema:\n{schema_ddl}\n\n"
            f"Question: {query}\n\n"
        )

        if error_hint:
            regenerate_prompt += f"Previous attempt failed with: {error_hint}\nAvoid this mistake.\n\n"

        regenerate_prompt += (
            f"Instructions:\n"
            f"- For period comparisons (this month vs last month), use UNION ALL with labeled [Result Type]\n"
            f"- For multi-month ranges (march and april, jan to june), use a single WHERE spanning both months (NOT UNION ALL)\n"
            f"- For ranking queries (Nth top), use DENSE_RANK() in a CTE\n"
            f"- Use only columns from the schema above\n"
            f"- Never guess or invent schema names. If the schema cannot support the request, return an empty SQL string.\n\n"
            f"Return ONLY the SQL query."
        )

        log.info("NL2SQL regenerating for: %s", query[:100])
        _log_prompt_budget(
            "nl2sql_regenerate",
            system_prompt,
            regenerate_prompt,
            schema_ddl=schema_ddl,
        )
        sql = self._call_llm(system_prompt, regenerate_prompt, max_tokens)
        return self._clean_sql(sql)

    def _build_user_prompt(
        self,
        query: str,
        schema_ddl: str,
        resolved_entities: Dict[str, str] = None,
        examples_text: str = "",
        session_context: Dict = None,
        today: str = "",
    ) -> str:
        """Assemble the user prompt with all context sections."""
        parts = []

        # Today's date (dynamic — kept here so system prompt stays cacheable)
        if today:
            parts.append(f"Today: {today}")

        # Schema DDL (semi-static — same table most queries)
        parts.append(f"Database Schema:\n{schema_ddl}")

        # Few-shot examples
        if examples_text:
            parts.append(f"Examples:\n{examples_text}")

        # Entity values — merge known values and resolved entities into one section
        # Pop brand filters first so we can suppress their columns from known_values
        # (otherwise the LLM sees a name list alongside the LIKE instruction and
        # inlines it as IN(…), bypassing the LIKE).
        brand_filters: dict = {}
        cross_collision: dict = {}
        if resolved_entities:
            brand_filters = resolved_entities.pop("_brand_filters", {}) or {}
            cross_collision = resolved_entities.pop("_cross_column_collision", {}) or {}

        entity_lines = []
        if resolved_entities and "_known_values" in resolved_entities:
            known = resolved_entities.pop("_known_values")
            referenced_cols = {k for k in resolved_entities.keys() if not k.startswith("_")}
            for col, values in known.items():
                if not referenced_cols or col not in referenced_cols:
                    continue
                if col in brand_filters:
                    # Brand LIKE filter already added below — skip the name list to
                    # prevent the LLM from converting it to an IN(…) clause.
                    continue
                entity_lines.append(f"- [{col}] (known): {', '.join(values[:SQL_AUTHOR_MAX_KNOWN_VALUES])}")

        if resolved_entities:
            for col, value in resolved_entities.items():
                if col.startswith("_"):
                    continue  # internal markers (_raw, _cross_column_collision, etc.)
                if isinstance(value, list):
                    vals = ", ".join(f"'{v}'" for v in value)
                    entity_lines.append(f"- [{col}] = {vals}")
                else:
                    entity_lines.append(f"- [{col}] = '{value}'")

        # Check if a Product Code entity is present — if so, skip any Product Name LIKE
        # filters because the code uniquely identifies the product already.
        _has_product_code = any(
            "product" in k.lower() and "code" in k.lower()
            for k in (resolved_entities or {})
            if not k.startswith("_")
        )
        def _br(name: str) -> str:
            """Wrap column in [brackets] if not already bracketed."""
            n = name.strip()
            if n.startswith("[") and n.endswith("]"):
                return n
            return f"[{n}]"

        primary_brand_col: Optional[str] = None
        for col, brand_kw in brand_filters.items():
            if _has_product_code and "product name" in col.lower():
                continue  # Product Code present — drop redundant name LIKE filter
            bcol = _br(col)
            if primary_brand_col is None:
                primary_brand_col = bcol
            entity_lines.append(f"- {bcol} LIKE '%{brand_kw}%'")

        # Build a negative constraint from the cross-column collision marker so the
        # LLM can't fall back to a column the user explicitly rejected.
        _TYPE_TO_DEFAULT_COL = {
            "customer": "Customer Name",
            "product": "Product Name",
            "salesman": "Salesman",
            "location": "Location Name",
        }
        rejected_cols: list = []
        if cross_collision:
            other_types = cross_collision.get("other_cols") or []
            for t in other_types:
                cname = _TYPE_TO_DEFAULT_COL.get(str(t).lower())
                if cname:
                    rejected_cols.append(_br(cname))

        if entity_lines:
            like_lines = [l for l in entity_lines if " LIKE " in l]
            exact_lines = [l for l in entity_lines if " LIKE " not in l]
            if exact_lines:
                parts.append("Entity values — MUST use these exact column = 'value' in WHERE (do NOT use names from the question):\n" + "\n".join(exact_lines))
            if like_lines:
                ex_col = primary_brand_col or "[Customer Name]"
                hard_rule = ""
                if primary_brand_col and rejected_cols:
                    hard_rule = (
                        f" HARD RULE — filter ONLY on {primary_brand_col}; "
                        f"do NOT use {', '.join(rejected_cols)}."
                    )
                parts.append(
                    f"Brand/keyword filter — MUST use LIKE '%keyword%' in WHERE (do NOT convert to IN or =)."
                    f"{hard_rule}"
                    f" Multiple rows will match, so you MUST: (1) include the LIKE column in SELECT,"
                    f" (2) GROUP BY that column. Example: SELECT {ex_col}, SUM([Net Total]) AS Sales"
                    f" FROM ... WHERE {ex_col} LIKE '%keyword%' GROUP BY {ex_col}:\n"
                    + "\n".join(like_lines)
                )

        # Session context for follow-ups (dynamic)
        if session_context:
            ctx_parts = []
            was_rewritten = bool(session_context.get("was_rewritten"))
            is_followup = bool(session_context.get("is_followup"))
            query_frame = session_context.get("query_frame") or {}

            if query_frame:
                frame_lines = []
                for key in (
                    "intent", "metric", "metric_family", "dimension", "limit", "rank_position",
                    "period_keyword", "comparison_period_keyword", "tax_mode",
                    "result_scope", "sort", "grain", "conversion_status",
                    "source_document", "target_document", "document_type",
                ):
                    val = query_frame.get(key)
                    if val not in (None, "", [], {}):
                        line = f"- {key}: {val}"
                        if key in ("period_keyword", "comparison_period_keyword"):
                            from pipeline.context_resolver import period_label_from_keyword
                            label = period_label_from_keyword(str(val))
                            if label:
                                line += f" ({label})"
                        frame_lines.append(line)
                entities = query_frame.get("entities") or {}
                if entities:
                    frame_lines.append(
                        "- entities: "
                        + ", ".join(f"{k}={v}" for k, v in entities.items() if v)
                    )
                if frame_lines:
                    parts.append(
                        "Normalized query frame (source of truth for this turn):\n"
                        + "\n".join(frame_lines)
                    )
                _is_doc_list = (
                    str(query_frame.get("intent") or "").lower() == "list"
                    and str(query_frame.get("metric_family") or "").lower() == "identifier"
                    and query_frame.get("document_type")
                    and re.sub(r"[^a-z0-9]+", "", str(query_frame.get("metric") or "").lower()).rstrip("s")
                    == re.sub(r"[^a-z0-9]+", "", str(query_frame.get("document_type") or "").lower()).rstrip("s")
                )
                _is_prior_doc = (
                    str(query_frame.get("result_scope") or "").lower() == "prior_result"
                    and query_frame.get("document_type")
                )
                if _is_doc_list or _is_prior_doc:
                    doc_identifier = None
                    doc_row_columns = []
                    try:
                        from pipeline.semantic_contract import build_expected_contract
                        expected_contract = build_expected_contract(
                            query_frame,
                            query_text=query,
                            raw_query=str(session_context.get("raw_query") or query),
                            schema_registry=self.schema_registry,
                        )
                        doc_identifier = expected_contract.get("document_identifier")
                        doc_row_columns = expected_contract.get("document_row_columns") or []
                    except Exception:
                        doc_identifier = None
                        doc_row_columns = []
                    identifier_hint = ""
                    if doc_identifier:
                        identifier_hint = (
                            f" Required document identifier: select "
                            f"{doc_identifier.get('table')}.[{doc_identifier.get('column')}] "
                            "as a visible row-level column."
                        )
                    if doc_row_columns:
                        identifier_hint += (
                            " Required row display columns from metadata: "
                            + ", ".join(f"[{col}]" for col in doc_row_columns)
                            + "."
                        )
                    parts.append(
                        "Document record list shape: return row-level document details, not only the document number. "
                        "Select the document identifier plus useful display columns from the chosen document table "
                        "(date, customer/entity, and amount columns when available)."
                        + identifier_hint
                        + " Do not aggregate unless the frame asks for count/total/ranking."
                    )

            if is_followup and session_context.get("last_question"):
                ctx_parts.append(f"Previous question: {session_context['last_question']}")
            # Inject Previous SQL only for follow-ups that were NOT already
            # rewritten into a standalone form. When the upstream rewriter has
            # produced a self-contained query, showing the old SQL biases the
            # LLM toward copy-pasting it (and was the root cause of the
            # "invented SUM aggregation" regression on short follow-ups).
            if session_context.get("last_sql") and is_followup and not was_rewritten:
                ctx_parts.append(f"Previous SQL: {session_context['last_sql']}")
                ctx_parts.append(
                    "FOLLOW-UP: preserve Previous SQL's SELECT, FROM/JOIN, GROUP BY, ORDER BY, TOP N — "
                    "only swap the date-filter predicate when Question changes the period."
                )

            # Structural hints from the chain's anchor (most recent
            # non-follow-up). Cheap insurance: if the rewriter dropped a
            # nuance, this re-asserts the original TOP N / GROUP BY / ORDER BY.
            base_struct = session_context.get("base_structural") or {}
            recent_turns = session_context.get("recent_turns") or []
            if is_followup and recent_turns and not was_rewritten:
                recent_lines: list[str] = []
                for turn in recent_turns[-2:]:
                    if not isinstance(turn, dict):
                        continue
                    role = "User" if (turn.get("role") or "").lower() == "user" else "Assistant"
                    content = (turn.get("content") or "").strip()
                    if content:
                        recent_lines.append(f"- {role}: {content[:220]}")
                if recent_lines:
                    ctx_parts.append(
                        "Recent conversation excerpt:\n" + "\n".join(recent_lines)
                    )
            if is_followup and base_struct and any(base_struct.get(k) for k in
                                                   ("top_n", "group_by", "order_by")):
                hint_lines = [
                    "Base query structure (preserve unless the current Question "
                    "explicitly contradicts it):"
                ]
                if base_struct.get("top_n"):
                    hint_lines.append(f"- TOP {base_struct['top_n']}")
                if base_struct.get("group_by"):
                    hint_lines.append(f"- GROUP BY: {', '.join(base_struct['group_by'])}")
                if base_struct.get("order_by"):
                    hint_lines.append(f"- ORDER BY: {base_struct['order_by']}")
                if base_struct.get("has_aggregate"):
                    hint_lines.append("- Has aggregation: yes")
                ctx_parts.append("\n".join(hint_lines))

            # Actual values from the prior query result — resolves implicit references
            # like "in that" / "from those" to concrete values (e.g. month=4 → April).
            # Gate on result-set deictic: when the user is NOT referencing the prior
            # rows ("in this/that", "among those", "of the top N"), this summary
            # only feeds hallucination (e.g. an [Invoice No] from row 1 becoming a
            # literal filter). Mirror the sql_author.py prior_rows gate.
            result_summary = session_context.get("base_result_summary")
            if result_summary and is_followup:
                from pipeline.context_resolver import RESULT_SET_DEICTIC_PAT
                _rs_raw_q = (query or "").lower()
                _frame_scope = (query_frame.get("result_scope") if isinstance(query_frame, dict) else None)
                if RESULT_SET_DEICTIC_PAT.search(_rs_raw_q) or _frame_scope == "prior_result":
                    ctx_parts.append(f"Previous result values: {result_summary}")

            # Structured inherited filters — always injected on follow-ups, even
            # when was_rewritten=True. Belt-and-suspenders: the rewriter may
            # produce a terse standalone like "for customer Madau in January,
            # which invoice date had the highest sales" — the SQL generator
            # still benefits from seeing the explicit (column = value) filter
            # and prior-result row values so it cannot silently drop them.
            result_shape = session_context.get("last_result_shape") or {}
            if is_followup and isinstance(result_shape, dict) and result_shape:
                shape_bits = []
                for key in ("row_count", "column_count", "has_dates", "has_amounts"):
                    val = result_shape.get(key)
                    if val not in (None, "", [], {}):
                        shape_bits.append(f"{key}={val}")
                group_keys = result_shape.get("group_keys") or []
                if group_keys:
                    shape_bits.append("group_keys=" + ", ".join(str(k) for k in group_keys[:5]))
                if shape_bits:
                    ctx_parts.append("Previous result shape:\n- " + "\n- ".join(shape_bits))

            inh = session_context.get("inherited_filters") or {}
            if is_followup and inh:
                inh_lines: list[str] = []
                inh_entity = inh.get("entity") or {}
                for col, val in inh_entity.items():
                    if isinstance(col, str) and isinstance(val, str) and val:
                        # Column may already be bracketed; preserve as-is.
                        col_disp = col if col.startswith("[") else f"[{col}]"
                        inh_lines.append(f"- {col_disp} = '{val}'")
                inh_date_kw = inh.get("date_keyword") or inh.get("last_date_keyword")
                if inh_date_kw:
                    from pipeline.context_resolver import period_label_from_keyword
                    label = period_label_from_keyword(str(inh_date_kw))
                    date_display = f"{inh_date_kw} ({label})" if label else inh_date_kw
                    inh_lines.append(f"- MANDATORY date filter (must be in WHERE clause): {date_display}")
                prior_rows = inh.get("prior_rows") or []
                if prior_rows:
                    _row_strs = []
                    for r in prior_rows[:10]:
                        if isinstance(r, dict):
                            _row_strs.append(
                                ", ".join(f"{k}={v}" for k, v in list(r.items())[:4])
                            )
                    if _row_strs:
                        inh_lines.append(
                            "- Prior-turn sample values (reference only — resolve 'these'/'among those' references, "
                            + "do NOT use as literal WHERE IN to replace mandatory date/entity filters): "
                            + "; ".join(_row_strs)
                        )
                if inh_lines:
                    ctx_parts.append(
                        "Inherited context from prior turn (mandatory filters MUST be in WHERE clause; "
                        "prior sample values are reference only):\n"
                        + "\n".join(inh_lines)
                    )

            if ctx_parts:
                parts.append("Context (follow-up):\n" + "\n".join(ctx_parts))

        # Country-based tax disambiguation hint
        cc = (session_context or {}).get("company_country", "")
        if cc:
            is_india = cc.lower() in ("india", "bharat", "in")
            tax_col = "[GST Amount]" if is_india else "[VAT Amount]"
            tax_pct = "[GST Percentage]" if is_india else "[VAT Percentage]"
            parts.append(
                f"Company country: {cc}. "
                f"Use {tax_col}/{tax_pct} for tax amounts. "
                f"When the query mentions 'tax' or 'excluding tax', "
                f"use {tax_col}."
            )

        # The actual question (dynamic)
        parts.append(f"Question: {query}")

        return "\n\n".join(parts)

    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Make the LLM call via Groq."""
        from utils.token_tracker import track_token_usage

        def _do_call(system_content):
            return create_reasoning_chat_completion(
                self.groq_client,
                {
                    "model": LLM_MODEL,
                    "messages": [
                        {"role": "system", "content": system_content},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
                caller="NL2SQL GENERATOR",
                reasoning_effort="medium",
                minimum_output_tokens=1024,
            )

        try:
            resp = _do_call(_build_system_messages(system_prompt))
        except Exception as exc:
            if _PROMPT_CACHE_SUPPORTED and _looks_like_cache_marker_error(exc):
                _disable_prompt_cache(f"{type(exc).__name__}: {str(exc)[:120]}")
                resp = _do_call(system_prompt)
            else:
                raise
        raw = resp.choices[0].message.content.strip()
        # Use real token counts from API response instead of tiktoken approximation
        if hasattr(resp, "usage") and resp.usage:
            track_token_usage(resp.usage.prompt_tokens, resp.usage.completion_tokens,
                              caller="nl2sql_generator")
        else:
            update_token_counts(system_prompt + user_prompt, raw, caller="nl2sql_generator")
        return raw

    @staticmethod
    def _clean_sql(raw: str) -> str:
        """Clean LLM output to extract pure SQL."""
        sql = raw.strip()

        # Remove markdown code fences
        if sql.startswith("```"):
            lines = sql.split("\n")
            # Remove first line (```sql or ```)
            lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            sql = "\n".join(lines).strip()

        # Remove leading "SQL:" or "sql:" prefix
        sql = re.sub(r"^(?:SQL|sql)\s*:\s*", "", sql)

        # Remove trailing semicolons (we add our own safety later if needed)
        sql = sql.rstrip(";").strip()

        # Remove any remaining backticks
        sql = sql.replace("`", "")

        if not SQL_USE_NOLOCK:
            sql = re.sub(r"\s+WITH\s*\(\s*NOLOCK\s*\)", "", sql, flags=re.IGNORECASE)

        # Detect truncation: count unclosed brackets outside string literals
        in_string = False
        open_brackets = 0
        close_brackets = 0
        for ch in sql:
            if ch == "'":
                in_string = not in_string
            elif not in_string:
                if ch == "[":
                    open_brackets += 1
                elif ch == "]":
                    close_brackets += 1
        if open_brackets != close_brackets:
            log.warning(
                "SQL truncation detected: %d [ vs %d ] — returning empty to trigger regeneration",
                open_brackets, close_brackets,
            )
            return ""

        upper = sql.upper()
        if not upper.startswith(("SELECT", "WITH")):
            extracted = NL2SQLGenerator._extract_sql(sql)
            if extracted and extracted.upper().startswith(("SELECT", "WITH")):
                log.debug("SQL cleanup recovered SQL from mixed output")
                return NL2SQLGenerator._clean_sql(extracted.strip())
            log.warning("SQL cleanup found no SQL-looking output — returning empty")
            return ""

        return sql

    @staticmethod
    def _parse_cot_output(raw_output: str, use_cot: bool) -> Tuple[str, Optional[str]]:
        """
        Parse structured SQL-plan JSON output with fallback to raw SQL.

        When use_cot is True, the LLM outputs JSON with {reasoning, tables_needed, sql}.
        We parse this to extract SQL and optionally log reasoning.

        On JSON parse failure, we only fall back to text that still looks like
        SQL. If the output is prose, return an empty SQL string so the caller
        can regenerate instead of trusting a shaky fallback.

        Returns: (sql_string, reasoning_string_or_None)
        """
        if not use_cot:
            # Legacy behavior: no CoT, treat entire output as SQL
            return raw_output.strip(), None

        # Try to parse JSON
        text = raw_output.strip()

        # Remove markdown code fences if present
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
            text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)

        parsed = extract_json_object(text)
        if parsed:
            sql = str(parsed.get("sql") or "").strip()
            reasoning = str(parsed.get("reasoning") or "").strip()
            if sql:
                log.debug("[SQLPlan] Parsed JSON: summary=%s", reasoning[:200])
                return sql, reasoning if reasoning else None

        # Fallback: only accept the output if it still looks like SQL.
        extracted = NL2SQLGenerator._extract_sql(text)
        candidate = extracted or text.strip()
        if candidate.upper().startswith(("SELECT", "WITH")):
            log.debug("[SQLPlan] No valid JSON found — using SQL-looking fallback")
            return candidate, None

        log.warning("[SQLPlan] No valid JSON/SQL found — returning empty to trigger regeneration")
        return "", None

    @staticmethod
    def _extract_sql(text: str) -> str:
        """Extract SQL from mixed text/SQL output.

        Safety net for when LLM mixes explanation with SQL.
        Returns the extracted SQL, or empty string if no SQL found.
        """
        upper = text.upper()
        select_idx = upper.find("SELECT")
        with_idx = upper.find("WITH")
        start = -1
        if with_idx != -1 and (select_idx == -1 or with_idx < select_idx):
            start = with_idx
        elif select_idx != -1:
            start = select_idx
        if start != -1:
            return text[start:].strip()
        return ""
