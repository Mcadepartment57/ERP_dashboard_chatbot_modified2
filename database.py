"""
Unified database module for Dashboard + Chatbot.
Uses the centralized connection pool from db_pool.py.
"""
import pyodbc
from datetime import datetime, timedelta
import logging
from logging.handlers import RotatingFileHandler
from dotenv import load_dotenv
import pandas as pd
import re

from db_pool import get_connection

load_dotenv()

logger = logging.getLogger(__name__)


def safe(value, default=0):
    return default if value is None else value


def safe_str(value, default=""):
    return default if value is None else value


# --------------- Connection helpers (thin wrappers around db_pool) ---------------

def get_db_connection():
    """Get a database connection from the centralized pool."""
    try:
        return get_connection()
    except Exception as e:
        user_message = "Unable to connect to the database right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def close_db_connection(conn):
    """Close/return connection."""
    try:
        if conn:
            conn.close()
    except Exception:
        pass


# --------------- Company ---------------

def get_company_code():
    """Fetch CompanyCode from tblCompany for the current database. Used as model cache key."""
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT TOP 1 CompanyCode FROM tblCompany")
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        if not row or not row[0]:
            return None
        return row[0].strip()
    except Exception as e:
        if conn:
            close_db_connection(conn)
        logger.error(f"Failed to fetch CompanyCode: {str(e)}", exc_info=True)
        return None


def get_company_start_date():
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT StartDate FROM tblCompany")
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        if not row:
            return None
        return row[0].strftime("%Y-%m-%d")
    except Exception as e:
        if conn:
            close_db_connection(conn)
        return None


def get_company_country():
    """Return the current company country from tblCompany."""
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT TOP 1 Country FROM tblCompany")
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        if not row or not row[0]:
            return None
        return str(row[0]).strip()
    except Exception as e:
        if conn:
            close_db_connection(conn)
        return None

# --------------- Dashboard Settings ---------------

def _normalize_dashboard_name(dashboard_name):
    dashboard_name = (dashboard_name or "sales").strip().lower()
    return dashboard_name[:50] if dashboard_name else "sales"


def save_dashboard_settings(username, items, dashboard_name="sales"):
    conn = None
    cursor = None
    try:
        username = username.strip().lower()
        dashboard_name = _normalize_dashboard_name(dashboard_name)
        conn = get_db_connection()
        cursor = conn.cursor()
        checkbox_ids = [item.get("id", "") for item in items if item.get("id")]
        if checkbox_ids:
            placeholders = ",".join("?" for _ in checkbox_ids)
            cursor.execute(
                f"""
                DELETE FROM tblDashboardSettings
                WHERE Username = ?
                  AND dashboardname = ?
                  AND CheckboxID IN ({placeholders})
                """,
                (username, dashboard_name, *checkbox_ids)
            )
        inserted = 0
        now = datetime.now()
        for item in items:
            checkbox_id = item.get("id", "")
            if not checkbox_id:
                continue
            cursor.execute("""
                INSERT INTO tblDashboardSettings
                (UserID, Username, dashboardname, Title, Type, Applied, CheckboxID, SavedDateTime)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                0,
                username,
                dashboard_name,
                item.get("title", ""),
                item.get("type", "card"),
                int(item.get("applied", 0)),
                checkbox_id,
                now
            ))
            inserted += cursor.rowcount
        if inserted == 0:
            raise RuntimeError("No dashboard settings inserted")
        conn.commit()
        return {"status": "success"}
    except Exception as e:
        if conn:
            conn.rollback()
        logger.error(f"Error saving dashboard settings: {e}")
        return {"status": "error", "message": str(e)}
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_dashboard_settings(username, dashboard_name="sales"):
    conn = None
    cursor = None
    try:
        username = username.strip().lower()
        dashboard_name = _normalize_dashboard_name(dashboard_name)
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT Title, Type, Applied, CheckboxID
            FROM tblDashboardSettings
            WHERE Username = ?
              AND dashboardname = ?
        """, (username, dashboard_name))
        rows = cursor.fetchall()
        settings = [{
            "id": r.CheckboxID,
            "title": r.Title,
            "type": r.Type,
            "applied": int(r.Applied)
        } for r in rows]
        return {"settings": settings}
    except Exception as e:
        logger.error(f"Error fetching dashboard settings: {e}")
        return {"settings": []}
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# --------------- Recent Activity ---------------

def get_recent_activity(filter_value='today', start_date=None, end_date=None, limit=10, offset=0, transaction_type=None):
    conn = None
    cursor = None
    try:
        today = datetime.now()

        if filter_value == 'today':
            start_dt = today.replace(hour=0, minute=0, second=0, microsecond=0)
            end_dt = today.replace(hour=23, minute=59, second=59, microsecond=999999)
        elif filter_value == 'yesterday':
            y = today - timedelta(days=1)
            start_dt = y.replace(hour=0, minute=0, second=0, microsecond=0)
            end_dt = y.replace(hour=23, minute=59, second=59, microsecond=999999)
        elif filter_value == 'this-week':
            start_dt = (today - timedelta(days=today.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
            end_dt = today.replace(hour=23, minute=59, second=59, microsecond=999999)
        elif filter_value == 'custom-date-range' or (start_date or end_date):
            if start_date and end_date:
                start_dt = datetime.strptime(start_date, "%Y-%m-%d")
                end_dt = datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, second=59, microsecond=999999)
            else:
                start_dt = today.replace(hour=0, minute=0, second=0, microsecond=0)
                end_dt = today.replace(hour=23, minute=59, second=59, microsecond=999999)
        else:
            start_dt = today.replace(hour=0, minute=0, second=0, microsecond=0)
            end_dt = today.replace(hour=23, minute=59, second=59, microsecond=999999)

        start_str = start_dt.strftime('%Y-%m-%d %H:%M:%S')
        end_str = end_dt.strftime('%Y-%m-%d %H:%M:%S')

        conn = get_db_connection()
        cursor = conn.cursor()

        try:
            offset_int = int(offset)
            limit_int = int(limit)
        except Exception:
            offset_int = 0
            limit_int = 10

        if str(filter_value or "").strip().lower() == "all":
            where_parts = ["1=1"]
            params = []
        else:
            where_parts = ["Date BETWEEN ? AND ?"]
            params = [start_str, end_str]

        type_values = []
        if transaction_type:
            if isinstance(transaction_type, (list, tuple, set)):
                raw_type_values = transaction_type
            else:
                raw_type_values = str(transaction_type).split(",")
            type_values = [str(value).strip().lower() for value in raw_type_values if str(value).strip()]

        if type_values:
            placeholders = ", ".join(["?"] * len(type_values))
            where_parts.append(f"LOWER(LTRIM(RTRIM(TransactionType))) IN ({placeholders})")
            params.extend(type_values)

        where_sql = " AND ".join(where_parts)
        # Sales dashboard panel: Recent Activity (paged activity rows).
        query = f"""
            SELECT ID, Type, Summary, Date, TransactionType
            FROM tblLogSummary
            WHERE {where_sql}
            ORDER BY Date DESC
            OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
        """

        cursor.execute(query, params + [offset_int, limit_int])
        rows = cursor.fetchall() or []

        activities = []
        action_patterns = [r'\binserted\b', r'\bupdated\b', r'\bdeleted\b']

        for r in rows:
            raw_summary = (r.Summary or "").strip()
            normalized = " ".join(raw_summary.split())

            user = ""
            m = re.search(r'\bby\s+([^\.,;\n]+)', normalized, flags=re.IGNORECASE)
            if m:
                user_name = m.group(1).strip()
                user_name = re.sub(r'[^\w\s\-@\.]', '', user_name)
                user = f"By {user_name}"

            lower = normalized.lower()
            action = ""
            for pat in action_patterns:
                if re.search(pat, lower):
                    action = re.search(pat, lower).group(0).capitalize()
                    break

            if re.search(r'\bby\b', lower):
                entity_candidate = re.split(r'\bby\b', normalized, flags=re.IGNORECASE)[0].strip()
            else:
                entity_candidate = normalized

            entity_candidate = re.sub(r'(?i)^\s*(inserted|updated|deleted)\b[:\-\s]*', '', entity_candidate).strip()
            entity_candidate = re.sub(r'(?i)\s*\b(inserted|updated|deleted)\s*$', '', entity_candidate).strip()

            if not entity_candidate or entity_candidate.strip() == "":
                type_val = r.Type.strip() if hasattr(r, 'Type') and r.Type else ""
                description = type_val if type_val else "Activity"
            else:
                description = entity_candidate[:200]

            details = f"{action} {user}".strip()

            try:
                date_text = r.Date.strftime('%d %b %Y, %I:%M %p') if r.Date else None
            except Exception:
                date_text = None

            activities.append({
                "id": getattr(r, 'ID', None),
                "description": description,
                "details": details,
                "date": date_text,
                "transaction_type": getattr(r, "TransactionType", None)
            })

        # Sales dashboard panel: Recent Activity (pagination total).
        count_q = f"SELECT COUNT(*) FROM tblLogSummary WHERE {where_sql}"
        cursor.execute(count_q, params)
        total_row = cursor.fetchone()
        total = int(total_row[0]) if total_row and len(total_row) > 0 else 0

        return {
            "activities": activities,
            "has_more": (offset_int + limit_int) < total,
            "total": total
        }

    except Exception as e:
        logger.error("get_recent_activity failed", exc_info=True)
        raise RuntimeError("Unable to fetch recent activities right now.")
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        try:
            if conn is not None:
                close_db_connection(conn)
        except Exception:
            pass


# --------------- Summary Metrics ---------------

def get_summary_metrics(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        today = datetime.now().date()
        current_month = today.month
        current_year = today.year

        # Sales dashboard cards: Sales Today, Avg Order Value,
        # Total Sales This Month, Total Sales This Year, and Total Invoices.
        cursor.execute("""
            SELECT
                SUM(CASE WHEN CAST(InvoiceDate AS DATE) = ? THEN NetTotal ELSE 0 END) AS sales_today,
                SUM(CASE WHEN MONTH(InvoiceDate) = ? AND YEAR(InvoiceDate) = ? THEN NetTotal ELSE 0 END) AS sales_this_month,
                SUM(CASE WHEN YEAR(InvoiceDate) = ? THEN NetTotal ELSE 0 END) AS sales_this_year,
                CASE WHEN COUNT(*) = 0 THEN 0 ELSE SUM(NetTotal) * 1.0 / COUNT(*) END AS avg_order_value,
                COUNT(*) AS total_invoices
            FROM tblInvoiceHead
            WHERE (InvoiceDate IS NOT NULL AND NetTotal IS NOT NULL)
        """, [today, current_month, current_year, current_year])

        row = cursor.fetchone()

        sales_today = safe(row[0])
        sales_this_month = safe(row[1])
        sales_this_year = safe(row[2])
        avg_order_value = float(safe(row[3]))
        total_invoices = safe(row[4])

        cursor.close()
        close_db_connection(conn)

        return {
            "sales_today": int(sales_today),
            "sales_this_month": int(sales_this_month),
            "sales_this_year": int(sales_this_year),
            "sales_in_selected_date": int(sales_today),
            "sales_in_selected_month": int(sales_this_month),
            "sales_in_selected_year": int(sales_this_year),
            "avg_order_value": float(avg_order_value),
            "total_invoices": int(total_invoices)
        }

    except Exception as e:
        if conn:
            close_db_connection(conn)
        if isinstance(e, ValueError):
            user_message = "Invalid region selected. Please choose a valid region."
        else:
            user_message = "Unable to fetch summary metrics right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


# --------------- Cards ---------------

def get_total_invoices(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Total Invoices.
        query = "SELECT COUNT(*) AS total_invoices FROM tblInvoiceHead"
        params = []
        if start_date and end_date:
            query += " WHERE InvoiceDate BETWEEN ? AND ?"
            params.extend([start_date, end_date])
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        return {"total_invoices": row[0] if row else 0}
    except Exception as e:
        if conn:
            close_db_connection(conn)
        user_message = "Unable to fetch total invoices right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_returned_orders(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Returned Orders.
        query = """
            SELECT COUNT(SalesInvoiceNo) AS returned_orders
            FROM tblSalesReturnhead
            WHERE 1=1
        """
        params = []
        if start_date and end_date:
            query += " AND DocumentDate BETWEEN ? AND ?"
            params.extend([start_date, end_date])
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        returned_orders = row[0] if row else 0
        return {"returned_orders": returned_orders}
    except Exception as e:
        if conn:
            close_db_connection(conn)
        user_message = "Unable to fetch returned orders right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_total_customers(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Total Customers.
        query = "SELECT COUNT(*) AS total_customers FROM tblBusinessPartner"
        params = []
        if start_date and end_date:
            query += " WHERE SavedDateTime BETWEEN ? AND ?"
            params.extend([start_date, end_date])
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        total_customers = row[0] if row else 0
        return {"total_customers": total_customers}
    except Exception as e:
        if conn:
            close_db_connection(conn)
        user_message = "Unable to fetch total customers right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_total_quotations(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Total Quotations.
        query = "SELECT COUNT(*) AS total_quotations FROM tblQuotHead"
        params = []
        if start_date and end_date:
            query += " WHERE DocumentDate BETWEEN ? AND ?"
            params.extend([start_date, end_date])
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        return {"total_quotations": row[0] if row else 0}
    except Exception as e:
        if conn:
            close_db_connection(conn)
        user_message = "Unable to fetch total quotations right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_pending_orders(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Pending Orders.
        query = """
            SELECT
                COUNT(DISTINCT q.DocumentNo) AS pending_count,
                (SELECT COUNT(*) FROM tblQuotHead) AS total_count
            FROM tblQuotHead q
            LEFT JOIN tblInvoiceHead i ON q.DocumentNo = i.QuotationNo
            WHERE i.QuotationNo IS NULL
        """
        params = []
        if start_date:
            query += " AND q.DocumentDate >= ?"
            params.append(start_date)
        if end_date:
            query += " AND q.DocumentDate <= ?"
            params.append(end_date)
        cursor.execute(query, params)
        row = cursor.fetchone()
        pending_count = safe(row[0]) if row else 0
        total_quotations = safe(row[1]) if row else 0
        pending_percentage = (pending_count / total_quotations) * 100 if total_quotations > 0 else 0
        cursor.close()
        close_db_connection(conn)
        return {
            "pending_orders": int(pending_count),
            "pending_orders_percentage": round(pending_percentage, 2)
        }
    except Exception as e:
        if conn:
            close_db_connection(conn)
        user_message = "Unable to fetch pending orders right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_total_enquiries_detailed(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Total Enquiries.
        query = "SELECT COUNT(*) AS total_enquiries FROM tblQuotInquiryHead"
        params = []
        where_clauses = []
        if start_date:
            where_clauses.append("DocumentDate >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("DocumentDate <= ?")
            params.append(end_date)
        if where_clauses:
            query += " WHERE " + " AND ".join(where_clauses)
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        return {'total_enquiries': row[0] if row else 0}
    except Exception as e:
        user_message = "Unable to fetch total enquiries right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_top_customers(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard card: Highest Sales.
        query_parts = [
            """
            SELECT
                LEFT(c.CustomerName, 25) AS customer_name,
                SUM(i.NetTotal) AS total_sales
            FROM tblinvoicehead i
            JOIN tblBusinessPartner c ON i.CustomerKeyCode = c.KeyCode
            """
        ]
        params = []
        where_clauses = []
        if start_date:
            where_clauses.append("i.InvoiceDate >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("i.InvoiceDate <= ?")
            params.append(end_date)
        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("GROUP BY c.CustomerName")
        query_parts.append("ORDER BY total_sales DESC")
        query_parts.append("OFFSET 0 ROWS FETCH NEXT 1 ROWS ONLY")
        query = " ".join(query_parts)
        cursor.execute(query, params)
        result = cursor.fetchone()
        top_customer = []
        if result:
            top_customer.append({
                'customer_name': result.customer_name,
                'total_sales': float(safe(result.total_sales))
            })
        cursor.close()
        close_db_connection(conn)
        return {'top_customers': top_customer}
    except Exception as e:
        user_message = "Failed to Load."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_top_products(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        params = []
        where_clause = ""
        if start_date and end_date:
            where_clause = "WHERE ihd.InvoiceDate >= ? AND ihd.InvoiceDate <= ?"
            params.extend([start_date, end_date])
        elif start_date:
            where_clause = "WHERE ihd.InvoiceDate >= ?"
            params.append(start_date)
        elif end_date:
            where_clause = "WHERE ihd.InvoiceDate <= ?"
            params.append(end_date)
        # Sales dashboard card: Top-Selling Product.
        query = f"""
            SELECT TOP 1
                LEFT(p.ProductName, 25) AS ProductName,
                SUM(ihd.Quantity) AS TotalQuantity
            FROM tblInvoiveDet ihd
            JOIN tblProduct p ON ihd.KeyCode = p.KeyCode
            {where_clause}
            GROUP BY p.ProductName
            ORDER BY TotalQuantity DESC
        """
        cursor.execute(query, params)
        results = cursor.fetchall()
        if not results:
            logger.warning("No data returned for top products")
            return {'top_products': []}
        top_products = [
            {
                'product_name': row[0],
                'quantity_sold': int(safe(row[1]))
            }
            for row in results
        ]
        cursor.close()
        close_db_connection(conn)
        return {'top_products': top_products}
    except Exception as e:
        user_message = "Failed to Load"
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_sales_card_details(
    detail_type, start_date=None, end_date=None, region=None, limit=100, offset=0,
    search=None, scope_value=None, period_start=None, period_end=None
):
    conn = None
    cursor = None
    try:
        detail_type = safe_str(detail_type, "").strip().lower()
        limit = max(1, min(int(limit or 100), 500))
        offset = max(0, int(offset or 0))
        search = safe_str(search, "").strip()
        scope_value = safe_str(scope_value, "").strip()
        if period_start and period_end:
            start_date, end_date = period_start, period_end

        def add_dates(where, params, field):
            if start_date:
                where.append(f"{field} >= ?")
                params.append(start_date)
            if end_date:
                where.append(f"{field} < DATEADD(day, 1, ?)")
                params.append(end_date)

        def add_search(where, params, fields):
            if not search:
                return
            pattern = "%" + search.replace("[", "[[]").replace("%", "[%]").replace("_", "[_]") + "%"
            where.append("(" + " OR ".join(f"{field} LIKE ?" for field in fields) + ")")
            params.extend([pattern] * len(fields))

        def result(query, params, columns):
            cursor.execute(query, params + [offset, limit])
            rows = cursor.fetchall()
            payload = []
            total_rows = 0
            detail_total = None
            for row in rows:
                item = {}
                for column in columns:
                    value = getattr(row, column["key"])
                    if hasattr(value, "strftime"):
                        value = value.strftime("%Y-%m-%d")
                    item[column["key"]] = value
                payload.append(item)
                total_rows = int(safe(getattr(row, "TotalRows", 0), 0))
                detail_total = round(float(safe(getattr(row, "DetailTotal", 0), 0)), 2)
            return {
                "columns": columns, "rows": payload, "total_rows": total_rows,
                "detail_total": detail_total, "has_more": offset + len(payload) < total_rows,
                "limit": limit, "offset": offset,
            }

        conn = get_db_connection()
        cursor = conn.cursor()

        customer_columns = [
            {"key": "customer_code", "label": "Customer Code"},
            {"key": "customer_name", "label": "Customer Name"},
            {"key": "type", "label": "Type"},
            {"key": "created_date", "label": "Created Date"},
        ]
        invoice_columns = [
            {"key": "document_no", "label": "Invoice No"},
            {"key": "date", "label": "Date"},
            {"key": "customer_name", "label": "Customer"},
            {"key": "salesperson", "label": "Salesperson"},
            {"key": "amount", "label": "Net Total"},
        ]
        document_columns = [
            {"key": "document_no", "label": "Document No"},
            {"key": "date", "label": "Date"},
            {"key": "customer_name", "label": "Customer"},
            {"key": "amount", "label": "Net Total"},
            {"key": "status", "label": "Status"},
        ]
        product_columns = [
            {"key": "document_no", "label": "Invoice No"},
            {"key": "date", "label": "Date"},
            {"key": "product_code", "label": "Product Code"},
            {"key": "product_name", "label": "Product"},
            {"key": "category", "label": "Category"},
            {"key": "quantity", "label": "Qty"},
            {"key": "amount", "label": "Net Total"},
        ]

        if detail_type == "customers":
            where, params = [], []
            add_dates(where, params, "bp.SavedDateTime")
            add_search(where, params, ["CAST(bp.KeyCode AS varchar(50))", "bp.CustomerName", "bp.Type"])
            # Sales dashboard card drilldown: Total Customers.
            query = f"""
                SELECT CAST(bp.KeyCode AS varchar(50)) AS customer_code,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Customer') AS customer_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.Type)), ''), 'Customer') AS type,
                    CONVERT(varchar(10), bp.SavedDateTime, 23) AS created_date,
                    COUNT(1) OVER() AS TotalRows, CAST(COUNT(1) OVER() AS decimal(18,2)) AS DetailTotal
                FROM tblBusinessPartner bp {_where_sql(where)}
                ORDER BY customer_name OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return result(query, params, customer_columns)

        if detail_type in {"invoices", "sales", "customer_sales", "salesperson_sales", "region_sales", "repeat_sales", "new_sales"}:
            where, params = ["ih.InvoiceDate IS NOT NULL"], []
            add_dates(where, params, "ih.InvoiceDate")
            if detail_type == "customer_sales" and scope_value:
                where.append("LEFT(bp.CustomerName, LEN(?)) = ?")
                params.extend([scope_value, scope_value])
            if detail_type == "salesperson_sales" and scope_value:
                where.append("LEFT(sm.Description, 15) = ?")
                params.append(scope_value)
            if detail_type == "region_sales" and scope_value:
                where.append("""EXISTS (
                    SELECT 1 FROM tblInvoiveDet rid
                    JOIN tbllocation rl ON rl.KeyCode = rid.LocationKeyCode
                    WHERE rid.InvoiceNo = ih.InvoiceNo AND LTRIM(RTRIM(rl.LocationName)) = LTRIM(RTRIM(?))
                )""")
                params.append(scope_value)
            elif region and safe_str(region, "").strip().lower() != "all":
                where.append("""EXISTS (
                    SELECT 1 FROM tblInvoiveDet rid
                    JOIN tbllocation rl ON rl.KeyCode = rid.LocationKeyCode
                    WHERE rid.InvoiceNo = ih.InvoiceNo AND LTRIM(RTRIM(rl.LocationName)) = LTRIM(RTRIM(?))
                )""")
                params.append(safe_str(region, "").strip())
            if detail_type in {"repeat_sales", "new_sales"}:
                comparator = ">" if detail_type == "repeat_sales" else "="
                where.append(f"""ih.CustomerKeyCode IN (
                    SELECT CustomerKeyCode FROM tblInvoiceHead
                    WHERE CustomerKeyCode IS NOT NULL
                    GROUP BY CustomerKeyCode HAVING COUNT(*) {comparator} 1
                )""")
            add_search(where, params, ["CAST(ih.InvoiceNo AS varchar(80))", "bp.CustomerName", "sm.Description"])
            # Sales dashboard card/chart drilldown: Total Invoices, sales metric
            # cards, Sales by Customer, Sales by Salesperson, Sales by Region,
            # and Repeat vs New Customer Sales.
            query = f"""
                SELECT CAST(ih.InvoiceNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), ih.InvoiceDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Customer') AS customer_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(sm.Description)), ''), 'Unassigned') AS salesperson,
                    ISNULL(ih.NetTotal, 0) AS amount,
                    COUNT(1) OVER() AS TotalRows, SUM(ISNULL(ih.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblInvoiceHead ih
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = ih.CustomerKeyCode
                LEFT JOIN tblSalesman sm ON sm.KeyCode = ih.SalesmanKeyCode
                {_where_sql(where)}
                ORDER BY customer_name ASC, ih.InvoiceDate DESC, ih.InvoiceNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return result(query, params, invoice_columns)

        if detail_type in {"product_sales", "category_sales"}:
            where, params = [], []
            add_dates(where, params, "d.InvoiceDate")
            if detail_type == "product_sales" and scope_value:
                where.append("LEFT(COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product'), LEN(?)) = ?")
                params.extend([scope_value, scope_value])
            if detail_type == "category_sales" and scope_value:
                where.append("COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized') = ?")
                params.append(scope_value)
            if region and safe_str(region, "").strip().lower() != "all":
                where.append("""EXISTS (
                    SELECT 1 FROM tbllocation rl
                    WHERE rl.KeyCode = d.LocationKeyCode AND LTRIM(RTRIM(rl.LocationName)) = LTRIM(RTRIM(?))
                )""")
                params.append(safe_str(region, "").strip())
            add_search(where, params, ["CAST(d.InvoiceNo AS varchar(80))", "p.ProducttCode", "p.ProductName", "pc.Category"])
            # Sales dashboard card/chart drilldown: Top-Selling Product and
            # Sales By Category.
            query = f"""
                SELECT CAST(d.InvoiceNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), d.InvoiceDate, 23) AS date,
                    COALESCE(p.ProducttCode, '') AS product_code,
                    COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product') AS product_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized') AS category,
                    ISNULL(d.Quantity, 0) AS quantity, ISNULL(d.NetTotal, 0) AS amount,
                    COUNT(1) OVER() AS TotalRows, SUM(ISNULL(d.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblInvoiveDet d
                LEFT JOIN tblProduct p ON p.KeyCode = d.KeyCode
                LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
                {_where_sql(where)}
                ORDER BY product_name ASC, d.InvoiceDate DESC, d.InvoiceNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return result(query, params, product_columns)

        table_map = {
            "returns": ("tblSalesReturnhead r", "r.DocumentDate", "r.DocumentNo", "r.NetTotal", "Returned"),
            "enquiries": ("tblQuotInquiryHead q", "q.DocumentDate", "q.DocumentNo", "0", "Enquiry"),
            "quotations": ("tblQuotHead q", "q.DocumentDate", "q.DocumentNo", "q.NetTotal", "Quotation"),
        }
        if detail_type in table_map:
            table, date_field, no_field, amount_field, status = table_map[detail_type]
            alias = table.split()[-1]
            where, params = [], []
            add_dates(where, params, date_field)
            add_search(where, params, [f"CAST({no_field} AS varchar(80))"])
            # Sales dashboard card drilldown: Returned Orders, Total Enquiries,
            # or Total Quotations, selected through table_map.
            query = f"""
                SELECT CAST({no_field} AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), {date_field}, 23) AS date,
                    CAST('' AS varchar(150)) AS customer_name,
                    ISNULL({amount_field}, 0) AS amount, CAST('{status}' AS varchar(30)) AS status,
                    COUNT(1) OVER() AS TotalRows, SUM(ISNULL({amount_field}, 0)) OVER() AS DetailTotal
                FROM {table} {_where_sql(where)}
                ORDER BY {date_field} DESC, {no_field} DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return result(query, params, document_columns)

        if detail_type == "pending_orders":
            where, params = ["i.QuotationNo IS NULL"], []
            add_dates(where, params, "q.DocumentDate")
            add_search(where, params, ["CAST(q.DocumentNo AS varchar(80))"])
            # Sales dashboard card drilldown: Pending Orders.
            query = f"""
                SELECT CAST(q.DocumentNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), q.DocumentDate, 23) AS date,
                    CAST('' AS varchar(150)) AS customer_name, ISNULL(q.NetTotal, 0) AS amount,
                    CAST('Pending' AS varchar(30)) AS status,
                    COUNT(1) OVER() AS TotalRows, SUM(ISNULL(q.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblQuotHead q LEFT JOIN tblInvoiceHead i ON i.QuotationNo = q.DocumentNo
                {_where_sql(where)}
                ORDER BY q.DocumentDate DESC, q.DocumentNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return result(query, params, document_columns)

        raise ValueError("Unsupported sales detail type.")
    except ValueError:
        raise
    except Exception as e:
        logger.error("Unable to fetch sales details. Details: %s", str(e), exc_info=True)
        raise RuntimeError("Unable to fetch sales details right now.")
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_shortfall(filter_value='today', start_date=None, end_date=None):
    try:
        if not start_date or not end_date:
            today = datetime.now()
            if filter_value == 'today':
                start_date = today.replace(hour=0, minute=0, second=0, microsecond=0)
                end_date = today
            elif filter_value == 'yesterday':
                start_date = (today - timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                end_date = (today - timedelta(days=1)).replace(hour=23, minute=59, second=59, microsecond=999999)
            elif filter_value == 'this-week':
                start_date = today - timedelta(days=today.weekday())
                start_date = start_date.replace(hour=0, minute=0, second=0, microsecond=0)
                end_date = today
            else:
                start_date = today.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                end_date = today
            start_date_str = start_date.strftime('%Y-%m-%d %H:%M:%S')
            end_date_str = end_date.strftime('%Y-%m-%d %H:%M:%S')
        else:
            start_date_str = start_date
            end_date_str = end_date

        conn = get_db_connection()
        cursor = conn.cursor()

        # Sales dashboard panel: Low Stock Alerts.
        query = """
        WITH LowStockProducts AS (
            SELECT
                KeyCode,
                ProductName,
                ProducttCode,
                Stock AS current_stock,
                MinStock,
                EnableMinLevel
            FROM tblProduct
            WHERE
                (EnableMinLevel = 1 AND Stock <= MinStock)
                OR (Stock <= 10)
        )
        SELECT DISTINCT
            lsp.KeyCode AS product_id,
            lsp.ProductName,
            lsp.ProducttCode,
            lsp.current_stock,
            lsp.MinStock,
            lsp.EnableMinLevel,
            MAX(i.DocumentDate) as DocumentDate
        FROM LowStockProducts lsp
        INNER JOIN tblInventory i ON lsp.KeyCode = i.ProductKeyCode
        WHERE i.SavedDateTime BETWEEN ? AND ?
        GROUP BY lsp.KeyCode, lsp.ProductName, lsp.ProducttCode, lsp.current_stock, lsp.MinStock, lsp.EnableMinLevel
        ORDER BY lsp.current_stock ASC
        """

        cursor.execute(query, (start_date_str, end_date_str))
        results = cursor.fetchall()

        shortfalls = [
            {
                'product_id': row.product_id,
                'description': f"{row.ProductName} ({row.ProducttCode}) stock is low",
                'current_stock': int(row.current_stock),
                'min_stock': row.MinStock or 10,
                'details': f"Current Stock: {int(row.current_stock)}, Minimum Level: {int(row.MinStock or 10)}",
                'type': 'inventory',
                'last_updated': row.DocumentDate.strftime('%Y-%m-%d %H:%M:%S') if row.DocumentDate else None
            }
            for row in results
        ]

        cursor.close()
        close_db_connection(conn)
        return {'shortfalls': shortfalls}

    except Exception as e:
        user_message = "Unable to fetch inventory shortfall right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


# --------------- Charts ---------------

def get_sales_trend_data(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard chart: Sales Trend.
        base_query = """
            SELECT
                DATEADD(MONTH, DATEDIFF(MONTH, 0, InvoiceDate), 0) AS month_start,
                SUM(NetTotal) AS total_sales
            FROM tblInvoiceHead
            WHERE InvoiceDate IS NOT NULL
              AND NetTotal IS NOT NULL
        """
        params = []
        if start_date:
            base_query += " AND InvoiceDate >= ?"
            params.append(start_date)
        if end_date:
            base_query += " AND InvoiceDate <= ?"
            params.append(end_date)
        base_query += """
            GROUP BY DATEADD(MONTH, DATEDIFF(MONTH, 0, InvoiceDate), 0)
            ORDER BY month_start
        """
        cursor.execute(base_query, params)
        results = cursor.fetchall()
        df = pd.DataFrame([(row.month_start, row.total_sales) for row in results], columns=['ds', 'y'])
        df['ds'] = pd.to_datetime(df['ds'])
        df['y'] = df['y'].apply(lambda x: safe(x, 0.0)).astype(float)
        return df
    except Exception as e:
        user_message = "Unable to fetch sales trend data right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise Exception(user_message)
    finally:
        try:
            if cursor is not None:
                cursor.close()
        except Exception:
            pass
        try:
            if conn is not None:
                close_db_connection(conn)
        except Exception:
            pass


def get_regions():
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard filter used by the Sales by Region chart.
        cursor.execute("""
            SELECT DISTINCT LTRIM(RTRIM(LocationName))
            FROM tbllocation
            WHERE LocationName IS NOT NULL AND LTRIM(RTRIM(LocationName)) <> ''
            ORDER BY LTRIM(RTRIM(LocationName))
        """)
        results = cursor.fetchall()
        cursor.close()
        close_db_connection(conn)
        return {"regions": [row[0] for row in results]}
    except Exception as e:
        if conn:
            close_db_connection(conn)
        logger.error("Region fetch failed", exc_info=True)
        raise RuntimeError("Unable to fetch regions right now. Please try again later.")


def get_sales_by_region(region_label=None, start_date=None, end_date=None, selected_date=None):
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard chart: Sales by Region.
        query = """
            SELECT
                l.LocationName AS region_label,
                l.LocationName AS location_name,
                SUM(ih.NetTotal) AS total_sales
            FROM tblInvoiceHead ih
            CROSS APPLY (
                SELECT DISTINCT id.LocationKeyCode
                FROM tblInvoiveDet id
                WHERE id.InvoiceNo = ih.InvoiceNo
            ) id
            JOIN tbllocation l ON id.LocationKeyCode = l.KeyCode
            WHERE 1=1
        """
        params = []
        if selected_date:
            dt = pd.to_datetime(selected_date)
            month_start = dt.replace(day=1).strftime('%Y-%m-%d')
            next_month = (dt + pd.offsets.MonthEnd(0) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
            query += " AND ih.InvoiceDate >= ? AND ih.InvoiceDate < ?"
            params.extend([month_start, next_month])
        elif start_date and end_date:
            query += " AND ih.InvoiceDate >= ? AND ih.InvoiceDate <= ?"
            params.extend([start_date, end_date])
        elif start_date:
            query += " AND ih.InvoiceDate >= ?"
            params.append(start_date)
        elif end_date:
            query += " AND ih.InvoiceDate <= ?"
            params.append(end_date)
        if region_label and region_label.strip().lower() != "all":
            query += " AND LTRIM(RTRIM(l.LocationName)) = LTRIM(RTRIM(?))"
            params.append(region_label.strip())
        query += " GROUP BY l.LocationName ORDER BY total_sales DESC"
        cursor.execute(query, params)
        results = cursor.fetchall()
        if not results:
            return {'regions': [], 'location_names': [], 'sales': []}
        regions = []
        sales = []
        for row in results:
            region = str(row[0]) if row[0] else "Unknown"
            sale = float(safe(row[2], 0.0))
            regions.append(region)
            sales.append(sale)
        return {
            'regions': regions,
            'location_names': regions,
            'sales': sales
        }
    except Exception as e:
        logger.error(f"Error in get_sales_by_region: {str(e)}", exc_info=True)
        raise
    finally:
        if conn:
            cursor.close() if 'cursor' in locals() else None
            close_db_connection(conn)


def get_sales_funnel(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        params = []
        date_filter_inquiry = ""
        date_filter_quote = ""
        date_filter_order = ""
        date_filter_invoice = ""
        if start_date and end_date:
            date_filter_inquiry = "WHERE DocumentDate >= ? AND DocumentDate < DATEADD(day, 1, ?)"
            date_filter_quote = "WHERE DocumentDate >= ? AND DocumentDate < DATEADD(day, 1, ?)"
            date_filter_order = "WHERE OrderDate >= ? AND OrderDate < DATEADD(day, 1, ?)"
            date_filter_invoice = "WHERE InvoiceDate >= ? AND InvoiceDate < DATEADD(day, 1, ?)"
            params = [
                start_date, end_date,
                start_date, end_date,
                start_date, end_date,
                start_date, end_date
            ]
        # Sales dashboard chart: Sales Funnel.
        query = f"""
            SELECT
                (SELECT COUNT(DISTINCT DocumentNo)
                 FROM tblQuotInquiryHead
                 {date_filter_inquiry}
                ) AS leads,
                (SELECT COUNT(DISTINCT InquiryNo)
                 FROM tblQuotHead
                 {date_filter_quote}
                ) AS quotes,
                (SELECT COUNT(DISTINCT QuotationNo)
                 FROM tblManpowerHead
                 {date_filter_order}
                ) AS orders,
                (SELECT COUNT(DISTINCT ManPowerOrderNo)
                 FROM tblInvoiceHead
                 {date_filter_invoice}
                ) AS invoices
        """
        cursor.execute(query, params)
        row = cursor.fetchone()
        cursor.close()
        close_db_connection(conn)
        return {
            "leads": row[0] or 0,
            "quotes": row[1] or 0,
            "orders": row[2] or 0,
            "invoices": row[3] or 0,
        }
    except Exception as e:
        logger.error(f"Error in get_sales_funnel: {str(e)}", exc_info=True)
        raise RuntimeError("Unable to fetch sales funnel data right now.")


def get_sales_by_customer(start_date=None, end_date=None, selected_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard chart: Sales by Customer.
        query_parts = [
            "SELECT Top 10 LEFT(c.CustomerName, 15) AS CustomerName, SUM(ih.NetTotal) AS TotalSales",
            "FROM tblInvoiceHead ih",
            "JOIN tblBusinessPartner c ON ih.CustomerKeyCode = c.KeyCode"
        ]
        params = []
        where_clauses = ["ih.NetTotal IS NOT NULL"]
        if start_date:
            where_clauses.append("ih.InvoiceDate >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("ih.InvoiceDate <= ?")
            params.append(end_date)
        if selected_date:
            where_clauses.append("ih.InvoiceDate = ?")
            params.append(selected_date)
        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("GROUP BY c.KeyCode, c.CustomerName")
        query_parts.append("ORDER BY TotalSales DESC")
        query = " ".join(query_parts)
        cursor.execute(query, params)
        results = cursor.fetchall()
        if not results:
            logger.warning("No data returned for sales by customer")
            return {'customers': [], 'revenues': [], 'cumulative_percentages': []}
        customer_data = pd.DataFrame(
            [{'customer_name': safe_str(row[0]) or 'Unknown',
              'total_sales': float(safe(row[1]))} for row in results]
        )
        total_revenue = customer_data['total_sales'].sum()
        if total_revenue > 0:
            customer_data['cumulative_sales'] = customer_data['total_sales'].cumsum()
            customer_data['cumulative_percentage'] = (
                (customer_data['cumulative_sales'] / total_revenue * 100).round(2)
            )
        else:
            customer_data['cumulative_percentage'] = 0
        cursor.close()
        close_db_connection(conn)
        return {
            'customers': customer_data['customer_name'].tolist(),
            'revenues': customer_data['total_sales'].tolist(),
            'cumulative_percentages': customer_data['cumulative_percentage'].tolist()
        }
    except Exception as e:
        user_message = "Unable to fetch sales by customer right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_sales_by_salesperson(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Sales dashboard chart: Sales by Salesperson.
        query_parts = [
            """
            SELECT
                LEFT(s.Description, 15) AS SalesmanName,
                SUM(ih.NetTotal) AS TotalSales
            FROM tblInvoiceHead ih
            JOIN tblSalesman s ON ih.SalesmanKeyCode = s.KeyCode
            """
        ]
        params = []
        where_clauses = [
            "ih.InvoiceDate IS NOT NULL",
            "ih.NetTotal IS NOT NULL"
        ]
        if start_date:
            where_clauses.append("ih.InvoiceDate >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("ih.InvoiceDate <= ?")
            params.append(end_date)
        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("GROUP BY s.Description")
        query_parts.append("ORDER BY TotalSales DESC")
        query = " ".join(query_parts)
        cursor.execute(query, params)
        results = cursor.fetchall()
        if not results:
            logger.warning("No data returned")
            return {'salespersons': [], 'sales': []}
        salesperson_data = pd.DataFrame(
            [{'salesperson_name': row[0], 'total_sales': float(safe(row[1]))} for row in results]
        )
        cursor.close()
        close_db_connection(conn)
        return {
            'salespersons': salesperson_data['salesperson_name'].tolist(),
            'sales': salesperson_data['total_sales'].tolist()
        }
    except Exception as e:
        user_message = "Unable to fetch sales by salesperson right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_sales_by_category(start_date=None, end_date=None, period_type='MS', selected_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        if selected_date:
            selected_date_dt = datetime.strptime(selected_date, '%Y-%m-%d')
            if period_type == 'MS':
                start_date = selected_date
                end_date = (selected_date_dt + pd.offsets.MonthEnd(0)).strftime('%Y-%m-%d')
            elif period_type == 'QS':
                quarter = (selected_date_dt.month - 1) // 3 + 1
                quarter_first_month = (quarter - 1) * 3 + 1
                quarter_start_dt = datetime(selected_date_dt.year, quarter_first_month, 1)
                start_date = quarter_start_dt.strftime('%Y-%m-%d')
                end_date = (pd.to_datetime(start_date) + pd.offsets.QuarterEnd(0)).strftime('%Y-%m-%d')
            else:
                year_start_dt = datetime(selected_date_dt.year, 1, 1)
                year_end_dt = datetime(selected_date_dt.year, 12, 31)
                start_date = year_start_dt.strftime('%Y-%m-%d')
                end_date = year_end_dt.strftime('%Y-%m-%d')

        # Sales dashboard chart: Sales By Category.
        query_parts = [
            """
            SELECT TOP 10
                pc.Category AS CategoryName,
                SUM(idet.NetTotal) AS TotalSales
            FROM tblInvoiveDet idet
            JOIN tblProduct p ON idet.KeyCode = p.KeyCode
            JOIN tblProductCategory pc ON p.CategoryKeyCode = pc.KeyCode
            """
        ]
        params = []
        where_clauses = []
        if start_date:
            where_clauses.append("idet.InvoiceDate >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("idet.InvoiceDate <= ?")
            params.append(end_date)
        if where_clauses:
            query_parts.append("WHERE " + " AND ".join(where_clauses))
        query_parts.append("GROUP BY pc.Category")
        query_parts.append("ORDER BY TotalSales DESC")
        query = " ".join(query_parts)
        cursor.execute(query, params)
        results = cursor.fetchall()
        if not results:
            logger.warning("No sales data found for selected period.")
            return {'categories': [], 'sales': []}
        category_data = pd.DataFrame(
            [{'category': row[0], 'total_sales': float(row[1])} for row in results]
        )
        total_sales = category_data['total_sales'].sum()
        category_data['sales_percentage'] = (category_data['total_sales'] / total_sales * 100).round(2)
        cursor.close()
        close_db_connection(conn)
        return {
            'categories': category_data['category'].tolist(),
            'sales': category_data['sales_percentage'].tolist()
        }
    except Exception as e:
        user_message = "Unable to fetch sales by category right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)


def get_repeat_vs_new_sales(start_date=None, end_date=None):
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        params = []
        where_clause = ""
        if start_date and end_date:
            where_clause = "WHERE ih.InvoiceDate >= ? AND ih.InvoiceDate <= ?"
            params.extend([start_date, end_date])
        elif start_date:
            where_clause = "WHERE ih.InvoiceDate >= ?"
            params.append(start_date)
        elif end_date:
            where_clause = "WHERE ih.InvoiceDate <= ?"
            params.append(end_date)
        # Sales dashboard chart: Repeat vs New Customer Sales.
        query = f"""
            WITH CustomerFirstSale AS (
                SELECT
                    CustomerKeyCode,
                    MIN(InvoiceDate) as FirstInvoiceDate
                FROM tblInvoiceHead
                GROUP BY CustomerKeyCode
            ),
            MonthlySales AS (
                SELECT
                    ih.CustomerKeyCode,
                    DATEADD(month, DATEDIFF(month, 0, ih.InvoiceDate), 0) AS SaleMonth,
                    SUM(ih.NetTotal) as MonthlyTotal
                FROM tblInvoiceHead ih
                {where_clause}
                GROUP BY ih.CustomerKeyCode, DATEADD(month, DATEDIFF(month, 0, ih.InvoiceDate), 0)
            )
            SELECT
                FORMAT(ms.SaleMonth, 'yyyy-MM-dd') as Period,
                SUM(CASE WHEN
                        DATEDIFF(month, cfs.FirstInvoiceDate, ms.SaleMonth) = 0
                    THEN ms.MonthlyTotal ELSE 0 END) as NewSales,
                SUM(CASE WHEN
                        DATEDIFF(month, cfs.FirstInvoiceDate, ms.SaleMonth) > 0
                    THEN ms.MonthlyTotal ELSE 0 END) as RepeatSales
            FROM MonthlySales ms
            JOIN CustomerFirstSale cfs ON ms.CustomerKeyCode = cfs.CustomerKeyCode
            GROUP BY ms.SaleMonth
            ORDER BY ms.SaleMonth;
        """
        cursor.execute(query, params)
        results = cursor.fetchall()
        periods = []
        new_sales = []
        repeat_sales = []
        for row in results:
            periods.append(row.Period)
            new_sales.append(float(row.NewSales))
            repeat_sales.append(float(row.RepeatSales))
        cursor.close()
        close_db_connection(conn)
        return {
            'periods': periods,
            'repeat_sales': repeat_sales,
            'new_sales': new_sales
        }
    except Exception as e:
        user_message = "Unable to fetch repeat vs new sales data right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)

# --------------- Inventory Dashboard ---------------

def _normalize_location_key(location_key=None):
    if location_key is None:
        return None
    location_text = str(location_key).strip()
    if not location_text or location_text.lower() == "all":
        return None
    return location_text


def _append_date_filter(where_clauses, params, column_name, start_date=None, end_date=None):
    if start_date:
        where_clauses.append(f"{column_name} >= ?")
        params.append(start_date)
    if end_date:
        where_clauses.append(f"{column_name} <= ?")
        params.append(end_date)


def _append_location_filter(where_clauses, params, column_name, location_key=None):
    location_key = _normalize_location_key(location_key)
    if location_key is not None:
        where_clauses.append(f"{column_name} = ?")
        params.append(location_key)


def _where_sql(where_clauses):
    return "WHERE " + " AND ".join(where_clauses) if where_clauses else ""


def _month_sql(column_name):
    return f"DATEADD(month, DATEDIFF(month, 0, {column_name}), 0)"


def _product_stock_source(location_key=None):
    location_key = _normalize_location_key(location_key)
    if location_key is None:
        return {
            "from_sql": "tblProduct p",
            "stock_sql": "ISNULL(p.Stock, 0)",
            "where": [],
            "params": []
        }
    return {
        "from_sql": "tblProductDetails pd JOIN tblProduct p ON p.KeyCode = pd.ProductKeyCode",
        "stock_sql": "ISNULL(pd.Quantity, 0)",
        "where": ["pd.LocationKeyCode = ?"],
        "params": [location_key]
    }

def get_inventory_locations():
    conn = None
    cursor = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Inventory and Purchase dashboard Location filters.
        cursor.execute("""
            SELECT DISTINCT
                l.KeyCode AS location_key,
                LTRIM(RTRIM(l.LocationName)) AS location_name
            FROM tbllocation l
            WHERE l.LocationName IS NOT NULL
              AND LTRIM(RTRIM(l.LocationName)) <> ''
            ORDER BY LTRIM(RTRIM(l.LocationName))
        """)
        rows = cursor.fetchall()
        return {
            "locations": [
                {
                    "location_key": int(float(row.location_key)) if row.location_key is not None else None,
                    "location_name": safe_str(row.location_name, "Unknown")
                }
                for row in rows
            ]
        }
    except Exception as e:
        user_message = "Unable to fetch inventory locations right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_summary(location_key=None, start_date=None, end_date=None, dead_days=90):
    conn = None
    cursor = None
    try:
        dead_days = max(1, int(dead_days or 90))
        stock_source = _product_stock_source(location_key)
        stock_sql = stock_source["stock_sql"]
        stock_where = list(stock_source["where"])
        stock_params = list(stock_source["params"])

        conn = get_db_connection()
        cursor = conn.cursor()

        # Inventory dashboard cards: Total Inventory Value, Total Stock Quantity,
        # Total Products In Stock, Out of Stock Products, and Low Stock Products.
        # All-location stock comes from tblProduct.Stock.
        # Selected-location stock comes from tblProductDetails.Quantity.
        # Negative stock is included because it represents allowed negative sales.
        cursor.execute(f"""
            SELECT
                SUM(CASE WHEN {stock_sql} > 0 THEN {stock_sql} * ISNULL(p.AvgCost, 0) ELSE 0 END) AS TotalInventoryValue,
                SUM(CASE WHEN {stock_sql} > 0 THEN {stock_sql} ELSE 0 END) AS TotalStockQuantity,
                COUNT(CASE WHEN {stock_sql} >= 1 THEN 1 END) AS ProductsInStock,
                COUNT(CASE WHEN {stock_sql} <= 0 THEN 1 END) AS OutOfStockItems,
                COUNT(CASE WHEN {stock_sql} <= 10 THEN 1 END) AS LowStockItems
            FROM {stock_source["from_sql"]}
            {_where_sql(stock_where)}
        """, stock_params)
        stock = cursor.fetchone()

        if end_date:
            dead_cutoff_sql = "DATEADD(day, -?, CAST(? AS date))"
            dead_cutoff_params = [dead_days, end_date]
        else:
            dead_cutoff_sql = "DATEADD(day, -?, GETDATE())"
            dead_cutoff_params = [dead_days]

        dead_where = list(stock_source["where"])
        dead_where.append(f"{stock_sql} <> 0")
        dead_params = list(stock_source["params"]) + dead_cutoff_params
        location_key = _normalize_location_key(location_key)
        invoice_location_sql = ""
        if location_key is not None:
            invoice_location_sql = "AND i.LocationKeyCode = ?"
            dead_params.append(location_key)

        # Inventory dashboard card: Dead Stock Value.
        cursor.execute(f"""
            SELECT SUM({stock_sql} * ISNULL(p.AvgCost, 0)) AS DeadStockValue
            FROM {stock_source["from_sql"]}
            {_where_sql(dead_where)}
              AND NOT EXISTS (
                  SELECT 1
                  FROM tblInvoiveDet i
                  WHERE i.KeyCode = p.KeyCode
                    AND i.InvoiceDate >= {dead_cutoff_sql}
                    {invoice_location_sql}
              )
        """, dead_params)
        dead = cursor.fetchone()

        received_where = []
        received_params = []
        _append_date_filter(received_where, received_params, "m.DocumentDate", start_date, end_date)
        _append_location_filter(received_where, received_params, "m.Location", location_key)

        # Inventory dashboard card: Stock Received.
        cursor.execute(f"""
            SELECT
                SUM(ISNULL(m.Quantity, 0)) AS ReceivedQty,
                SUM(ISNULL(m.NetTotal, 0)) AS ReceivedValue
            FROM tblMRNDet m
            {_where_sql(received_where)}
        """, received_params)
        received = cursor.fetchone()

        sold_where = []
        sold_params = []
        _append_date_filter(sold_where, sold_params, "i.InvoiceDate", start_date, end_date)
        _append_location_filter(sold_where, sold_params, "i.LocationKeyCode", location_key)

        # Inventory dashboard card: Stock Sold.
        cursor.execute(f"""
            SELECT
                SUM(ISNULL(i.Quantity, 0)) AS SoldQty,
                SUM(ISNULL(i.NetTotal, 0)) AS SoldValue
            FROM tblInvoiveDet i
            {_where_sql(sold_where)}
        """, sold_params)
        sold = cursor.fetchone()

        return {
            "total_inventory_value": round(float(safe(stock.TotalInventoryValue, 0)), 2),
            "total_stock_quantity": round(float(safe(stock.TotalStockQuantity, 0)), 2),
            "total_active_products": int(safe(stock.ProductsInStock, 0)),
            "out_of_stock_items": int(safe(stock.OutOfStockItems, 0)),
            "low_stock_items": int(safe(stock.LowStockItems, 0)),
            "dead_stock_value": round(float(safe(dead.DeadStockValue, 0)), 2),
            "stock_received_qty": round(float(safe(received.ReceivedQty, 0)), 2),
            "stock_received_value": round(float(safe(received.ReceivedValue, 0)), 2),
            "stock_issued_qty": round(float(safe(sold.SoldQty, 0)), 2),
            "stock_issued_value": round(float(safe(sold.SoldValue, 0)), 2),
            "dead_days": dead_days
        }
    except Exception as e:
        user_message = "Unable to fetch inventory summary right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_stock_by_category(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        stock_source = _product_stock_source(location_key)
        stock_sql = stock_source["stock_sql"]
        # Inventory dashboard chart: Stock Distribution by Category (Top 10).
        query = f"""
            SELECT TOP 10
                COALESCE(pc.Category, 'Uncategorized') AS CategoryName,
                SUM({stock_sql}) AS StockQty,
                SUM({stock_sql} * ISNULL(p.AvgCost, 0)) AS InventoryValue
            FROM {stock_source["from_sql"]}
            LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
            {_where_sql(stock_source["where"])}
            GROUP BY COALESCE(pc.Category, 'Uncategorized')
            ORDER BY InventoryValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, stock_source["params"])
        rows = cursor.fetchall()
        return {
            "categories": [safe_str(row.CategoryName, "Uncategorized") for row in rows],
            "stock_qty": [round(float(safe(row.StockQty, 0)), 2) for row in rows],
            "inventory_value": [round(float(safe(row.InventoryValue, 0)), 2) for row in rows]
        }
    except Exception as e:
        user_message = "Unable to fetch stock by category right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_top_value_products(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        stock_source = _product_stock_source(location_key)
        stock_sql = stock_source["stock_sql"]
        where_clauses = list(stock_source["where"])
        where_clauses.append(f"{stock_sql} <> 0")
        # Inventory dashboard chart: Top 10 Products by Inventory Value.
        query = f"""
            SELECT TOP {limit}
                p.KeyCode AS ProductKey,
                p.ProducttCode,
                p.ProductName,
                {stock_sql} AS StockQty,
                ISNULL(p.AvgCost, 0) AS UnitPrice,
                {stock_sql} * ISNULL(p.AvgCost, 0) AS InventoryValue
            FROM {stock_source["from_sql"]}
            {_where_sql(where_clauses)}
            ORDER BY InventoryValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, stock_source["params"])
        rows = cursor.fetchall()
        return {
            "products": [safe_str(row.ProductName, "Unknown") for row in rows],
            "product_keys": [safe_str(row.ProductKey, "") for row in rows],
            "product_codes": [safe_str(row.ProducttCode, "") for row in rows],
            "stock_qty": [round(float(safe(row.StockQty, 0)), 2) for row in rows],
            "unit_cost": [round(float(safe(row.UnitPrice, 0)), 2) for row in rows],
            "inventory_value": [round(float(safe(row.InventoryValue, 0)), 2) for row in rows]
        }
    except Exception as e:
        user_message = "Unable to fetch top inventory value products right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)

def get_inventory_fast_moving_items(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        where_clauses = []
        params = []
        _append_date_filter(where_clauses, params, "i.InvoiceDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "i.LocationKeyCode", location_key)

        # Inventory dashboard chart: Top 10 Fast Moving Products.
        query = f"""
            SELECT TOP {limit}
                p.KeyCode AS ProductKey,
                p.ProductName,
                p.ProducttCode,
                SUM(ISNULL(i.Quantity, 0)) AS SoldQty,
                SUM(ISNULL(i.NetTotal, 0)) AS SoldValue
            FROM tblInvoiveDet i
            JOIN tblProduct p ON p.KeyCode = i.KeyCode
            {_where_sql(where_clauses)}
            GROUP BY p.KeyCode, p.ProductName, p.ProducttCode
            ORDER BY SoldQty DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "products": [safe_str(row.ProductName, "Unknown") for row in rows],
            "product_keys": [safe_str(row.ProductKey, "") for row in rows],
            "product_codes": [safe_str(row.ProducttCode, "") for row in rows],
            "issued_qty": [round(float(safe(row.SoldQty, 0)), 2) for row in rows],
            "issued_value": [round(float(safe(row.SoldValue, 0)), 2) for row in rows]
        }
    except Exception as e:
        user_message = "Unable to fetch fast moving inventory items right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_value_trend(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        where_clauses = ["i.InvoiceDate IS NOT NULL"]
        params = []
        _append_date_filter(where_clauses, params, "i.InvoiceDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "i.LocationKeyCode", location_key)
        month_start = _month_sql("i.InvoiceDate")

        # Inventory dashboard chart: Inventory Value Trend.
        query = f"""
            SELECT
                CONVERT(varchar(10), {month_start}, 23) AS Period,
                SUM(ISNULL(i.NetTotal, 0)) AS InventoryValue
            FROM tblInvoiveDet i
            {_where_sql(where_clauses)}
            GROUP BY {month_start}
            ORDER BY {month_start}
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "periods": [row.Period for row in rows],
            "inventory_value": [round(float(safe(row.InventoryValue, 0)), 2) for row in rows]
        }
    except Exception as e:
        user_message = "Unable to fetch inventory value trend right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_stock_in_out(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        purchase_where = ["m.DocumentDate IS NOT NULL"]
        purchase_params = []
        _append_date_filter(purchase_where, purchase_params, "m.DocumentDate", start_date, end_date)
        _append_location_filter(purchase_where, purchase_params, "m.Location", location_key)
        purchase_month = _month_sql("m.DocumentDate")

        sales_where = ["i.InvoiceDate IS NOT NULL"]
        sales_params = []
        _append_date_filter(sales_where, sales_params, "i.InvoiceDate", start_date, end_date)
        _append_location_filter(sales_where, sales_params, "i.LocationKeyCode", location_key)
        sales_month = _month_sql("i.InvoiceDate")

        # Inventory dashboard chart: Stock In vs Stock Out (stock-in series).
        purchase_query = f"""
            SELECT
                CONVERT(varchar(10), {purchase_month}, 23) AS Period,
                SUM(ISNULL(m.Quantity, 0)) AS StockInQty
            FROM tblMRNDet m
            {_where_sql(purchase_where)}
            GROUP BY {purchase_month}
            ORDER BY {purchase_month}
        """

        # Inventory dashboard chart: Stock In vs Stock Out (stock-out series).
        sales_query = f"""
            SELECT
                CONVERT(varchar(10), {sales_month}, 23) AS Period,
                SUM(ISNULL(i.Quantity, 0)) AS StockOutQty
            FROM tblInvoiveDet i
            {_where_sql(sales_where)}
            GROUP BY {sales_month}
            ORDER BY {sales_month}
        """

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(purchase_query, purchase_params)
        purchase_rows = cursor.fetchall()

        cursor.execute(sales_query, sales_params)
        sales_rows = cursor.fetchall()

        months = {}
        for row in purchase_rows:
            months.setdefault(row.Period, {"stock_in_qty": 0, "stock_out_qty": 0})
            months[row.Period]["stock_in_qty"] = round(float(safe(row.StockInQty, 0)), 2)

        for row in sales_rows:
            months.setdefault(row.Period, {"stock_in_qty": 0, "stock_out_qty": 0})
            months[row.Period]["stock_out_qty"] = round(float(safe(row.StockOutQty, 0)), 2)

        periods = sorted(months.keys())
        return {
            "periods": periods,
            "stock_in_qty": [months[period]["stock_in_qty"] for period in periods],
            "stock_out_qty": [months[period]["stock_out_qty"] for period in periods]
        }
    except Exception as e:
        user_message = "Unable to fetch stock in vs stock out right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_inventory_aging(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        reference_date = end_date or datetime.now().strftime('%Y-%m-%d')
        stock_source = _product_stock_source(location_key)
        stock_sql = stock_source["stock_sql"]
        stock_where = list(stock_source["where"])
        stock_where.append(f"{stock_sql} <> 0")

        location_key = _normalize_location_key(location_key)
        last_sold_where = []
        last_sold_params = []
        _append_location_filter(last_sold_where, last_sold_params, "LocationKeyCode", location_key)

        # Inventory dashboard chart: Inventory Aging.
        query = f"""
            SELECT
                ProductAging.AgingBucket,
                SUM(ProductAging.StockQty) AS StockQty,
                SUM(ProductAging.InventoryValue) AS InventoryValue
            FROM (
                SELECT
                    CASE
                        WHEN LastSold.LastSoldDate IS NULL THEN '90+ Days'
                        WHEN DATEDIFF(day, LastSold.LastSoldDate, CAST(? AS date)) <= 30 THEN '0-30 Days'
                        WHEN DATEDIFF(day, LastSold.LastSoldDate, CAST(? AS date)) <= 60 THEN '31-60 Days'
                        WHEN DATEDIFF(day, LastSold.LastSoldDate, CAST(? AS date)) <= 90 THEN '61-90 Days'
                        ELSE '90+ Days'
                    END AS AgingBucket,
                    {stock_sql} AS StockQty,
                    {stock_sql} * ISNULL(p.AvgCost, 0) AS InventoryValue
                FROM {stock_source["from_sql"]}
                LEFT JOIN (
                    SELECT KeyCode, MAX(InvoiceDate) AS LastSoldDate
                    FROM tblInvoiveDet
                    {_where_sql(last_sold_where)}
                    GROUP BY KeyCode
                ) LastSold ON LastSold.KeyCode = p.KeyCode
                {_where_sql(stock_where)}
            ) ProductAging
            GROUP BY ProductAging.AgingBucket
        """
        params = [reference_date, reference_date, reference_date]
        params.extend(last_sold_params)
        params.extend(stock_source["params"])

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()

        order = ["0-30 Days", "31-60 Days", "61-90 Days", "90+ Days"]
        values_by_bucket = {
            row.AgingBucket: {
                "stock_qty": round(float(safe(row.StockQty, 0)), 2),
                "inventory_value": round(float(safe(row.InventoryValue, 0)), 2)
            }
            for row in rows
        }
        return {
            "buckets": order,
            "stock_qty": [values_by_bucket.get(bucket, {}).get("stock_qty", 0) for bucket in order],
            "inventory_value": [values_by_bucket.get(bucket, {}).get("inventory_value", 0) for bucket in order]
        }
    except Exception as e:
        user_message = "Unable to fetch inventory aging right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)

def get_inventory_stock_value_by_location(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        location_key = _normalize_location_key(location_key)
        where_clauses = []
        params = []
        _append_location_filter(where_clauses, params, "pd.LocationKeyCode", location_key)

        # Inventory dashboard chart: Stock Value by Location.
        query = f"""
            SELECT TOP 10
                pd.LocationKeyCode AS LocationKey,
                COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS LocationName,
                SUM(ISNULL(pd.Quantity, 0)) AS StockQty,
                SUM(ISNULL(pd.Quantity, 0) * ISNULL(p.AvgCost, 0)) AS InventoryValue
            FROM tblProductDetails pd
            JOIN tblProduct p ON p.KeyCode = pd.ProductKeyCode
            LEFT JOIN tbllocation l ON l.KeyCode = pd.LocationKeyCode
            {_where_sql(where_clauses)}
            GROUP BY pd.LocationKeyCode, COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')
            HAVING SUM(ISNULL(pd.Quantity, 0) * ISNULL(p.AvgCost, 0)) <> 0
            ORDER BY InventoryValue DESC
        """

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()

        return {
            "locations": [safe_str(row.LocationName, "Unknown") for row in rows],
            "location_keys": [safe_str(row.LocationKey, "") for row in rows],
            "stock_quantities": [round(float(safe(row.StockQty, 0)), 2) for row in rows],
            "inventory_values": [round(float(safe(row.InventoryValue, 0)), 2) for row in rows]
        }
    except Exception as e:
        user_message = "Unable to fetch stock value by location right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)



def _inventory_card_detail_columns(card):
    product_columns = [
        {"key": "product_code", "label": "Product Code"},
        {"key": "product_name", "label": "Product Name"},
        {"key": "category", "label": "Category"},
        {"key": "location", "label": "Location"},
        {"key": "quantity", "label": "Quantity", "align": "right"},
        {"key": "unit_cost", "label": "Unit Cost", "align": "right", "format": "currency"},
        {"key": "inventory_value", "label": "Inventory Value", "align": "right", "format": "currency"},
    ]
    transaction_columns = [
        {"key": "document_no", "label": "Document No"},
        {"key": "date", "label": "Date"},
        {"key": "product_code", "label": "Product Code"},
        {"key": "product_name", "label": "Product Name"},
        {"key": "location", "label": "Location"},
        {"key": "quantity", "label": "Quantity", "align": "right"},
        {"key": "value", "label": "Value", "align": "right", "format": "currency"},
    ]
    if card == "low_stock":
        return product_columns[:5] + [{"key": "minimum_quantity", "label": "Minimum Qty", "align": "right"}]
    if card == "out_of_stock":
        return product_columns[:4] + [{"key": "last_movement_date", "label": "Last Movement"}]
    if card == "dead_stock":
        return product_columns + [{"key": "last_movement_date", "label": "Last Movement"}]
    if card in ("stock_received", "stock_sold"):
        return transaction_columns
    return product_columns


def _inventory_product_detail_source(location_key=None):
    location_key = _normalize_location_key(location_key)
    if location_key is None:
        return {
            "from_sql": """
                tblProduct p
                LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
            """,
            "stock_sql": "ISNULL(p.Stock, 0)",
            "location_sql": "'All Locations'",
            "where": [],
            "params": []
        }
    return {
        "from_sql": """
            tblProductDetails pd
            JOIN tblProduct p ON p.KeyCode = pd.ProductKeyCode
            LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
            LEFT JOIN tbllocation l ON l.KeyCode = pd.LocationKeyCode
        """,
        "stock_sql": "ISNULL(pd.Quantity, 0)",
        "location_sql": "COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')",
        "where": ["pd.LocationKeyCode = ?"],
        "params": [location_key]
    }


def get_inventory_card_details(card, location_key=None, start_date=None, end_date=None, limit=500, dead_days=90, offset=0, search=None, product_key=None, product_code=None, product_name=None, category=None, aging_bucket=None):
    conn = None
    cursor = None
    try:
        card = safe_str(card, "").strip().lower()
        allowed_cards = {
            "total_value", "total_quantity", "active_products", "out_of_stock",
            "low_stock", "dead_stock", "stock_received", "stock_sold"
        }
        if card not in allowed_cards:
            raise ValueError("Invalid inventory detail card")
        try:
            limit_value = int(limit)
        except Exception:
            limit_value = 500
        limit_value = max(1, min(limit_value, 500))
        try:
            offset_value = int(offset)
        except Exception:
            offset_value = 0
        offset_value = max(0, offset_value)
        search_value = safe_str(search, "").strip()
        search_terms = [term for term in re.split(r"\s+", search_value) if term][:8]
        product_key_value = safe_str(product_key, "").strip()
        product_code_value = safe_str(product_code, "").strip()
        product_name_value = safe_str(product_name, "").strip()
        category_value = safe_str(category, "").strip()
        aging_bucket_value = safe_str(aging_bucket, "").strip()

        def _like_term(term):
            return "%" + re.sub(r"([\\%_\[])", r"\\\1", term) + "%"

        def _append_token_search(target_clauses, target_params, expressions):
            for term in search_terms:
                target_clauses.append("(" + " OR ".join([expr + " LIKE ? ESCAPE '\\'" for expr in expressions]) + ")")
                target_params.extend([_like_term(term)] * len(expressions))

        def _append_product_scope(target_clauses, target_params, product_key_expr, product_code_expr, product_name_expr, category_expr=None):
            if product_key_value:
                target_clauses.append(product_key_expr + " = ?")
                target_params.append(product_key_value)
            elif product_code_value:
                target_clauses.append(product_code_expr + " = ?")
                target_params.append(product_code_value)
            elif product_name_value:
                target_clauses.append(product_name_expr + " = ?")
                target_params.append(product_name_value)
            if category_value and category_expr:
                target_clauses.append(category_expr + " = ?")
                target_params.append(category_value)

        dead_days = max(1, int(dead_days or 90))
        location_key = _normalize_location_key(location_key)
        conn = get_db_connection()
        cursor = conn.cursor()

        if card in ("stock_received", "stock_sold"):
            where_clauses = []
            params = []
            if card == "stock_received":
                uses_category_lookup = bool(category_value or search_terms)
                category_expr = "COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized')" if uses_category_lookup else None
                category_join_sql = "LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode" if uses_category_lookup else ""
                _append_date_filter(where_clauses, params, "m.DocumentDate", start_date, end_date)
                _append_location_filter(where_clauses, params, "m.Location", location_key)
                _append_product_scope(
                    where_clauses,
                    params,
                    "m.KeyCode",
                    "ISNULL(p.ProducttCode, '')",
                    "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product')",
                    category_expr
                )
                if search_terms:
                    _append_token_search(where_clauses, params, [
                        "CAST(ISNULL(m.DocumentNo, '') AS varchar(80))",
                        "ISNULL(p.ProducttCode, '')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product')",
                        category_expr,
                        "COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')"
                    ] if category_expr else [
                        "CAST(ISNULL(m.DocumentNo, '') AS varchar(80))",
                        "ISNULL(p.ProducttCode, '')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')"
                    ])
                order_sql = "ProductName ASC, m.DocumentDate DESC, m.DocumentNo DESC"
                # Inventory dashboard card drilldown: Stock Received.
                query = f"""
                    SELECT
                        CAST(ISNULL(m.DocumentNo, '') AS varchar(80)) AS DocumentNo,
                        CONVERT(varchar(10), m.DocumentDate, 23) AS DocumentDate,
                        p.ProducttCode,
                        COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product') AS ProductName,
                        COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS LocationName,
                        ISNULL(m.Quantity, 0) AS Quantity,
                        ISNULL(m.NetTotal, 0) AS Value,
                        COUNT(1) OVER() AS TotalRows,
                        SUM(ISNULL(m.Quantity, 0)) OVER() AS TotalQuantity,
                        SUM(ISNULL(m.NetTotal, 0)) OVER() AS DetailTotal
                    FROM tblMRNDet m
                    LEFT JOIN tblProduct p ON p.KeyCode = m.KeyCode
                    {category_join_sql}
                    LEFT JOIN tbllocation l ON l.KeyCode = m.Location
                    {_where_sql(where_clauses)}
                    ORDER BY {order_sql}
                    OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
                """
            else:
                _append_date_filter(where_clauses, params, "i.InvoiceDate", start_date, end_date)
                _append_location_filter(where_clauses, params, "i.LocationKeyCode", location_key)
                _append_product_scope(
                    where_clauses,
                    params,
                    "i.KeyCode",
                    "ISNULL(p.ProducttCode, '')",
                    "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product')",
                    "COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized')"
                )
                if search_terms:
                    _append_token_search(where_clauses, params, [
                        "CAST(ISNULL(i.InvoiceNo, '') AS varchar(80))",
                        "ISNULL(p.ProducttCode, '')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized')",
                        "COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')"
                    ])
                order_sql = "ProductName ASC, i.InvoiceDate DESC, i.InvoiceNo DESC"
                # Inventory dashboard card drilldown: Stock Sold.
                query = f"""
                    SELECT
                        CAST(ISNULL(i.InvoiceNo, '') AS varchar(80)) AS DocumentNo,
                        CONVERT(varchar(10), i.InvoiceDate, 23) AS DocumentDate,
                        p.ProducttCode,
                        COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product') AS ProductName,
                        COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS LocationName,
                        ISNULL(i.Quantity, 0) AS Quantity,
                        ISNULL(i.NetTotal, 0) AS Value,
                        COUNT(1) OVER() AS TotalRows,
                        SUM(ISNULL(i.Quantity, 0)) OVER() AS TotalQuantity,
                        SUM(ISNULL(i.NetTotal, 0)) OVER() AS DetailTotal
                    FROM tblInvoiveDet i
                    LEFT JOIN tblProduct p ON p.KeyCode = i.KeyCode
                    LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
                    LEFT JOIN tbllocation l ON l.KeyCode = i.LocationKeyCode
                    {_where_sql(where_clauses)}
                    ORDER BY {order_sql}
                    OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
                """
            cursor.execute(query, params + [offset_value, limit_value])
            rows = cursor.fetchall()
            total_rows = int(safe(rows[0].TotalRows, 0)) if rows else 0
            total_quantity = round(float(safe(rows[0].TotalQuantity, 0)), 2) if rows else 0
            detail_total = round(float(safe(rows[0].DetailTotal, 0)), 2) if rows else 0
            return {
                "columns": _inventory_card_detail_columns(card),
                "total_rows": total_rows,
                "total_quantity": total_quantity,
                "detail_total": detail_total,
                "limit": limit_value,
                "offset": offset_value,
                "has_more": offset_value + len(rows) < total_rows,
                "limited": offset_value + len(rows) < total_rows,
                "rows": [
                    {
                        "document_no": safe_str(row.DocumentNo, ""),
                        "date": safe_str(row.DocumentDate, ""),
                        "product_code": safe_str(row.ProducttCode, ""),
                        "product_name": safe_str(row.ProductName, "Unknown Product"),
                        "location": safe_str(row.LocationName, "Unknown"),
                        "quantity": round(float(safe(row.Quantity, 0)), 2),
                        "value": round(float(safe(row.Value, 0)), 2),
                    }
                    for row in rows
                ]
            }

        source = _inventory_product_detail_source(location_key)
        stock_sql = source["stock_sql"]
        where_clauses = list(source["where"])
        params = list(source["params"])
        location_invoice_filter = ""
        last_movement_params = []
        if location_key is not None:
            location_invoice_filter = "WHERE LocationKeyCode = ?"
            last_movement_params.append(location_key)
        last_movement_join = f"""
            LEFT JOIN (
                SELECT KeyCode, MAX(InvoiceDate) AS LastSoldDate
                FROM tblInvoiveDet
                {location_invoice_filter}
                GROUP BY KeyCode
            ) LastSold ON LastSold.KeyCode = p.KeyCode
        """

        if card in ("total_value", "total_quantity"):
            where_clauses.append(f"{stock_sql} > 0")
            order_sql = "ProductName ASC, p.ProducttCode ASC"
        elif card == "active_products":
            where_clauses.append(f"{stock_sql} >= 1")
            order_sql = "ProductName ASC, p.ProducttCode ASC"
        elif card == "out_of_stock":
            where_clauses.append(f"{stock_sql} <= 0")
            order_sql = "ProductName ASC, p.ProducttCode ASC"
        elif card == "low_stock":
            where_clauses.append(f"{stock_sql} <= 10")
            order_sql = "ProductName ASC, p.ProducttCode ASC"
        else:
            where_clauses.append(f"{stock_sql} <> 0")
            if end_date:
                dead_cutoff_sql = "DATEADD(day, -?, CAST(? AS date))"
                params.extend([dead_days, end_date])
            else:
                dead_cutoff_sql = "DATEADD(day, -?, GETDATE())"
                params.append(dead_days)
            if location_key is not None:
                where_clauses.append(f"NOT EXISTS (SELECT 1 FROM tblInvoiveDet i WHERE i.KeyCode = p.KeyCode AND i.InvoiceDate >= {dead_cutoff_sql} AND i.LocationKeyCode = ?)")
                params.append(location_key)
            else:
                where_clauses.append(f"NOT EXISTS (SELECT 1 FROM tblInvoiveDet i WHERE i.KeyCode = p.KeyCode AND i.InvoiceDate >= {dead_cutoff_sql})")
            order_sql = "ProductName ASC, p.ProducttCode ASC"

        _append_product_scope(
            where_clauses,
            params,
            "p.KeyCode",
            "ISNULL(p.ProducttCode, '')",
            "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product')",
            "COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized')"
        )

        if aging_bucket_value:
            aging_reference_date = end_date or datetime.now().strftime('%Y-%m-%d')
            age_expr = "DATEDIFF(day, LastSold.LastSoldDate, CAST(? AS date))"
            if aging_bucket_value == "0-30 Days":
                where_clauses.append(f"LastSold.LastSoldDate IS NOT NULL AND {age_expr} <= 30")
                params.append(aging_reference_date)
            elif aging_bucket_value == "31-60 Days":
                where_clauses.append(f"LastSold.LastSoldDate IS NOT NULL AND {age_expr} > 30 AND {age_expr} <= 60")
                params.extend([aging_reference_date, aging_reference_date])
            elif aging_bucket_value == "61-90 Days":
                where_clauses.append(f"LastSold.LastSoldDate IS NOT NULL AND {age_expr} > 60 AND {age_expr} <= 90")
                params.extend([aging_reference_date, aging_reference_date])
            elif aging_bucket_value == "90+ Days":
                where_clauses.append(f"(LastSold.LastSoldDate IS NULL OR {age_expr} > 90)")
                params.append(aging_reference_date)

        if search_terms:
            _append_token_search(where_clauses, params, [
                "ISNULL(p.ProducttCode, '')",
                "COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product')",
                "COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized')",
                source['location_sql']
            ])

        # Inventory dashboard card drilldown: Total Inventory Value, Total Stock
        # Quantity, Total Products In Stock, Out of Stock Products, Low Stock
        # Products, or Dead Stock Value, selected through the card parameter.
        query = f"""
            SELECT
                p.ProducttCode,
                COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), 'Unknown Product') AS ProductName,
                COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized') AS CategoryName,
                {source['location_sql']} AS LocationName,
                {stock_sql} AS StockQty,
                ISNULL(p.AvgCost, 0) AS UnitCost,
                {stock_sql} * ISNULL(p.AvgCost, 0) AS InventoryValue,
                CONVERT(varchar(10), LastSold.LastSoldDate, 23) AS LastMovementDate,
                COUNT(1) OVER() AS TotalRows,
                SUM({stock_sql}) OVER() AS TotalQuantity,
                SUM({stock_sql} * ISNULL(p.AvgCost, 0)) OVER() AS DetailTotal
            FROM {source['from_sql']}
            {last_movement_join}
            {_where_sql(where_clauses)}
            ORDER BY {order_sql}
            OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
        """
        cursor.execute(query, last_movement_params + params + [offset_value, limit_value])
        rows = cursor.fetchall()
        total_rows = int(safe(rows[0].TotalRows, 0)) if rows else 0
        total_quantity = round(float(safe(rows[0].TotalQuantity, 0)), 2) if rows else 0
        detail_total = round(float(safe(rows[0].DetailTotal, 0)), 2) if rows else 0
        detail_rows = []
        for row in rows:
            item = {
                "product_code": safe_str(row.ProducttCode, ""),
                "product_name": safe_str(row.ProductName, "Unknown Product"),
                "category": safe_str(row.CategoryName, "Uncategorized"),
                "location": safe_str(row.LocationName, "Unknown"),
                "quantity": round(float(safe(row.StockQty, 0)), 2),
                "unit_cost": round(float(safe(row.UnitCost, 0)), 2),
                "inventory_value": round(float(safe(row.InventoryValue, 0)), 2),
            }
            if card in ("out_of_stock", "dead_stock"):
                item["last_movement_date"] = safe_str(row.LastMovementDate, "")
            if card == "low_stock":
                item["minimum_quantity"] = 10
            detail_rows.append(item)
        return {
            "columns": _inventory_card_detail_columns(card),
            "total_rows": total_rows,
            "total_quantity": total_quantity,
            "detail_total": detail_total,
            "limit": limit_value,
            "offset": offset_value,
            "has_more": offset_value + len(rows) < total_rows,
            "limited": offset_value + len(rows) < total_rows,
            "rows": detail_rows
        }
    except ValueError:
        raise
    except Exception as e:
        user_message = "Unable to fetch inventory card details right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)

def get_inventory_purchase_vs_consumption(location_key=None, start_date=None, end_date=None):
    return get_inventory_stock_value_by_location(location_key, start_date, end_date)



# Purchase dashboard chart: Top Suppliers
def get_purchase_by_vendor(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        location_key = _normalize_location_key(location_key)
        where_clauses = []
        params = []
        _append_date_filter(where_clauses, params, "h.DocumentDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "h.LocationKeyCode", location_key)

        # Purchase dashboard chart: Top Suppliers.
        query = f"""
            SELECT TOP {limit}
                COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Vendor') AS VendorName,
                SUM(ISNULL(h.NetTotal, 0)) AS PurchaseValue,
                COUNT(DISTINCT h.DocumentNo) AS MRNCount
            FROM tblMRNHead h
            LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
            {_where_sql(where_clauses)}
            GROUP BY COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Vendor')
            ORDER BY PurchaseValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "vendors": [safe_str(row.VendorName, "Unknown Vendor") for row in rows],
            "purchase_value": [round(float(safe(row.PurchaseValue, 0)), 2) for row in rows],
            "mrn_count": [int(safe(row.MRNCount, 0)) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase by vendor right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard chart: Purchase Value Trend
def get_purchase_value_trend(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        location_key = _normalize_location_key(location_key)
        where_clauses = ["h.DocumentDate IS NOT NULL"]
        params = []
        _append_date_filter(where_clauses, params, "h.DocumentDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "h.LocationKeyCode", location_key)
        month_start = _month_sql("h.DocumentDate")

        # Purchase dashboard chart: Purchase Value Trend.
        query = f"""
            SELECT
                CONVERT(varchar(10), {month_start}, 23) AS Period,
                SUM(ISNULL(h.NetTotal, 0)) AS PurchaseValue,
                COUNT(DISTINCT h.DocumentNo) AS MRNCount
            FROM tblMRNHead h
            {_where_sql(where_clauses)}
            GROUP BY {month_start}
            ORDER BY {month_start}
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "periods": [row.Period for row in rows],
            "purchase_value": [round(float(safe(row.PurchaseValue, 0)), 2) for row in rows],
            "mrn_count": [int(safe(row.MRNCount, 0)) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase value trend right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard chart: Purchase Spend By Category
def get_purchase_by_category(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        where_clauses = []
        params = []
        _append_date_filter(where_clauses, params, "m.DocumentDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "m.Location", location_key)

        # Purchase dashboard chart: Purchase Spend by Category.
        query = f"""
            SELECT TOP {limit}
                COALESCE(pc.Category, 'Uncategorized') AS CategoryName,
                SUM(ISNULL(m.Quantity, 0)) AS ReceivedQty,
                SUM(ISNULL(m.NetTotal, 0)) AS PurchaseValue
            FROM tblMRNDet m
            LEFT JOIN tblProduct p ON p.KeyCode = m.KeyCode
            LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
            {_where_sql(where_clauses)}
            GROUP BY COALESCE(pc.Category, 'Uncategorized')
            ORDER BY PurchaseValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "categories": [safe_str(row.CategoryName, "Uncategorized") for row in rows],
            "received_qty": [round(float(safe(row.ReceivedQty, 0)), 2) for row in rows],
            "purchase_value": [round(float(safe(row.PurchaseValue, 0)), 2) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase by category right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard chart: Top Received Products
def get_purchase_received_products(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        where_clauses = []
        params = []
        _append_date_filter(where_clauses, params, "m.DocumentDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "m.Location", location_key)

        # Purchase dashboard chart: Top Received Products.
        query = f"""
            SELECT TOP {limit}
                COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product') AS ProductName,
                p.ProducttCode,
                SUM(ISNULL(m.Quantity, 0)) AS ReceivedQty,
                SUM(ISNULL(m.NetTotal, 0)) AS PurchaseValue
            FROM tblMRNDet m
            LEFT JOIN tblProduct p ON p.KeyCode = m.KeyCode
            {_where_sql(where_clauses)}
            GROUP BY COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product'), p.ProducttCode
            ORDER BY PurchaseValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "products": [safe_str(row.ProductName, "Unknown Product") for row in rows],
            "product_codes": [safe_str(row.ProducttCode, "") for row in rows],
            "received_qty": [round(float(safe(row.ReceivedQty, 0)), 2) for row in rows],
            "purchase_value": [round(float(safe(row.PurchaseValue, 0)), 2) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase received products right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard chart: Purchase Value By Location
def get_purchase_value_by_location(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        location_key = _normalize_location_key(location_key)
        where_clauses = []
        params = []
        _append_date_filter(where_clauses, params, "h.DocumentDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "h.LocationKeyCode", location_key)

        # Purchase dashboard chart: Purchase Value by Location.
        query = f"""
            SELECT TOP 10
                COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS LocationName,
                SUM(ISNULL(h.NetTotal, 0)) AS PurchaseValue,
                COUNT(DISTINCT h.DocumentNo) AS MRNCount
            FROM tblMRNHead h
            LEFT JOIN tbllocation l ON l.KeyCode = h.LocationKeyCode
            {_where_sql(where_clauses)}
            GROUP BY COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown')
            ORDER BY PurchaseValue DESC
        """
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "locations": [safe_str(row.LocationName, "Unknown") for row in rows],
            "purchase_value": [round(float(safe(row.PurchaseValue, 0)), 2) for row in rows],
            "mrn_count": [int(safe(row.MRNCount, 0)) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase value by location right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)




# --------------- Purchase dashboard production KPIs ---------------

def _purchase_period_dates(period):
    today = datetime.now().date()
    key = (period or "all").strip().lower()
    if key == "today":
        return today, today
    if key == "week":
        return today - timedelta(days=today.weekday()), today
    if key == "month":
        return today.replace(day=1), today
    if key == "year":
        return today.replace(month=1, day=1), today
    return None, None


def _date_range_clause(column_name, start_date=None, end_date=None):
    where = []
    params = []
    _append_date_filter(where, params, column_name, start_date, end_date)
    return where, params


def get_purchase_summary(location_key=None, start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        location_key = _normalize_location_key(location_key)
        mrn_where, mrn_params = _date_range_clause("h.DocumentDate", start_date, end_date)
        _append_location_filter(mrn_where, mrn_params, "h.LocationKeyCode", location_key)
        mrn_detail_where, mrn_detail_params = _date_range_clause("m.DocumentDate", start_date, end_date)
        _append_location_filter(mrn_detail_where, mrn_detail_params, "m.Location", location_key)
        invoice_where, invoice_params = _date_range_clause("h.InvoiceDate", start_date, end_date)
        po_where, po_params = _date_range_clause("p.OrderDate", start_date, end_date)
        return_where, return_params = _date_range_clause("r.DocumentDate", start_date, end_date)

        conn = get_db_connection()
        cursor = conn.cursor()

        # Purchase dashboard card: Total Cost
        cursor.execute(f"""
            SELECT
                SUM(ISNULL(m.NetTotal, 0)) AS TotalCost
            FROM tblMRNDet m
            {_where_sql(mrn_detail_where)}
        """, mrn_detail_params)
        detail = cursor.fetchone()

        # Purchase dashboard card: Total Suppliers
        cursor.execute("""
            SELECT COUNT(DISTINCT KeyCode) AS TotalSuppliers
            FROM tblBusinessPartner
            WHERE Type IN ('Supplier', 'Both')
        """)
        suppliers = cursor.fetchone()

        # Purchase dashboard card: Top Supplier
        cursor.execute(f"""
            SELECT TOP 1
                COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS SupplierName,
                SUM(ISNULL(h.NetTotal, 0)) AS PurchaseValue
            FROM tblMRNHead h
            LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
            {_where_sql(mrn_where)}
            GROUP BY COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier')
            ORDER BY PurchaseValue DESC
        """, mrn_params)
        top_supplier = cursor.fetchone()

        # Purchase dashboard card: Purchase Today
        cursor.execute("""
            SELECT SUM(ISNULL(NetTotal, 0)) AS PurchaseToday
            FROM tblPurchaseInvHead
            WHERE CAST(InvoiceDate AS date) = CAST(GETDATE() AS date)
        """)
        today = cursor.fetchone()

        # Purchase dashboard card: Purchase This Month
        cursor.execute("""
            SELECT SUM(ISNULL(NetTotal, 0)) AS PurchaseMonth
            FROM tblPurchaseInvHead
            WHERE InvoiceDate >= DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1)
              AND InvoiceDate < DATEADD(MONTH, 1, DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1))
        """)
        month = cursor.fetchone()

        # Purchase dashboard card: Highest Purchase
        cursor.execute(f"""
            SELECT TOP 1
                COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS SupplierName,
                ISNULL(h.NetTotal, 0) AS PurchaseValue
            FROM tblPurchaseInvHead h
            LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
            {_where_sql(invoice_where)}
            ORDER BY ISNULL(h.NetTotal, 0) DESC
        """, invoice_params)
        highest = cursor.fetchone()

        # Purchase dashboard card: Total Purchase Order
        cursor.execute(f"""
            SELECT COUNT(DISTINCT p.OrderNo) AS TotalPO
            FROM tblPurOrdHead p
            {_where_sql(po_where)}
        """, po_params)
        total_po = cursor.fetchone()

        # Purchase dashboard card: Completed Orders
        cursor.execute(f"""
            SELECT COUNT(DISTINCT p.OrderNo) AS CompletePO
            FROM tblPurOrdHead p
            INNER JOIN (
                SELECT DISTINCT VendorPONO
                FROM tblMRNHead
                WHERE VendorPONO IS NOT NULL
            ) mrn ON mrn.VendorPONO = p.OrderNo
            {_where_sql(po_where)}
        """, po_params)
        complete_po = cursor.fetchone()

        # Purchase dashboard card: Pending Orders
        cursor.execute(f"""
            SELECT COUNT(DISTINCT p.OrderNo) AS PendingPO
            FROM tblPurOrdHead p
            LEFT JOIN (
                SELECT DISTINCT VendorPONO
                FROM tblMRNHead
                WHERE VendorPONO IS NOT NULL
            ) mrn ON mrn.VendorPONO = p.OrderNo
            {_where_sql(po_where + ["mrn.VendorPONO IS NULL"])}
        """, po_params)
        pending_po = cursor.fetchone()

        # Purchase dashboard card: Purchase Not Paid
        cursor.execute(f"""
            SELECT SUM(CASE WHEN ISNULL(h.Balance, 0) > 0 THEN ISNULL(h.Balance, 0) ELSE 0 END) AS PurchaseNotPaidAmount
            FROM tblPurchaseInvHead h
            {_where_sql(invoice_where)}
        """, invoice_params)
        purchase_not_paid = cursor.fetchone()

        # Purchase dashboard card: Pending Payments
        cursor.execute(f"""
            SELECT COUNT(CASE WHEN ISNULL(h.Balance, 0) > 0 THEN 1 END) AS PendingPayments
            FROM tblPurchaseInvHead h
            {_where_sql(invoice_where)}
        """, invoice_params)
        pending_payments = cursor.fetchone()

        # Purchase dashboard card: Purchase Return
        cursor.execute(f"""
            SELECT
                COUNT(DISTINCT r.DocumentNo) AS ReturnCount,
                SUM(ISNULL(r.NetTotal, 0)) AS ReturnValue
            FROM tblPurchaseRetHead r
            {_where_sql(return_where)}
        """, return_params)
        returns = cursor.fetchone()

        # Purchase dashboard chart: Purchase Conversion & Payment Exceptions
        # (Purchase Receiving Not Converted To Invoices series).
        cursor.execute(f"""
            SELECT
                COUNT(DISTINCT h.DocumentNo) AS NotInvoicedCount,
                SUM(ISNULL(h.NetTotal, 0)) AS NotInvoicedValue
            FROM tblMRNHead h
            LEFT JOIN tblPurchaseInvHead i ON i.MRNNO = h.DocumentNo
            {_where_sql(mrn_where + ["i.MRNNO IS NULL"])}
        """, mrn_params)
        mrn_not_invoiced = cursor.fetchone()

        # Purchase dashboard chart: Purchase Conversion & Payment Exceptions
        # (Purchase Order Not Converted To Invoice series).
        cursor.execute(f"""
            SELECT
                COUNT(DISTINCT p.OrderNo) AS NotInvoicedCount,
                SUM(ISNULL(p.Ntotal, 0)) AS NotInvoicedValue
            FROM tblPurOrdHead p
            LEFT JOIN tblPurchaseInvHead i ON CASE WHEN ISNUMERIC(i.PONO) = 1 THEN CAST(i.PONO AS numeric(18, 0)) END = p.OrderNo
            {_where_sql(po_where + ["i.PONO IS NULL"])}
        """, po_params)
        po_not_invoiced = cursor.fetchone()

        return {
            "total_suppliers": int(safe(suppliers.TotalSuppliers, 0)),
            "top_supplier_name": safe_str(top_supplier.SupplierName if top_supplier else "", "Unknown Supplier"),
            "top_supplier_value": round(float(safe(top_supplier.PurchaseValue if top_supplier else 0, 0)), 2),
            "purchase_today": round(float(safe(today.PurchaseToday, 0)), 2),
            "purchase_this_month": round(float(safe(month.PurchaseMonth, 0)), 2),
            "highest_purchase_value": round(float(safe(highest.PurchaseValue if highest else 0, 0)), 2),
            "highest_purchase_supplier": safe_str(highest.SupplierName if highest else "", "Unknown Supplier"),
            "total_purchase_orders": int(safe(total_po.TotalPO, 0)),
            "pending_orders": int(safe(pending_po.PendingPO, 0)),
            "completed_orders": int(safe(complete_po.CompletePO, 0)),
            "total_payables": round(float(safe(purchase_not_paid.PurchaseNotPaidAmount, 0)), 2),
            "pending_payments": int(safe(pending_payments.PendingPayments, 0)),
            "purchase_not_paid_amount": round(float(safe(purchase_not_paid.PurchaseNotPaidAmount, 0)), 2),
            "total_cost": round(float(safe(detail.TotalCost, 0)), 2),
            "purchase_return_count": int(safe(returns.ReturnCount, 0)),
            "purchase_return_value": round(float(safe(returns.ReturnValue, 0)), 2),
            "receiving_not_invoiced_count": int(safe(mrn_not_invoiced.NotInvoicedCount, 0)),
            "receiving_not_invoiced_value": round(float(safe(mrn_not_invoiced.NotInvoicedValue, 0)), 2),
            "po_not_invoiced_count": int(safe(po_not_invoiced.NotInvoicedCount, 0)),
            "po_not_invoiced_value": round(float(safe(po_not_invoiced.NotInvoicedValue, 0)), 2),
        }
    except Exception as e:
        user_message = "Unable to fetch purchase summary right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


def get_purchase_card_details(
    card, location_key=None, start_date=None, end_date=None, limit=100, offset=0, search=None,
    vendor_name=None, category=None, product_code=None, product_name=None, location_name=None,
    aging_bucket=None, period_start=None, period_end=None
):
    conn = None
    cursor = None
    try:
        card_key = safe_str(card, "").strip().lower()
        limit = max(1, min(int(limit or 100), 500))
        offset = max(0, int(offset or 0))
        location_key = _normalize_location_key(location_key)
        search_value = safe_str(search, "").strip()
        search_terms = [term for term in re.split(r"\s+", search_value) if term][:8]
        vendor_name = safe_str(vendor_name, "").strip()
        category = safe_str(category, "").strip()
        product_code = safe_str(product_code, "").strip()
        product_name = safe_str(product_name, "").strip()
        location_name = safe_str(location_name, "").strip()
        aging_bucket = safe_str(aging_bucket, "").strip()
        if period_start and period_end:
            start_date, end_date = period_start, period_end

        def like_term(term):
            escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_").replace("[", "\\[")
            return f"%{escaped}%"

        def append_search(where, params, fields):
            for term in search_terms:
                pattern = like_term(term)
                where.append("(" + " OR ".join([f"{field} LIKE ? ESCAPE '\\'" for field in fields]) + ")")
                params.extend([pattern] * len(fields))

        def execute_detail_query(query, params, columns):
            cursor.execute(query, params + [offset, limit])
            rows = cursor.fetchall()
            data = []
            total_rows = 0
            detail_total = None
            for row in rows:
                row_dict = {}
                for column in columns:
                    value = getattr(row, column["key"])
                    if hasattr(value, "strftime"):
                        value = value.strftime("%Y-%m-%d")
                    row_dict[column["key"]] = value
                data.append(row_dict)
                total_rows = int(safe(getattr(row, "TotalRows", 0), 0))
                if hasattr(row, "DetailTotal"):
                    detail_total = round(float(safe(getattr(row, "DetailTotal", 0), 0)), 2)
            return {
                "columns": columns,
                "rows": data,
                "total_rows": total_rows,
                "detail_total": detail_total,
                "has_more": offset + len(data) < total_rows,
                "limit": limit,
                "offset": offset,
            }

        conn = get_db_connection()
        cursor = conn.cursor()

        supplier_columns = [
            {"key": "supplier_code", "label": "Supplier Code"},
            {"key": "supplier_name", "label": "Supplier Name"},
            {"key": "type", "label": "Type"},
            {"key": "phone", "label": "Phone"},
            {"key": "email", "label": "Email"},
        ]
        invoice_columns = [
            {"key": "document_no", "label": "Invoice No"},
            {"key": "date", "label": "Date"},
            {"key": "supplier_name", "label": "Supplier"},
            {"key": "location", "label": "Location"},
            {"key": "amount", "label": "Net Total"},
            {"key": "balance", "label": "Balance"},
        ]
        po_columns = [
            {"key": "document_no", "label": "PO No"},
            {"key": "date", "label": "Order Date"},
            {"key": "supplier_name", "label": "Supplier"},
            {"key": "amount", "label": "Order Value"},
            {"key": "status", "label": "Status"},
        ]
        mrn_columns = [
            {"key": "document_no", "label": "MRN No"},
            {"key": "date", "label": "Date"},
            {"key": "supplier_name", "label": "Supplier"},
            {"key": "location", "label": "Location"},
            {"key": "amount", "label": "Purchase Value"},
        ]
        detail_columns = [
            {"key": "document_no", "label": "MRN No"},
            {"key": "date", "label": "Date"},
            {"key": "product_name", "label": "Product"},
            {"key": "category", "label": "Category"},
            {"key": "quantity", "label": "Qty"},
            {"key": "amount", "label": "Net Total"},
        ]
        return_columns = [
            {"key": "document_no", "label": "Return No"},
            {"key": "date", "label": "Date"},
            {"key": "supplier_name", "label": "Supplier"},
            {"key": "amount", "label": "Return Value"},
        ]

        if card_key == "total_suppliers":
            where = ["bp.Type IN ('Supplier', 'Both')"]
            params = []
            append_search(where, params, ["CAST(bp.KeyCode AS varchar(50))", "bp.CustomerName", "bp.Type"])
            # Purchase dashboard card drilldown: Total Suppliers.
            query = f"""
                SELECT
                    CAST(bp.KeyCode AS varchar(50)) AS supplier_code,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.Type)), ''), 'Supplier') AS type,
                    CAST('' AS varchar(100)) AS phone,
                    CAST('' AS varchar(150)) AS email,
                    COUNT(1) OVER() AS TotalRows,
                    CAST(NULL AS decimal(18, 2)) AS DetailTotal
                FROM tblBusinessPartner bp
                {_where_sql(where)}
                ORDER BY supplier_name
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, params, supplier_columns)

        invoice_where = []
        invoice_params = []
        if card_key == "purchase_today":
            invoice_where.append("CAST(h.InvoiceDate AS date) = CAST(GETDATE() AS date)")
        elif card_key == "purchase_this_month":
            invoice_where.append("h.InvoiceDate >= DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1)")
            invoice_where.append("h.InvoiceDate < DATEADD(MONTH, 1, DATEFROMPARTS(YEAR(GETDATE()), MONTH(GETDATE()), 1))")
        else:
            _append_date_filter(invoice_where, invoice_params, "h.InvoiceDate", start_date, end_date)
        _append_location_filter(invoice_where, invoice_params, "m.LocationKeyCode", location_key)

        if card_key in {"purchase_today", "purchase_this_month", "purchase_not_paid", "pending_payments"}:
            if card_key in {"purchase_not_paid", "pending_payments"}:
                invoice_where.append("ISNULL(h.Balance, 0) > 0")
            if vendor_name:
                invoice_where.append("COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') = ?")
                invoice_params.append(vendor_name)
            if aging_bucket:
                aging_conditions = {
                    "0-30 Days": "DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 30",
                    "31-60 Days": "DATEDIFF(day, h.InvoiceDate, GETDATE()) BETWEEN 31 AND 60",
                    "61-90 Days": "DATEDIFF(day, h.InvoiceDate, GETDATE()) BETWEEN 61 AND 90",
                    "90+ Days": "DATEDIFF(day, h.InvoiceDate, GETDATE()) > 90",
                }
                if aging_bucket not in aging_conditions:
                    raise ValueError("Unsupported A/P aging bucket.")
                invoice_where.append(aging_conditions[aging_bucket])
            append_search(invoice_where, invoice_params, ["CAST(h.InvoiceNo AS varchar(80))", "bp.CustomerName", "l.LocationName"])
            # Purchase dashboard card drilldown: Purchase Today, Purchase This
            # Month, Purchase Not Paid, or Pending Payments.
            query = f"""
                SELECT
                    CAST(h.InvoiceNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), h.InvoiceDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS location,
                    ISNULL(h.NetTotal, 0) AS amount,
                    ISNULL(h.Balance, 0) AS balance,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(CASE WHEN '{card_key}' IN ('purchase_not_paid', 'pending_payments') THEN ISNULL(h.Balance, 0) ELSE ISNULL(h.NetTotal, 0) END) OVER() AS DetailTotal
                FROM tblPurchaseInvHead h
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
                LEFT JOIN tblMRNHead m ON m.DocumentNo = h.MRNNO
                LEFT JOIN tbllocation l ON l.KeyCode = m.LocationKeyCode
                {_where_sql(invoice_where)}
                ORDER BY supplier_name ASC, h.InvoiceDate DESC, h.InvoiceNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, invoice_params, invoice_columns)

        if card_key == "highest_purchase":
            append_search(invoice_where, invoice_params, ["CAST(h.InvoiceNo AS varchar(80))", "bp.CustomerName", "l.LocationName"])
            # Purchase dashboard card drilldown: Highest Purchase.
            query = f"""
                WITH RankedPurchase AS (
                    SELECT
                        CAST(h.InvoiceNo AS varchar(80)) AS document_no,
                        CONVERT(varchar(10), h.InvoiceDate, 23) AS date,
                        COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                        COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS location,
                        ISNULL(h.NetTotal, 0) AS amount,
                        ISNULL(h.Balance, 0) AS balance,
                        RANK() OVER(ORDER BY ISNULL(h.NetTotal, 0) DESC) AS PurchaseRank
                    FROM tblPurchaseInvHead h
                    LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
                    LEFT JOIN tblMRNHead m ON m.DocumentNo = h.MRNNO
                    LEFT JOIN tbllocation l ON l.KeyCode = m.LocationKeyCode
                    {_where_sql(invoice_where)}
                )
                SELECT
                    document_no, date, supplier_name, location, amount, balance,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(amount) OVER() AS DetailTotal
                FROM RankedPurchase
                WHERE PurchaseRank = 1
                ORDER BY supplier_name ASC, amount DESC, date DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, invoice_params, invoice_columns)

        if card_key in {"total_purchase_orders", "pending_orders", "completed_orders"}:
            po_where, po_params = _date_range_clause("p.OrderDate", start_date, end_date)
            if card_key == "pending_orders":
                po_where.append("mrn.VendorPONO IS NULL")
                status_value = "Pending"
            elif card_key == "completed_orders":
                po_where.append("mrn.VendorPONO IS NOT NULL")
                status_value = "Completed"
            else:
                status_value = "Open"
            append_search(po_where, po_params, ["CAST(p.OrderNo AS varchar(80))", "bp.CustomerName"])
            # Purchase dashboard card drilldown: Total Purchase Order, Pending
            # Orders, or Completed Orders.
            query = f"""
                SELECT
                    CAST(p.OrderNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), p.OrderDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    ISNULL(p.Ntotal, 0) AS amount,
                    CAST('{status_value}' AS varchar(30)) AS status,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(ISNULL(p.Ntotal, 0)) OVER() AS DetailTotal
                FROM tblPurOrdHead p
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = p.SupplierKeyCode
                LEFT JOIN (
                    SELECT DISTINCT VendorPONO
                    FROM tblMRNHead
                    WHERE VendorPONO IS NOT NULL
                ) mrn ON mrn.VendorPONO = p.OrderNo
                {_where_sql(po_where)}
                ORDER BY supplier_name ASC, p.OrderDate DESC, p.OrderNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, po_params, po_columns)

        if card_key == "receiving_not_invoiced":
            mrn_where, mrn_params = _date_range_clause("h.DocumentDate", start_date, end_date)
            _append_location_filter(mrn_where, mrn_params, "h.LocationKeyCode", location_key)
            mrn_where.append("i.MRNNO IS NULL")
            append_search(mrn_where, mrn_params, ["CAST(h.DocumentNo AS varchar(80))", "bp.CustomerName", "l.LocationName"])
            # Purchase dashboard chart drilldown: Purchase Conversion & Payment
            # Exceptions - Purchase Receiving Not Converted To Invoices.
            query = f"""
                SELECT
                    CAST(h.DocumentNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), h.DocumentDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS location,
                    ISNULL(h.NetTotal, 0) AS amount,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(ISNULL(h.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblMRNHead h
                LEFT JOIN tblPurchaseInvHead i ON i.MRNNO = h.DocumentNo
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
                LEFT JOIN tbllocation l ON l.KeyCode = h.LocationKeyCode
                {_where_sql(mrn_where)}
                ORDER BY supplier_name ASC, h.DocumentDate DESC, h.DocumentNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, mrn_params, mrn_columns)

        if card_key == "po_not_invoiced":
            po_where, po_params = _date_range_clause("p.OrderDate", start_date, end_date)
            po_where.append("i.PONO IS NULL")
            append_search(po_where, po_params, ["CAST(p.OrderNo AS varchar(80))", "bp.CustomerName"])
            # Purchase dashboard chart drilldown: Purchase Conversion & Payment
            # Exceptions - Purchase Order Not Converted To Invoice.
            query = f"""
                SELECT
                    CAST(p.OrderNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), p.OrderDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    ISNULL(p.Ntotal, 0) AS amount,
                    CAST('Not Invoiced' AS varchar(30)) AS status,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(ISNULL(p.Ntotal, 0)) OVER() AS DetailTotal
                FROM tblPurOrdHead p
                LEFT JOIN tblPurchaseInvHead i
                    ON CASE WHEN ISNUMERIC(i.PONO) = 1 THEN CAST(i.PONO AS numeric(18, 0)) END = p.OrderNo
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = p.SupplierKeyCode
                {_where_sql(po_where)}
                ORDER BY supplier_name ASC, p.OrderDate DESC, p.OrderNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, po_params, po_columns)

        if card_key == "top_supplier":
            mrn_where, mrn_params = _date_range_clause("h.DocumentDate", start_date, end_date)
            _append_location_filter(mrn_where, mrn_params, "h.LocationKeyCode", location_key)
            if vendor_name:
                mrn_where.append("COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Vendor') = ?")
                mrn_params.append(vendor_name)
            if location_name:
                mrn_where.append("COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') = ?")
                mrn_params.append(location_name)
            append_search(mrn_where, mrn_params, ["CAST(h.DocumentNo AS varchar(80))", "bp.CustomerName", "l.LocationName"])
            # Purchase dashboard card drilldown: Top Supplier.
            query = f"""
                WITH BasePurchase AS (
                    SELECT
                        h.VendorKeyCode,
                        CAST(h.DocumentNo AS varchar(80)) AS document_no,
                        CONVERT(varchar(10), h.DocumentDate, 23) AS date,
                        COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                        COALESCE(NULLIF(LTRIM(RTRIM(l.LocationName)), ''), 'Unknown') AS location,
                        ISNULL(h.NetTotal, 0) AS amount
                    FROM tblMRNHead h
                    LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
                    LEFT JOIN tbllocation l ON l.KeyCode = h.LocationKeyCode
                    {_where_sql(mrn_where)}
                ),
                ScopedSupplier AS (
                    SELECT TOP 1 VendorKeyCode
                    FROM BasePurchase
                    GROUP BY VendorKeyCode
                    ORDER BY SUM(amount) DESC
                )
                SELECT
                    document_no, date, supplier_name, location, amount,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(amount) OVER() AS DetailTotal
                FROM BasePurchase
                WHERE {'1 = 1' if vendor_name or location_name or (period_start and period_end) else 'VendorKeyCode IN (SELECT VendorKeyCode FROM ScopedSupplier)'}
                ORDER BY supplier_name ASC, amount DESC, date DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, mrn_params, mrn_columns)

        if card_key == "total_cost":
            detail_where, detail_params = _date_range_clause("m.DocumentDate", start_date, end_date)
            _append_location_filter(detail_where, detail_params, "m.Location", location_key)
            if category:
                detail_where.append("COALESCE(pc.Category, 'Uncategorized') = ?")
                detail_params.append(category)
            if product_code:
                detail_where.append("p.ProducttCode = ?")
                detail_params.append(product_code)
            elif product_name:
                detail_where.append("COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product') = ?")
                detail_params.append(product_name)
            append_search(detail_where, detail_params, ["CAST(m.DocumentNo AS varchar(80))", "p.ProductName", "p.ProducttCode", "pc.Category"])
            # Purchase dashboard card drilldown: Total Cost.
            query = f"""
                SELECT
                    CAST(m.DocumentNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), m.DocumentDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(p.ProductName)), ''), m.NonStockDescription, 'Unknown Product') AS product_name,
                    COALESCE(NULLIF(LTRIM(RTRIM(pc.Category)), ''), 'Uncategorized') AS category,
                    ISNULL(m.Quantity, 0) AS quantity,
                    ISNULL(m.NetTotal, 0) AS amount,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(ISNULL(m.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblMRNDet m
                LEFT JOIN tblProduct p ON p.KeyCode = m.KeyCode
                LEFT JOIN tblProductCategory pc ON pc.KeyCode = p.CategoryKeyCode
                {_where_sql(detail_where)}
                ORDER BY product_name ASC, m.DocumentDate DESC, m.DocumentNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, detail_params, detail_columns)

        if card_key == "purchase_return":
            return_where, return_params = _date_range_clause("r.DocumentDate", start_date, end_date)
            append_search(return_where, return_params, ["CAST(r.DocumentNo AS varchar(80))", "bp.CustomerName"])
            # Purchase dashboard card drilldown: Purchase Return.
            query = f"""
                SELECT
                    CAST(r.DocumentNo AS varchar(80)) AS document_no,
                    CONVERT(varchar(10), r.DocumentDate, 23) AS date,
                    COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS supplier_name,
                    ISNULL(r.NetTotal, 0) AS amount,
                    COUNT(1) OVER() AS TotalRows,
                    SUM(ISNULL(r.NetTotal, 0)) OVER() AS DetailTotal
                FROM tblPurchaseRetHead r
                LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = r.VendorKeyCode
                {_where_sql(return_where)}
                ORDER BY supplier_name ASC, r.DocumentDate DESC, r.DocumentNo DESC
                OFFSET ? ROWS FETCH NEXT ? ROWS ONLY
            """
            return execute_detail_query(query, return_params, return_columns)

        raise ValueError("Unsupported purchase detail card.")
    except ValueError:
        raise
    except Exception as e:
        user_message = "Unable to fetch purchase card details right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard panel period metric: Payables Overview
def get_purchase_payables_period_metric(period="all"):
    conn = None
    cursor = None
    try:
        start, end = _purchase_period_dates(period)
        where = ["ISNULL(h.Balance, 0) > 0"]
        params = []
        _append_date_filter(where, params, "h.InvoiceDate", start, end)
        conn = get_db_connection()
        cursor = conn.cursor()
        # Purchase dashboard panel: Payables Overview.
        cursor.execute(f"SELECT SUM(ISNULL(h.Balance, 0)) AS Value FROM tblPurchaseInvHead h {_where_sql(where)}", params)
        row = cursor.fetchone()
        return {"period": period, "value": round(float(safe(row.Value, 0)), 2)}
    except Exception as e:
        user_message = "Unable to fetch purchase payables period metric right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)

# Purchase dashboard chart: Aging A/P
def get_purchase_ap_aging(start_date=None, end_date=None):
    conn = None
    cursor = None
    try:
        where = ["ISNULL(h.Balance, 0) > 0"]
        params = []
        _append_date_filter(where, params, "h.InvoiceDate", start_date, end_date)
        conn = get_db_connection()
        cursor = conn.cursor()
        # Purchase dashboard chart: Aging A/P (All Suppliers).
        cursor.execute(f"""
            SELECT
                CASE
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 30 THEN '0-30 Days'
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 60 THEN '31-60 Days'
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 90 THEN '61-90 Days'
                    ELSE '90+ Days'
                END AS Bucket,
                SUM(ISNULL(h.Balance, 0)) AS PayableValue,
                COUNT(*) AS InvoiceCount
            FROM tblPurchaseInvHead h
            {_where_sql(where)}
            GROUP BY CASE
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 30 THEN '0-30 Days'
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 60 THEN '31-60 Days'
                    WHEN DATEDIFF(day, h.InvoiceDate, GETDATE()) <= 90 THEN '61-90 Days'
                    ELSE '90+ Days'
                END
            ORDER BY MIN(DATEDIFF(day, h.InvoiceDate, GETDATE()))
        """, params)
        rows = cursor.fetchall()
        return {
            "buckets": [safe_str(row.Bucket, "Unknown") for row in rows],
            "payable_value": [round(float(safe(row.PayableValue, 0)), 2) for row in rows],
            "invoice_count": [int(safe(row.InvoiceCount, 0)) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch purchase A/P aging right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard panel: Recent Purchase Updates
def get_purchase_recent_updates(limit=12):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 12), 30))
        conn = get_db_connection()
        cursor = conn.cursor()
        # Purchase dashboard panel: Recent Activity.
        cursor.execute(f"""
            SELECT TOP {limit} * FROM (
                SELECT 'Purchase Order' AS EventType, OrderNo AS DocumentNo, OrderDate AS DocumentDate, SavedDateTime, ISNULL(Ntotal, 0) AS Amount FROM tblPurOrdHead
                UNION ALL
                SELECT 'Goods Received' AS EventType, DocumentNo, DocumentDate, SavedDateTime, ISNULL(NetTotal, 0) AS Amount FROM tblMRNHead
                UNION ALL
                SELECT 'Purchase Invoice' AS EventType, InvoiceNo, InvoiceDate, SavedDateTime, ISNULL(NetTotal, 0) AS Amount FROM tblPurchaseInvHead
                UNION ALL
                SELECT 'Purchase Return' AS EventType, DocumentNo, DocumentDate, SavedDateTime, ISNULL(NetTotal, 0) AS Amount FROM tblPurchaseRetHead
            ) x
            ORDER BY ISNULL(x.SavedDateTime, x.DocumentDate) DESC
        """)
        rows = cursor.fetchall()
        updates = []
        for row in rows:
            date_value = row.SavedDateTime or row.DocumentDate
            updates.append({
                "type": safe_str(row.EventType, "Purchase Update"),
                "document_no": str(row.DocumentNo),
                "date": date_value.strftime("%Y-%m-%d") if date_value else None,
                "amount": round(float(safe(row.Amount, 0)), 2),
            })
        return {"updates": updates}
    except Exception as e:
        user_message = "Unable to fetch recent purchase updates right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)


# Purchase dashboard chart: Outstanding Payables by Supplier
def get_purchase_outstanding_by_supplier(location_key=None, start_date=None, end_date=None, limit=10):
    conn = None
    cursor = None
    try:
        limit = max(1, min(int(limit or 10), 50))
        location_key = _normalize_location_key(location_key)
        where_clauses = ["ISNULL(h.Balance, 0) > 0"]
        params = []
        _append_date_filter(where_clauses, params, "h.InvoiceDate", start_date, end_date)
        _append_location_filter(where_clauses, params, "m.LocationKeyCode", location_key)
        conn = get_db_connection()
        cursor = conn.cursor()
        # Purchase dashboard chart: Outstanding Payables by Supplier.
        query = f"""
            SELECT TOP {limit}
                COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier') AS SupplierName,
                SUM(ISNULL(h.Balance, 0)) AS OutstandingBalance,
                COUNT(*) AS InvoiceCount
            FROM tblPurchaseInvHead h
            LEFT JOIN tblBusinessPartner bp ON bp.KeyCode = h.VendorKeyCode
            LEFT JOIN tblMRNHead m ON m.DocumentNo = h.MRNNO
            {_where_sql(where_clauses)}
            GROUP BY COALESCE(NULLIF(LTRIM(RTRIM(bp.CustomerName)), ''), 'Unknown Supplier')
            ORDER BY OutstandingBalance DESC
        """
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return {
            "suppliers": [safe_str(row.SupplierName, "Unknown Supplier") for row in rows],
            "outstanding_balance": [round(float(safe(row.OutstandingBalance, 0)), 2) for row in rows],
            "invoice_count": [int(safe(row.InvoiceCount, 0)) for row in rows],
        }
    except Exception as e:
        user_message = "Unable to fetch outstanding payables by supplier right now. Please try again later."
        logger.error(f"{user_message} Details: {str(e)}", exc_info=True)
        raise RuntimeError(user_message)
    finally:
        if cursor:
            cursor.close()
        if conn:
            close_db_connection(conn)

# Purchase dashboard chart: Purchase Conversion & Payment Exceptions
def get_purchase_exception_panels(start_date=None, end_date=None):
    summary = get_purchase_summary(None, start_date, end_date)
    return {
        "items": [
            {"label": "Purchase receiving not converted to invoices", "count": summary["receiving_not_invoiced_count"], "value": summary["receiving_not_invoiced_value"]},
            {"label": "Purchase order not converted to invoice", "count": summary["po_not_invoiced_count"], "value": summary["po_not_invoiced_value"]},
        ]
    }









