import os
import uuid
import openpyxl
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, Border, Side, Alignment, PatternFill
from config import DOWNLOADS_DIR
from utils.serialization import convert_decimal, safe_len


def generate_excel_file(rows, columns, title=None):
    """Generate an Excel file from query results and return the filename.

    If `title` is provided, a styled title row is inserted at row 1 (indigo
    background, white bold text, merged across all columns). The column headers
    then sit at row 2 and data starts at row 3.
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Query Results"

    border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin'),
    )
    center = Alignment(horizontal='center', vertical='center')
    col_count = len(columns)

    header_row = 1  # row where column names go

    # ── Optional title row ──────────────────────────────────
    if title and col_count > 0:
        ws.merge_cells(
            start_row=1, start_column=1,
            end_row=1,   end_column=col_count,
        )
        title_cell = ws.cell(row=1, column=1)
        title_cell.value = title
        title_cell.font = Font(bold=True, color="FFFFFF", size=12)
        title_cell.fill = PatternFill(fill_type="solid", fgColor="6366F1")
        title_cell.alignment = center
        ws.row_dimensions[1].height = 26
        header_row = 2

    data_start = header_row + 1

    # ── Column headers ──────────────────────────────────────
    for i, col in enumerate(columns, 1):
        cell = ws.cell(row=header_row, column=i)
        cell.value = col
        cell.font = Font(bold=True)
        cell.border = border
        cell.alignment = center

    # ── Data rows ───────────────────────────────────────────
    for row_idx, row in enumerate(rows, start=data_start):
        for col_idx, col in enumerate(columns, start=1):
            val = row.get(col, "")
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.value = convert_decimal(val)
            cell.border = border
            cell.alignment = center

    # ── Auto-width ──────────────────────────────────────────
    for i, col in enumerate(columns, 1):
        max_length = max(
            len(col),
            max((safe_len(convert_decimal(row.get(col, ''))) for row in rows), default=0),
        )
        ws.column_dimensions[get_column_letter(i)].width = min(max_length + 2, 50)

    filename = f"results_{uuid.uuid4().hex}.xlsx"
    filepath = os.path.join(DOWNLOADS_DIR, filename)
    os.makedirs(DOWNLOADS_DIR, exist_ok=True)
    wb.save(filepath)
    return filename
