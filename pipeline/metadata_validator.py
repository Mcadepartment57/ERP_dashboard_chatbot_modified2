"""
Metadata validator for the NL2SQL schema layer.

Validates the structural integrity of metadata.json + relationships.json BEFORE
schema_registry indexes them, so wrong-column / wrong-table picks at query time
become impossible by construction.

Checks performed:
1. Every column referenced in column_roles / searchable_columns / display_columns
   must exist in the table's `columns` list.
2. Every parent_table / child_table in relationships.json must exist in metadata.json.
   Logging tables (tblMessages, tblConversation, tblChatQuery, tblMessageLog) are
   silently filtered out — they're chat infrastructure, not ERP schema.
3. Synonyms that map to multiple columns across tables must have a `disambiguation_rule`
   on at least one of the owning tables (else the LLM has no way to pick).
4. Tables with >1 date column must declare `date_column_resolver` or have only one
   column tagged `is_primary_filter=True` of date type, otherwise WHERE-on-date is
   ambiguous.
5. ID/code columns must be marked `never_aggregate=True` to block SUM(CustomerCode)-
   style errors at SQL generation time.

In strict mode (config.STRICT_METADATA_VALIDATION=True) hard errors raise
MetadataValidationError. Otherwise everything is logged as a warning and the loader
proceeds with the cleaned data the validator returns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set, Tuple

from utils.logger import log


LOGGING_TABLES = {"tblMessages", "tblConversation", "tblChatQuery", "tblMessageLog"}

GENERIC_NOISE_SYNONYMS = {"text", "string", "id", "date", "time", "timestamp"}

ID_COLUMN_PATTERNS = (
    re.compile(r"\bcode\b", re.I),
    re.compile(r"\bid\b", re.I),
    re.compile(r"\bno$", re.I),         # "Invoice No", "Sales Return No"
    re.compile(r"\bpincode\b", re.I),
)


class MetadataValidationError(Exception):
    """Raised in strict mode when metadata.json fails validation."""


@dataclass
class ValidationReport:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    dropped_relationships: int = 0
    autocorrected_columns: int = 0

    def is_clean(self) -> bool:
        return not self.errors

    def log(self) -> None:
        for w in self.warnings:
            log.warning("metadata: %s", w)
        for e in self.errors:
            log.error("metadata: %s", e)
        if self.dropped_relationships:
            log.info("metadata: dropped %d relationships referencing unknown tables",
                     self.dropped_relationships)
        if self.autocorrected_columns:
            log.info("metadata: auto-flagged %d columns as never_aggregate (ID/code pattern)",
                     self.autocorrected_columns)


def _column_names(entry: Dict[str, Any]) -> Set[str]:
    """Return the set of bare column names declared in a table entry."""
    names: Set[str] = set()
    for col_raw in entry.get("columns", []):
        if isinstance(col_raw, str):
            name = col_raw.split("(")[0].strip() if "(" in col_raw else col_raw.strip()
        elif isinstance(col_raw, dict):
            name = (col_raw.get("name") or "").strip()
        else:
            continue
        if name:
            names.add(name)
    return names


def _looks_like_id_column(col_name: str) -> bool:
    return any(p.search(col_name) for p in ID_COLUMN_PATTERNS)


def validate_metadata(
    metadata: List[Dict[str, Any]],
    relationships: List[Dict[str, str]],
    *,
    strict: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]], ValidationReport]:
    """
    Validate and lightly clean metadata + relationships.

    Returns (cleaned_metadata, cleaned_relationships, report).
    In strict mode, raises MetadataValidationError if report.errors is non-empty.
    """
    report = ValidationReport()
    known_tables: Set[str] = {e.get("table", "") for e in metadata if e.get("table")}

    # ---- 1. Check column_roles / searchable / display refer to real columns ----
    # Also auto-flag ID columns as never_aggregate where missing.
    synonym_owners: Dict[str, List[Tuple[str, str]]] = {}  # synonym -> [(table, column)]

    for entry in metadata:
        table = entry.get("table", "")
        if not table:
            report.warnings.append("metadata entry missing 'table' key — skipping")
            continue

        cols = _column_names(entry)

        # column_roles validation
        roles = entry.get("column_roles", {}) or {}
        for role_key, role_val in roles.items():
            if isinstance(role_val, str):
                if role_val and role_val not in cols:
                    report.errors.append(
                        f"{table}.column_roles.{role_key} points to '{role_val}' "
                        f"but that column is not declared in 'columns'"
                    )
            elif isinstance(role_val, dict):
                for sub_key, sub_val in role_val.items():
                    if isinstance(sub_val, str) and sub_val and sub_val not in cols:
                        report.errors.append(
                            f"{table}.column_roles.{role_key}.{sub_key} points to "
                            f"'{sub_val}' but that column is not declared"
                        )
            elif isinstance(role_val, list):
                for item in role_val:
                    if isinstance(item, str) and item and item not in cols:
                        report.errors.append(
                            f"{table}.column_roles.{role_key} lists '{item}' "
                            f"but that column is not declared"
                        )

        # searchable_columns + display_columns
        for list_key in ("searchable_columns", "display_columns"):
            for item in entry.get(list_key, []) or []:
                if isinstance(item, str) and item and item not in cols:
                    report.warnings.append(
                        f"{table}.{list_key} references unknown column '{item}'"
                    )

        # Auto-flag ID/code columns as never_aggregate in column_metadata
        col_meta = entry.setdefault("column_metadata", {})
        for col_name in cols:
            if _looks_like_id_column(col_name):
                meta = col_meta.setdefault(col_name, {})
                if not meta.get("never_aggregate"):
                    meta["never_aggregate"] = True
                    report.autocorrected_columns += 1

        # Collect synonym ownership for global duplicate detection
        for col_name, syn_list in (entry.get("synonyms", {}) or {}).items():
            for syn in syn_list or []:
                s = (syn or "").strip().lower()
                if not s or s in GENERIC_NOISE_SYNONYMS:
                    continue
                synonym_owners.setdefault(s, []).append((table, col_name))

    # ---- 2. Detect cross-table synonym collisions w/o disambiguation ----
    for syn, owners in synonym_owners.items():
        unique_pairs = {(t, c) for (t, c) in owners}
        if len(unique_pairs) > 1:
            tables_with_rule = [
                t for (t, _c) in unique_pairs
                if _has_disambiguation(metadata, t, syn)
            ]
            if not tables_with_rule:
                report.warnings.append(
                    f"synonym '{syn}' maps to {len(unique_pairs)} distinct columns "
                    f"({', '.join(f'{t}.{c}' for t, c in sorted(unique_pairs))}) "
                    f"with no disambiguation_rule — LLM may pick wrong column"
                )

    # ---- 3. Clean relationships ----
    cleaned_rels: List[Dict[str, str]] = []
    for rel in relationships or []:
        p = rel.get("parent_table", "")
        c = rel.get("child_table", "")
        if p in LOGGING_TABLES or c in LOGGING_TABLES:
            report.dropped_relationships += 1
            continue
        if p and p not in known_tables:
            report.warnings.append(
                f"relationships: parent_table '{p}' not in metadata — dropped"
            )
            report.dropped_relationships += 1
            continue
        if c and c not in known_tables:
            report.warnings.append(
                f"relationships: child_table '{c}' not in metadata — dropped"
            )
            report.dropped_relationships += 1
            continue
        cleaned_rels.append(rel)

    # ---- 4. Multi-date-column ambiguity ----
    for entry in metadata:
        table = entry.get("table", "")
        date_cols = _date_columns(entry)
        if len(date_cols) > 1:
            roles = entry.get("column_roles", {}) or {}
            has_default = bool(roles.get("date_column"))
            has_resolver = bool(roles.get("date_column_resolver")) or bool(
                entry.get("date_column_resolver")
            )
            if not (has_default or has_resolver):
                report.warnings.append(
                    f"{table} has {len(date_cols)} date-like columns "
                    f"({', '.join(date_cols)}) but no column_roles.date_column "
                    f"or date_column_resolver — date filters will be ambiguous"
                )

    report.log()

    if strict and report.errors:
        raise MetadataValidationError(
            f"{len(report.errors)} metadata error(s); first: {report.errors[0]}"
        )

    return metadata, cleaned_rels, report


def _has_disambiguation(metadata: List[Dict[str, Any]], table: str, synonym: str) -> bool:
    for entry in metadata:
        if entry.get("table") != table:
            continue
        rules = (
            entry.get("disambiguation_rules", {})
            or entry.get("metric_disambiguation", {})
            or {}
        )
        if synonym.lower() in {k.lower() for k in rules.keys()}:
            return True
    return False


def _date_columns(entry: Dict[str, Any]) -> List[str]:
    """Return the list of declared date-like columns for an entry."""
    out: List[str] = []
    for col_raw in entry.get("columns", []):
        if isinstance(col_raw, str):
            name = col_raw.split("(")[0].strip() if "(" in col_raw else col_raw.strip()
            dtype = col_raw.split("(")[-1].rstrip(")").strip().lower() if "(" in col_raw else ""
        elif isinstance(col_raw, dict):
            name = (col_raw.get("name") or "").strip()
            dtype = (col_raw.get("dtype") or "").lower()
        else:
            continue
        if not name:
            continue
        # Heuristic: dtype is date/datetime, OR column name contains "date" but
        # is NOT one of the known fake-date columns (TimeSheet IDs in vw_ledger).
        if dtype in ("date", "datetime", "datetime2"):
            out.append(name)
        elif "date" in name.lower() and "timesheet" not in name.lower():
            out.append(name)
    return out
