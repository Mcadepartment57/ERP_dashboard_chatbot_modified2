"""
Schema Registry: Single source of truth for all database schema information.

Loads from metadata.json at startup, indexes columns and synonyms,
and provides DDL formatting for NL2SQL prompts.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from utils.logger import log


@dataclass
class ColumnInfo:
    """Metadata for a single database column."""
    name: str
    dtype: str
    description: str
    synonyms: List[str] = field(default_factory=list)
    sample_values: List[str] = field(default_factory=list)
    table: str = ""
    # Phase 1: Semantic richness fields
    semantic_meaning: str = ""          # LLM-generated plain-English explanation of the column
    business_alias: List[str] = field(default_factory=list)  # Business terms that map to this column
    is_aggregatable: bool = False       # True if SUM/AVG makes sense (amounts, quantities)
    is_primary_filter: bool = False     # True if commonly used in WHERE clauses
    is_display_column: bool = False     # True if shown to users in results
    never_aggregate: bool = False       # True for ID/code columns — never SUM/AVG these


@dataclass
class TableInfo:
    """Metadata for a single database table/view."""
    name: str
    description: str
    columns: List[ColumnInfo] = field(default_factory=list)
    primary_keys: List[str] = field(default_factory=list)
    relationships: List[Dict[str, str]] = field(default_factory=list)
    table_synonyms: List[str] = field(default_factory=list)
    priority: int = 100
    display_columns: List[str] = field(default_factory=list)
    # Phase 1: Semantic richness fields
    business_purpose: str = ""          # One-sentence business explanation of this view
    grain: str = ""                     # "one_row_per_invoice", "one_row_per_line_item", etc.
    common_queries: List[str] = field(default_factory=list)   # Typical query types for this table
    business_terms: Dict[str, str] = field(default_factory=dict)  # term → SQL expression mapping
    #  e.g. {"balance": "[Net Total] - [Paid Amount]", "overdue": "[Due Date] < GETDATE()"}
    use_for: List[str] = field(default_factory=list)          # Query types this view should be used for
    never_join_with: List[str] = field(default_factory=list)  # Join anti-patterns to warn the LLM about
    # Phase 0: cross-table metric disambiguation. Keyed by synonym (e.g. "total", "amount").
    # Each rule has {context, prefer_when: [keywords]} — when the user query mentions any
    # of prefer_when, this table should win the synonym contest over other tables.
    metric_disambiguation: Dict[str, Dict[str, Any]] = field(default_factory=dict)


class SchemaRegistry:
    """
    Central schema management for NL2SQL.

    Loads schema from metadata.json, builds indexes for fast lookup,
    and formats schema as DDL for LLM prompts.
    """

    def __init__(self):
        self.tables: Dict[str, TableInfo] = {}
        # column_name_lower → list of ColumnInfo across all tables
        self.column_index: Dict[str, List[ColumnInfo]] = {}
        # synonym_lower → ColumnInfo
        self.synonym_index: Dict[str, ColumnInfo] = {}
        # all relationship records from relationships.json
        self.relationships: List[Dict[str, str]] = []
        # Per-table column roles loaded from metadata.json "column_roles" section
        # table_name → {"primary_key": "InvoiceNo", "date_column": "InvoiceDate", ...}
        self.column_roles: Dict[str, Dict] = {}
        self.business_ontology: Dict[str, Dict[str, List[str]]] = {
            "dimensions": {},
            "documents": {},
        }
        self._auto_alias_count = 0

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize SQL identifiers for case-insensitive lookup."""
        if not name:
            return ""
        cleaned = str(name).strip().strip("[]").strip('"').strip("'")
        parts = [p.strip().strip("[]").strip('"').strip("'") for p in cleaned.split(".") if p.strip()]
        return (parts[-1] if parts else cleaned).lower()

    @staticmethod
    def _humanize_identifier(name: str) -> str:
        text = str(name or "").strip().strip("[]")
        text = re.sub(r"[_\-]+", " ", text)
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        text = re.sub(r"\s+", " ", text).strip().lower()
        return text

    @classmethod
    def _derive_aliases(cls, col_name: str, col_meta: Dict[str, Any], roles: Dict[str, Any]) -> List[str]:
        """Derive conservative aliases for columns missing curated aliases."""
        base = cls._humanize_identifier(col_name)
        aliases: List[str] = []
        if base:
            aliases.append(base)
            compact = base.replace(" ", "")
            if compact != base:
                aliases.append(compact)

        words = set(re.findall(r"[a-z0-9]+", base))
        if words & {"no", "number", "id", "code"} or base.endswith((" no", " number", " code", " id")):
            stem = re.sub(r"\b(no|number|id|code)\b", "", base).strip()
            if stem:
                aliases.extend([f"{stem} no", f"{stem} number", f"{stem} id"])
        if "date" in words:
            stem = base.replace("date", "").strip()
            aliases.extend([f"{stem} date".strip(), f"{stem} created date".strip()])
        if words & {"amount", "total", "balance"}:
            aliases.extend([
                base.replace("amount", "value").strip(),
                base.replace("total", "amount").strip(),
            ])

        for role_name, role_value in (roles.get("entity_columns") or {}).items():
            if str(role_value).strip().lower() == str(col_name).strip().lower():
                label = str(role_name).replace("_", " ")
                aliases.extend([label, f"{label} wise"])
        for metric_name, metric_col in (roles.get("metric_columns") or {}).items():
            if str(metric_col).strip().lower() == str(col_name).strip().lower():
                aliases.append(str(metric_name).replace("_", " "))

        semantic = str(col_meta.get("semantic_meaning", "") or "").lower()
        for phrase in (
            "pending amount", "overdue", "customer balance", "ledger balance",
            "sales order", "quotation converted to invoice", "quotation converted to order",
            "inquiry converted to invoice", "inquiry converted to order",
        ):
            if phrase in semantic:
                aliases.append(phrase)

        out: List[str] = []
        seen = set()
        for alias in aliases:
            cleaned = re.sub(r"\s+", " ", str(alias or "").strip().lower())
            if cleaned and cleaned not in seen:
                out.append(cleaned)
                seen.add(cleaned)
        return out[:8]

    def load_from_metadata(self, metadata_path: str, relationships_path: str = None):
        """Load schema from metadata.json and optionally relationships.json."""
        if not os.path.exists(metadata_path):
            log.warning("metadata.json not found at %s", metadata_path)
            return

        with open(metadata_path, "r", encoding="utf-8") as f:
            raw_metadata = json.load(f)

        # Load relationships
        if relationships_path and os.path.exists(relationships_path):
            with open(relationships_path, "r", encoding="utf-8") as f:
                self.relationships = json.load(f)

        # Phase 0: validate + auto-clean before indexing. Drops bad relationships
        # (e.g. logging tables) and surfaces wrong-column references in roles.
        try:
            from pipeline.metadata_validator import validate_metadata
            import config as _cfg
            raw_metadata, self.relationships, _report = validate_metadata(
                raw_metadata,
                self.relationships,
                strict=getattr(_cfg, "STRICT_METADATA_VALIDATION", False),
            )
        except ImportError:
            # Validator not yet present in older deployments — keep loading.
            pass

        self._auto_alias_count = 0
        for entry in raw_metadata:
            table_name = entry.get("table", "")
            if not table_name:
                continue

            table_info = self._parse_table_entry(entry)
            self.tables[table_name] = table_info

            # Load column roles if defined
            if "column_roles" in entry:
                self.column_roles[table_name] = entry["column_roles"]

            # Attach relationships relevant to this table
            table_info.relationships = [
                r for r in self.relationships
                if r.get("parent_table") == table_name or r.get("child_table") == table_name
            ]

            # Build column and synonym indexes
            for col in table_info.columns:
                col_lower = col.name.lower()
                if col_lower not in self.column_index:
                    self.column_index[col_lower] = []
                self.column_index[col_lower].append(col)

                for syn in col.synonyms:
                    self.synonym_index[syn.lower()] = col

        self._build_business_ontology()
        log.info(
            "SchemaRegistry loaded: %d tables, %d columns indexed, %d synonyms, %d auto aliases",
            len(self.tables),
            sum(len(cols) for cols in self.column_index.values()),
            len(self.synonym_index),
            self._auto_alias_count,
        )

    def _parse_table_entry(self, entry: Dict[str, Any]) -> TableInfo:
        """Parse a single table entry from metadata.json into TableInfo."""
        table_name = entry["table"]
        raw_columns = entry.get("columns", [])
        col_descriptions = entry.get("column_descriptions", {})
        col_synonyms = entry.get("synonyms", {})
        sample_values_map = entry.get("sample_values", {})

        columns = []
        for col_raw in raw_columns:
            # Handle both formats:
            # Old: "InvoiceNo (numeric)"
            # New: {"name": "InvoiceNo", "dtype": "numeric", ...}
            if isinstance(col_raw, str):
                if "(" in col_raw:
                    col_name = col_raw.split("(")[0].strip()
                    col_dtype = col_raw.split("(")[-1].rstrip(")").strip()
                else:
                    col_name = col_raw.strip()
                    col_dtype = "unknown"
            elif isinstance(col_raw, dict):
                col_name = col_raw.get("name", "")
                col_dtype = col_raw.get("dtype", "unknown")
            else:
                continue

            if not col_name:
                continue

            # Phase 1: read semantic richness fields from metadata (backward-compat: default to "")
            # Support both old format (semantic_meanings dict) and new format (column_metadata nested)
            column_meta = entry.get("column_metadata", {})  # NEW: nested per-column metadata
            table_roles = entry.get("column_roles", {}) or {}

            # Build from new column_metadata format if available
            if column_meta and col_name in column_meta:
                meta = column_meta[col_name]
                semantic_map = {col_name: meta.get("semantic_meaning", "")}
                aliases = list(meta.get("business_alias", []) or [])
                if not aliases:
                    aliases = self._derive_aliases(col_name, meta, table_roles)
                    self._auto_alias_count += len(aliases)
                alias_map = {col_name: aliases}
                is_agg = meta.get("is_aggregatable", False)
                is_filter = meta.get("is_primary_filter", False)
                is_display = meta.get("is_display_column", False)
                never_agg = meta.get("never_aggregate", False)
                sample_vals = meta.get("example_values", [])
            else:
                # Fallback to old format
                semantic_map = entry.get("semantic_meanings", {})
                alias_map = entry.get("business_aliases", {})
                agg_set = set(entry.get("aggregatable_columns", []))
                filter_set = set(entry.get("primary_filter_columns", []))
                display_set = set(entry.get("display_column_names", []))
                never_agg_set = set(entry.get("never_aggregate_columns", []))
                is_agg = col_name in agg_set
                is_filter = col_name in filter_set
                is_display = col_name in display_set
                never_agg = col_name in never_agg_set
                sample_vals = sample_values_map.get(col_name, [])

            col_info = ColumnInfo(
                name=col_name,
                dtype=col_dtype,
                description=col_descriptions.get(col_name, ""),
                synonyms=col_synonyms.get(col_name, []),
                sample_values=sample_vals,
                table=table_name,
                semantic_meaning=semantic_map.get(col_name, ""),
                business_alias=alias_map.get(col_name, []),
                is_aggregatable=is_agg,
                is_primary_filter=is_filter,
                is_display_column=is_display,
                never_aggregate=never_agg,
            )
            columns.append(col_info)

        return TableInfo(
            name=table_name,
            description=entry.get("description", ""),
            columns=columns,
            primary_keys=entry.get("primary_keys", []),
            table_synonyms=entry.get("table_synonyms", []),
            priority=entry.get("priority", 100),
            display_columns=entry.get("display_columns", []),
            business_purpose=entry.get("business_purpose", ""),
            grain=entry.get("grain", ""),
            common_queries=entry.get("common_queries", []),
            business_terms=entry.get("business_terms", {}),
            use_for=entry.get("use_for", []),
            never_join_with=entry.get("never_join_with", []),
            metric_disambiguation=entry.get("metric_disambiguation", {}) or {},
        )

    def column_exists(self, column_name: str, table_name: str = None) -> bool:
        """Check if a column exists, optionally scoped to a specific table."""
        col_lower = column_name.lower()
        table_lower = self._normalize_name(table_name) if table_name else ""

        # Check direct column index
        if col_lower in self.column_index:
            if table_lower:
                return any(
                    self._normalize_name(c.table) == table_lower
                    for c in self.column_index[col_lower]
                )
            return True

        # Check synonyms
        if col_lower in self.synonym_index:
            if table_lower:
                return self._normalize_name(self.synonym_index[col_lower].table) == table_lower
            return True

        return False

    def resolve_column(self, name: str) -> Optional[ColumnInfo]:
        """Resolve a column name or synonym to a ColumnInfo."""
        lower = name.lower()
        if lower in self.column_index:
            return self.column_index[lower][0]
        if lower in self.synonym_index:
            return self.synonym_index[lower]
        return None

    def get_table(self, table_name: str) -> Optional[TableInfo]:
        """Get table info by name (case-insensitive)."""
        wanted = self._normalize_name(table_name)
        for name, table in self.tables.items():
            if self._normalize_name(name) == wanted:
                return table
        return None

    def get_all_table_names(self) -> List[str]:
        """Return all registered table names."""
        return list(self.tables.keys())

    def get_columns_for_table(self, table_name: str) -> List[ColumnInfo]:
        """Get all columns for a specific table."""
        table = self.get_table(table_name)
        return table.columns if table else []

    def get_related_tables(self, table_name: str) -> List[str]:
        """Get tables related to a given table via relationships."""
        wanted = self._normalize_name(table_name)
        related = set()
        for rel in self.relationships:
            if self._normalize_name(rel.get("parent_table", "")) == wanted:
                related.add(rel["child_table"])
            elif self._normalize_name(rel.get("child_table", "")) == wanted:
                related.add(rel["parent_table"])
        return list(related)

    def get_roles(self, table_name: str = None) -> Dict:
        """Get column_roles for a table. If no table specified, uses first table."""
        if table_name:
            table_lower = self._normalize_name(table_name)
            for key, val in self.column_roles.items():
                if self._normalize_name(key) == table_lower:
                    return val
        if not table_name and self.column_roles:
            return next(iter(self.column_roles.values()))
        return {}

    def get_entity_columns(self, table_name: str = None) -> Dict[str, str]:
        """Get entity column mapping: {"customer": "CustomerName", "product": "ProductName", ...}"""
        roles = self.get_roles(table_name)
        return roles.get("entity_columns", {})

    def get_date_column(self, table_name: str = None) -> str:
        """Get the date column for a table (e.g., 'InvoiceDate')."""
        roles = self.get_roles(table_name)
        return roles.get("date_column", "")

    def get_important_columns(self, table_name: str = None) -> List[str]:
        """Get the important/mandatory columns for a table."""
        roles = self.get_roles(table_name)
        return roles.get("important_columns", [])

    def get_metric_columns(self, table_name: str = None) -> Dict[str, str]:
        """Get metric columns: {"net_total": "NetTotal", "quantity": "Quantity", ...}"""
        roles = self.get_roles(table_name)
        return roles.get("metric_columns", {})

    def get_merged_metric_columns(self) -> Dict[str, str]:
        """Aggregate metric_columns from ALL tables into a single dict.
        Use this when you need to look up a metric key (e.g. "balance")
        without knowing which table it lives in."""
        merged: Dict[str, str] = {}
        for tname in self.column_roles:
            roles = self.column_roles[tname]
            for key, val in roles.get("metric_columns", {}).items():
                merged[key] = val
        return merged

    def get_filter_columns(self, table_name: str = None) -> Dict[str, str]:
        """Get filter columns: {"customer_type": "CustomerType", "customer_code": "CustomerCode", ...}"""
        roles = self.get_roles(table_name)
        return roles.get("filter_columns", {})

    def get_primary_key(self, table_name: str = None) -> str:
        """Get the primary key column for a table."""
        roles = self.get_roles(table_name)
        return roles.get("primary_key", "")

    def get_dimension_columns(self, table_name: str = None) -> List[str]:
        """Get dimension columns used for grouping/display (e.g. CustomerName, ProductName)."""
        roles = self.get_roles(table_name)
        return roles.get("dimension_columns", [])

    def get_display_labels(self, table_name: str = None) -> Dict[str, str]:
        """Get human-readable label mapping for columns: {"NetTotal": "sales", ...}"""
        roles = self.get_roles(table_name)
        return roles.get("display_labels", {})

    def get_display_columns(self, table_name: str = None) -> List[str]:
        """Get the display_columns list defined at the table level in metadata.json."""
        if not table_name:
            return []
        table = self.get_table(table_name)
        if table is None:
            return []
        return list(table.display_columns or [])

    def format_table_ddl(self, table: TableInfo, highlight_columns: List[str] = None,
                         compact: bool = False) -> str:
        """Format a single table as CREATE TABLE DDL for LLM prompt.

        Args:
            table: Table metadata.
            highlight_columns: If provided, only include these columns in the DDL.
                               Columns not in this list are omitted to reduce prompt size.
            compact: When True, drop AKA synonyms and trim descriptions to save tokens.
        """
        lines = []
        if compact:
            lines.append(f"-- {table.name}")
        else:
            lines.append(f"-- {table.name}: {table.description}")

        # Emit grain/use_for/never_join_with as prominent DDL comments so the LLM
        # sees table-selection guidance directly alongside the schema.
        if not compact:
            if table.grain:
                lines.append(f"-- GRAIN: {table.grain}")
            if table.use_for:
                lines.append(f"-- USE FOR: {'; '.join(table.use_for)}")
            if table.never_join_with:
                for warn in table.never_join_with:
                    lines.append(f"-- WARNING — NEVER JOIN WITH: {warn}")
            if table.metric_disambiguation:
                for syn, rule in table.metric_disambiguation.items():
                    ctx = rule.get("context", "")
                    prefer = ", ".join(rule.get("prefer_when", []))
                    lines.append(
                        f"-- PREFER FOR \"{syn}\": {ctx}"
                        + (f" (keywords: {prefer})" if prefer else "")
                    )

        # Filter columns if highlight_columns is specified
        columns = table.columns
        if highlight_columns:
            hl_set = {c.lower() for c in highlight_columns}
            columns = [col for col in table.columns if col.name.lower() in hl_set]
            if not compact and len(columns) < len(table.columns):
                lines.append(f"-- ({len(columns)} of {len(table.columns)} columns shown, filtered by relevance)")

        col_defs = []
        for col in columns:
            dtype = self._map_dtype(col.dtype)
            comment_parts = []

            # Phase 2: Aggregation hints from metadata.json column_metadata
            if col.never_aggregate:
                comment_parts.append("NEVER AGGREGATE (ID/Code column)")
            elif col.is_aggregatable:
                comment_parts.append("AGGREGATABLE (use for SUM/AVG/COUNT)")

            if col.description and not compact:
                comment_parts.append(col.description)

            if col.semantic_meaning and not compact:
                comment_parts.append(col.semantic_meaning)

            if col.business_alias and not compact:
                comment_parts.append(f"Business: {', '.join(col.business_alias)}")

            if col.synonyms and not compact:
                comment_parts.append(f"AKA: {', '.join(col.synonyms)}")

            comment = " -- " + " | ".join(comment_parts) if comment_parts else ""
            # Quote column names containing spaces or non-identifier chars with [ ]
            col_ident = f"[{col.name}]" if (" " in col.name or not col.name.isidentifier()) else col.name
            col_defs.append(f"    {col_ident} {dtype}{comment}")

        lines.append(f"CREATE TABLE {table.name} (")
        lines.append(",\n".join(col_defs))
        lines.append(");")

        return "\n".join(lines)

    def format_ddl(self, tables: List[TableInfo] = None) -> str:
        """Format multiple tables as DDL. If tables is None, format all."""
        if tables is None:
            tables = list(self.tables.values())

        ddl_parts = []
        for table in tables:
            ddl_parts.append(self.format_table_ddl(table))

        return "\n\n".join(ddl_parts)

    def format_column_list(self, tables: List[TableInfo] = None) -> str:
        """Compact column listing for lightweight correction prompts.

        Returns column names with AKA hints, much smaller than full DDL.
        Example: "Columns in V_InvoiceHeader: InvoiceDate, CustomerName, VATAmount (AKA: tax), ..."
        """
        if tables is None:
            tables = list(self.tables.values())

        parts = []
        for table in tables:
            col_entries = []
            for col in table.columns:
                entry = f"[{col.name}]" if (" " in col.name or not col.name.isidentifier()) else col.name
                if col.synonyms:
                    entry += f" (AKA: {', '.join(col.synonyms)})"
                col_entries.append(entry)
            parts.append(f"Columns in {table.name}: {', '.join(col_entries)}")
        return "\n".join(parts)

    def format_relationships_text(self, tables: List[TableInfo] = None) -> str:
        """Format relationships as text for LLM prompt."""
        if not self.relationships:
            return ""

        table_names = {t.name.lower() for t in tables} if tables else None

        relevant = []
        for rel in self.relationships:
            if table_names:
                if (rel.get("parent_table", "").lower() not in table_names and
                        rel.get("child_table", "").lower() not in table_names):
                    continue
            relevant.append(
                f"{rel['parent_table']}.{rel['parent_column']} -> "
                f"{rel['child_table']}.{rel['child_column']}"
            )

        if not relevant:
            return ""
        return "Table Relationships:\n" + "\n".join(f"- {r}" for r in relevant)

    @staticmethod
    def _map_dtype(dtype: str) -> str:
        """Map metadata dtype to SQL-friendly type name."""
        dtype_map = {
            "numeric": "NUMERIC",
            "decimal": "DECIMAL",
            "int": "INT",
            "bigint": "BIGINT",
            "float": "FLOAT",
            "money": "MONEY",
            "nvarchar": "NVARCHAR",
            "varchar": "VARCHAR",
            "char": "CHAR",
            "text": "TEXT",
            "date": "DATE",
            "datetime": "DATETIME",
            "datetime2": "DATETIME2",
            "bit": "BIT",
            "unknown": "NVARCHAR",
        }
        return dtype_map.get(dtype.lower(), dtype.upper())

    def load_sample_values(self, db_connection):
        """
        Fetch top N distinct values for nvarchar columns from the live database.
        Always overwrites whatever is in metadata — metadata values are a cold-start
        fallback only and must not persist into production with stale data.
        """
        try:
            cursor = db_connection.cursor()
            string_types = {"nvarchar", "varchar", "char", "text"}

            for table_name, table_info in self.tables.items():
                for col in table_info.columns:
                    if col.dtype.lower() in string_types:
                        try:
                            cursor.execute(
                                f"SELECT DISTINCT TOP 5 [{col.name}] "
                                f"FROM [{table_name}] WITH (NOLOCK) "
                                f"WHERE [{col.name}] IS NOT NULL AND [{col.name}] != ''"
                            )
                            live_vals = [str(row[0]) for row in cursor.fetchall()]
                            if live_vals:
                                col.sample_values = live_vals
                        except Exception as e:
                            log.debug(
                                "Failed to fetch samples for %s.%s: %s",
                                table_name, col.name, e,
                            )
            cursor.close()
            log.info("Sample values refreshed from live DB for all string columns")
        except Exception as e:
            log.warning("Failed to load sample values: %s", e)

    def refresh(self, metadata_path: str, relationships_path: str = None,
                db_connection=None):
        """Reload schema from metadata and optionally refresh sample values."""
        self.tables.clear()
        self.column_index.clear()
        self.synonym_index.clear()
        self.relationships.clear()
        self.business_ontology = {"dimensions": {}, "documents": {}}
        self.load_from_metadata(metadata_path, relationships_path)
        if db_connection:
            self.load_sample_values(db_connection)

    # ── Phase 1: Semantic Richness Methods ────────────────────────────────────

    @staticmethod
    def _add_ontology_terms(target: Dict[str, List[str]], key: str, terms: List[str]) -> None:
        bucket = target.setdefault(key, [])
        seen = {t.lower() for t in bucket}
        for term in terms:
            cleaned = re.sub(r"\s+", " ", str(term or "").strip().lower())
            if cleaned and cleaned not in seen:
                bucket.append(cleaned)
                seen.add(cleaned)

    def _build_business_ontology(self) -> None:
        """Build dynamic frame vocabulary from metadata roles and aliases."""
        dimensions: Dict[str, List[str]] = {}
        documents: Dict[str, List[str]] = {
            "sales_order": ["sales order", "sales orders", "sale order", "sale orders", "salesorder", "salesorders"],
            "sales_return": ["sales return", "sales returns", "sale return", "sale returns", "credit note", "credit notes"],
            "delivery_note": ["delivery note", "delivery notes", "dispatch note", "dispatch notes"],
            "quotation": ["quotation", "quotations", "quote", "quotes"],
            "inquiry": ["inquiry", "inquiries", "enquiry", "enquiries"],
            "invoice": ["invoice", "invoices", "bill", "bills"],
            "order": ["order", "orders"],
        }

        for table in self.tables.values():
            roles = self.get_roles(table.name)
            for dimension, col_name in (roles.get("entity_columns") or {}).items():
                terms = [str(dimension).replace("_", " ")]
                col = next((c for c in table.columns if c.name.lower() == str(col_name).lower()), None)
                if col:
                    terms.extend(col.business_alias or [])
                    terms.append(self._humanize_identifier(col.name))
                self._add_ontology_terms(dimensions, str(dimension), terms)

            for col in table.columns:
                alias_text = " ".join([col.name, " ".join(col.business_alias or [])]).lower()
                semantic = str(col.semantic_meaning or "").lower()
                identifier_like = (
                    col.never_aggregate
                    or col.is_display_column
                    or bool(re.search(r"\b(no|number|id|code)\b", self._humanize_identifier(col.name)))
                )
                for doc_key, doc_terms in documents.items():
                    direct_doc_alias = any(term in alias_text for term in doc_terms)
                    identifier_doc_semantic = (
                        identifier_like
                        and "document identifier" in semantic
                        and any(term in semantic for term in doc_terms)
                    )
                    if direct_doc_alias or identifier_doc_semantic:
                        doc_aliases = [
                            alias for alias in (col.business_alias or [])
                            if any(term in str(alias).lower() for term in doc_terms)
                        ]
                        col_label = self._humanize_identifier(col.name)
                        if any(term in col_label for term in doc_terms):
                            doc_aliases.append(col_label)
                        self._add_ontology_terms(documents, doc_key, doc_aliases)

        self.business_ontology = {"dimensions": dimensions, "documents": documents}

    def get_business_ontology(self) -> Dict[str, Dict[str, List[str]]]:
        """Return metadata-derived vocabulary for frame/query reducers."""
        return {
            "dimensions": {k: list(v) for k, v in self.business_ontology.get("dimensions", {}).items()},
            "documents": {k: list(v) for k, v in self.business_ontology.get("documents", {}).items()},
        }

    def get_business_terms(self, table_name: str = None) -> Dict[str, str]:
        """
        Return the business_terms dict for a table (term → SQL expression).

        Example: {"balance": "[Net Total] - [Paid Amount]", "overdue": "[Due Date] < GETDATE()"}

        If table_name is None, merges terms from all tables (last-write wins on conflicts).
        """
        if table_name:
            table = self.get_table(table_name)
            return dict(table.business_terms) if table else {}
        merged: Dict[str, str] = {}
        for table in self.tables.values():
            merged.update(table.business_terms)
        return merged

    def get_column_by_alias(self, alias: str, table_name: str = None) -> Optional[ColumnInfo]:
        """
        Find a column by its business alias (e.g. "revenue" → [Net Total] column).

        Searches business_alias lists across all columns (or a specific table).
        Returns the first matching ColumnInfo, or None.
        """
        alias_lower = alias.lower()
        tables = (
            [self.get_table(table_name)] if table_name and self.get_table(table_name)
            else list(self.tables.values())
        )
        for table in tables:
            if table is None:
                continue
            for col in table.columns:
                if any(a.lower() == alias_lower for a in col.business_alias):
                    return col
                # Also check synonyms for backward compat
                if any(s.lower() == alias_lower for s in col.synonyms):
                    return col
        return None

    def get_aggregatable_columns(self, table_name: str = None) -> List[ColumnInfo]:
        """Return columns where is_aggregatable=True (SUM/AVG makes sense)."""
        tables = (
            [self.get_table(table_name)] if table_name and self.get_table(table_name)
            else list(self.tables.values())
        )
        result = []
        for table in tables:
            if table is None:
                continue
            for col in table.columns:
                if col.is_aggregatable:
                    result.append(col)
        return result

    def get_primary_filter_columns(self, table_name: str = None) -> List[ColumnInfo]:
        """Return columns where is_primary_filter=True (commonly used in WHERE)."""
        tables = (
            [self.get_table(table_name)] if table_name and self.get_table(table_name)
            else list(self.tables.values())
        )
        result = []
        for table in tables:
            if table is None:
                continue
            for col in table.columns:
                if col.is_primary_filter:
                    result.append(col)
        return result

    def format_semantic_context(self, table_name: str = None) -> str:
        """
        Format a compact semantic context block for injection into the NL2SQL prompt.

        Includes: grain, business_purpose, business_terms, and aggregatable columns.
        Only adds content that actually exists — empty fields are silently skipped.
        This is injected alongside the DDL to help the LLM understand the domain.
        """
        tables = (
            [self.get_table(table_name)] if table_name and self.get_table(table_name)
            else list(self.tables.values())
        )
        parts = []
        for table in tables:
            if table is None:
                continue
            lines = []
            if table.business_purpose:
                lines.append(f"-- Purpose: {table.business_purpose}")
            if table.grain:
                lines.append(f"-- Grain: {table.grain}")
            if table.use_for:
                lines.append(f"-- Use for: {'; '.join(table.use_for)}")
            if table.never_join_with:
                for warn in table.never_join_with:
                    lines.append(f"-- NEVER JOIN WITH: {warn}")
            if table.business_terms:
                terms_str = "; ".join(f'"{k}"={v}' for k, v in table.business_terms.items())
                lines.append(f"-- Business terms: {terms_str}")
            if table.metric_disambiguation:
                for syn, rule in table.metric_disambiguation.items():
                    prefer = ", ".join(rule.get("prefer_when", []))
                    lines.append(
                        f'-- Prefer this table for "{syn}" when query mentions: {prefer}'
                    )
            agg_cols = [c.name for c in table.columns if c.is_aggregatable]
            if agg_cols:
                lines.append(f"-- Aggregatable: {', '.join(agg_cols)}")
            if lines:
                parts.append(f"\n-- {table.name} semantic context:\n" + "\n".join(lines))
        return "\n".join(parts)
