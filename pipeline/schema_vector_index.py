"""
SchemaVectorIndex — FAISS-backed semantic index over per-table metadata (PR 3).

Built so the existing keyword-based ``pipeline.schema_linker.SchemaLinker`` can
blend cosine similarity into its per-table score and recover the right table on
queries where lexical overlap fails (e.g. "what each rep collected" → Salesman
even though "rep" is not a synonym).

Public API:
    idx = SchemaVectorIndex()
    idx.build(registry)                     # embed every table in the registry
    idx.load()                              # restore from disk if manifest fresh
    scores = idx.query(text, top_k=8)       # {table_name: cosine}
    cos    = idx.score_for(table_name, text)

Behaviour with ``config.SCHEMA_VECTOR_HYBRID_ENABLED = False`` (default in PR 3):
the linker never constructs this index → no embedding-model load at startup,
no FAISS dependency required. PR 4 flips the flag on.

Implementation notes:
  - Embedding model and FAISS are imported lazily inside ``_ensure_model()`` so
    ``import pipeline.schema_vector_index`` is always cheap (no heavy deps
    pulled in unless someone actually builds the index).
  - The index is persisted at ``config.SCHEMA_VECTOR_INDEX_DIR`` and keyed on
    ``sha256(metadata.json) + mtime + embedding_model_name + dim``. Any drift
    invalidates the cache; ``load()`` returns ``False`` and the caller rebuilds.
  - Indexing is normalize-L2 + ``IndexFlatIP`` (inner-product == cosine on
    L2-normalized vectors) — matches the convention used by the PDF RAG and
    QueryLearningStore so all three indexes are consistent.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import config
from utils.logger import log
from utils.model_runtime import get_sentence_transformer


_MANIFEST_FILENAME = "manifest.json"
_INDEX_FILENAME = "index.faiss"
_METADATA_FILENAME = "metadata.json"  # the metadata.json the index was built from

# Column-level index (PR 7) — separate from table index so top-K semantics
# and invalidation are independent.
_COL_INDEX_FILENAME = "column_index.faiss"
_COL_MANIFEST_FILENAME = "column_manifest.json"


# ── Helpers ─────────────────────────────────────────────────────────────────


def _sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _table_document(table) -> str:
    """Compose the embeddable text for one table.

    Pulls every semantically useful field already populated in metadata.json
    by ``index_schema.py``'s Phase 1 enrichment. Order matters: the table name
    and synonyms come first so they dominate the embedding when present.
    """
    name = getattr(table, "name", "") or ""
    table_synonyms = getattr(table, "table_synonyms", []) or []
    description = getattr(table, "description", "") or ""
    business_purpose = getattr(table, "business_purpose", "") or ""
    common_queries = getattr(table, "common_queries", []) or []
    business_terms = getattr(table, "business_terms", {}) or {}

    columns = getattr(table, "columns", []) or []
    col_names: List[str] = []
    col_synonyms: List[str] = []
    col_semantic: List[str] = []
    col_aliases: List[str] = []
    for col in columns:
        col_names.append(getattr(col, "name", "") or "")
        col_synonyms.extend(getattr(col, "synonyms", []) or [])
        col_aliases.extend(getattr(col, "business_alias", []) or [])
        sem = getattr(col, "semantic_meaning", "") or ""
        if sem:
            col_semantic.append(sem)

    parts = [
        f"Table: {name}",
        f"Synonyms: {', '.join(table_synonyms)}" if table_synonyms else "",
        f"Description: {description}" if description else "",
        f"Business purpose: {business_purpose}" if business_purpose else "",
        f"Common queries: {', '.join(common_queries)}" if common_queries else "",
        f"Business terms: {', '.join(business_terms.keys())}" if business_terms else "",
        f"Columns: {', '.join(col_names)}" if col_names else "",
        f"Column synonyms: {', '.join(col_synonyms)}" if col_synonyms else "",
        f"Column aliases: {', '.join(col_aliases)}" if col_aliases else "",
        f"Column meanings: {' | '.join(col_semantic)}" if col_semantic else "",
    ]
    return "\n".join(p for p in parts if p)


def _column_document(col, table_name: str) -> str:
    """Compose the embeddable text for one column.

    The table name is prefixed so that the embedding captures the column-in-
    table context. Every semantically useful field (description, meaning,
    synonyms, alias) is included so that a query mentioning any of these
    surface words gets a high cosine with the right column.
    """
    name = getattr(col, "name", "") or ""
    description = getattr(col, "description", "") or ""
    semantic_meaning = getattr(col, "semantic_meaning", "") or ""
    synonyms = getattr(col, "synonyms", []) or []
    business_alias = getattr(col, "business_alias", []) or []

    parts = [
        f"Table: {table_name}  Column: {name}",
        f"Description: {description}" if description else "",
        f"Meaning: {semantic_meaning}" if semantic_meaning else "",
        f"Synonyms: {', '.join(synonyms)}" if synonyms else "",
        f"Alias: {', '.join(business_alias)}" if business_alias else "",
    ]
    return "\n".join(p for p in parts if p)


# ── Main class ──────────────────────────────────────────────────────────────


class SchemaVectorIndex:
    """FAISS-backed semantic index over per-table metadata."""

    def __init__(
        self,
        *,
        metadata_source_path: str = "metadata.json",
        index_dir: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
    ):
        self._metadata_source_path = metadata_source_path
        self._index_dir = index_dir or getattr(
            config, "SCHEMA_VECTOR_INDEX_DIR",
            os.path.join(os.getcwd(), "memory_storage", "schema_index"),
        )
        self._embedding_model_name = embedding_model_name or getattr(
            config, "NL2SQL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"
        )

        self._model = None            # lazy-loaded SentenceTransformer
        self._index = None            # lazy-loaded FAISS index (tables)
        self._table_order: List[str] = []   # row index → table name
        self._dim: int = 0
        # PR 7: column-level FAISS index (separate from table index).
        self._col_index = None        # lazy-loaded FAISS index (columns)
        self._col_order: List[str] = []    # "TableName.ColumnName"
        self._col_dim: int = 0
        # Per-query memoisation. The linker calls score_for() once per table for
        # the same query; without caching that's N embedding calls per turn.
        self._query_cache: Dict[str, Dict[str, float]] = {}
        self._query_cache_cap = 64    # plenty for one turn; bound memory
        # PR 7: separate cache for column queries (different key → column name keys).
        self._col_query_cache: Dict[str, Dict[str, float]] = {}
        self._col_query_cache_cap = 64

    # ── Public API ─────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """True when the index has rows loaded and is ready to query."""
        return self._index is not None and bool(self._table_order)

    def build(self, registry) -> bool:
        """Embed every table in the registry and persist to disk.

        Returns True on success, False on any error (caller falls back to
        keyword-only scoring).
        """
        try:
            self._ensure_model()
        except Exception as exc:
            log.warning("SchemaVectorIndex.build: embedding model unavailable: %s", exc)
            return False

        tables = list(getattr(registry, "tables", {}).items())
        if not tables:
            log.warning("SchemaVectorIndex.build: registry has no tables — skipping")
            return False

        try:
            import faiss
            import numpy as np

            docs: List[str] = []
            order: List[str] = []
            for table_name, table in tables:
                doc = _table_document(table)
                if not doc.strip():
                    continue
                docs.append(doc)
                order.append(table_name)

            if not docs:
                log.warning("SchemaVectorIndex.build: no embeddable docs produced")
                return False

            t0 = time.perf_counter()
            vectors = self._model.encode(docs, show_progress_bar=False)
            vectors = np.asarray(vectors, dtype="float32")
            if vectors.ndim != 2:
                log.error("SchemaVectorIndex.build: bad embedding shape %s", vectors.shape)
                return False
            faiss.normalize_L2(vectors)
            dim = vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)

            os.makedirs(self._index_dir, exist_ok=True)
            faiss.write_index(index, os.path.join(self._index_dir, _INDEX_FILENAME))
            manifest = self._build_manifest(order, dim)
            with open(os.path.join(self._index_dir, _MANIFEST_FILENAME), "w", encoding="utf-8") as fh:
                json.dump(manifest, fh, ensure_ascii=False, indent=2)

            self._index = index
            self._table_order = order
            self._dim = dim
            self._query_cache.clear()
            log.info(
                "SchemaVectorIndex.build: %d tables embedded (dim=%d) in %.2fs",
                len(order), dim, time.perf_counter() - t0,
            )
            # PR 7: build column-level index (non-fatal — table index is the
            # critical path; column index is best-effort).
            self.build_column_index(registry)
            return True
        except Exception as exc:
            log.error("SchemaVectorIndex.build failed: %s", exc)
            return False

    def load(self) -> bool:
        """Restore index from disk if the manifest matches the current metadata.

        Returns True when the in-memory index was successfully populated, False
        when the cache is stale, missing, or unreadable (caller should rebuild).
        """
        manifest_path = os.path.join(self._index_dir, _MANIFEST_FILENAME)
        index_path = os.path.join(self._index_dir, _INDEX_FILENAME)
        if not (os.path.exists(manifest_path) and os.path.exists(index_path)):
            return False

        try:
            with open(manifest_path, "r", encoding="utf-8") as fh:
                manifest = json.load(fh)
        except Exception as exc:
            log.warning("SchemaVectorIndex.load: manifest unreadable: %s", exc)
            return False

        # Validate manifest matches current state.
        current = self._build_manifest(
            table_order=manifest.get("tables") or [],
            dim=int(manifest.get("dim") or 0),
        )
        # Compare only the bits that affect correctness — `tables` and `dim`
        # are echoed from the manifest itself, so really we're checking source
        # hash + embedding model.
        for key in ("source_sha256", "source_mtime", "embedding_model"):
            if manifest.get(key) != current.get(key):
                log.info(
                    "SchemaVectorIndex.load: cache stale (%s changed) — rebuild needed", key,
                )
                return False

        try:
            import faiss
            self._ensure_model()        # need model for queries even on cache hit
            self._index = faiss.read_index(index_path)
            self._table_order = list(manifest.get("tables") or [])
            self._dim = int(manifest.get("dim") or 0)
            self._query_cache.clear()
            log.info(
                "SchemaVectorIndex.load: restored %d tables (dim=%d) from cache",
                len(self._table_order), self._dim,
            )
            # PR 7: load column-level index (non-fatal — may be missing on
            # older caches that predate the column index feature).
            self._load_column_index()
            return True
        except Exception as exc:
            log.warning("SchemaVectorIndex.load failed: %s", exc)
            return False

    # ── Column-level index (PR 7) ──────────────────────────────────────────

    def build_column_index(self, registry) -> bool:
        """Embed every column across all tables into a separate FAISS index.

        Non-fatal — the table index is the critical path for query routing;
        the column index is a best-effort enhancement for per-column scoring.
        Returns True when the column index was built, False on any error or
        when the registry has no columns.
        """
        tables = list(getattr(registry, "tables", {}).items())
        if not tables:
            return False

        try:
            import faiss
            import numpy as np

            docs: List[str] = []
            order: List[str] = []
            for table_name, table in tables:
                columns = getattr(table, "columns", []) or []
                for col in columns:
                    doc = _column_document(col, table_name)
                    if not doc.strip():
                        continue
                    key = f"{table_name}.{getattr(col, 'name', '') or ''}"
                    docs.append(doc)
                    order.append(key)

            if not docs:
                log.info("SchemaVectorIndex.build_column_index: no columns to embed")
                return False

            t0 = time.perf_counter()
            vectors = self._model.encode(docs, show_progress_bar=False)
            vectors = np.asarray(vectors, dtype="float32")
            if vectors.ndim != 2:
                log.error(
                    "SchemaVectorIndex.build_column_index: bad shape %s", vectors.shape,
                )
                return False
            faiss.normalize_L2(vectors)
            dim = vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)

            os.makedirs(self._index_dir, exist_ok=True)
            col_index_path = os.path.join(self._index_dir, _COL_INDEX_FILENAME)
            faiss.write_index(index, col_index_path)
            col_manifest = self._build_manifest(order, dim)
            col_manifest_path = os.path.join(self._index_dir, _COL_MANIFEST_FILENAME)
            with open(col_manifest_path, "w", encoding="utf-8") as fh:
                json.dump(col_manifest, fh, ensure_ascii=False, indent=2)

            self._col_index = index
            self._col_order = order
            self._col_dim = dim
            self._col_query_cache.clear()
            log.info(
                "SchemaVectorIndex.build_column_index: %d columns embedded (dim=%d) in %.2fs",
                len(order), dim, time.perf_counter() - t0,
            )
            return True
        except Exception as exc:
            log.error("SchemaVectorIndex.build_column_index failed: %s", exc)
            return False

    def query(self, text: str, top_k: int = 8) -> Dict[str, float]:
        """Return {table_name: cosine_similarity} for the top-K matches.

        Tables outside the top-K return cosine 0.0 (treat as not-relevant).
        Results are memoised per query string until the cache cap is hit.
        """
        if not self.is_available() or not text:
            return {}

        cached = self._query_cache.get(text)
        if cached is not None:
            return cached

        try:
            import faiss
            import numpy as np

            vec = self._model.encode([text], show_progress_bar=False)
            vec = np.asarray(vec, dtype="float32")
            faiss.normalize_L2(vec)
            k = min(top_k, self._index.ntotal)
            sims, indices = self._index.search(vec, k)
            scores: Dict[str, float] = {}
            for sim, idx in zip(sims[0].tolist(), indices[0].tolist()):
                if 0 <= idx < len(self._table_order):
                    scores[self._table_order[idx]] = float(sim)

            # Bound the cache.
            if len(self._query_cache) >= self._query_cache_cap:
                self._query_cache.pop(next(iter(self._query_cache)))
            self._query_cache[text] = scores
            return scores
        except Exception as exc:
            log.error("SchemaVectorIndex.query failed: %s", exc)
            return {}

    def score_for(self, table_name: str, text: str) -> float:
        """Cosine similarity for one (table, query) pair. 0.0 if not in top-K
        or if the index is unavailable."""
        return float(self.query(text).get(table_name, 0.0))

    # ── Column-level index (PR 7) ──────────────────────────────────────────

    def has_column_index(self) -> bool:
        """True when the column-level index has rows and is ready to query."""
        return self._col_index is not None and bool(self._col_order)

    def query_columns(self, text: str, top_k: int = 50) -> Dict[str, float]:
        """Return {TableName.ColumnName: cosine_similarity} for the top-K columns.

        Results are memoised per query string. Returns empty dict when the
        column index is unavailable or the query is empty.
        """
        if not self.has_column_index() or not text:
            return {}

        cached = self._col_query_cache.get(text)
        if cached is not None:
            return cached

        try:
            import faiss
            import numpy as np

            vec = self._model.encode([text], show_progress_bar=False)
            vec = np.asarray(vec, dtype="float32")
            faiss.normalize_L2(vec)
            k = min(top_k, self._col_index.ntotal)
            sims, indices = self._col_index.search(vec, k)
            scores: Dict[str, float] = {}
            for sim, idx in zip(sims[0].tolist(), indices[0].tolist()):
                if 0 <= idx < len(self._col_order):
                    scores[self._col_order[idx]] = float(sim)

            if len(self._col_query_cache) >= self._col_query_cache_cap:
                self._col_query_cache.pop(next(iter(self._col_query_cache)))
            self._col_query_cache[text] = scores
            return scores
        except Exception as exc:
            log.error("SchemaVectorIndex.query_columns failed: %s", exc)
            return {}

    # ── Internals ──────────────────────────────────────────────────────────

    def _ensure_model(self) -> None:
        """Lazy-load the embedding model. Raises on failure."""
        if self._model is not None:
            return
        self._model = get_sentence_transformer(
            self._embedding_model_name,
            local_files_only=getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True),
        )

    def _build_manifest(self, table_order: List[str], dim: int) -> Dict:
        """Build the manifest dict used to detect cache staleness."""
        try:
            mtime = os.path.getmtime(self._metadata_source_path)
        except OSError:
            mtime = 0.0
        try:
            sha = _sha256_of_file(self._metadata_source_path)
        except OSError:
            sha = ""
        return {
            "tables": list(table_order),
            "dim": int(dim),
            "embedding_model": self._embedding_model_name,
            "source_mtime": float(mtime),
            "source_sha256": sha,
            "metadata_source_path": os.path.abspath(self._metadata_source_path),
        }

    def _load_column_index(self) -> None:
        """Restore the column-level FAISS index from disk.

        Non-fatal: failure here (missing files, stale manifest, corrupted
        index) is silently ignored — the table index is the critical path
        and has already validated freshness.
        """
        col_index_path = os.path.join(self._index_dir, _COL_INDEX_FILENAME)
        col_manifest_path = os.path.join(self._index_dir, _COL_MANIFEST_FILENAME)
        if not (os.path.exists(col_manifest_path) and os.path.exists(col_index_path)):
            return

        try:
            import faiss
            with open(col_manifest_path, "r", encoding="utf-8") as fh:
                col_manifest = json.load(fh)

            # Validate freshness against the same source hash — if the table
            # manifest was fresh, the column manifest should be too.
            current = self._build_manifest(
                table_order=col_manifest.get("tables") or [],
                dim=int(col_manifest.get("dim") or 0),
            )
            for key in ("source_sha256", "source_mtime", "embedding_model"):
                if col_manifest.get(key) != current.get(key):
                    log.info(
                        "SchemaVectorIndex._load_column_index: stale (%s) — skipping", key,
                    )
                    return

            self._col_index = faiss.read_index(col_index_path)
            self._col_order = list(col_manifest.get("tables") or [])
            self._col_dim = int(col_manifest.get("dim") or 0)
            self._col_query_cache.clear()
            log.info(
                "SchemaVectorIndex._load_column_index: restored %d columns (dim=%d)",
                len(self._col_order), self._col_dim,
            )
        except Exception as exc:
            log.warning("SchemaVectorIndex._load_column_index failed: %s", exc)
            self._col_index = None
            self._col_order = []
            self._col_dim = 0


# ── Convenience factory used by app.py during startup ──────────────────────


def build_or_load(registry, metadata_source_path: str = "metadata.json") -> Optional[SchemaVectorIndex]:
    """Build (or restore) the index for a SchemaRegistry.

    Returns the populated ``SchemaVectorIndex`` on success, ``None`` on any
    failure. Callers wrap construction in a try/except so a vector-index
    outage never blocks the keyword-only scoring path.
    """
    if not getattr(config, "SCHEMA_VECTOR_HYBRID_ENABLED", False):
        return None

    idx = SchemaVectorIndex(metadata_source_path=metadata_source_path)
    if idx.load():
        return idx
    if idx.build(registry):
        return idx
    return None
