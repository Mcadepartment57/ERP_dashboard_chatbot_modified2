"""
QueryLearningStore: Long-term memory for verified NL2SQL query pairs.

Stores user-confirmed and auto-confirmed query→SQL mappings on disk
and provides semantic similarity search to reuse past answers.

Storage format: JSONL file + optional FAISS vector index.
Falls back to keyword-only search if faiss or sentence-transformers
are not installed.
"""

import json
import os
import time
import hashlib
import threading
from typing import Dict, List, Optional, Any
from datetime import datetime

from utils.logger import log
from utils.model_runtime import get_sentence_transformer
from config import (
    VERIFIED_QUERIES_PATH,
    FAILURE_LOG_PATH,
    NL2SQL_EMBEDDING_MODEL,
    EMBEDDING_LOCAL_FILES_ONLY,
)


# Ensure storage directories exist on import
os.makedirs(VERIFIED_QUERIES_PATH, exist_ok=True)
_VERIFIED_QUERIES_FILE = os.path.join(VERIFIED_QUERIES_PATH, "verified_queries.jsonl")
_INDEX_FILE = os.path.join(VERIFIED_QUERIES_PATH, "query_index.faiss")
_METADATA_FILE = os.path.join(VERIFIED_QUERIES_PATH, "query_metadata.json")


class QueryLearningStore:
    """
    Persistent store for verified NL→SQL query pairs.

    Supports:
    - store(): Save a confirmed question-SQL pair
    - search(): Find semantically similar past queries
    - record_failure(): Log failed queries for analysis
    """

    def __init__(self, embedding_model_name: str = None):
        self._embedding_model_name = embedding_model_name or NL2SQL_EMBEDDING_MODEL
        self._embedding_model = None          # lazy-loaded
        self._index = None                    # FAISS index (lazy-loaded)
        self._metadata: List[Dict] = []       # parallel list to FAISS vectors
        self._faiss_available = False
        self._embeddings_available = False
        self._embeddings_initialized = False
        self._embedding_init_lock = threading.Lock()

        # Load existing metadata
        self._load_metadata()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def store(
        self,
        question: str,
        sql: str,
        tables: Optional[List[str]] = None,
        entities: Optional[Dict[str, str]] = None,
        row_count: int = 0,
        feedback: str = "auto_confirmed",
    ) -> bool:
        """
        Persist a confirmed question-SQL pair.

        Returns True on success, False on any error.
        """
        if not question or not sql:
            return False

        entry = {
            "id": self._make_id(question),
            "question": question,
            "sql": sql,
            "tables": tables or [],
            "entities": entities or {},
            "row_count": row_count,
            "feedback": feedback,
            "stored_at": datetime.utcnow().isoformat(),
        }

        try:
            # Initialize before appending so a newly built index cannot contain
            # the new row twice.
            self._ensure_embeddings()

            # Append to JSONL file
            with open(_VERIFIED_QUERIES_FILE, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

            # Update in-memory metadata and FAISS index
            self._metadata.append(entry)
            self._save_metadata()

            if self._embeddings_available and self._faiss_available:
                self._add_to_index(question, len(self._metadata) - 1)

            log.debug("QueryLearningStore: stored '%s' (feedback=%s)", question[:60], feedback)
            return True

        except Exception as exc:
            log.error("QueryLearningStore.store failed: %s", exc)
            return False

    def search(
        self,
        query: str,
        threshold: float = 0.85,
        top_k: int = 3,
    ) -> Optional[Dict[str, Any]]:
        """
        Search for a past query similar to `query`.

        Returns the best match dict (with 'sql', 'similarity' keys)
        if similarity >= threshold, else None.
        """
        if not self._metadata:
            return None

        try:
            self._ensure_embeddings()
            if self._embeddings_available and self._faiss_available and self._index is not None:
                return self._search_faiss(query, threshold, top_k)
            else:
                return self._search_keyword(query, threshold)
        except Exception as exc:
            log.error("QueryLearningStore.search failed: %s", exc)
            return None

    def record_failure(
        self,
        question: str,
        sql: str,
        error: str,
        error_type: str = "unknown",
    ) -> None:
        """Log a failed query to the failure log for offline analysis."""
        entry = {
            "question": question,
            "sql": sql,
            "error": error,
            "error_type": error_type,
            "logged_at": datetime.utcnow().isoformat(),
        }
        try:
            os.makedirs(os.path.dirname(FAILURE_LOG_PATH), exist_ok=True)
            # Load existing failures
            failures = []
            if os.path.exists(FAILURE_LOG_PATH):
                with open(FAILURE_LOG_PATH, "r", encoding="utf-8") as fh:
                    try:
                        failures = json.load(fh)
                    except json.JSONDecodeError:
                        failures = []
            failures.append(entry)
            # Keep last 1000 failures
            failures = failures[-1000:]
            with open(FAILURE_LOG_PATH, "w", encoding="utf-8") as fh:
                json.dump(failures, fh, indent=2, ensure_ascii=False)
            log.debug("QueryLearningStore: logged failure for '%s'", question[:60])
        except Exception as exc:
            log.error("QueryLearningStore.record_failure failed: %s", exc)

    def get_all(self) -> List[Dict]:
        """Return all stored query entries."""
        return list(self._metadata)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_id(self, question: str) -> str:
        return hashlib.md5(question.lower().strip().encode("utf-8")).hexdigest()[:12]

    def _load_metadata(self) -> None:
        """Load metadata from JSONL file into memory."""
        if not os.path.exists(_VERIFIED_QUERIES_FILE):
            return
        try:
            with open(_VERIFIED_QUERIES_FILE, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            self._metadata.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            log.debug("QueryLearningStore: loaded %d entries from disk", len(self._metadata))
        except Exception as exc:
            log.error("QueryLearningStore._load_metadata failed: %s", exc)

    def _save_metadata(self) -> None:
        """Rewrite the metadata JSON (used for FAISS parallel list)."""
        try:
            with open(_METADATA_FILE, "w", encoding="utf-8") as fh:
                json.dump(self._metadata, fh, ensure_ascii=False)
        except Exception as exc:
            log.error("QueryLearningStore._save_metadata failed: %s", exc)

    def _ensure_embeddings(self) -> None:
        """Initialize the semantic backend once, on first search or store."""
        if self._embeddings_initialized:
            return
        with self._embedding_init_lock:
            if self._embeddings_initialized:
                return
            self._embeddings_initialized = True
            self._initialize_embedding_backend()

    def _initialize_embedding_backend(self) -> None:
        """Load the shared embedding model and FAISS without failing callers."""
        try:
            self._embedding_model = get_sentence_transformer(
                self._embedding_model_name,
                local_files_only=EMBEDDING_LOCAL_FILES_ONLY,
            )
            self._embeddings_available = True
            log.debug(
                "QueryLearningStore: shared embeddings available (%s)",
                self._embedding_model_name,
            )
        except ImportError:
            log.debug("QueryLearningStore: sentence-transformers not installed — keyword search only")
            return
        except Exception as exc:
            log.warning("QueryLearningStore: embedding init failed: %s", exc)
            return

        try:
            import faiss  # noqa: F401
            self._faiss_available = True
            self._load_faiss_index()
            log.debug("QueryLearningStore: FAISS available")
        except ImportError:
            log.debug("QueryLearningStore: faiss not installed — keyword search only")
        except Exception as exc:
            log.warning("QueryLearningStore: FAISS init failed: %s", exc)

    def _load_faiss_index(self) -> None:
        """Load FAISS index from disk, or build from metadata if missing."""
        try:
            import faiss
            import numpy as np

            if os.path.exists(_INDEX_FILE) and self._metadata:
                self._index = faiss.read_index(_INDEX_FILE)
                log.debug("QueryLearningStore: loaded FAISS index (%d vectors)", self._index.ntotal)
                return

            if not self._metadata:
                return

            # Build index from scratch
            log.info("QueryLearningStore: building FAISS index from %d entries", len(self._metadata))
            questions = [e["question"] for e in self._metadata]
            vectors = self._embedding_model.encode(questions, show_progress_bar=False)
            vectors = np.array(vectors, dtype="float32")
            dim = vectors.shape[1]
            self._index = faiss.IndexFlatIP(dim)
            faiss.normalize_L2(vectors)
            self._index.add(vectors)
            faiss.write_index(self._index, _INDEX_FILE)
            log.info("QueryLearningStore: FAISS index built and saved")
        except Exception as exc:
            log.warning("QueryLearningStore._load_faiss_index failed: %s", exc)
            self._index = None

    def _add_to_index(self, question: str, idx: int) -> None:
        """Add a single question embedding to the FAISS index."""
        try:
            import faiss
            import numpy as np

            vector = self._embedding_model.encode([question], show_progress_bar=False)
            vector = np.array(vector, dtype="float32")
            faiss.normalize_L2(vector)

            if self._index is None:
                dim = vector.shape[1]
                self._index = faiss.IndexFlatIP(dim)

            self._index.add(vector)
            faiss.write_index(self._index, _INDEX_FILE)
        except Exception as exc:
            log.warning("QueryLearningStore._add_to_index failed: %s", exc)

    def _search_faiss(
        self,
        query: str,
        threshold: float,
        top_k: int,
    ) -> Optional[Dict[str, Any]]:
        """Search using FAISS cosine similarity."""
        try:
            import faiss
            import numpy as np

            if self._index is None or self._index.ntotal == 0:
                return None

            vector = self._embedding_model.encode([query], show_progress_bar=False)
            vector = np.array(vector, dtype="float32")
            faiss.normalize_L2(vector)

            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(vector, k)

            best_score = float(scores[0][0])
            best_idx = int(indices[0][0])

            if best_score >= threshold and 0 <= best_idx < len(self._metadata):
                entry = self._metadata[best_idx]
                return {**entry, "similarity": best_score}

            return None
        except Exception as exc:
            log.error("QueryLearningStore._search_faiss failed: %s", exc)
            return None

    def _search_keyword(
        self,
        query: str,
        threshold: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Keyword-overlap fallback when FAISS/embeddings are unavailable.

        Uses Jaccard similarity on word tokens.
        """
        if not self._metadata:
            return None

        query_tokens = set(query.lower().split())
        best_entry = None
        best_score = 0.0

        for entry in self._metadata:
            stored_tokens = set(entry["question"].lower().split())
            if not query_tokens or not stored_tokens:
                continue
            intersection = len(query_tokens & stored_tokens)
            union = len(query_tokens | stored_tokens)
            score = intersection / union if union else 0.0
            if score > best_score:
                best_score = score
                best_entry = entry

        # Keyword Jaccard threshold is typically much lower than cosine similarity
        keyword_threshold = min(threshold, 0.5)
        if best_score >= keyword_threshold and best_entry is not None:
            return {**best_entry, "similarity": best_score}

        return None
