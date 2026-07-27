"""
Embedding-based intent pre-classifier for the Router node.

Classifies incoming queries into db_query | pdf_query | vague using cosine
similarity to both per-class centroids and the nearest class prototypes. The
scoring view with the clearest winner-to-runner-up separation is selected.
Uses BAAI/bge-base-en-v1.5 — the same model already loaded for schema
vector search and NL2SQL example selection (no extra model download).

Public API:
    from pipeline.embedding_router import classify
    intent, confidence = classify("show me top customers this month")
    # → ("db_query", 0.93)

When confidence >= config.ROUTER_CONFIDENCE_SKIP (default 0.90), the
Router node skips the Stage-0 LLM call entirely — zero API tokens spent.
When confidence < ROUTER_CONFIDENCE_SKIP, the Router falls through to the
normal LLM path unchanged.

Why only three classes?
    quick_classify() already handles greetings / farewells / small-talk /
    non-ERP via regex before this runs. So only the three classes that
    survive quick_classify need embedding discrimination.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from utils.logger import log
from utils.model_runtime import get_sentence_transformer

# ---------------------------------------------------------------------------
# Anchor sentences — ERP sales-context vocabulary your users actually type.
# 20 anchors per class gives a stable centroid without overfitting.
# ---------------------------------------------------------------------------

_ANCHORS: dict[str, list[str]] = {
    "db_query": [
        "show me top customers this month",
        "total sales last year",
        "list all invoices this week",
        "how much revenue did we make this quarter",
        "top 10 products by sales value",
        "pending payments for this month",
        "which salesman has highest sales",
        "customer outstanding balance",
        "show all orders placed today",
        "sales by region last month",
        "how many invoices were raised this year",
        "total collection from all customers",
        "overdue payments report",
        "best performing products this year",
        "customer wise sales summary",
        "delivery status of pending orders",
        "top 5 salesman by revenue last quarter",
        "quotations converted to sales orders this month",
        "monthly sales trend this year",
        "products with zero sales this month",
        # specific-record lookups — "what is X for invoice/customer N"
        "what is the overdue day for invoice no 10853",
        "what is the due date for invoice 10001",
        "how many days overdue is invoice 5001",
        "what is the pending amount for invoice 12345",
        "what is the credit days for invoice 10853",
        "check overdue status of invoice 10001",
        "how much is pending for invoice 9999",
        "what is the balance for customer ABC Trading",
        "show details of invoice number 10500",
        "what is the net total for invoice 10200",
        "how many days is invoice 10853 overdue",
        "when is invoice 10001 due",
        "is invoice 10500 overdue",
        "what is the paid amount for invoice 10853",
        "show overdue invoices for customer XYZ",
    ],
    "pdf_query": [
        "how to create an invoice in the system",
        "steps to approve a quotation",
        "where can I find the credit note option",
        "how do I add a new customer",
        "what is a delivery note",
        "how can I configure the tax settings",
        "explain the sales order workflow",
        "how to process a sales return",
        "what is the procedure for stock transfer",
        "guide to creating a purchase order",
        "how to set up a new product category",
        "steps to generate a monthly sales report",
        "how to record a payment receipt",
        "where is the inventory adjustment module",
        "how to apply a discount to an invoice",
        "how to create a debit note",
        "user manual for the quotation module",
        "how to view the customer ledger",
        "steps for month end closing procedure",
        "how to configure user permissions in the system",
    ],
    "vague": [
        "show me data",
        "give me information",
        "I want to see something",
        "show",
        "list everything",
        "give me all details",
        "what do you have",
        "tell me something",
        "I need data",
        "show me something please",
    ],
}

# ---------------------------------------------------------------------------
# Module-level singletons — initialized lazily on first classify() call
# ---------------------------------------------------------------------------

_model = None
_centroids: dict[str, np.ndarray] = {}
_prototype_vectors: dict[str, np.ndarray] = {}
_ready = False


def _ensure_ready() -> bool:
    """Load the embedding model and compute centroids once. Thread-safe for
    read-heavy workloads (multiple concurrent requests after warm-up)."""
    global _model, _centroids, _prototype_vectors, _ready
    if _ready:
        return True
    try:
        import config

        model_name = getattr(config, "NL2SQL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
        _model = get_sentence_transformer(
            model_name,
            local_files_only=getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True),
        )
        log.info("[EmbeddingRouter] Using shared model: %s", model_name)

        centroids: dict[str, np.ndarray] = {}
        prototype_vectors: dict[str, np.ndarray] = {}
        for intent, anchors in _ANCHORS.items():
            # encode() with normalize_embeddings=True → each row has unit norm
            vecs = _model.encode(anchors, normalize_embeddings=True).astype(np.float32)
            centroid = vecs.mean(axis=0)
            norm = float(np.linalg.norm(centroid))
            centroids[intent] = (centroid / (norm + 1e-9)).astype(np.float32)
            prototype_vectors[intent] = vecs

        _centroids = centroids
        _prototype_vectors = prototype_vectors

        log.info(
            "[EmbeddingRouter] Centroids and prototypes ready — classes: %s",
            list(_centroids.keys()),
        )
        _ready = True
        return True

    except Exception as exc:
        log.warning(
            "[EmbeddingRouter] Init failed (%s: %s) — LLM fallback stays active",
            type(exc).__name__, exc,
        )
        return False


def _score_separation(scores: dict[str, float]) -> float:
    """Return the winner-to-runner-up gap for a classification score view."""
    ranked = sorted((float(value) for value in scores.values()), reverse=True)
    if len(ranked) < 2:
        return 0.0
    return ranked[0] - ranked[1]


def _select_score_view(
    centroid_scores: dict[str, float],
    prototype_scores: dict[str, float],
    *,
    prototype_enabled: bool,
) -> tuple[str, dict[str, float]]:
    """Select the semantic view with the clearest class separation."""
    if not prototype_enabled or not prototype_scores:
        return "centroid", centroid_scores
    if _score_separation(prototype_scores) > _score_separation(centroid_scores):
        return "prototype", prototype_scores
    return "centroid", centroid_scores


def classify_with_scores(query: str) -> Tuple[Optional[str], float, dict[str, float]]:
    """Return (intent, confidence, scores) from the clearest semantic view.

    Args:
        query: The preprocessed user query string.

    Returns:
        (intent, confidence) where intent is one of db_query | pdf_query | vague
        and confidence is in [0.0, 1.0].
        Returns (None, 0.0) when the model is unavailable or on any error —
        the caller should fall through to the LLM path.
    """
    if not _ensure_ready():
        return None, 0.0, {}

    try:
        vec = _model.encode([query], normalize_embeddings=True)[0].astype(np.float32)

        centroid_scores: dict[str, float] = {}
        prototype_scores: dict[str, float] = {}
        for intent, centroid in _centroids.items():
            # Both vectors are L2-normalized → dot product == cosine similarity
            centroid_scores[intent] = float(np.dot(vec, centroid))
            prototypes = _prototype_vectors.get(intent)
            if prototypes is not None and len(prototypes):
                prototype_scores[intent] = float(np.max(prototypes @ vec))

        import config

        method, scores = _select_score_view(
            centroid_scores,
            prototype_scores,
            prototype_enabled=getattr(
                config,
                "EMBEDDING_ROUTER_PROTOTYPE_ENABLED",
                True,
            ),
        )
        if not scores:
            return None, 0.0, {}

        best_intent, best_score = max(scores.items(), key=lambda item: item[1])

        log.info(
            "[EmbeddingRouter] %r → %s (method=%s conf=%.3f gap=%.3f) "
            "scores=%s centroid_gap=%.3f prototype_gap=%.3f",
            query[:60],
            best_intent,
            method,
            best_score,
            _score_separation(scores),
            {k: f"{v:.3f}" for k, v in scores.items()},
            _score_separation(centroid_scores),
            _score_separation(prototype_scores),
        )
        return best_intent, best_score, scores

    except Exception as exc:
        log.warning("[EmbeddingRouter] classify() failed (%s: %s)", type(exc).__name__, exc)
        return None, 0.0, {}


def classify(query: str) -> Tuple[Optional[str], float]:
    """Backward-compatible wrapper returning only (intent, confidence)."""
    intent, confidence, _scores = classify_with_scores(query)
    return intent, confidence
