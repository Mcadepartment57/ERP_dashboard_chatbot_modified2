"""
Semantic guard — invariants for the router and critic.

Replaces keyword-driven polarity/topic heuristics with two complementary
signals. The choice of signal per predicate is empirical: production
sentence-transformers (BGE / MiniLM) score 'Revenue before GST' vs
'Revenue after GST' at >0.9 cosine because they were trained for retrieval,
not nuance — so cosine cannot reliably detect polarity flips. We use:

  information_preserved(raw, rebuilt)
      STRUCTURAL word-set containment. Returns True iff every content word in
      `raw` (stopwords excluded) appears in `rebuilt`. build_standalone is
      supposed to APPEND period/entity to the raw query, never replace words,
      so the rebuilt should always be a superset of the raw's content words.
      A missing word (e.g. 'before') is unambiguous evidence of corruption.
      Polarity-flip carriers (before/after/with/without/excluding/including/…)
      are deliberately NOT in the stopword set.

  topic_shifted(current, anchor)
      SEMANTIC cosine over sentence-transformer embeddings. Returns True when
      the current turn is semantically far from the anchor (prior question).
      Used to drop inherited entities when the user pivots to a new topic
      WITHOUT a pronoun or deictic — the router gates this check on the
      absence of explicit continuation signals to avoid false positives on
      legitimate pronoun follow-ups (which score low cosine but ARE the same
      topic).

The embedding model is loaded lazily on first call (singleton) and reuses
sentence-transformers — already present in requirements.txt for PDF RAG, so
there is no new dependency and no cold-start cost.

If the embedding model fails to load (offline first run, missing weights),
topic_shifted falls back to a structural content-word/business-subject check.
information_preserved is purely structural and works without any model.
"""

from __future__ import annotations

import re
import threading
from typing import Optional

import numpy as np

import config
from utils.logger import log
from utils.model_runtime import get_sentence_transformer


_model = None
_model_lock = threading.Lock()
_model_load_failed = False


def _get_model():
    """Lazy singleton loader for the sentence-transformer."""
    global _model, _model_load_failed
    if _model is not None or _model_load_failed:
        return _model
    with _model_lock:
        if _model is not None or _model_load_failed:
            return _model
        try:
            name = getattr(config, "SEMANTIC_GUARD_MODEL", None) \
                or getattr(config, "NL2SQL_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
            _model = get_sentence_transformer(
                name,
                local_files_only=getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True),
            )
            log.info("[SemanticGuard] using shared embedding model: %s", name)
        except Exception as exc:
            _model_load_failed = True
            log.warning(
                "[SemanticGuard] embedding model load failed (%s) — "
                "guards will pass-through (no-op).",
                exc,
            )
    return _model


def embed(text: str) -> Optional[np.ndarray]:
    """Return a normalized embedding for `text`, or None if the model is unavailable."""
    if not text or not text.strip():
        return None
    model = _get_model()
    if model is None:
        return None
    try:
        vec = model.encode(text.strip(), normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)
    except Exception as exc:
        log.warning("[SemanticGuard] encode failed for %r: %s", text[:60], exc)
        return None


def cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    """Cosine similarity for two pre-normalized embeddings; None if either is missing."""
    if a is None or b is None:
        return None
    # Embeddings are normalized at encode time, so dot product == cosine.
    return float(np.dot(a, b))


def similarity(text_a: str, text_b: str) -> Optional[float]:
    """Cosine similarity between two raw strings; None if model unavailable."""
    return cosine(embed(text_a), embed(text_b))


_WORD_PAT = re.compile(r"[a-z0-9]+")

_REFERENCE_WORDS = frozenset({
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "theirs", "same", "one", "ones", "previous", "prior", "above", "below",
})

_IDENTIFIER_CONTEXT_WORDS = frozenset({
    "invoice", "invoices", "order", "orders", "quotation", "quotations",
    "quote", "quotes", "enquiry", "enquiries", "inquiry", "inquiries",
    "return", "returns", "voucher", "vouchers", "delivery", "document",
    "documents", "sales",
})

_BUSINESS_SUBJECT_WORDS = frozenset({
    "sales", "sale", "customer", "customers", "client", "clients",
    "product", "products", "item", "items", "invoice", "invoices",
    "order", "orders", "payment", "payments", "receipt", "receipts",
    "quotation", "quotations", "quote", "quotes", "vendor", "vendors",
    "supplier", "suppliers", "branch", "branches", "region", "regions",
    "location", "locations", "employee", "employees", "salary", "salaries",
    "stock", "inventory", "ledger", "balance", "balances", "revenue",
    "profit", "loss", "expense", "expenses", "income", "voucher", "vouchers",
    "journal", "journals", "account", "accounts", "transaction", "transactions",
    "bill", "bills", "collection", "collections",
})


def _content_words(text: str) -> set[str]:
    """Canonical content tokens used by the preservation guard.

    The guard compares *meaningful unresolved content*, not literal surface
    wording. Deictic words are references once resolved ("that" -> concrete
    customer), and ERP shorthand like "invoice no" is equivalent to
    "invoice number".
    """
    words = _WORD_PAT.findall((text or "").lower())
    out: set[str] = set()
    for idx, word in enumerate(words):
        if word in _STOPWORDS or word in _REFERENCE_WORDS:
            continue
        neighbors = set(words[max(0, idx - 2): idx] + words[idx + 1: idx + 3])
        if word in {"before", "without", "excluding", "exclude"} and neighbors & {"gst", "tax", "vat"}:
            out.add("before_tax")
            continue
        if word in {"after", "with", "including", "include"} and neighbors & {"gst", "tax", "vat"}:
            out.add("after_tax")
            continue
        if word in {"compare", "compared", "comparison", "versus", "vs"}:
            out.add("compare")
            continue
        if word in {"no", "num", "nbr"}:
            if neighbors & _IDENTIFIER_CONTEXT_WORDS:
                out.add("number")
                continue
        out.add(word)
    return out


def information_preserved(raw: str, rebuilt: str) -> bool:
    """Return True iff `rebuilt` carries forward every content word from `raw`.

    Structural check, not semantic — sentence-transformer embeddings score
    'Revenue before GST' vs 'Revenue after GST' at ~0.91 cosine, so cosine
    cannot reliably distinguish polarity flips. Word-set containment can.

    The check: every content word in `raw` (stopwords excluded) must appear
    in `rebuilt`. This is what assembly is supposed to do — it APPENDS period
    and entity to the raw query, never replaces words.

    Used by the router after build_standalone. The router skips this check
    when INJECT_PRIOR_SUBJECT was the active action (the raw legitimately
    had no subject so divergence is intentional).
    """
    if not raw or not rebuilt:
        return True
    if raw.strip().lower() == rebuilt.strip().lower():
        return True
    raw_words = _content_words(raw)
    reb_words = _content_words(rebuilt)
    missing = raw_words - reb_words
    if missing:
        log.info(
            "[SemanticGuard] info-loss: words %s dropped  raw=%r  rebuilt=%r",
            sorted(missing), raw[:60], rebuilt[:80],
        )
        return False
    return True


def prior_subject_preserved(base_question: str, rebuilt: str) -> bool:
    """Return True iff `rebuilt` carries forward content words from `base_question`.

    For INJECT_PRIOR_SUBJECT rewrites (when the raw query had no subject), the
    prior subject IS the content being carried forward.  If the rewrite drops
    prior-content words while adding unrelated words not in the raw query, it
    likely hallucinated — revert to the raw query.

    Also catches the case where `base_question` had a specific subject like
    "journal details" and the rewrite dropped it in favor of unrelated terms
    like "balance".
    """
    if not base_question or not rebuilt:
        return True
    base_words = _content_words(base_question)
    reb_words = _content_words(rebuilt)
    missing = base_words - reb_words
    if missing:
        log.info(
            "[SemanticGuard] prior-subject-loss: words %s dropped  base=%r  rebuilt=%r",
            sorted(missing), base_question[:60], rebuilt[:80],
        )
        return False
    return True


def _has_business_subject_words(words: set[str]) -> bool:
    """Return True when the content words include a business subject."""
    return bool(words & _BUSINESS_SUBJECT_WORDS)


# Very small stopword set — only function words. Content words like
# "before", "after", "with", "without" MUST be considered (they are the
# polarity carriers we want to preserve).
_STOPWORDS = frozenset({
    "a", "an", "the", "of", "for", "to", "in", "on", "at", "from",
    "is", "are", "be", "was", "were", "do", "does", "did",
    "i", "me", "my", "we", "our", "you", "your",
    "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "please", "show", "give", "list", "fetch", "display", "want",
    "tell", "can", "could", "would",
})




def topic_shifted(current: str, anchor: str) -> bool:
    """Return True iff `current` is semantically far from `anchor`.

    Used by the router to detect when the user pivoted to a new topic
    without explicit reset language ("forget that"). Replaces the
    regex-driven entity-stripping safety net with a continuous semantic
    measure that handles paraphrases.

    Safe default on model unavailability: a structural fallback based on
    content-word overlap and business-subject presence. This keeps the guard
    useful even when the embedding model cannot be loaded.
    """
    if not current or not anchor:
        return False
    sim = similarity(current, anchor)
    if sim is None:
        current_words = _content_words(current)
        anchor_words = _content_words(anchor)
        if not current_words or not anchor_words:
            return False
        if current_words & anchor_words:
            return False
        if _has_business_subject_words(current_words) and _has_business_subject_words(anchor_words):
            log.info(
                "[SemanticGuard] structural topic-shift fallback: current=%r anchor=%r",
                current[:60], anchor[:60],
            )
            return True
        return False
    threshold = float(getattr(config, "SEMANTIC_TOPIC_SHIFT_THRESHOLD", 0.50))
    shifted = sim < threshold
    if shifted:
        log.info(
            "[SemanticGuard] topic-shift: sim=%.3f < %.3f  current=%r  anchor=%r",
            sim, threshold, current[:60], anchor[:60],
        )
    return shifted
