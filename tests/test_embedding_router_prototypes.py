import numpy as np

import config
from pipeline import embedding_router


def test_prototype_view_is_selected_when_it_has_clearer_separation():
    method, scores = embedding_router._select_score_view(
        {"db_query": 0.782, "pdf_query": 0.825, "vague": 0.644},
        {"db_query": 0.733, "pdf_query": 0.831, "vague": 0.593},
        prototype_enabled=True,
    )

    assert method == "prototype"
    assert max(scores, key=scores.get) == "pdf_query"


def test_centroid_view_is_retained_when_it_has_clearer_separation():
    method, scores = embedding_router._select_score_view(
        {"db_query": 0.848, "pdf_query": 0.773, "vague": 0.659},
        {"db_query": 0.812, "pdf_query": 0.783, "vague": 0.646},
        prototype_enabled=True,
    )

    assert method == "centroid"
    assert max(scores, key=scores.get) == "db_query"


def test_prototype_scoring_can_be_disabled_without_changing_centroid_results():
    centroid_scores = {"db_query": 0.71, "pdf_query": 0.70, "vague": 0.30}
    method, scores = embedding_router._select_score_view(
        centroid_scores,
        {"db_query": 0.60, "pdf_query": 0.95, "vague": 0.20},
        prototype_enabled=False,
    )

    assert method == "centroid"
    assert scores == centroid_scores


def test_classifier_uses_nearest_prototype_without_an_llm_call():
    class _FakeModel:
        def encode(self, values, normalize_embeddings=True):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    previous = {
        "model": embedding_router._model,
        "centroids": embedding_router._centroids,
        "prototypes": embedding_router._prototype_vectors,
        "ready": embedding_router._ready,
        "enabled": config.EMBEDDING_ROUTER_PROTOTYPE_ENABLED,
    }
    try:
        embedding_router._model = _FakeModel()
        embedding_router._centroids = {
            "db_query": np.array([0.82, 0.0], dtype=np.float32),
            "pdf_query": np.array([0.80, 0.0], dtype=np.float32),
            "vague": np.array([0.20, 0.0], dtype=np.float32),
        }
        embedding_router._prototype_vectors = {
            "db_query": np.array([[0.70, 0.0]], dtype=np.float32),
            "pdf_query": np.array([[0.90, 0.0]], dtype=np.float32),
            "vague": np.array([[0.20, 0.0]], dtype=np.float32),
        }
        embedding_router._ready = True
        config.EMBEDDING_ROUTER_PROTOTYPE_ENABLED = True

        intent, confidence, scores = embedding_router.classify_with_scores(
            "a semantically procedural request"
        )

        assert intent == "pdf_query"
        assert confidence == scores["pdf_query"]
        assert abs(confidence - 0.90) < 1e-6
    finally:
        embedding_router._model = previous["model"]
        embedding_router._centroids = previous["centroids"]
        embedding_router._prototype_vectors = previous["prototypes"]
        embedding_router._ready = previous["ready"]
        config.EMBEDDING_ROUTER_PROTOTYPE_ENABLED = previous["enabled"]
