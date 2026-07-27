import unittest
from unittest.mock import patch

import numpy as np
import sentence_transformers

from utils import model_runtime


class _FakeSentenceTransformer:
    constructed = 0

    def __init__(self, model_name, **kwargs):
        type(self).constructed += 1
        self.model_name = model_name

    def encode(self, texts, **kwargs):
        values = [texts] if isinstance(texts, str) else list(texts)
        return np.asarray(
            [[float(len(value)), float(index + 1)] for index, value in enumerate(values)],
            dtype=np.float32,
        )


class _FakeCrossEncoder:
    constructed = 0
    predict_calls = 0

    def __init__(self, model_name, **kwargs):
        type(self).constructed += 1

    def predict(self, pairs):
        type(self).predict_calls += 1
        return np.asarray([float(len(left) + len(right)) for left, right in pairs])


class ModelRuntimeTests(unittest.TestCase):
    def setUp(self):
        model_runtime._reset_for_tests()
        _FakeSentenceTransformer.constructed = 0
        _FakeCrossEncoder.constructed = 0
        _FakeCrossEncoder.predict_calls = 0
        self._patches = [
            patch.object(model_runtime, "_configure_torch_runtime", lambda: None),
            patch.object(
                sentence_transformers,
                "SentenceTransformer",
                _FakeSentenceTransformer,
            ),
            patch.object(sentence_transformers, "CrossEncoder", _FakeCrossEncoder),
        ]
        for active_patch in self._patches:
            active_patch.start()

    def tearDown(self):
        for active_patch in reversed(self._patches):
            active_patch.stop()
        model_runtime._reset_for_tests()

    def test_embedding_registry_constructs_one_model_per_name_and_device(self):
        first = model_runtime.get_sentence_transformer("shared-model", device="cpu")
        second = model_runtime.get_sentence_transformer("shared-model", device="cpu")

        self.assertIs(first, second)
        self.assertEqual(_FakeSentenceTransformer.constructed, 1)
        np.testing.assert_array_equal(
            first.encode(["invoice"]),
            np.asarray([[7.0, 1.0]], dtype=np.float32),
        )

    def test_langchain_adapter_preserves_managed_embedding_values(self):
        adapter = model_runtime.SharedLangChainEmbeddings(
            "shared-model",
            device="cpu",
        )

        self.assertEqual(adapter.embed_query("invoice"), [7.0, 1.0])
        self.assertEqual(
            adapter.embed_documents(["a", "abcd"]),
            [[1.0, 1.0], [4.0, 2.0]],
        )

    def test_reranker_is_constructed_only_on_first_score(self):
        reranker = model_runtime.get_lazy_cross_encoder("large-reranker", device="cpu")
        self.assertFalse(reranker.is_loaded)
        self.assertEqual(_FakeCrossEncoder.constructed, 0)

        scores = reranker.score([("question", "document")])

        self.assertTrue(reranker.is_loaded)
        self.assertEqual(_FakeCrossEncoder.constructed, 1)
        self.assertEqual(scores.tolist(), [16.0])

    def test_reranker_registry_reuses_lazy_instance(self):
        first = model_runtime.get_lazy_cross_encoder("large-reranker", device="cpu")
        second = model_runtime.get_lazy_cross_encoder("large-reranker", device="cpu")

        self.assertIs(first, second)
        self.assertEqual(_FakeCrossEncoder.constructed, 0)

    def test_reranker_cache_reuses_identical_query_chunk_pairs(self):
        reranker = model_runtime.get_lazy_cross_encoder(
            "large-reranker",
            device="cpu",
        )

        first = reranker.score([
            ("question", "document"),
            ("question", "document"),
        ])
        second = reranker.score([("question", "document")])

        self.assertEqual(first.tolist(), [16.0, 16.0])
        self.assertEqual(second.tolist(), [16.0])
        self.assertEqual(_FakeCrossEncoder.predict_calls, 1)

    def test_reranker_cache_is_bounded(self):
        with patch.object(model_runtime.config, "MODEL_RERANKER_CACHE_SIZE", 1):
            reranker = model_runtime.get_lazy_cross_encoder(
                "bounded-reranker",
                device="cpu",
            )
            reranker.score([("q1", "d1")])
            reranker.score([("q2", "d2")])
            reranker.score([("q1", "d1")])

        self.assertEqual(_FakeCrossEncoder.predict_calls, 3)

    def test_runtime_metrics_are_not_emitted_when_monitoring_is_disabled(self):
        with (
            patch.object(
                model_runtime.config,
                "MODEL_RUNTIME_MONITORING_ENABLED",
                False,
            ),
            patch.object(model_runtime, "log_json") as log_json,
        ):
            model_runtime.log_runtime_metrics(reason="periodic")

        log_json.assert_not_called()


if __name__ == "__main__":
    unittest.main()
