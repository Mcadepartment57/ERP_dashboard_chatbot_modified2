import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory import query_learning_store


class QueryLearningLazyTests(unittest.TestCase):
    def test_constructor_does_not_initialize_embeddings(self):
        calls = []
        with tempfile.TemporaryDirectory() as directory:
            verified_file = Path(directory) / "verified_queries.jsonl"
            with patch.object(
                query_learning_store,
                "_VERIFIED_QUERIES_FILE",
                str(verified_file),
            ), patch.object(
                query_learning_store.QueryLearningStore,
                "_initialize_embedding_backend",
                lambda instance: calls.append(instance._embedding_model_name),
            ):
                store = query_learning_store.QueryLearningStore("shared-model")

                self.assertEqual(calls, [])
                store._ensure_embeddings()
                store._ensure_embeddings()
                self.assertEqual(calls, ["shared-model"])


if __name__ == "__main__":
    unittest.main()
