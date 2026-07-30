from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from db import usage_limit_repository
from pipeline.workflow_metadata import SemanticWorkflowExtractor


class _UsageCursor:
    def __init__(self, row):
        self._row = row

    def execute(self, *_args, **_kwargs):
        return self

    def fetchone(self):
        return self._row


def _cursor_factory(row):
    @contextmanager
    def get_cursor(*_args, **_kwargs):
        yield _UsageCursor(row)

    return get_cursor


class UsageAccountingTests(unittest.TestCase):
    def test_add_usage_acknowledges_committed_update(self):
        with (
            patch.object(
                usage_limit_repository,
                "_usage_limit_columns",
                return_value=set(),
            ),
            patch.object(
                usage_limit_repository,
                "get_cursor",
                _cursor_factory((10_000, 1_250)),
            ),
        ):
            result = usage_limit_repository.add_usage(
                user_id="",
                company_id="COMP-001",
                tokens=250,
            )

        self.assertEqual(
            result,
            {
                "remaining": 8_750,
                "blocked": False,
                "recorded": True,
            },
        )

    def test_add_usage_reports_unmatched_quota_row(self):
        with (
            patch.object(
                usage_limit_repository,
                "_usage_limit_columns",
                return_value=set(),
            ),
            patch.object(
                usage_limit_repository,
                "get_cursor",
                _cursor_factory(None),
            ),
        ):
            result = usage_limit_repository.add_usage(
                user_id="",
                company_id="COMP-001",
                tokens=250,
            )

        self.assertFalse(result["recorded"])
        self.assertIsNone(result["remaining"])

    def test_add_usage_acknowledges_unlimited_quota_row(self):
        with (
            patch.object(
                usage_limit_repository,
                "_usage_limit_columns",
                return_value=set(),
            ),
            patch.object(
                usage_limit_repository,
                "get_cursor",
                _cursor_factory((None, 1_250)),
            ),
        ):
            result = usage_limit_repository.add_usage(
                user_id="",
                company_id="COMP-001",
                tokens=250,
            )

        self.assertEqual(
            result,
            {
                "remaining": None,
                "blocked": False,
                "recorded": True,
            },
        )

    def test_workflow_extraction_reports_provider_usage(self):
        tracked = []
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"workflows":[]}')
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=12,
            ),
        )
        with TemporaryDirectory() as temporary_dir:
            extractor = SemanticWorkflowExtractor(
                client=object(),
                model="test-model",
                cache_path=str(
                    Path(temporary_dir) / "workflow-cache.json"
                ),
                max_retries=1,
            )
            with (
                patch.object(
                    extractor,
                    "_call_model",
                    return_value=response,
                ),
                patch(
                    "pipeline.workflow_metadata.track_response_usage",
                    side_effect=lambda resp, input_text, output_text, caller: (
                        tracked.append(
                            (resp, input_text, output_text, caller)
                        )
                    ),
                ),
            ):
                routes = extractor.extract(
                    "This section contains no document-copy workflow.",
                    "SALES INVOICE",
                    "overview",
                )

        self.assertEqual(routes, [])
        self.assertEqual(len(tracked), 1)
        self.assertIs(tracked[0][0], response)
        self.assertEqual(tracked[0][2], '{"workflows":[]}')
        self.assertEqual(
            tracked[0][3],
            "workflow_metadata_extraction",
        )


if __name__ == "__main__":
    unittest.main()
