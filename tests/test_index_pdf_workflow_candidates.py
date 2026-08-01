from types import SimpleNamespace

from index_pdf import (
    _section_owned_by_module,
    _select_workflow_candidates,
    _workflow_analysis_windows,
    build_ui_element_documents,
    split_page_by_module_markers,
    validate_module_boundaries,
)


class _FakeExtractor:
    @staticmethod
    def has_cached_result(text, _module_title, _section):
        return text.startswith("cached")


class _FakeEmbeddings:
    @staticmethod
    def embed_documents(texts):
        vectors = []
        for text in texts:
            is_workflow = (
                "strong" in text
                or "Instructions for creating" in text
                or "source business document" in text
            )
            vectors.append([1.0, 0.0] if is_workflow else [0.0, 1.0])
        return vectors


def _doc(text):
    return SimpleNamespace(
        page_content=text,
        metadata={"module_title": "Target Document", "section": "target"},
    )


def test_module_marker_repairs_unrelated_inherited_section():
    assert _section_owned_by_module("sales return", "TAX") == "tax"


def test_module_marker_preserves_related_family_section():
    assert (
        _section_owned_by_module("quotation", "QUOTATION CREATION")
        == "quotation"
    )


def test_cached_workflow_windows_are_kept_outside_external_candidate_limit():
    docs = [
        _doc("cached workflow evidence"),
        _doc("strong uncached workflow evidence"),
        _doc("weak unrelated documentation"),
    ]

    selected = _select_workflow_candidates(
        docs,
        _FakeEmbeddings(),
        extractor=_FakeExtractor(),
        candidate_limit=1,
    )

    assert [window[3] for window in selected] == [
        "cached workflow evidence",
        "strong uncached workflow evidence",
    ]


def test_markdown_headings_isolate_multiple_workflows_in_one_document():
    document = _doc(
        "## Create Target From Source A\n"
        "Select Source A and continue.\n\n"
        "## Create Target From Source B\n"
        "Select Source B and continue."
    )

    windows = _workflow_analysis_windows([document])

    assert len(windows) == 2
    assert "Source A" in windows[0][3]
    assert "Source B" not in windows[0][3]
    assert "Source B" in windows[1][3]


def test_indexer_creates_module_scoped_ui_element_children():
    source = SimpleNamespace(
        page_content=(
            "- **Job Type:** Classifies the work for the quotation.\n"
            "- **Site Location:** Records the selected site's location."
        ),
        metadata={
            "source": "manual.pdf",
            "type": "text",
            "page": 12,
            "pages": [12],
            "module_title": "QUOTATION CREATION",
            "section": "quotation",
            "subsection": "quotation - header",
            "topic": "header",
            "parent_id": "quotation-parent",
            "chunk_id": "quotation-parent:0",
        },
    )

    children = build_ui_element_documents([source])

    assert [child.metadata["entity_name"] for child in children] == [
        "Job Type",
        "Site Location",
    ]
    assert all(
        child.metadata["module_title"] == "QUOTATION CREATION"
        and child.metadata["knowledge_unit"] == "ui_element"
        and child.metadata["source_parent_id"] == "quotation-parent"
        for child in children
    )


def test_indexer_creates_children_from_plain_definition_lines():
    source = SimpleNamespace(
        page_content=(
            "[MODULE: MANUAL INVOICE | SECTION: HEADER | TOPIC: FIELD DESCRIPTION]\n"
            "Purpose: The module-level purpose is documentation metadata.\n"
            "Discount With NetTotal: Applies the overall discount against Net Total.\n"
            "Invoice No: Captures the manual invoice number."
        ),
        metadata={
            "source": "manual.pdf",
            "type": "text",
            "page": 210,
            "pages": [210],
            "module_title": "MANUAL INVOICE",
            "section": "manual invoice",
            "subsection": "manual invoice - header",
            "topic": "header",
            "parent_id": "manual-invoice-parent",
            "chunk_id": "manual-invoice-parent:0",
        },
    )

    children = build_ui_element_documents([source])

    assert [child.metadata["entity_name"] for child in children] == [
        "Discount With NetTotal",
        "Invoice No",
    ]
    assert all(
        child.metadata["module_title"] == "MANUAL INVOICE"
        and child.metadata["knowledge_unit"] == "ui_element"
        for child in children
    )


def test_module_marker_splits_previous_page_tail_from_new_module():
    text = (
        "PREVIOUS REPORT - Step 8: Review totals.\n\n"
        "**NEW REPORT**\n\n"
        "**[MODULE: NEW REPORT | SECTION: OVERVIEW | TOPIC: OVERVIEW]**\n"
        "The new report shows its own records."
    )

    assert split_page_by_module_markers(text, "PREVIOUS REPORT") == [
        ("PREVIOUS REPORT - Step 8: Review totals.", "PREVIOUS REPORT"),
        (
            "**NEW REPORT**\n\n"
            "**[MODULE: NEW REPORT | SECTION: OVERVIEW | TOPIC: OVERVIEW]**\n"
            "The new report shows its own records.",
            "NEW REPORT",
        ),
    ]


def test_module_marker_keeps_continuation_steps_before_next_module():
    text = (
        "CURRENT REPORT - Step 7: Open the selected record.\n\n"
        "**NEXT REPORT**\n\n"
        "**[MODULE: NEXT REPORT | SECTION: OVERVIEW | TOPIC: OVERVIEW]**\n"
        "The next report begins here."
    )

    segments = split_page_by_module_markers(text, "CURRENT REPORT")

    assert segments[0][1] == "CURRENT REPORT"
    assert "Step 7" in segments[0][0]
    assert segments[1][1] == "NEXT REPORT"


def test_module_boundary_validation_rejects_conflicting_marker():
    document = SimpleNamespace(
        page_content="[MODULE: ANOTHER REPORT | SECTION: OVERVIEW]",
        metadata={"type": "text", "page": 10, "module_title": "CURRENT REPORT"},
    )

    try:
        validate_module_boundaries([document])
    except ValueError as error:
        assert "contaminated index" in str(error)
    else:
        raise AssertionError("Expected conflicting module marker to fail validation")
