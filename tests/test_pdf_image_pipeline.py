from types import SimpleNamespace

from index_pdf import _content_addressed_image_name, _image_quality_metrics
from pipeline.pdf_rag import (
    PDFRAGService,
    _image_has_reliable_quality,
    _image_matches_module,
    _public_image_path,
)


def _image_doc(
    content: str,
    *,
    module: str = "Sales Return",
    page: int = 40,
    ocr: str = "",
    quality: float = 0.9,
):
    return SimpleNamespace(
        page_content=content,
        metadata={
            "type": "image_caption",
            "page": page,
            "section": "sales return",
            "module_title": module,
            "topic": "guide",
            "image_path": f"../Images/chatbotimages/{page}.png",
            "image_hash": content,
            "image_width": 1280,
            "image_height": 720,
            "image_ocr": ocr,
            "image_context": content,
            "image_quality_score": quality,
            "image_page_coverage": 0.55,
            "image_metadata_version": 3,
        },
    )


def _text_doc(module: str, content: str = ""):
    return SimpleNamespace(
        page_content=content or module,
        metadata={"type": "text", "module_title": module, "section": module.lower()},
    )


def test_indexed_image_path_is_exposed_through_api_route():
    assert _public_image_path(
        "../Images/chatbotimages/image with spaces.jpg"
    ) == "/pdf-images/image%20with%20spaces.jpg"


class _SemanticEmbedding:
    """Small deterministic embedding fixture for image-ranking behavior."""

    @staticmethod
    def embed_documents(texts):
        vectors = []
        for text in texts:
            lowered = text.lower()
            if "customer address" in lowered or "unrelated visual" in lowered:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([1.0, 0.0])
        return vectors


def _service_with_catalog(*docs):
    service = object.__new__(PDFRAGService)
    all_docs = list(docs)
    service._vector_store = SimpleNamespace(
        embedding_function=_SemanticEmbedding(),
        docstore=SimpleNamespace(_dict={str(index): doc for index, doc in enumerate(all_docs)}),
    )
    service._module_title_inventory = None
    return service


def test_quality_filter_rejects_tiny_pdf_resources_and_accepts_screenshot():
    tiny = _image_quality_metrics(14, 49, 600, 800, 14 * 49)
    screenshot = _image_quality_metrics(1280, 720, 600, 800, 600 * 500)

    assert tiny["eligible"] is False
    assert screenshot["eligible"] is True
    assert screenshot["score"] > tiny["score"]


def test_content_addressed_name_is_stable_and_preserves_supported_format():
    image_hash = "a" * 64

    assert _content_addressed_image_name(image_hash, "jpeg") == f"image_{image_hash}.jpg"
    assert _content_addressed_image_name(image_hash, "jpg") == f"image_{image_hash}.jpg"


def test_runtime_requires_versioned_quality_metadata():
    assert _image_has_reliable_quality(_image_doc("sales return form")) is True
    assert _image_has_reliable_quality(SimpleNamespace(metadata={})) is False


def test_module_match_does_not_accept_empty_unverified_metadata():
    unverified = SimpleNamespace(metadata={"image_ocr": "", "image_context": ""})
    visible_match = SimpleNamespace(metadata={"image_ocr": "Delivery Note Entry"})

    assert _image_matches_module(unverified, "Delivery Note") is False
    assert _image_matches_module(visible_match, "Delivery Note") is True


def test_semantic_ranking_selects_relevant_screenshot_not_first_candidate():
    wrong = _image_doc("unrelated visual customer address", page=40)
    correct = _image_doc("sales return trading invoice workflow", page=41)
    evidence = _text_doc("Sales Return", "Use Trading Invoice to copy invoice details")
    service = _service_with_catalog(evidence)

    ranked = service._rank_relevant_images(
        [wrong, correct],
        "How do I create a sales return from a trading invoice?",
        [evidence],
        "Sales Return",
        {
            "target": "Sales Return",
            "source": "Trading Invoice",
            "button": "Trading Invoice",
        },
        {40, 41},
        "guide",
    )

    assert ranked == [correct]


def test_visible_module_conflict_is_rejected_dynamically_from_catalog():
    sales_return = _text_doc("Sales Return")
    tax_master = _text_doc("Tax Master")
    conflicting = _image_doc(
        "tax setup screen",
        module="Sales Return",
        ocr="Tax Master Tax Percentage Save",
    )
    service = _service_with_catalog(sales_return, tax_master)

    assert service._image_conflicts_with_module(conflicting, "Sales Return") is True


def test_low_semantic_confidence_returns_no_image():
    unrelated = _image_doc("unrelated visual customer address")
    evidence = _text_doc("Sales Return", "Trading invoice workflow")
    service = _service_with_catalog(evidence)

    ranked = service._rank_relevant_images(
        [unrelated],
        "How do I create a sales return?",
        [evidence],
        "Sales Return",
        None,
        {40},
        "guide",
    )

    assert ranked == []
