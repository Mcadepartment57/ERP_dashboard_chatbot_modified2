"""
Offline PDF indexing script.

Extracts text from MB-SalesModule.pdf, optionally enriches PDF images,
detects ERP module sections automatically, chunks text, builds a FAISS index,
and saves it to pdf_storage/faiss_index/.

Run once:
    python index_pdf.py
"""

import os
import io
import re
import math
import time
import hashlib
import shutil
import subprocess
import tempfile
import threading
import uuid
import fitz
import pymupdf4llm

# Dynamic heading fallback: matches ALL-CAPS lines ending in common ERP suffixes
_DYNAMIC_HEADING_RE = re.compile(
    r'^[A-Z][A-Z\s\/\-]{4,}'
    r'(?:REPORT|SUMMARY|MASTER|INVOICE|NOTE|VOUCHER|ORDER|LIST|REGISTER|LEDGER|STATEMENT|AGING|ANALYSIS|ENTRY|TRANSFER|ADJUSTMENT)\s*$'
)
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document as LangChainDocument
from langchain.text_splitter import (
    MarkdownHeaderTextSplitter,
    MarkdownTextSplitter,
    RecursiveCharacterTextSplitter,
)

from pipeline.workflow_metadata import (
    deserialize_workflow_routes,
    merge_workflow_routes,
    render_workflow_document,
    SemanticWorkflowExtractor,
    serialize_workflow_routes,
    workflow_route_key,
    WorkflowExtractionError,
)
from pipeline.document_elements import (
    element_name_key,
    extract_documented_ui_elements,
    render_ui_element_fact,
    serialize_element_names,
)


# ---------------------------------------------------
# Configuration
# ---------------------------------------------------

PDF_PATH = "MB-SalesModule-RAG-Optimized(final).pdf"

from dotenv import load_dotenv
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _project_relative_path(env_name: str, default_path: str) -> str:
    configured = os.getenv(env_name, default_path)
    configured = os.path.expandvars(os.path.expanduser(configured))
    if os.path.isabs(configured):
        return os.path.normpath(configured)
    return os.path.normpath(os.path.join(BASE_DIR, configured))


IMAGE_STORAGE_DIR = _project_relative_path("PDF_IMAGES_DIR", os.path.join("Images", "chatbotimages"))
FAISS_STORAGE_DIR = os.path.join("pdf_storage", "faiss_index")

EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


def _env_flag(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() not in {"0", "false", "no", "off"}


INDEX_IMAGES = _env_flag("PDF_INDEX_IMAGES", "false")
ENABLE_IMAGE_CAPTIONS = os.getenv("PDF_ENABLE_IMAGE_CAPTIONS", "true").lower() not in {"0", "false", "no", "off"}
REUSE_IMAGE_CAPTIONS = os.getenv("PDF_REUSE_IMAGE_CAPTIONS", "true").lower() not in {"0", "false", "no", "off"}
SEMANTIC_WORKFLOW_EXTRACTION = os.getenv("PDF_SEMANTIC_WORKFLOW_EXTRACTION", "false").lower() not in {"0", "false", "no", "off"}
WORKFLOW_CACHE_PATH = os.path.join("pdf_storage", "workflow_metadata_cache.json")
WORKFLOW_MIN_CONFIDENCE = float(os.getenv("PDF_WORKFLOW_MIN_CONFIDENCE", "0.75"))
WORKFLOW_ANALYSIS_WINDOW = int(os.getenv("PDF_WORKFLOW_ANALYSIS_WINDOW", "6000"))
WORKFLOW_ANALYSIS_OVERLAP = int(os.getenv("PDF_WORKFLOW_ANALYSIS_OVERLAP", "600"))
WORKFLOW_CANDIDATE_LIMIT = int(os.getenv("PDF_WORKFLOW_CANDIDATE_LIMIT", "30"))
WORKFLOW_TOKENS_PER_MINUTE = int(os.getenv("PDF_WORKFLOW_TOKENS_PER_MINUTE", "8000"))
WORKFLOW_MAX_OUTPUT_TOKENS = int(os.getenv("PDF_WORKFLOW_MAX_OUTPUT_TOKENS", "1800"))
IMAGE_PUBLIC_PREFIX = os.getenv("PDF_IMAGE_PUBLIC_PREFIX", "../Images/chatbotimages").replace("\\", "/").rstrip("/")
IMAGE_METADATA_VERSION = 3
TESSERACT_CMD = os.getenv("PDF_TESSERACT_CMD", "").strip() or shutil.which("tesseract")

# Generic screenshot-quality controls. These evaluate intrinsic image and page-layout
# properties only; they do not contain ERP module, workflow, or button names.
IMAGE_MIN_PIXEL_AREA = int(os.getenv("PDF_IMAGE_MIN_PIXEL_AREA", "20000"))
IMAGE_MIN_EDGE = int(os.getenv("PDF_IMAGE_MIN_EDGE", "64"))
IMAGE_MIN_PAGE_COVERAGE = float(os.getenv("PDF_IMAGE_MIN_PAGE_COVERAGE", "0.01"))
IMAGE_MAX_ASPECT_RATIO = float(os.getenv("PDF_IMAGE_MAX_ASPECT_RATIO", "12"))
IMAGE_MIN_QUALITY_SCORE = float(os.getenv("PDF_IMAGE_MIN_QUALITY_SCORE", "0.30"))
IMAGE_CONTEXT_BLOCK_LIMIT = int(os.getenv("PDF_IMAGE_CONTEXT_BLOCK_LIMIT", "4"))

LARGE_SECTION_CHUNK_SIZE = 1500
LARGE_SECTION_CHUNK_OVERLAP = 200
MAX_SINGLE_CHUNK_SIZE = 2000  # sections smaller than this stay as one chunk

if INDEX_IMAGES:
    os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)

os.makedirs(os.path.dirname(FAISS_STORAGE_DIR), exist_ok=True)


# ---------------------------------------------------
# Known ERP section names (longest first for greedy match)
# ---------------------------------------------------

KNOWN_SECTIONS = [
    # Longest / most-specific first for greedy matching
    "CUSTOMER ACCOUNTING INVOICE SUMMARY",
    "CUSTOMER ACCOUNTING INVOICE REPORT",
    "CUSTOMER SALES REPORT",
    "CUSTOMER SALES SUMMARY",
    "CUSTOMER BALANCE REPORT",
    "CUSTOMER BALANCE SUMMARY",
    "CUSTOMER AGING REPORT",
    "CUSTOMER AGING SUMMARY",
    "CUSTOMER LEDGER REPORT",
    "CUSTOMER LEDGER SUMMARY",
    "CUSTOMER STATEMENT REPORT",
    "CUSTOMER STATEMENT SUMMARY",
    "SALES ANALYSIS REPORT",
    "SALES ANALYSIS SUMMARY",
    "SALES REGISTER REPORT",
    "SALES REGISTER SUMMARY",
    "ITEM WISE SALES REPORT",
    "ITEM WISE SALES SUMMARY",
    "SALESMAN WISE SALES REPORT",
    "SALESMAN WISE SALES SUMMARY",
    "QUOTATION STATUS SUMMARY",
    "QUOTATION STATUS REPORT",
    "REQUEST FOR QUOTATION",
    "QUOTATION INQUIRY",
    "QUOTATION ENTRY",
    "PURCHASE ORDER",
    "SALES INVOICE",
    "SALES ORDER",
    "SALES RETURN",
    "DELIVERY NOTE",
    "DELIVERY REPORT",
    "CREDIT NOTE",
    "DEBIT NOTE",
    "GOODS RECEIVED NOTE",
    "PAYMENT VOUCHER",
    "RECEIPT VOUCHER",
    "JOURNAL VOUCHER",
    "STOCK TRANSFER",
    "STOCK ADJUSTMENT",
    "STOCK REPORT",
    "STOCK SUMMARY",
    "PROFORMA INVOICE",
    "CUSTOMER MASTER",
    "ITEM MASTER",
    "SALESMAN MASTER",
    "PRICE LIST",
    "TAX MASTER",
    "HSN/SAC REPORT",
    # Legacy short/generic entries — must stay LAST
    "QUOTATION",
    "ENQUIRY",
    "RECEIVING",
    "INVOICE",
    "ORDER",
]

# ---------------------------------------------------
# Section Detection
# ---------------------------------------------------

_MODULE_TAG_RE = re.compile(r"\[MODULE:\s*([^\]|]+)", re.IGNORECASE)


def extract_module_title(text: str) -> str:
    """Read the precise parent title emitted by the document preparation step."""
    match = _MODULE_TAG_RE.search(text or "")
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else ""


def _module_marker_boundary(text: str, marker_start: int, module_title: str) -> int:
    """Include a matching display heading immediately before its module marker."""
    marker_line_start = text.rfind("\n", 0, marker_start) + 1
    prefix = text[:marker_line_start]
    previous_line_end = len(prefix.rstrip("\r\n"))
    if not previous_line_end:
        return marker_line_start
    previous_line_start = prefix.rfind("\n", 0, previous_line_end) + 1
    previous_line = prefix[previous_line_start:previous_line_end].strip()
    heading = previous_line.strip("#*_` ").strip()
    if _module_title_key(heading) == _module_title_key(module_title):
        return previous_line_start
    return marker_line_start


def _module_title_key(title: str) -> str:
    """Return a stable comparison key for structural module labels."""
    return " ".join(str(title or "").casefold().split())


def _section_owned_by_module(section: str, module_title: str) -> str:
    """Keep a detected section only when it belongs to the marked module."""
    section_key = _module_title_key(section)
    module_key = _module_title_key(module_title)
    if not module_key or module_key == "general":
        return section or "general"
    if not section_key or section_key == "general":
        return module_key
    if set(section_key.split()) & set(module_key.split()):
        return section
    return module_key


def split_page_by_module_markers(text: str, inherited_module_title: str) -> list[tuple[str, str]]:
    """Split one extracted page into module-pure structural segments."""
    content = str(text or "")
    markers = []
    for match in _MODULE_TAG_RE.finditer(content):
        title = re.sub(r"\s+", " ", match.group(1)).strip()
        if not title:
            continue
        boundary = _module_marker_boundary(content, match.start(), title)
        markers.append((boundary, title))

    if not markers:
        return [(content, inherited_module_title)] if content.strip() else []

    segments = []
    cursor = 0
    active_title = inherited_module_title
    for boundary, title in markers:
        if boundary > cursor:
            segment = content[cursor:boundary].strip()
            if segment:
                segments.append((segment, active_title))
        cursor = boundary
        active_title = title

    trailing = content[cursor:].strip()
    if trailing:
        segments.append((trailing, active_title))
    return segments

def detect_section(text: str) -> tuple:
    """
    Detect module section by scanning lines for known ALL-CAPS ERP headings.

    Returns (section_name, is_late) where:
    - section_name: the detected heading in lowercase, or "" if none found
    - is_late: True if the heading appears in the bottom 30% of the page.
              When late, the page's main content belongs to the PREVIOUS section;
              the heading only starts the new section for subsequent pages.
    """
    lines = text.split("\n")
    non_empty = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]

    if not non_empty:
        return ("", False)

    total_lines = len(non_empty)
    late_threshold = int(total_lines * 0.7)  # bottom 30%

    for idx, (line_num, stripped) in enumerate(non_empty):
        # Clean line: remove numbering, bullets, extra punctuation
        cleaned = re.sub(r'^[\d\.\)\-\s]+', '', stripped).strip()
        upper = cleaned.upper()

        # Exact match first (most reliable)
        for known in KNOWN_SECTIONS:
            if known == upper:
                is_late = idx >= late_threshold
                return (known.lower(), is_late)

        # Partial match: line contains the known heading as a distinct phrase
        # Only for short lines (likely headings, not body text)
        if len(cleaned) <= 60:
            for known in KNOWN_SECTIONS:
                if known in upper and len(known) >= 5:
                    # Verify it's a heading-like line (mostly uppercase or title case)
                    alpha_chars = [c for c in cleaned if c.isalpha()]
                    if alpha_chars:
                        upper_ratio = sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)
                        if upper_ratio >= 0.6:
                            is_late = idx >= late_threshold
                            return (known.lower(), is_late)

    # Dynamic fallback: match ALL-CAPS lines with common ERP suffixes
    for idx, (line_num, stripped) in enumerate(non_empty):
        cleaned = re.sub(r'^[\d\.\)\-\s]+', '', stripped).strip()
        if len(cleaned) >= 8 and _DYNAMIC_HEADING_RE.match(cleaned):
            is_late = idx >= late_threshold
            return (cleaned.lower(), is_late)

    return ("", False)


# ---------------------------------------------------
# Subsection Detection
# ---------------------------------------------------

def detect_subsection(text: str, section: str) -> str:
    """
    Detect finer-grained sub-topic headings within a page.
    Only matches lines that LOOK like headings (short, standalone, heading-style).
    Returns e.g. 'quotation - header section' or just the section if none found.
    """
    lines = text.split("\n")
    last_sub = None

    # Known sub-heading phrases — only match when the line IS the heading,
    # not when it appears inside a body-text sentence.
    known_sub_patterns = [
        "step-by-step guide", "step-by-step user guide",
        "header section", "entry table", "detail table", "item table",
        "line items", "footer", "term & condition", "terms & conditions",
        "quotation summary", "invoice summary", "order summary",
        "overview", "summary",
    ]

    for line in lines:
        stripped = line.strip()
        if not stripped or len(stripped) < 4:
            continue

        # Skip lines that are clearly body text (too long or start with bullets)
        if len(stripped) > 80:
            continue
        if stripped.startswith(('\uf0b7', 'o ', '- ', '* ', '\u2022')):
            continue

        lower = stripped.lower()

        # Match known sub-heading only if the line is SHORT and heading-like
        # (the keyword should be the primary content, not buried in a sentence)
        if len(stripped) <= 60:
            for sub in known_sub_patterns:
                if sub in lower:
                    # Verify line is heading-like: keyword covers most of the line
                    # or line has few extra words beyond the keyword
                    word_count = len(stripped.split())
                    if word_count <= 8:
                        last_sub = lower
                        break

        # Title Case lines that are short (likely headings, not body text)
        # e.g. "Header Section", "Quotation Entry Table"
        if not last_sub or last_sub != lower:
            if (len(stripped) <= 50
                    and re.match(r'^[A-Z][a-z]+(?:[\s&\-]+[A-Z][a-z]+){1,5}\s*$', stripped)):
                last_sub = lower
            # ALL-CAPS sub-headings (but not known main sections)
            elif (len(stripped) <= 60
                    and re.match(r'^[A-Z][A-Z\s\-]{5,}$', stripped)
                    and stripped.upper() not in KNOWN_SECTIONS):
                last_sub = lower
            # "Step N:" pattern — common in user guides
            elif re.match(r'^Step\s+\d+', stripped, re.IGNORECASE) and len(stripped) <= 60:
                last_sub = lower

    if last_sub and section and section != "general":
        return f"{section} - {last_sub}"
    elif last_sub:
        return last_sub
    return section


def detect_topic(subsection: str, text: str) -> str:
    """
    Classify a page into a high-level topic category for metadata filtering.
    Returns one of: 'guide', 'summary', 'header', 'footer', 'entry-table',
    'terms', 'overview', or 'general'.
    """
    lower = subsection.lower() if subsection else ""
    text_lower = text.lower()

    # Check subsection heading first (most reliable)
    if any(kw in lower for kw in ("step-by-step", "step 1", "step 2", "guide", "procedure")):
        return "guide"
    if any(kw in lower for kw in ("summary", "report")):
        return "summary"
    if "header section" in lower or "header" == lower.split(" - ")[-1].strip():
        return "header"
    if "footer" in lower:
        return "footer"
    if any(kw in lower for kw in ("entry table", "detail table", "item table", "line items")):
        return "entry-table"
    if any(kw in lower for kw in ("term & condition", "terms & conditions", "terms")):
        return "terms"
    if "overview" in lower:
        return "overview"

    # Fallback: scan page text for strong signals
    if re.search(r'step[\s\-]*by[\s\-]*step|step\s+\d+', text_lower):
        return "guide"
    if "summary" in text_lower[:200]:
        return "summary"

    return "general"


# ---------------------------------------------------
# Phase 3a: Step Extraction
# ---------------------------------------------------

STEP_PATTERN = re.compile(r'(?:Step\s*(\d+)|^\s*(\d+)[\.\)])', re.IGNORECASE | re.MULTILINE)


def extract_steps(text: str) -> list:
    """
    Extract numbered steps from text.
    Handles: "Step 1:", "Step 1 -", "1.", "1)" formats.
    Returns: [{"step_number": int, "step_title": str, "step_text": str}]
    Empty list for non-step pages.
    """
    matches = list(STEP_PATTERN.finditer(text))
    if not matches:
        return []

    steps = []
    for i, match in enumerate(matches):
        step_num = int(match.group(1) or match.group(2))

        # Extract the step title (rest of the line)
        line_start = match.start()
        line_end = text.find("\n", match.end())
        if line_end == -1:
            line_end = len(text)
        step_title = text[match.end():line_end].strip().lstrip(":- ")

        # Step text goes until the next step match or end of text
        text_start = line_end + 1
        if i + 1 < len(matches):
            text_end = matches[i + 1].start()
        else:
            text_end = len(text)
        step_text = text[text_start:text_end].strip()

        steps.append({
            "step_number": step_num,
            "step_title": step_title,
            "step_text": step_text,
        })

    return steps


def split_by_steps(text: str, steps: list, max_size: int = 1200) -> list:
    """
    Phase 3b: Split text by step boundaries, grouping consecutive steps
    into chunks respecting max_size limits.
    Returns list of (chunk_text, step_numbers) tuples.
    """
    if not steps:
        return [(text, [])]

    chunks = []
    current_text = ""
    current_steps = []

    for step in steps:
        step_content = f"Step {step['step_number']}"
        if step["step_title"]:
            step_content += f": {step['step_title']}"
        step_content += f"\n{step['step_text']}"

        if current_text and len(current_text) + len(step_content) > max_size:
            # Flush current chunk
            chunks.append((current_text.strip(), current_steps))
            current_text = step_content
            current_steps = [step["step_number"]]
        else:
            current_text += ("\n\n" if current_text else "") + step_content
            current_steps.append(step["step_number"])

    if current_text.strip():
        chunks.append((current_text.strip(), current_steps))

    return chunks


# ---------------------------------------------------
# Section-Aware Page Grouping
# ---------------------------------------------------

def group_pages_into_sections(text_docs):
    """
    Group consecutive pages with the same (section, topic) into single documents.
    This keeps multi-page guides/sections intact instead of splitting them arbitrarily.
    """
    if not text_docs:
        return []

    groups = []
    current_text = text_docs[0].page_content
    current_section = text_docs[0].metadata.get("section", "general")
    current_module_title = text_docs[0].metadata.get("module_title", current_section)
    current_subsection = detect_subsection(current_text, current_section)
    current_topic = detect_topic(current_subsection, current_text)
    current_pages = [text_docs[0].metadata.get("page", 0)]
    current_source = text_docs[0].metadata.get("source", "")

    for doc in text_docs[1:]:
        section = doc.metadata.get("section", "general")
        module_title = doc.metadata.get("module_title", section)
        text = doc.page_content
        subsection = detect_subsection(text, section)
        topic = detect_topic(subsection, text)
        page = doc.metadata.get("page", 0)

        # Merge condition: same section AND compatible topic.
        # A "general" page continues the previous group (it's a continuation
        # page without its own heading — e.g. Steps 4-6 without "Step-by-Step" title).
        # Also merge if topics match exactly.
        #
        # Guide-related topics (guide, header, footer, entry-table) MUST also
        # merge together: a step-by-step guide spans multiple pages where the
        # continuation pages often get annotated as 'header' or 'entry-table'
        # (because those are the last visible subheadings on those pages).
        # Without this rule, Steps 4-6 would be stored as a separate doc and
        # missed by FAISS similarity search when querying for step-by-step guides.
        _GUIDE_RELATED = {"guide", "header", "footer", "entry-table"}
        same_section = section == current_section
        same_module = module_title == current_module_title
        compatible_topic = (
            topic == current_topic
            or topic == "general"  # continuation page absorbs into current group
            or current_topic == "general"  # current group is generic, adopt new topic
            or (topic in _GUIDE_RELATED and current_topic in _GUIDE_RELATED)  # guide continuation
        )

        if same_section and same_module and compatible_topic:
            # Same section, compatible topic — append to current group
            current_text += "\n\n" + text
            current_pages.append(page)
            # Keep the more specific subsection
            if subsection and subsection != section:
                current_subsection = subsection
            # Adopt the more specific topic
            if current_topic == "general" and topic != "general":
                current_topic = topic
        else:
            # Different section or topic — flush current group
            groups.append(LangChainDocument(
                page_content=current_text,
                metadata={
                    "source": current_source,
                    "type": "text",
                    "page": current_pages[0],
                    "pages": current_pages,
                    "section": current_section,
                    "module_title": current_module_title,
                    "subsection": current_subsection,
                    "topic": current_topic,
                },
            ))
            current_text = text
            current_section = section
            current_module_title = module_title
            current_subsection = subsection
            current_topic = topic
            current_pages = [page]

    # Flush last group
    groups.append(LangChainDocument(
        page_content=current_text,
        metadata={
            "source": current_source,
            "type": "text",
            "page": current_pages[0],
            "pages": current_pages,
            "section": current_section,
            "module_title": current_module_title,
            "subsection": current_subsection,
            "topic": current_topic,
        },
    ))

    print(f"Grouped {len(text_docs)} pages into {len(groups)} section groups")
    return groups


def _stable_parent_id(metadata: dict, segment_index: int) -> str:
    pages = metadata.get("pages") or [metadata.get("page", 0)]
    identity = "|".join((
        str(metadata.get("source", "")),
        str(metadata.get("module_title", "")),
        str(metadata.get("section", "")),
        ",".join(str(page) for page in pages),
        str(segment_index),
    ))
    return hashlib.sha1(identity.encode("utf-8")).hexdigest()[:16]


def build_ui_element_documents(source_docs):
    """Create small field/control children linked to their source sections."""
    element_docs = []
    seen = set()
    for source_doc in source_docs:
        metadata = source_doc.metadata
        if (
            metadata.get("type") == "image_caption"
            or metadata.get("semantic_workflow")
            or metadata.get("knowledge_unit") == "ui_element"
        ):
            continue

        module_title = metadata.get(
            "module_title",
            metadata.get("section", "general"),
        )
        for fact_index, fact in enumerate(
            extract_documented_ui_elements(source_doc.page_content)
        ):
            identity = (
                element_name_key(module_title),
                element_name_key(fact.get("canonical_name")),
                element_name_key(fact.get("description")),
            )
            if not all(identity) or identity in seen:
                continue
            seen.add(identity)

            source_parent_id = str(
                metadata.get("parent_id")
                or metadata.get("chunk_id")
                or _stable_parent_id(metadata, fact_index)
            )
            fact_identity = "|".join((
                source_parent_id,
                str(metadata.get("page", "")),
                fact["canonical_name"],
                fact["description"],
            ))
            fact_id = "ui-" + hashlib.sha1(
                fact_identity.encode("utf-8")
            ).hexdigest()[:16]

            element_docs.append(LangChainDocument(
                page_content=render_ui_element_fact(fact),
                metadata={
                    "source": metadata.get("source", ""),
                    "type": "text",
                    "page": metadata.get("page", 0),
                    "pages": metadata.get("pages")
                    or [metadata.get("page", 0)],
                    "section": metadata.get("section", "general"),
                    "module_title": module_title,
                    "subsection": metadata.get("subsection", ""),
                    "topic": metadata.get("topic", "general"),
                    "parent_id": fact_id,
                    "source_parent_id": source_parent_id,
                    "source_parent_chunk_id": metadata.get("chunk_id", ""),
                    "chunk_index": 0,
                    "total_chunks": 1,
                    "chunk_id": f"{fact_id}:0",
                    "step_numbers": [],
                    "has_steps": False,
                    "knowledge_unit": "ui_element",
                    "entity_type": fact.get("entity_type", "ui_element"),
                    "entity_name": fact["canonical_name"],
                    "entity_names": serialize_element_names(
                        fact.get("aliases", [])
                    ),
                    "entity_description": fact["description"],
                },
            ))

    print(
        "Structured UI-element children created: "
        f"{len(element_docs)} from {len(source_docs)} source chunks"
    )
    return element_docs


def _workflow_analysis_windows(grouped_docs):
    windows = []
    window_size = max(1000, WORKFLOW_ANALYSIS_WINDOW)
    overlap = max(0, min(WORKFLOW_ANALYSIS_OVERLAP, window_size - 1))
    step = window_size - overlap
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "heading_1"),
            ("##", "heading_2"),
            ("###", "heading_3"),
        ],
        strip_headers=False,
    )
    for group_index, doc in enumerate(grouped_docs):
        text = doc.page_content
        window_index = 0
        try:
            structural_segments = [
                segment.page_content
                for segment in header_splitter.split_text(text)
                if segment.page_content.strip()
            ]
        except Exception:
            structural_segments = []
        if not structural_segments:
            structural_segments = [text]

        for segment in structural_segments:
            if len(segment) <= window_size:
                windows.append((group_index, window_index, doc, segment))
                window_index += 1
                continue
            for start in range(0, len(segment), step):
                window_text = segment[start:start + window_size]
                if not window_text.strip():
                    continue
                windows.append((group_index, window_index, doc, window_text))
                window_index += 1
                if start + window_size >= len(segment):
                    break
    return windows


def _select_workflow_candidates(
    grouped_docs,
    embeddings,
    extractor=None,
    candidate_limit=None,
):
    """Keep cached windows and semantically limit only external extraction calls."""
    windows = _workflow_analysis_windows(grouped_docs)
    limit = WORKFLOW_CANDIDATE_LIMIT if candidate_limit is None else max(0, int(candidate_limit))

    cached_windows = []
    uncached_windows = []
    for window in windows:
        _group_index, _window_index, doc, window_text = window
        metadata = doc.metadata
        module_title = metadata.get("module_title", metadata.get("section", "general"))
        section = metadata.get("section", "general")
        if extractor and extractor.has_cached_result(window_text, module_title, section):
            cached_windows.append(window)
        else:
            uncached_windows.append(window)

    if len(uncached_windows) <= limit:
        return windows

    if limit == 0:
        selected = cached_windows
        selected.sort(key=lambda item: (item[0], item[1]))
        return selected

    reference_texts = [
        "Instructions for creating or populating one business transaction document "
        "by selecting an existing different transaction document.",
        "A source business document is chosen and its data is copied into a target "
        "business document through an ordered workflow.",
    ]
    reference_vectors = embeddings.embed_documents(reference_texts)
    document_vectors = embeddings.embed_documents([window[3] for window in uncached_windows])

    ranked = []
    for index, vector in enumerate(document_vectors):
        score = max(
            sum(left * right for left, right in zip(vector, reference_vector))
            for reference_vector in reference_vectors
        )
        ranked.append((score, index))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = cached_windows + [
        uncached_windows[index] for _score, index in ranked[:limit]
    ]
    selected.sort(key=lambda item: (item[0], item[1]))
    print(
        f"Local semantic workflow prefilter: selected {len(selected)}/{len(windows)} "
        f"analysis windows ({len(cached_windows)} cached, "
        f"{min(limit, len(uncached_windows))} external candidates)"
    , flush=True)
    return selected


def add_semantic_workflow_documents(grouped_docs, embeddings):
    """Keep source sections intact and add isolated, model-extracted workflow parents."""
    prepared_docs = []
    for doc in grouped_docs:
        metadata = {
            **doc.metadata,
            "parent_id": _stable_parent_id(doc.metadata, 0),
            "workflow_routes": "[]",
            "has_workflow": False,
        }
        prepared_docs.append(LangChainDocument(
            page_content=doc.page_content,
            metadata=metadata,
        ))

    if not SEMANTIC_WORKFLOW_EXTRACTION:
        print("Semantic workflow extraction disabled; indexing source sections only")
        return prepared_docs

    from config import LLM_MODEL
    from utils.llm_client import create_llm_client

    progress_context = {
        "candidate": 0,
        "candidate_total": 0,
        "external": 0,
        "external_total": 0,
    }

    def report_extractor_progress(event: str, details: dict) -> None:
        context = progress_context
        prefix = (
            f"Workflow LLM [candidate {context['candidate']}/{context['candidate_total']}"
        )
        if context["external_total"]:
            prefix += f" | external {context['external']}/{context['external_total']}"
        prefix += "]"
        detail_text = " ".join(
            f"{key}={value!r}" for key, value in sorted(details.items())
        )
        print(f"{prefix} {event}: {detail_text}".rstrip(), flush=True)

    extractor = SemanticWorkflowExtractor(
        client=create_llm_client(timeout=60.0, max_retries=0),
        model=os.getenv("PDF_WORKFLOW_MODEL", LLM_MODEL),
        cache_path=WORKFLOW_CACHE_PATH,
        minimum_confidence=WORKFLOW_MIN_CONFIDENCE,
        tokens_per_minute=WORKFLOW_TOKENS_PER_MINUTE,
        max_output_tokens=WORKFLOW_MAX_OUTPUT_TOKENS,
        progress_callback=report_extractor_progress,
    )
    extracted_by_route = {}
    candidates = _select_workflow_candidates(grouped_docs, embeddings, extractor=extractor)
    cache_flags = []
    for _group_index, _window_index, doc, window_text in candidates:
        metadata = doc.metadata
        module_title = metadata.get("module_title", metadata.get("section", "general"))
        section = metadata.get("section", "general")
        cache_flags.append(extractor.has_cached_result(window_text, module_title, section))

    external_total = sum(not is_cached for is_cached in cache_flags)
    progress_context["candidate_total"] = len(candidates)
    progress_context["external_total"] = external_total
    print(
        "Semantic workflow extraction queue: "
        f"{len(candidates)} selected windows, "
        f"{len(candidates) - external_total} cached, {external_total} external",
        flush=True,
    )

    extraction_started = time.monotonic()
    external_position = 0
    for candidate_index, (group_index, window_index, doc, window_text) in enumerate(candidates):
        metadata = doc.metadata
        module_title = metadata.get("module_title", metadata.get("section", "general"))
        section = metadata.get("section", "general")
        is_cached = cache_flags[candidate_index]
        if not is_cached:
            external_position += 1
        progress_context.update({
            "candidate": candidate_index + 1,
            "external": external_position,
        })
        pages = metadata.get("pages") or [metadata.get("page", 0)]
        source_label = "CACHE" if is_cached else "EXTERNAL"
        candidate_started = time.monotonic()
        print(
            f"Workflow candidate {candidate_index + 1}/{len(candidates)} START "
            f"source={source_label} external={external_position}/{external_total} "
            f"module={module_title!r} section={section!r} pages={pages} "
            f"window={window_index + 1} chars={len(window_text)}",
            flush=True,
        )
        try:
            routes = extractor.extract(window_text, module_title, section)
        except WorkflowExtractionError as exc:
            print(
                f"Workflow candidate {candidate_index + 1}/{len(candidates)} FAILED "
                f"source={source_label} external={external_position}/{external_total} "
                f"module={module_title!r} elapsed={time.monotonic() - candidate_started:.1f}s: {exc}",
                flush=True,
            )
            continue

        stats = extractor.stats
        print(
            f"Workflow candidate {candidate_index + 1}/{len(candidates)} DONE "
            f"source={source_label} external={external_position}/{external_total} "
            f"routes={len(routes)} elapsed={time.monotonic() - candidate_started:.1f}s "
            f"total_elapsed={time.monotonic() - extraction_started:.1f}s "
            f"requests={stats.requests} cache_hits={stats.cache_hits} failures={stats.failures}",
            flush=True,
        )

        for route in routes:
            key = workflow_route_key(route)
            existing = extracted_by_route.get(key)
            if existing:
                merged = merge_workflow_routes(existing[0], route)
                if merged == existing[0]:
                    continue
                route = merged
            extracted_by_route[key] = (route, metadata, window_index)

    workflow_docs = []
    for route_index, (_key, (route, metadata, window_index)) in enumerate(
        sorted(extracted_by_route.items()), 1,
    ):
        section = metadata.get("section", "general")
        route_metadata = {
            **metadata,
            "type": "text",
            "topic": "guide",
            "subsection": f"{section} - semantic workflow",
            "parent_id": _stable_parent_id(metadata, route_index),
            "workflow_routes": serialize_workflow_routes([route]),
            "has_workflow": True,
            "workflow_route_id": route.get("route_id", ""),
            "workflow_target": route.get("target", ""),
            "workflow_source": route.get("source", ""),
            "workflow_button": route.get("button", ""),
            "workflow_action": route.get("action", ""),
            "workflow_confidence": route.get("confidence", 0.0),
            "semantic_workflow": True,
            "workflow_window": window_index,
        }
        workflow_docs.append(LangChainDocument(
            page_content=render_workflow_document(route),
            metadata=route_metadata,
        ))

    stats = extractor.stats
    print(
        "Semantic workflow extraction: "
        f"{len(workflow_docs)} workflow parents, {stats.requests} model requests, "
        f"{stats.cache_hits} cache hits, {stats.failures} failures"
    , flush=True)
    return prepared_docs + workflow_docs


# ---------------------------------------------------
# Extract PDF Content
# ---------------------------------------------------

def _load_existing_image_captions() -> dict[str, dict]:
    """Reuse version-compatible image enrichment from the previous local index."""
    if not REUSE_IMAGE_CAPTIONS:
        return {}
    index_pickle = os.path.join(FAISS_STORAGE_DIR, "index.pkl")
    if not os.path.exists(index_pickle):
        return {}
    try:
        import pickle
        with open(index_pickle, "rb") as handle:
            docstore, _index_map = pickle.load(handle)
        captions = {}
        for stored_doc in docstore._dict.values():
            if stored_doc.metadata.get("type") != "image_caption":
                continue
            if stored_doc.metadata.get("image_metadata_version") != IMAGE_METADATA_VERSION:
                continue
            image_hash = str(stored_doc.metadata.get("image_hash") or "")
            image_path = str(stored_doc.metadata.get("image_path") or "")
            cached = {
                "caption": stored_doc.page_content,
                "ocr": str(stored_doc.metadata.get("image_ocr") or ""),
                "description": str(stored_doc.metadata.get("image_description") or ""),
            }
            if image_hash:
                captions[image_hash] = cached
            if image_path:
                captions[image_path.replace("\\", "/")] = cached
                captions[os.path.basename(image_path)] = cached
        return captions
    except Exception as exc:
        print(f"Existing image captions could not be reused: {exc}")
        return {}


def _extract_image_ocr(image_bytes: bytes, extension: str) -> str:
    """Extract visible image text locally when Tesseract is available."""
    if not TESSERACT_CMD:
        return ""
    suffix = f".{str(extension or 'png').lstrip('.')}"
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(image_bytes)
            temp_path = temp_file.name
        completed = subprocess.run(
            [TESSERACT_CMD, temp_path, "stdout", "--psm", "11"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if completed.returncode != 0:
            return ""
        return " ".join(completed.stdout.split())[:2000]
    except (OSError, subprocess.SubprocessError):
        return ""
    finally:
        if temp_path:
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _largest_image_rect(page, xref: int):
    """Return the largest visible placement for an embedded image resource."""
    try:
        rects = [rect for rect in page.get_image_rects(xref) if rect and not rect.is_empty]
    except (RuntimeError, ValueError):
        rects = []
    return max(rects, key=lambda rect: rect.get_area()) if rects else None


def _image_quality_metrics(
    width: int,
    height: int,
    page_width: float,
    page_height: float,
    placement_area: float,
) -> dict:
    """Score whether an embedded object is large enough to be a useful screenshot."""
    pixel_area = max(int(width), 0) * max(int(height), 0)
    short_edge = min(max(int(width), 0), max(int(height), 0))
    long_edge = max(max(int(width), 0), max(int(height), 0))
    aspect_ratio = long_edge / max(short_edge, 1)
    page_area = max(float(page_width) * float(page_height), 1.0)
    page_coverage = max(float(placement_area), 0.0) / page_area

    pixel_score = min(1.0, math.sqrt(pixel_area) / 512.0)
    edge_score = min(1.0, short_edge / 180.0)
    coverage_score = min(1.0, page_coverage / 0.12)
    if aspect_ratio <= 4.0:
        aspect_score = 1.0
    else:
        aspect_score = max(
            0.0,
            1.0 - ((aspect_ratio - 4.0) / max(IMAGE_MAX_ASPECT_RATIO - 4.0, 1.0)),
        )

    quality_score = (
        0.25 * pixel_score
        + 0.20 * edge_score
        + 0.40 * coverage_score
        + 0.15 * aspect_score
    )
    eligible = bool(
        pixel_area >= IMAGE_MIN_PIXEL_AREA
        and short_edge >= IMAGE_MIN_EDGE
        and aspect_ratio <= IMAGE_MAX_ASPECT_RATIO
        and page_coverage >= IMAGE_MIN_PAGE_COVERAGE
        and quality_score >= IMAGE_MIN_QUALITY_SCORE
    )
    return {
        "eligible": eligible,
        "score": round(quality_score, 6),
        "pixel_area": pixel_area,
        "page_coverage": round(page_coverage, 6),
        "aspect_ratio": round(aspect_ratio, 6),
    }


def _rect_distance(left, right) -> float:
    """Euclidean gap between two rectangles; overlapping rectangles have distance zero."""
    horizontal_gap = max(left.x0 - right.x1, right.x0 - left.x1, 0.0)
    vertical_gap = max(left.y0 - right.y1, right.y0 - left.y1, 0.0)
    return math.hypot(horizontal_gap, vertical_gap)


def _nearest_image_context(page, image_rect, fallback_text: str) -> str:
    """Collect nearby PDF text blocks so an image is indexed with its local context."""
    if image_rect is None:
        return " ".join((fallback_text or "").split()[:120])

    candidates = []
    try:
        blocks = page.get_text("blocks")
    except (RuntimeError, ValueError):
        blocks = []
    for block in blocks:
        if len(block) < 7 or int(block[6]) != 0:
            continue
        text = " ".join(str(block[4] or "").split())
        if not text:
            continue
        block_rect = fitz.Rect(block[:4])
        candidates.append((_rect_distance(image_rect, block_rect), block_rect.y0, block_rect.x0, text))

    nearest = sorted(candidates)[:max(IMAGE_CONTEXT_BLOCK_LIMIT, 1)]
    nearest.sort(key=lambda item: (item[1], item[2]))
    context = " ".join(item[3] for item in nearest)
    return context[:2000] or " ".join((fallback_text or "").split()[:120])


def _content_addressed_image_name(image_hash: str, extension: str) -> str:
    """Create an immutable browser path for image bytes, independent of PDF page order."""
    normalized_extension = str(extension or "png").lower().lstrip(".")
    if normalized_extension == "jpeg":
        normalized_extension = "jpg"
    if normalized_extension not in {"png", "jpg", "webp", "gif", "bmp", "tif", "tiff"}:
        normalized_extension = "png"
    return f"image_{image_hash}.{normalized_extension}"

def extract_text_and_images(pdf_path: str):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found at {pdf_path}")

    processor = None
    model = None
    caption_model_attempted = False
    existing_captions = (
        _load_existing_image_captions()
        if INDEX_IMAGES and REUSE_IMAGE_CAPTIONS
        else {}
    )
    if not INDEX_IMAGES:
        print("PDF image indexing disabled (PDF_INDEX_IMAGES=false)")
    elif existing_captions:
        print(f"Reusing captions from the existing index ({len(existing_captions) // 2} images)")
    elif not ENABLE_IMAGE_CAPTIONS:
        print("BLIP image captioning disabled; images will still be extracted with page context")

    documents = []
    image_ocr_cache = {}

    doc = fitz.open(pdf_path)

    # Extract markdown per page for better table/structure preservation
    print("Extracting markdown with pymupdf4llm...")
    try:
        md_pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
        print(f"Markdown extraction successful: {len(md_pages)} pages")
    except Exception as e:
        print(f"pymupdf4llm markdown extraction failed ({e}), falling back to plain text")
        md_pages = None

    # Carry-forward: if a page has no heading, it inherits from the previous page
    current_section = "general"
    current_module_title = "general"

    for page_num in range(len(doc)):

        page = doc.load_page(page_num)

        # Use plain text for section detection (ALL-CAPS detection works better on plain text)
        plain_text = page.get_text("text")

        # Use markdown text for content (preserves tables, formatting, bullets)
        if md_pages and page_num < len(md_pages):
            page_text = md_pages[page_num].get("text", plain_text) if isinstance(md_pages[page_num], dict) else plain_text
        else:
            page_text = plain_text

        detected, is_late = detect_section(plain_text)
        if detected and not is_late:
            # Heading found early on the page → this page belongs to the new section
            current_section = detected
        elif detected and is_late:
            # Heading found late (bottom 30%) → page content belongs to CURRENT section,
            # but update carry-forward for the NEXT page
            pass  # section stays as current_section for THIS page
            # We'll update current_section AFTER assigning metadata below

        section = current_section
        # NOW update carry-forward if heading was late
        if detected and is_late:
            current_section = detected

        # -------------------------
        # Add page text document (RAW — no prefix yet, enriched post-chunking)
        # -------------------------

        inherited_title = current_module_title if current_module_title != "general" else section
        page_segments = split_page_by_module_markers(page_text, inherited_title)
        dominant_module_title = inherited_title
        if page_segments:
            dominant_module_title = max(page_segments, key=lambda item: len(item[0]))[1]

        for segment_text, segment_module_title in page_segments:
            module_title = segment_module_title or inherited_title
            current_module_title = module_title
            segment_section = _section_owned_by_module(
                section,
                module_title,
            )
            print(
                f"Processing page {page_num+1} | section: {segment_section} | "
                f"module: {module_title}"
            )
            documents.append(
                LangChainDocument(
                    page_content=segment_text,
                    metadata={
                        "source": pdf_path,
                        "type": "text",
                        "page": page_num + 1,
                        "section": segment_section,
                        "module_title": module_title,
                    },
                )
            )

        # Images without a more precise local caption inherit the module that
        # owns most of the page's text rather than an arbitrary boundary marker.
        module_title = dominant_module_title

        # -------------------------
        # Process Images
        # -------------------------

        if not INDEX_IMAGES:
            continue

        from PIL import Image

        image_list = page.get_images(full=True)

        print(f"Images found: {len(image_list)}")

        for img_index, img in enumerate(image_list):

            try:

                xref = img[0]

                base_image = doc.extract_image(xref)

                image_bytes = base_image["image"]
                image_hash = hashlib.sha256(image_bytes).hexdigest()

                pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                image_width, image_height = pil_image.size

                image_rect = _largest_image_rect(page, xref)
                placement_area = image_rect.get_area() if image_rect else 0.0
                quality = _image_quality_metrics(
                    image_width,
                    image_height,
                    page.rect.width,
                    page.rect.height,
                    placement_area,
                )
                if not quality["eligible"]:
                    print(
                        "Image skipped (non-content object): "
                        f"page={page_num+1} index={img_index+1} "
                        f"size={image_width}x{image_height} "
                        f"coverage={quality['page_coverage']:.4f} "
                        f"quality={quality['score']:.3f}"
                    )
                    continue

                image_filename = _content_addressed_image_name(
                    image_hash, base_image.get("ext", "png")
                )
                image_path = os.path.join(IMAGE_STORAGE_DIR, image_filename)
                if not os.path.exists(image_path):
                    with open(image_path, "wb") as f:
                        f.write(image_bytes)

                public_image_path = f"{IMAGE_PUBLIC_PREFIX}/{image_filename}"
                snippet = _nearest_image_context(page, image_rect, page_text)
                existing_image_data = (
                    existing_captions.get(image_hash)
                    or existing_captions.get(public_image_path)
                    or existing_captions.get(image_filename)
                )
                if existing_image_data:
                    ocr_text = existing_image_data.get("ocr", "")
                    image_ocr_cache[image_hash] = ocr_text
                    caption = existing_image_data.get("description", "")
                    if not caption:
                        caption = (
                            f"Visible screen text: {ocr_text}"
                            if ocr_text else f"ERP screen image from module {module_title}"
                        )
                    caption_source = "existing index"
                else:
                    ocr_text = image_ocr_cache.get(image_hash)
                    if ocr_text is None:
                        ocr_text = _extract_image_ocr(image_bytes, base_image.get("ext", "png"))
                        image_ocr_cache[image_hash] = ocr_text

                    if not ocr_text and ENABLE_IMAGE_CAPTIONS and not caption_model_attempted:
                        caption_model_attempted = True
                        print("Loading BLIP image captioning model for new images...")
                        try:
                            from transformers import BlipForConditionalGeneration, BlipProcessor
                            processor = BlipProcessor.from_pretrained(
                                "Salesforce/blip-image-captioning-base", local_files_only=True,
                            )
                            model = BlipForConditionalGeneration.from_pretrained(
                                "Salesforce/blip-image-captioning-base", local_files_only=True,
                            )
                        except Exception as e:
                            print(
                                "BLIP image captioning unavailable; extracting images "
                                f"with page context only: {e}"
                            )

                    if ocr_text:
                        caption = f"Visible screen text: {ocr_text}"
                        caption_source = "local OCR"
                    elif processor is not None and model is not None:
                        inputs = processor(pil_image, return_tensors="pt")
                        out = model.generate(**inputs)
                        caption = processor.decode(out[0], skip_special_tokens=True)
                        caption_source = "BLIP"
                    else:
                        caption = f"ERP screen image from module {module_title}"
                        caption_source = "page context"

                caption_text = (
                    f"Image from page {page_num+1}: {caption}. "
                    f"Nearby context: {snippet}"
                )

                image_subsection = detect_subsection(page_text, section)
                image_topic = detect_topic(image_subsection, page_text)

                documents.append(
                    LangChainDocument(
                        page_content=caption_text,
                        metadata={
                            "source": pdf_path,
                            "type": "image_caption",
                            "page": page_num + 1,
                            "section": section,
                            "module_title": module_title,
                            "subsection": image_subsection,
                            "topic": image_topic,
                            "image_path": public_image_path,
                            "image_hash": image_hash,
                            "image_width": image_width,
                            "image_height": image_height,
                            "image_ocr": ocr_text,
                            "image_description": caption,
                            "image_context": snippet,
                            "image_bbox": (
                                [round(value, 3) for value in image_rect]
                                if image_rect else []
                            ),
                            "image_page_coverage": quality["page_coverage"],
                            "image_aspect_ratio": quality["aspect_ratio"],
                            "image_quality_score": quality["score"],
                            "image_metadata_version": IMAGE_METADATA_VERSION,
                        },
                    )
                )

                print(f"Image extracted ({caption_source}): {image_filename} -> {image_path}")

            except Exception as e:

                print(
                    f"Image processing failed on page {page_num+1} index {img_index+1}: {e}"
                )

    doc.close()

    return documents


# ---------------------------------------------------
# Post-chunk enrichment: detect topic PER CHUNK, add prefix
# ---------------------------------------------------

def enrich_chunks(chunks):
    """
    After chunking, detect subsection and topic from each chunk's OWN content.
    If the chunk already has a specific topic/subsection from section grouping
    (e.g. "guide"), preserve it — only override for chunks that are still "general".
    Then prepend a module/topic prefix so embeddings capture the context.
    """
    topic_counts = {}
    for chunk in chunks:
        if chunk.metadata.get("type") == "image_caption":
            continue

        section = chunk.metadata.get("section", "general")
        module_title = chunk.metadata.get("module_title", section)
        content = chunk.page_content
        existing_topic = chunk.metadata.get("topic", "")
        existing_subsection = chunk.metadata.get("subsection", "")

        # Detect subsection and topic from THIS chunk's content
        detected_subsection = detect_subsection(content, section)
        detected_topic = detect_topic(detected_subsection, content)

        # Preserve group-level topic if already specific (e.g. "guide"),
        # only use per-chunk detection if group had no specific topic
        if existing_topic and existing_topic != "general":
            topic = existing_topic
        else:
            topic = detected_topic

        if existing_subsection and existing_subsection != section:
            subsection = existing_subsection
        else:
            subsection = detected_subsection

        # Update metadata
        chunk.metadata["subsection"] = subsection
        chunk.metadata["topic"] = topic

        workflow_routes = deserialize_workflow_routes(chunk.metadata.get("workflow_routes"))
        chunk.metadata["workflow_routes"] = serialize_workflow_routes(workflow_routes)
        chunk.metadata["has_workflow"] = bool(workflow_routes)
        if workflow_routes:
            primary = workflow_routes[0]
            chunk.metadata["workflow_target"] = primary.get("target", "")
            chunk.metadata["workflow_source"] = primary.get("source", "")
            chunk.metadata["workflow_button"] = primary.get("button", "")
            chunk.metadata["workflow_action"] = primary.get("action", "")

        # Phase 3c: Detect steps in this chunk if not already set
        step_numbers = chunk.metadata.get("step_numbers")
        if step_numbers is None:
            detected_steps = extract_steps(content)
            step_numbers = [s["step_number"] for s in detected_steps]
            chunk.metadata["step_numbers"] = step_numbers
            chunk.metadata["has_steps"] = bool(step_numbers)

        # Prepend enrichment prefix so embeddings capture module context
        prefix = f"[Module: {module_title}] [Topic: {topic}]"
        if subsection and subsection != section:
            prefix += f" [Subsection: {subsection}]"
        if workflow_routes:
            primary = workflow_routes[0]
            prefix += (
                f" [Workflow: {primary.get('target', module_title)} "
                f"from {primary.get('source', '')}]"
            )
        if step_numbers:
            if len(step_numbers) == 1:
                prefix += f" [Step: {step_numbers[0]}]"
            else:
                prefix += f" [Steps: {step_numbers[0]}-{step_numbers[-1]}]"
        chunk.page_content = f"{prefix}\n{content}"

        topic_counts[topic] = topic_counts.get(topic, 0) + 1

    print(f"Topic distribution across chunks: {topic_counts}")
    return chunks


def validate_module_boundaries(chunks) -> None:
    """Reject text chunks containing structural markers for another module."""
    conflicts = []
    for chunk in chunks:
        if chunk.metadata.get("type") == "image_caption":
            continue
        expected = _module_title_key(chunk.metadata.get("module_title", ""))
        embedded = {
            _module_title_key(match.group(1))
            for match in _MODULE_TAG_RE.finditer(chunk.page_content or "")
            if _module_title_key(match.group(1))
        }
        unexpected = sorted(title for title in embedded if title != expected)
        if unexpected:
            conflicts.append({
                "page": chunk.metadata.get("page"),
                "module": chunk.metadata.get("module_title"),
                "unexpected": unexpected,
            })

    if conflicts:
        preview = conflicts[:5]
        raise ValueError(
            "Module-boundary validation failed; refusing to build a contaminated index: "
            f"{preview}"
        )


# ---------------------------------------------------
# Build FAISS Index
# ---------------------------------------------------

def build_index():

    print(f"Extracting content from {PDF_PATH}")

    documents = extract_text_and_images(PDF_PATH)

    if not documents:
        raise ValueError("No documents extracted from PDF.")

    print(f"Total raw documents: {len(documents)}")

    # -------------------------------------
    # Separate text and image documents
    # -------------------------------------

    text_docs = [d for d in documents if d.metadata.get("type") != "image_caption"]
    image_docs = [d for d in documents if d.metadata.get("type") == "image_caption"]

    print(f"Text pages: {len(text_docs)}, Image captions: {len(image_docs)}")

    # -------------------------------------
    # Group consecutive pages by (section, topic)
    # -------------------------------------

    grouped_docs = group_pages_into_sections(text_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )
    grouped_docs = add_semantic_workflow_documents(grouped_docs, embeddings)

    # -------------------------------------
    # Conditional chunking: keep small sections intact,
    # split large ones with bigger chunk size
    # -------------------------------------

    splitter = MarkdownTextSplitter(
        chunk_size=LARGE_SECTION_CHUNK_SIZE,
        chunk_overlap=LARGE_SECTION_CHUNK_OVERLAP,
    )

    final_docs = []
    step_split_count = 0
    for doc in grouped_docs:
        doc_topic = doc.metadata.get("topic", "general")

        # Phase 3b: For guide-topic sections, try step-aware chunking first
        if doc_topic in ("guide", "general") and len(doc.page_content) > MAX_SINGLE_CHUNK_SIZE:
            steps = extract_steps(doc.page_content)
            if steps:
                step_chunks = split_by_steps(doc.page_content, steps, max_size=LARGE_SECTION_CHUNK_SIZE)
                for i, (chunk_text, step_nums) in enumerate(step_chunks):
                    chunk_doc = LangChainDocument(
                        page_content=chunk_text,
                        metadata={
                            **doc.metadata,
                            "chunk_index": i,
                            "total_chunks": len(step_chunks),
                            "chunk_id": f"{doc.metadata.get('parent_id', 'parent')}:{i}",
                            "step_numbers": step_nums,
                            "has_steps": True,
                        },
                    )
                    final_docs.append(chunk_doc)
                step_split_count += 1
                continue

        # Fallback: existing RecursiveCharacterTextSplitter
        if len(doc.page_content) > MAX_SINGLE_CHUNK_SIZE:
            sub_chunks = splitter.split_documents([doc])
            for i, chunk in enumerate(sub_chunks):
                chunk.metadata["chunk_index"] = i
                chunk.metadata["total_chunks"] = len(sub_chunks)
                chunk.metadata["chunk_id"] = f"{chunk.metadata.get('parent_id', 'parent')}:{i}"
                chunk.metadata["step_numbers"] = []
                chunk.metadata["has_steps"] = False
            final_docs.extend(sub_chunks)
        else:
            doc.metadata["chunk_index"] = 0
            doc.metadata["total_chunks"] = 1
            doc.metadata["chunk_id"] = f"{doc.metadata.get('parent_id', 'parent')}:0"
            doc.metadata["step_numbers"] = []
            doc.metadata["has_steps"] = False
            final_docs.append(doc)

    print(f"Step-aware splits: {step_split_count} sections")

    element_docs = build_ui_element_documents(final_docs)
    if INDEX_IMAGES:
        split_docs = final_docs + element_docs + image_docs
    else:
        split_docs = final_docs + element_docs

    print(f"Total chunks after section-aware splitting: {len(split_docs)}")

    # -------------------------------------
    # Enrich chunks: detect topic per chunk, add prefix
    # -------------------------------------

    split_docs = enrich_chunks(split_docs)

    print("Chunks enriched with per-chunk topic detection")
    validate_module_boundaries(split_docs)
    print("Module-boundary validation passed")

    # -------------------------------------
    # Create embeddings
    # -------------------------------------

    print("Building FAISS index...")

    vector_store = FAISS.from_documents(split_docs, embeddings)

    vector_store.save_local(FAISS_STORAGE_DIR)

    print(f"FAISS index saved at {FAISS_STORAGE_DIR}")

    # -------------------------------------
    # Build BM25 index for hybrid search
    # -------------------------------------

    try:
        import pickle
        from langchain_community.retrievers import BM25Retriever

        bm25_retriever = BM25Retriever.from_documents(split_docs, k=20)
        bm25_path = os.path.join(FAISS_STORAGE_DIR, "bm25_retriever.pkl")
        with open(bm25_path, "wb") as f:
            pickle.dump(bm25_retriever, f)
        print(f"BM25 index saved at {bm25_path}")
    except Exception as e:
        print(f"BM25 index creation failed (non-critical): {e}")


# ---------------------------------------------------
# Main
# ---------------------------------------------------

def _configure_index_usage_tracking():
    """Charge external indexing-model usage to the configured quota row."""
    from db import usage_limit_repository
    import config
    from utils.token_tracker import (
        get_query_token_data,
        reset_query_tokens,
        set_query_charge_callback,
        set_query_metadata,
    )

    request_id = f"index-pdf-{uuid.uuid4().hex}"
    actor_user_id = os.getenv("INDEXING_ACTOR_USER_ID", "index_pdf").strip()
    company_id = usage_limit_repository.get_company_code()
    quota_user_id = (
        actor_user_id if config.QUOTA_SCOPE == "user" else ""
    )
    reset_query_tokens()
    set_query_metadata(
        request_id=request_id,
        provider=config.LLM_PROVIDER,
        model=os.getenv("PDF_WORKFLOW_MODEL", config.LLM_MODEL),
        company_id=company_id,
        user_id=actor_user_id,
    )

    if not company_id:
        print(
            "Workflow LLM usage tracking warning: company code could not be "
            "resolved, so tblusage_limit cannot be updated.",
            flush=True,
        )
        return lambda: None

    charged_tokens = 0
    charge_lock = threading.Lock()

    def charge(new_tokens: int, query_total: int, caller: str) -> None:
        nonlocal charged_tokens
        if new_tokens <= 0:
            return
        with charge_lock:
            result = usage_limit_repository.add_usage(
                user_id=quota_user_id,
                tokens=new_tokens,
                company_id=company_id,
                provider=config.LLM_PROVIDER,
                model=os.getenv("PDF_WORKFLOW_MODEL", config.LLM_MODEL),
                request_id=request_id,
                actor_user_id=actor_user_id,
            )
            if result.get("recorded"):
                charged_tokens += new_tokens
            else:
                print(
                    "Workflow LLM usage tracking warning: "
                    f"{caller} consumed {new_tokens} tokens but the quota "
                    "row was not updated.",
                    flush=True,
                )

    set_query_charge_callback(charge)

    def finalize() -> None:
        nonlocal charged_tokens
        with charge_lock:
            total_tokens = get_query_token_data().get("total_tokens", 0)
            outstanding = max(0, total_tokens - charged_tokens)
            if outstanding:
                result = usage_limit_repository.add_usage(
                    user_id=quota_user_id,
                    tokens=outstanding,
                    company_id=company_id,
                    provider=config.LLM_PROVIDER,
                    model=os.getenv(
                        "PDF_WORKFLOW_MODEL",
                        config.LLM_MODEL,
                    ),
                    request_id=request_id,
                    actor_user_id=actor_user_id,
                )
                if result.get("recorded"):
                    charged_tokens += outstanding
            print(
                "Workflow LLM token usage: "
                f"tracked={total_tokens} stored={charged_tokens}",
                flush=True,
            )
        set_query_charge_callback(None)

    return finalize


if __name__ == "__main__":

    _finalize_index_usage = _configure_index_usage_tracking()
    try:

        build_index()

        print("PDF indexed successfully.")

    except Exception as e:

        print(f"PDF indexing failed: {e}")
    finally:
        _finalize_index_usage()
