"""
ERP Unified Application (FastAPI) — Dashboard + Chatbot
Serves both the dashboard API and the chatbot on the same port (5001).
Architecture: Quick Classify -> LLM Semantic Parse -> Deterministic Plan -> SQL AST Builder
LLM parses ALL data queries. Regex only handles greetings/farewells/non-ERP.
"""

import os
import re
import sys
import json
import xml.etree.ElementTree as ET
import time
import asyncio
import logging
import traceback
import threading
import uuid
from typing import Optional, Tuple
from datetime import datetime, timedelta

from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse, Response, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.encoders import jsonable_encoder
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from pydantic import BaseModel
# from groq import Groq  # commented out — switched to OpenRouter
from langsmith import traceable
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
import socketio
import pandas as pd
from utils.logger import log, log_json
from utils.llm_client import create_llm_client
from utils.prompt_contracts import create_short_chat_completion
from pipeline.error_mapper import format_pipeline_error
# -- Config --
from config import (
    LLM_MODEL, DOWNLOADS_DIR,
    LANGCHAIN_TRACING_V2, LANGCHAIN_API_KEY, LANGCHAIN_PROJECT,
    USAGE_RESET_SCHEDULE, QUOTA_MIN_BUFFER,
    PRODUCT_DRILLDOWN_THRESHOLD,
    USE_AGENT_GRAPH,
    AGENT_MODEL_MAIN, AGENT_MODEL_FAST,
    AGENT_MAX_REPLANS, AGENT_MAX_CORRECTIONS,
)

# -- Dashboard DB functions --
from database import (
    get_db_connection,
    close_db_connection,
    get_company_code,
    save_dashboard_settings,
    get_dashboard_settings,
    get_company_start_date,
    get_company_country,
    get_recent_activity,
    get_summary_metrics,
    get_pending_orders,
    get_returned_orders,
    get_total_customers,
    get_total_quotations,
    get_total_invoices,
    get_total_enquiries_detailed,
    get_top_customers,
    get_top_products,
    get_sales_card_details,
    get_inventory_shortfall,
    get_sales_trend_data,
    get_regions,
    get_sales_by_region,
    get_sales_funnel,
    get_sales_by_customer,
    get_sales_by_salesperson,
    get_sales_by_category,
    get_repeat_vs_new_sales,
    get_inventory_locations,
    get_inventory_summary,
    get_inventory_stock_by_category,
    get_inventory_top_value_products,
    get_inventory_fast_moving_items,
    get_inventory_value_trend,
    get_inventory_stock_in_out,
    get_inventory_aging,
    get_inventory_stock_value_by_location,
    get_inventory_card_details,
    get_purchase_summary,
    get_purchase_by_vendor,
    get_purchase_value_trend,
    get_purchase_by_category,
    get_purchase_received_products,
    get_purchase_value_by_location,
    get_purchase_payables_period_metric,
    get_purchase_ap_aging,
    get_purchase_recent_updates,
    get_purchase_exception_panels,
    get_purchase_outstanding_by_supplier,
    get_purchase_card_details,
)
from forecasting_service import forecast_with_model, simple_forecast, get_model_cache

# -- Pipeline modules --
from pipeline.preprocessor import QueryPreprocessor
from pipeline.intent_classifier import Intent, llm_intent_gate, classify_clarification_response
from pipeline.entity_extractor import EntityExtractor
from pipeline.executor import execute_sql
from pipeline.query_context import QueryContext, _format_date_range_label, _DATE_KEYWORD_TO_LABEL
from pipeline.clarification import (
    resolve_clarification, ClarificationRequest, ClarificationOption,
)
from pipeline.route_clarification import (
    assess_route_evidence,
    build_route_clarification,
    parse_route_choice,
)
from pipeline.source_route_adjudicator import adjudicate_source_route

# -- NL2SQL Pipeline (new) --
from schema.schema_registry import SchemaRegistry
from pipeline.example_store import ExampleStore
from pipeline.nl2sql_generator import NL2SQLGenerator
from pipeline.schema_linker import SchemaLinker as _NL2SQLSchemaLinker

# -- Memory --
from memory.session_manager import SessionManager
from memory.query_learning_store import QueryLearningStore

# -- Schema --
from schema.metadata_loader import load_metadata

# -- Utils --
from utils.excel_export import generate_excel_file
from utils.token_tracker import (
    reset_query_tokens,
    set_query_metadata,
    get_query_summary,
    get_query_token_data,
    set_query_charge_callback,
)
from utils.output_sanitizer import sanitize_text
from utils.model_runtime import start_runtime_monitor

# -- DB Persistence --
from db import chat_repository, usage_limit_repository
from db_pool import get_connection, get_cursor
import config


def _sanitize_outgoing_response(payload):
    """Scrub user-visible response text without changing the response shape."""
    if isinstance(payload, dict):
        for key in ("response", "question", "clarification_question", "message", "error"):
            if isinstance(payload.get(key), str):
                payload[key] = sanitize_text(payload[key])
        for key in ("followups", "hint_suggestions", "suggestions"):
            if isinstance(payload.get(key), list):
                payload[key] = [
                    sanitize_text(item) if isinstance(item, str) else item
                    for item in payload[key]
                ]
        options = payload.get("options")
        if isinstance(options, list):
            for option in options:
                if isinstance(option, dict) and isinstance(option.get("label"), str):
                    option["label"] = sanitize_text(option["label"])
        return payload
    return payload

# -- PDF RAG --
from pipeline.pdf_rag import (
    PDFRAGService,
    _detect_query_section_hint as _pdf_detect_query_section_hint,
    _normalize_module_section as _pdf_normalize_module_section,
)

# -- Pre-LLM relevance check --
_BROAD_ERP_TERMS = frozenset({
    "customer", "client", "invoice", "sales", "order", "balance",
    "payment", "receipt", "ledger", "collection", "product",
    "supplier", "stock", "receivable", "pending", "due",
    "outstanding", "top", "total", "show", "list", "data",
    "report", "salesman", "amount", "transaction", "history",
    "today", "month", "week", "year", "trend", "compare",
    "revenue", "earning", "profit", "tax", "vat", "discount",
    "quantity", "city", "address", "contact", "code", "name",
    "details", "summary", "all", "give", "find", "get",
    "who", "what", "when", "how", "which", "where",
})


def _looks_like_erp_query(query: str) -> bool:
    """
    Fast, zero-LLM heuristic: decide whether a query is worth sending to the LLM.
    """
    q = query.strip()
    if not q:
        return False

    q_lower = q.lower()
    if any(k in q_lower for k in _BROAD_ERP_TERMS):
        return True

    words = q.split()
    if len(words) >= 4:
        return True

    if any(c.isdigit() for c in q):
        return True

    if any(w[0].isupper() and len(w) >= 4 and w.isalpha() for w in words):
        return True

    return False


def _is_empty_parsed(parsed) -> bool:
    """Return True if the LLM extracted no meaningful signals from the query."""
    return (
        parsed.aggregation is None
        and not parsed.customer_refs
        and not parsed.product_refs
        and not parsed.salesman_refs
        and parsed.city_ref is None
        and parsed.date_keyword is None
        and parsed.date_from is None
        and not parsed.filters
        and not parsed.columns
        and not parsed.comparison_periods
        and parsed.rank_position is None
        and parsed.group_by is None
        and parsed.limit is None
        and parsed.sort is None
    )










def _is_pdf_followup(query: str, session, pdf_service=None) -> bool:
    """Signal-based detection of PDF follow-up queries.
    Works even if last_pdf_section is None — falls back to last_pdf_query presence."""
    # Must have SOME prior PDF context
    if not session.last_pdf_query and not session.last_pdf_section:
        return False
    q = query.lower()
    words = q.split()

    # A title resolved from the live documentation inventory makes this turn
    # self-contained. Pronouns in the same sentence refer locally to that title.
    explicit_module_title = None
    if pdf_service is not None:
        try:
            explicit_module_title = pdf_service.resolve_explicit_module_title(query)
        except Exception as exc:
            log.warning("PDF FOLLOWUP: dynamic module resolution failed: %s", exc)
    if explicit_module_title:
        log.info(
            "PDF FOLLOWUP SIGNAL: explicit module '%s' makes this a new PDF topic",
            explicit_module_title,
        )
        return False

    # Backward-compatible coarse section check for indexes without precise titles.
    current_section = _pdf_normalize_module_section(_pdf_detect_query_section_hint(query), query)
    previous_section = _pdf_normalize_module_section(session.last_pdf_section, session.last_pdf_query or "")
    if current_section and previous_section and current_section != previous_section:
        log.info(
            "PDF FOLLOWUP SIGNAL: explicit module shift %s -> %s; treating as new PDF topic",
            previous_section,
            current_section,
        )
        return False

    # Strong signals: anaphora / pronouns referencing prior answer
    if any(w in words for w in ["it", "its", "this", "that", "those",
                                 "same", "above", "previous", "these"]):
        return True
    # Medium signals: follow-up phrases
    if any(p in q for p in ["tell me more", "explain more", "what about", "how about",
                             "elaborate", "clarify", "go deeper", "in detail",
                             "more detail", "which field", "next step",
                             "show me how", "image", "screenshot",
                             "picture", "with image"]):
        return True
    # Step reference: "step 3", "the 8 step", "8th step", "step number 5"
    import re
    if re.search(r'\bstep\s*\d+|\b\d+\s*(?:st|nd|rd|th)?\s*step|\bstep\s*(?:number|no\.?|#)\s*\d+', q):
        return True
    # Short query (<=5 words) while in PDF context — likely a follow-up
    if len(words) <= 5 and session.last_pdf_query:
        return True
    return False


def _rewrite_pdf_query(query: str, session, groq_client_ref) -> str:
    """LLM-powered query rewriting for PDF follow-ups.
    Resolves anaphora and injects section context so RAG gets a standalone query."""
    section_ctx = session.last_pdf_section or "ERP documentation"
    prev_query = session.last_pdf_query or ""

    rewrite_prompt = (
        "Rewrite the follow-up into a standalone ERP documentation query.\n"
        "The rewritten query must be specific enough for vector search retrieval.\n\n"
        f"Section: {section_ctx}\n"
        f"Previous query: {prev_query}\n"
    )
    # Add chat history if available for richer context
    history_str = session.get_pdf_context_string(max_pairs=2)
    if history_str:
        rewrite_prompt += f"Recent Q&A:\n{history_str}\n"
    rewrite_prompt += (
        f"\nFollow-up: {query}\n\n"
        "Return ONLY the rewritten standalone query, nothing else."
    )

    try:
        resp = create_short_chat_completion(
            groq_client_ref,
            {
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": rewrite_prompt}],
                "max_tokens": 80,
                "temperature": 0,
            },
            caller="PDF FOLLOWUP REWRITE",
        )
        rewritten = resp.choices[0].message.content.strip()
        from utils.token_tracker import track_response_usage
        track_response_usage(resp, rewrite_prompt, rewritten, caller="pdf_followup_rewrite")
        # Strip quotes if LLM wrapped the query
        if rewritten.startswith('"') and rewritten.endswith('"'):
            rewritten = rewritten[1:-1]
        log.info("PDF REWRITE: '%s' -> '%s'", query, rewritten)
        return rewritten if len(rewritten) > 5 else query
    except Exception as e:
        log.warning("PDF rewrite failed (%s) — using fallback concatenation", e)
        # Deterministic fallback: combine section + previous query + current query
        return f"{section_ctx} {prev_query} {query}"


def _format_route_clarification_message(payload: dict) -> str:
    lines = [payload.get("question") or "Do you want ERP data or documentation?"]
    for i, opt in enumerate(payload.get("options") or [], 1):
        lines.append(f"  {i}. {opt.get('label', opt.get('value', 'Option'))}")
    lines.append("\nPlease select one option below. Chat input stays locked until you choose an option or Cancel.")
    return "\n".join(lines)


def _fuse_clarification_response(
    original_query: str,
    clarifier_question: str,
    user_answer: str,
    groq_client,
) -> str:
    """Merge a user's clarification response into the original query.

    When the system asks a clarification question and the user responds with a
    short answer that also reads as a standalone query ("sales", "last month",
    "customer X"), this merges it back into the original query to preserve
    full semantic context before the graph processes it.

    Uses a small LLM call (~150 in / ~15 out tokens). Falls back to raw
    user_answer if the call fails or returns something degenerate.
    """
    if not original_query or not user_answer:
        return user_answer

    prompt = (
        "You are an ERP query merger. The system asked a clarification question, "
        "and the user answered. Merge the user's answer into the original query "
        "to produce ONE complete, self-contained query.\n"
        "Do NOT add information not present in the inputs.\n"
        "Output ONLY the merged query, no explanation.\n\n"
        f"Original query: {original_query}\n"
        f"Clarification: {clarifier_question}\n"
        f"User answer: {user_answer}\n\n"
        "Merged query:"
    )

    try:
        resp = create_short_chat_completion(
            groq_client,
            {
                "model": LLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 100,
                "temperature": 0,
            },
            caller="CLARIFICATION FUSION",
        )
        fused = resp.choices[0].message.content.strip()
        from utils.token_tracker import track_response_usage
        track_response_usage(resp, prompt, fused, caller="clarification_fusion")
        if fused.startswith('"') and fused.endswith('"'):
            fused = fused[1:-1]
        if len(fused) > 5:
            return fused
    except Exception as exc:
        log.warning("Clarification fusion failed (%s) — using concatenation fallback", exc)

    return f"{original_query} {user_answer}"


# ====================== LANGSMITH SETUP ======================
os.environ["LANGCHAIN_TRACING_V2"] = LANGCHAIN_TRACING_V2
os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT

# ====================== ENV ======================
API_BASE_URL = os.getenv("BASE_URL")
SOCKET_URL = os.getenv("SOCKET_URL")

# ====================== FASTAPI INIT ======================
from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global event_loop
    event_loop = asyncio.get_running_loop()
    stop_model_monitor = start_runtime_monitor()
    thread = threading.Thread(
        target=process_service_broker_events_safe,
        args=(sio,),
        daemon=True,
    )
    thread.start()
    log.info("[SYSTEM] Background realtime watcher started.")
    try:
        yield
    finally:
        stop_model_monitor()


app = FastAPI(title="ERP Unified App", lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"type": "text", "response": "Too many requests. Please wait a moment and try again."},
    )


os.makedirs(DOWNLOADS_DIR, exist_ok=True)

# ====================== SOCKET.IO ======================
event_loop = None
_sids_lock = threading.Lock()
CONNECTED_SIDS = set()

sio = socketio.AsyncServer(
    async_mode='asgi',
    cors_allowed_origins='*',
    logger=False,
    engineio_logger=False
)


@sio.event
async def connect(sid, environ):
    with _sids_lock:
        CONNECTED_SIDS.add(sid)
        count = len(CONNECTED_SIDS)
    log.info(f"[SOCKET] Client connected: {sid} | total={count}")
    return True


@sio.event
async def disconnect(sid):
    with _sids_lock:
        CONNECTED_SIDS.discard(sid)
        count = len(CONNECTED_SIDS)
    log.info(f"[SOCKET] Client disconnected: {sid} | total={count}")


socket_app = socketio.ASGIApp(
    socketio_server=sio,
    other_asgi_app=app,
    socketio_path="/socket.io"
)

# ====================== INITIALIZE COMPONENTS ======================
log.info("=" * 60)
log.info("INITIALIZING ERP INTELLIGENCE ENGINE")
if str(getattr(config, "SQL_SERVER_UID", "")).strip().lower() in {"sa", "admin", "administrator"}:
    log.warning(
        "SECURITY: SQL_SERVER_UID=%r looks administrative. Production app DB user should be least-privilege for logs/quota/history only.",
        getattr(config, "SQL_SERVER_UID", ""),
    )
if str(getattr(config, "SQL_SERVER_REPORTING_UID", "")).strip().lower() in {"sa", "admin", "administrator"}:
    log.warning(
        "SECURITY: SQL_SERVER_REPORTING_UID=%r looks administrative. Production reporting DB user should be read-only with SELECT on approved views only.",
        getattr(config, "SQL_SERVER_REPORTING_UID", ""),
    )
log.info("=" * 60)

# groq_client = Groq(api_key=GROQ_API_KEY, timeout=30.0)  # Groq — commented out
# SSL verification disabled: network proxy intercepts TLS and presents its own cert
# which Python's certifi bundle does not trust (SSLCertVerificationError).
groq_client = create_llm_client(timeout=30.0)

all_metadata = load_metadata()

preprocessor = QueryPreprocessor()

session_manager = SessionManager()

# ── NL2SQL Pipeline (new architecture) ──
# Schema registry must be loaded BEFORE constructing EntityExtractor and other
# components that read column names from metadata.json column_roles.
schema_registry = SchemaRegistry()
schema_registry.load_from_metadata(config.METADATA_FILE, config.RELATIONSHIPS_FILE)

# Phase 6: Auto schema change detection
if config.SCHEMA_AUTO_DETECT:
    try:
        import pyodbc
        from schema.metadata_loader import schema_has_changed, compute_schema_hash, save_schema_hash

        with get_cursor() as cursor:
            changed = schema_has_changed(cursor)
        if changed:
            log.warning("[Startup] Schema changed — triggering silent index_schema.py")
            # Run index_schema.py in background thread
            import threading
            def _run_index_schema():
                try:
                    import subprocess
                    subprocess.run(["python", "index_schema.py"], check=True, capture_output=True)
                    # Reload after update
                    schema_registry.load_from_metadata(config.METADATA_FILE, config.RELATIONSHIPS_FILE)
                    # Save the new hash so we don't re-run on the next startup
                    with get_cursor() as _cur:
                        new_hash = compute_schema_hash(_cur)
                    save_schema_hash(new_hash)
                    log.info("[Startup] Schema re-indexed and reloaded")
                except Exception as exc:
                    log.error("[Startup] Silent re-index failed: %s", exc)

            threading.Thread(target=_run_index_schema, daemon=True).start()
        else:
            log.info("[Startup] Schema unchanged — using cached metadata")
    except Exception as exc:
        log.warning("[Startup] Schema fingerprint check failed: %s", exc)

entity_extractor = EntityExtractor(schema_registry=schema_registry)
try:
    _temp_conn = get_connection(purpose="reporting")
    schema_registry.load_sample_values(_temp_conn)
    _temp_conn.close()
    log.info("NL2SQL: Sample values loaded from DB")
except Exception as _e:
    log.warning("NL2SQL: Could not load sample values: %s", _e)

# Configure all modules that cache column names from metadata.json column_roles.
# Each configure() call reads names once from schema_registry and populates
# module-level state used by their helpers.
from pipeline.nl2sql_business_rules import configure as configure_business_rules
from pipeline.executor import configure as configure_executor
from pipeline.response_formatter import configure as configure_response_formatter
from pipeline.query_context import configure as configure_query_context
from pipeline.query_frame import configure_business_ontology as configure_query_frame_ontology
from memory.session_manager import configure as configure_session_manager
from utils.output_sanitizer import configure as configure_output_sanitizer
configure_business_rules(schema_registry)
configure_executor(schema_registry)
configure_response_formatter(schema_registry, groq_client=groq_client, llm_model=LLM_MODEL)
configure_query_context(schema_registry)
configure_query_frame_ontology(schema_registry)
configure_session_manager(schema_registry)
configure_output_sanitizer(schema_registry)

example_store = ExampleStore()

# PR 3: Schema vector index for hybrid keyword + cosine table scoring.
# Constructed lazily (build_or_load returns None when the flag is off, so
# there's no embedding-model load penalty in the default PR 3 configuration).
_schema_vector_index = None
try:
    from pipeline.schema_vector_index import build_or_load as _build_schema_vector_index
    _schema_vector_index = _build_schema_vector_index(
        schema_registry,
        metadata_source_path=config.METADATA_FILE,
    )
    if _schema_vector_index is not None:
        log.info("SCHEMA VECTOR INDEX: ENABLED (%d tables embedded)",
                 len(_schema_vector_index._table_order))
except Exception as _svi_exc:
    log.warning("SCHEMA VECTOR INDEX: init failed (%s) — keyword scoring only", _svi_exc)

_nl2sql_schema_linker = _NL2SQLSchemaLinker(
    schema_registry, groq_client, vector_index=_schema_vector_index,
)
nl2sql_generator = NL2SQLGenerator(
    groq_client=groq_client,
    schema_registry=schema_registry,
    schema_linker=_nl2sql_schema_linker,
    example_store=example_store,
)
log.info(
    "NL2SQL Generator: INITIALIZED (%d tables, %d examples)",
    len(schema_registry.tables),
    len(example_store.examples),
)

pdf_rag_service = PDFRAGService(groq_client=groq_client)
log.info("PDF RAG: %s", "ENABLED" if pdf_rag_service.is_available else "DISABLED")

query_learning_store = QueryLearningStore()
log.info("QUERY LEARNING STORE: initialized (%d verified queries)", len(query_learning_store.get_all()))

# ── LangGraph Multi-Agent Graph ──
agent_graph = None
if config.USE_AGENT_GRAPH:
    try:
        from agents.graph import build_graph as _build_agent_graph
        from agents.dependencies import AgentDependencies as _AgentDeps
        from pipeline.schema_linker import SchemaLinker as _AgentSchemaLinker
        _agent_schema_linker = _AgentSchemaLinker(
            schema_registry, groq_client, vector_index=_schema_vector_index,
        )
        _agent_deps = _AgentDeps(
            groq_client=groq_client,
            schema_registry=schema_registry,
            entity_extractor=entity_extractor,
            schema_linker=_agent_schema_linker,
            example_store=example_store,
            nl2sql_generator=nl2sql_generator,
            pdf_rag_service=pdf_rag_service,
            llm_model_main=config.AGENT_MODEL_MAIN,
            llm_model_fast=config.AGENT_MODEL_FAST,
            planner_model=config.AGENT_MODEL_MAIN,
            max_replans=config.AGENT_MAX_REPLANS,
            max_corrections=config.AGENT_MAX_CORRECTIONS,
        )
        agent_graph = _build_agent_graph(_agent_deps)
        log.info("AGENT GRAPH: INITIALIZED (LangGraph multi-agent, model_main=%s, model_fast=%s)",
                 config.AGENT_MODEL_MAIN, config.AGENT_MODEL_FAST)
    except Exception as _agent_graph_err:
        log.warning("AGENT GRAPH: FAILED to initialize: %s", _agent_graph_err)
        agent_graph = None
else:
    log.info("AGENT GRAPH: DISABLED (USE_AGENT_GRAPH=false)")

log.info("=" * 60)
log.info("ERP INTELLIGENCE ENGINE READY (NL2SQL mode)")
log.info("=" * 60)


# ====================== PYDANTIC MODELS ======================

class ChatRequest(BaseModel):
    query: str
    conversation_id: Optional[int] = None
    username: Optional[str] = ""


class FeedbackRequest(BaseModel):
    message_id: int
    feedback: int


# ====================== ROUTES ======================

@app.get("/")
async def home():
    return JSONResponse({"status": "ERP Chatbot API is running"})


@app.get("/api/status")
async def api_status():
    return JSONResponse({"status": "API is running", "api_base_url": API_BASE_URL, "socket_url": SOCKET_URL})


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/download/{filename}")
async def download_file(filename: str):
    file_path = os.path.join(DOWNLOADS_DIR, filename)
    # Prevent path traversal attacks (../../etc/passwd)
    if not os.path.realpath(file_path).startswith(os.path.realpath(DOWNLOADS_DIR)):
        raise HTTPException(status_code=403, detail="Access denied")
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(file_path, filename=filename, media_type="application/octet-stream")


@app.get(f"{config.PDF_IMAGE_API_PREFIX}/{{filename}}")
async def pdf_image(filename: str):
    """Serve an indexed PDF image from the configured storage directory."""
    if not filename or os.path.basename(filename) != filename:
        raise HTTPException(status_code=403, detail="Access denied")
    image_root = os.path.realpath(config.PDF_IMAGES_DIR)
    file_path = os.path.realpath(os.path.join(image_root, filename))
    try:
        inside_image_root = os.path.commonpath((image_root, file_path)) == image_root
    except ValueError:
        inside_image_root = False
    if not inside_image_root:
        raise HTTPException(status_code=403, detail="Access denied")
    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(
        file_path,
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/chat")
@limiter.limit("30/minute")
async def chat(request: Request, body: ChatRequest):
    """
    Main chat endpoint.
    Pipeline: Preprocess -> Quick Classify -> LLM Parse -> Plan -> SQL -> Execute -> Respond
    """
    _request_started_at = time.perf_counter()
    user_query = body.query.strip()
    # Hide internal cross-column token from DB/UI; keep raw value for pipeline logic
    _display_query = user_query
    if _display_query.startswith("__col__:"):
        try:
            _, _ctype, _cref = _display_query.split(":", 2)
            _display_query = _cref
        except ValueError:
            pass
    raw_conv_id = body.conversation_id
    username = (body.username or "").strip()

    if not user_query:
        return {"type": "text", "response": "Please enter a query."}

    try:
        reset_query_tokens()
        trace_id = uuid.uuid4().hex

        _user_id = chat_repository.get_user_keycode(username) if username else None
        _actor_user_id = str(_user_id or username or "")

        _company_id = usage_limit_repository.get_company_code()
        _quota_user_id = _actor_user_id if config.QUOTA_SCOPE == "user" else ""
        set_query_metadata(
            request_id=trace_id,
            provider=config.LLM_PROVIDER,
            model=config.LLM_MODEL,
            company_id=_company_id,
            user_id=_actor_user_id,
        )
        _quota = usage_limit_repository.check_limit(user_id=_quota_user_id, company_id=_company_id)
        log.info(
            "QUOTA: company_id=%r quota_user=%r actor_user=%r remaining=%s",
            _company_id, _quota_user_id, _actor_user_id, _quota.get("remaining"),
        )
        if not _company_id:
            log.error(
                "QUOTA: tblusage_limit accounting is unavailable because "
                "the company code could not be resolved"
            )

        if not _quota["allowed"]:
            log.info("QUOTA BLOCKED: company=%s quota_user=%s actor_user=%s", _company_id, _quota_user_id, _actor_user_id)
            return {
                "type": "text",
                "response": "You have reached your token limit. Please contact your administrator.",
                "quota_blocked": True,
            }

        # -- Charge tokens (defined early so all code paths can use it) --
        _charged_tokens = 0
        _quota_charge_lock = threading.Lock()

        def _charge_tokens():
            nonlocal _quota, _charged_tokens
            with _quota_charge_lock:
                _tokens_used = get_query_token_data().get("total_tokens", 0)
                _tokens_to_charge = max(0, _tokens_used - _charged_tokens)
                if _tokens_to_charge > 0 and _company_id:
                    _quota = usage_limit_repository.add_usage(
                        user_id=_quota_user_id,
                        tokens=_tokens_to_charge,
                        company_id=_company_id,
                        provider=config.LLM_PROVIDER,
                        model=config.LLM_MODEL,
                        request_id=trace_id,
                        actor_user_id=_actor_user_id,
                    )
                    if _quota.get("recorded"):
                        _charged_tokens += _tokens_to_charge
                    else:
                        log.warning(
                            "QUOTA: final reconciliation did not persist "
                            "%d tokens (company=%r quota_user=%r)",
                            _tokens_to_charge,
                            _company_id,
                            _quota_user_id,
                        )
                    log.info(
                        "QUOTA: charge attempt tokens=%d query_total=%d "
                        "recorded=%s remaining=%s blocked=%s",
                        _tokens_to_charge,
                        _tokens_used,
                        _quota.get("recorded"),
                        _quota.get("remaining"),
                        _quota.get("blocked"),
                    )

        def _charge_llm_call_tokens(new_tokens: int, query_total: int, caller: str):
            nonlocal _quota, _charged_tokens
            if new_tokens <= 0 or not _company_id:
                return
            with _quota_charge_lock:
                _quota = usage_limit_repository.add_usage(
                    user_id=_quota_user_id,
                    tokens=new_tokens,
                    company_id=_company_id,
                    provider=config.LLM_PROVIDER,
                    model=config.LLM_MODEL,
                    request_id=trace_id,
                    actor_user_id=_actor_user_id,
                )
                if _quota.get("recorded"):
                    _charged_tokens += new_tokens
                else:
                    log.warning(
                        "QUOTA: LLM call %s consumed %d tokens but the "
                        "usage row was not updated; final reconciliation "
                        "will retry",
                        caller,
                        new_tokens,
                    )
                log.info(
                    "QUOTA: LLM call %s tokens=%d query_total=%d "
                    "recorded=%s remaining=%s blocked=%s",
                    caller,
                    new_tokens,
                    query_total,
                    _quota.get("recorded"),
                    _quota.get("remaining"),
                    _quota.get("blocked"),
                )

        set_query_charge_callback(_charge_llm_call_tokens)

        def _with_quota(d: dict) -> dict:
            _charge_tokens()
            if _quota.get("blocked"):
                return {
                    "type": "text",
                    "response": "You have reached your token limit. Please contact your administrator.",
                    "quota_blocked": True,
                }
            d = _sanitize_outgoing_response(d)
            if config.CHAT_DEBUG_TRACE and isinstance(d, dict):
                dbg = d.setdefault("debug_trace", {})
                dbg["trace_id"] = trace_id
                dbg["response_type"] = d.get("type")
                dbg["response_preview"] = (d.get("response") or "")[:200]
                if session is not None:
                    dbg["trace_state"] = getattr(session, "last_trace_state", None)
                    dbg["query_frame"] = getattr(session, "query_frame", {}) or {}
                    dbg["base_question"] = getattr(session, "base_question", None)
                    dbg["last_standalone_query"] = getattr(session, "last_standalone_query", None)
                    dbg["last_date_keyword"] = getattr(session, "last_date_keyword", None)
            return d

        # -- Step 1: DB Conversation setup --
        db_conv_id = None
        if raw_conv_id:
            try:
                db_conv_id = int(raw_conv_id)
            except (TypeError, ValueError):
                db_conv_id = None

        if not db_conv_id:
            try:
                db_conv_id = chat_repository.create_conversation(user_id=_user_id)
            except Exception as e:
                log.error("DB: create_conversation failed: %s", e)

        session_key = str(db_conv_id) if db_conv_id else None

        # -- Step 2: Create exchange row --
        user_msg_id = None
        if db_conv_id:
            try:
                user_msg_id = chat_repository.create_message(db_conv_id, _display_query)
            except Exception as e:
                log.error("DB: create_message failed: %s", e)

        # -- Step 3: Get/create in-memory session --
        session_key, session = session_manager.get_or_create(session_key)
        session.current_trace_id = trace_id
        session.current_request_started_at = _request_started_at
        session.add_message("user", user_query)

        # -- Load company country once per session (cached after first DB call) --
        if not session.entity_slots.get("company_country"):
            session.update_entity_slots(company_country=get_company_country() or "")

        # -- Restore session context from DB --
        if raw_conv_id and db_conv_id and not session_manager.has_context(session_key):
            try:
                saved_ctx = chat_repository.get_last_session_context(db_conv_id)
                if saved_ctx:
                    session.last_table = saved_ctx["last_table"]
                    session.last_customer = saved_ctx.get("last_customer")
                    session.last_product = saved_ctx.get("last_product")
                    session.last_salesman = saved_ctx.get("last_salesman")
                    session.last_date_from = saved_ctx.get("last_date_from")
                    session.last_date_to = saved_ctx.get("last_date_to")
                    session.last_standalone_query = saved_ctx.get("last_standalone_query")
                    session.last_resolved_entities = saved_ctx.get("last_entities") or saved_ctx.get("last_resolved_entities") or {}
                    session.base_question = saved_ctx.get("base_question")
                    session.base_sql = saved_ctx.get("base_sql")
                    session.base_intent = saved_ctx.get("base_intent")
                    session.base_structural = saved_ctx.get("base_structural") or {}
                    session.base_result_summary = saved_ctx.get("base_result_summary")
                    session.last_result_top_entity = saved_ctx.get("last_result_top_entity")
                    session.last_result_shape = saved_ctx.get("last_result_shape")
                    session.query_chain = saved_ctx.get("query_chain") or []
                    session.last_date_keyword = saved_ctx.get("last_date_keyword")
                    session.last_result_rows_compact = saved_ctx.get("last_result_rows_compact") or []
                    session.query_frame = saved_ctx.get("query_frame") or {}
                    session.query_frame_action = saved_ctx.get("query_frame_action")
                    session.query_frame_confidence = saved_ctx.get("query_frame_confidence", 0.0) or 0.0
                    session.query_frame_rationale = saved_ctx.get("query_frame_rationale")
                    session.last_pdf_query = saved_ctx.get("last_pdf_query")
                    session.last_pdf_section = saved_ctx.get("last_pdf_section")
                    session.last_pdf_topic = saved_ctx.get("last_pdf_topic")
                    session.pdf_chat_history = saved_ctx.get("pdf_chat_history") or []
                    session.pdf_conversation_memory = saved_ctx.get("pdf_conversation_memory") or {}
                    session.last_parsed_slim = saved_ctx.get("slim_state") or ""
                    log.info("SESSION RESTORED from DB: conv=%s table=%s customer=%s slim=%s",
                             session_key, session.last_table, session.last_customer,
                             session.last_parsed_slim[:60] if session.last_parsed_slim else "")
                # Restore PDF continuation state
                if saved_ctx.get("last_intent") == "PDF_QUERY":
                    session.last_intent = "PDF_QUERY"
                    session.last_pdf_section = saved_ctx.get("last_pdf_section")
                    session.last_pdf_topic = saved_ctx.get("last_pdf_topic")
                    session.last_pdf_query = saved_ctx.get("last_pdf_query")
                    session.pdf_chat_history = saved_ctx.get("pdf_chat_history") or []
                    session.pdf_conversation_memory = saved_ctx.get("pdf_conversation_memory") or {}
                    log.info("SESSION RESTORED PDF state: section=%s topic=%s history=%d",
                             session.last_pdf_section, session.last_pdf_topic,
                             len(session.pdf_chat_history))
                # Restore rolling summary and entity slots (Phase A: Conversational Intelligence)
                if saved_ctx.get("rolling_summary"):
                    session.rolling_summary = saved_ctx["rolling_summary"]
                if saved_ctx.get("entity_slots"):
                    session.entity_slots.update(saved_ctx["entity_slots"])
                for _k in (
                    "base_question", "base_sql", "base_intent", "base_structural",
                    "base_result_summary", "last_standalone_query",
                    "last_resolved_entities", "last_date_keyword",
                    "last_result_top_entity", "last_result_rows_compact",
                    "query_chain", "query_frame",
                    "query_frame_action", "query_frame_confidence", "query_frame_rationale",
                    "pending_agent_clarification", "pending_pdf_clarification",
                    "pending_route_clarification", "pending_product_refinement",
                ):
                    if saved_ctx.get(_k) not in (None, "", [], {}):
                        setattr(session, _k, saved_ctx.get(_k))
                # Restore typed SessionContext (Phase 1.5 — PR 1). Built from
                # the persisted snapshot, then refreshed against the loose
                # attributes we just restored so the two stay in sync from
                # turn zero of the resumed conversation.
                try:
                    from memory.session_context import SessionContext as _SCtx
                    ctx_blob = saved_ctx.get("session_context") or {}
                    if not ctx_blob and any(saved_ctx.get(k) is not None for k in (
                        "active_period", "active_customer", "active_product", "active_salesman",
                        "active_metric", "active_module", "base_question", "base_sql",
                        "base_intent", "base_structural", "base_result_summary",
                        "last_standalone_query", "last_resolved_entities",
                        "last_date_keyword", "last_result_rows_compact",
                        "query_chain", "query_frame", "query_frame_action",
                        "query_frame_confidence", "query_frame_rationale",
                        "history",
                        "pending_clarification", "pending_agent_clarification",
                        "pending_pdf_clarification", "pending_route_clarification",
                        "pending_product_refinement",
                        "last_pdf_query", "last_pdf_section", "last_pdf_topic",
                        "pdf_chat_history", "pdf_conversation_memory", "rolling_summary", "top_entity",
                        "last_result_shape",
                    )):
                        ctx_blob = {
                            "active_period": saved_ctx.get("active_period"),
                            "active_customer": saved_ctx.get("active_customer"),
                            "active_product": saved_ctx.get("active_product"),
                            "active_salesman": saved_ctx.get("active_salesman"),
                            "active_metric": saved_ctx.get("active_metric"),
                            "active_module": saved_ctx.get("active_module"),
                            "top_entity": saved_ctx.get("top_entity"),
                            "last_result_shape": saved_ctx.get("last_result_shape"),
                            "rolling_summary": saved_ctx.get("rolling_summary") or "",
                            "base_question": saved_ctx.get("base_question"),
                            "base_sql": saved_ctx.get("base_sql"),
                            "base_intent": saved_ctx.get("base_intent"),
                            "base_structural": saved_ctx.get("base_structural") or {},
                            "base_result_summary": saved_ctx.get("base_result_summary"),
                            "last_standalone_query": saved_ctx.get("last_standalone_query"),
                            "last_resolved_entities": saved_ctx.get("last_resolved_entities") or {},
                            "last_date_keyword": saved_ctx.get("last_date_keyword"),
                            "last_result_rows_compact": saved_ctx.get("last_result_rows_compact") or [],
                            "query_chain": saved_ctx.get("query_chain") or [],
                            "query_frame": saved_ctx.get("query_frame") or {},
                            "query_frame_action": saved_ctx.get("query_frame_action"),
                            "query_frame_confidence": saved_ctx.get("query_frame_confidence"),
                            "query_frame_rationale": saved_ctx.get("query_frame_rationale"),
                            "history": saved_ctx.get("history") or [],
                            "pdf_context": {
                                "last_intent": saved_ctx.get("last_intent"),
                                "last_pdf_query": saved_ctx.get("last_pdf_query"),
                                "last_pdf_section": saved_ctx.get("last_pdf_section"),
                                "last_pdf_topic": saved_ctx.get("last_pdf_topic"),
                                "pdf_chat_history": saved_ctx.get("pdf_chat_history") or [],
                                "pdf_conversation_memory": saved_ctx.get("pdf_conversation_memory") or {},
                            },
                            "pending_clarification": saved_ctx.get("pending_clarification"),
                            "pending_agent_clarification": saved_ctx.get("pending_agent_clarification"),
                            "pending_pdf_clarification": saved_ctx.get("pending_pdf_clarification"),
                            "pending_route_clarification": saved_ctx.get("pending_route_clarification"),
                            "pending_product_refinement": saved_ctx.get("pending_product_refinement"),
                        }
                    session.context = _SCtx.from_dict(ctx_blob) if ctx_blob else _SCtx()
                    if ctx_blob and hasattr(session, "hydrate_from_context"):
                        session.hydrate_from_context()
                    _restore_pending_clarification(session)
                    if hasattr(session, "sync_context"):
                        session.sync_context()
                    if hasattr(session, "entity_slots") and isinstance(session.entity_slots, dict):
                        session.entity_slots.update({
                            "customer": getattr(session, "last_customer", None),
                            "product": getattr(session, "last_product", None),
                            "salesman": getattr(session, "last_salesman", None),
                            "date_from": getattr(session, "last_date_from", None),
                            "date_to": getattr(session, "last_date_to", None),
                            "metric": getattr(getattr(session, "context", None), "active_metric", None),
                            "table": getattr(getattr(session, "context", None), "active_module", None),
                            "last_topic": getattr(session, "base_question", None)
                            or getattr(session, "last_standalone_query", None),
                        })
                    # Rebuild the prompt-facing transcript buffer from the DB so
                    # the LLM sees the real recent conversation, not only the
                    # current user turn plus compact memory.
                    if user_msg_id:
                        try:
                            _rows = chat_repository.get_conversation_messages(db_conv_id) or []
                            _prior_rows = [
                                r for r in _rows
                                if int(r.get("MessageId") or 0) < int(user_msg_id)
                            ]
                            _prior_rows = _prior_rows[-8:]  # keep recent verbatim history compact
                            _restored_msgs = []
                            for r in _prior_rows:
                                _msg_id = r.get("MessageId")
                                _ts = r.get("CreatedAt")
                                _user_text = (r.get("UserMessage") or "").strip()
                                _bot_text = (r.get("BotMessage") or "").strip()
                                if _user_text:
                                    _restored_msgs.append({
                                        "role": "user",
                                        "content": _user_text,
                                        "timestamp": str(_ts) if _ts is not None else "",
                                        "metadata": {"message_id": _msg_id, "source": "restore"},
                                    })
                                if _bot_text:
                                    _restored_msgs.append({
                                        "role": "assistant",
                                        "content": _bot_text,
                                        "timestamp": str(_ts) if _ts is not None else "",
                                        "metadata": {"message_id": _msg_id, "source": "restore"},
                                    })
                            if _restored_msgs:
                                session.message_history = _restored_msgs + list(getattr(session, "message_history", []))
                                log.info(
                                    "SESSION RESTORED message_history: conv=%s restored_messages=%d current_buffer=%d",
                                    db_conv_id,
                                    len(_restored_msgs),
                                    len(getattr(session, "message_history", [])),
                                )
                            elif saved_ctx.get("recent_turns"):
                                _fallback_msgs = []
                                for t in (saved_ctx.get("recent_turns") or []):
                                    if not isinstance(t, dict):
                                        continue
                                    role = (t.get("role") or "").strip() or "user"
                                    content = (t.get("content") or "").strip()
                                    if content:
                                        _fallback_msgs.append({
                                            "role": role,
                                            "content": content,
                                            "timestamp": str(t.get("timestamp") or ""),
                                            "metadata": t.get("metadata") or {"source": "restore_fallback"},
                                        })
                                if _fallback_msgs:
                                    session.message_history = _fallback_msgs + list(getattr(session, "message_history", []))
                                    log.info(
                                        "SESSION RESTORED message_history from fallback: conv=%s restored_messages=%d current_buffer=%d",
                                        db_conv_id,
                                        len(_fallback_msgs),
                                        len(getattr(session, "message_history", [])),
                                    )
                        except Exception as _hist_exc:
                            log.warning("Session message_history restore skipped: %s", _hist_exc)
                    if hasattr(session, "context") and getattr(session.context, "history", None) is not None:
                        from collections import deque as _deque
                        from memory.session_context import TurnRecord as _TurnRecord
                        session.context.history = _deque(
                            [
                                _TurnRecord(
                                    question=t.get("question", "") if isinstance(t, dict) else "",
                                    standalone_query=t.get("standalone_query", "") if isinstance(t, dict) else "",
                                    intent=t.get("intent") if isinstance(t, dict) else None,
                                    sql=t.get("sql") if isinstance(t, dict) else None,
                                    row_count=int(t.get("row_count") or 0) if isinstance(t, dict) else 0,
                                    top_entity_name=t.get("top_entity_name") if isinstance(t, dict) else None,
                                )
                                for t in (saved_ctx.get("history") or [])
                            ],
                            maxlen=3,
                        )
                    log.info(
                        "SESSION RESTORED context: trace=%s base=%r standalone=%r entities=%s date=%s rows_compact=%d",
                        trace_id,
                        getattr(session, "base_question", None),
                        getattr(session, "last_standalone_query", None),
                        list((getattr(session, "last_resolved_entities", {}) or {}).keys()),
                        getattr(session, "last_date_keyword", None),
                        len(getattr(session, "last_result_rows_compact", []) or []),
                    )
                except Exception as _ctx_exc:
                    log.warning("SessionContext restore skipped: %s", _ctx_exc)
            except Exception as _e:
                log.warning("SESSION RESTORE failed: %s", _e)

        has_context = session_manager.has_context(session_key)
        conversation_id = session_key

        log.info("")
        log.info("=" * 60)
        log.info("TRACE: %s", trace_id)
        log.info("QUERY: %s", user_query)
        log.info("SESSION: conv_id=%s db_id=%s has_context=%s", conversation_id, db_conv_id, has_context)
        log.info("=" * 60)
        log_json(
            "chat_request_start",
            trace_id=trace_id,
            conversation_id=conversation_id,
            db_conversation_id=db_conv_id,
            company_id=_company_id,
            user_id=_actor_user_id,
            quota_user_id=_quota_user_id,
            provider=config.LLM_PROVIDER,
            model=config.LLM_MODEL,
            has_context=has_context,
        )

        # -- Step 2: Preprocess --
        query = preprocessor.preprocess(user_query)
        if query != user_query:
            log.info("PREPROCESSED: %s", query)

        # -- Step 3: Resolve pronouns --
        if has_context:
            resolved = session_manager.resolve_pronouns(query, conversation_id)
            if resolved != query:
                log.info("PRONOUN RESOLVED: '%s' -> '%s'", query, resolved)
            query = resolved

        # -- Step 4: Clarification response --
        skip_clarification = False
        _skip_route_clarification = False
        _route_choice_override = None

        # Route clarification: DB records vs PDF/documentation. This is used
        # when local semantic evidence and LLM adjudication cannot resolve the source safely.
        if getattr(session, "pending_route_clarification", None):
            route_clar = session.pending_route_clarification
            choice = parse_route_choice(query)
            if choice == "cancel":
                session.pending_route_clarification = None
                msg = "Okay, I cleared that pending clarification. What would you like to check next?"
                log.info("ROUTE CLARIFICATION CANCELLED: '%s'", query[:60])
                _save_and_respond(session, msg)
                _db_update_bot(user_msg_id, msg)
                _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                _log_query_summary()
                return _with_quota({"type": "text", "response": msg,
                                    "input_locked": False,
                                    "conversation_id": db_conv_id, "message_id": user_msg_id})
            if choice == "new_query":
                if route_clar.get("allow_free_text") is False:
                    msg = _format_route_clarification_message(route_clar)
                    log.info("ROUTE CLARIFICATION FREE TEXT BLOCKED: '%s'", query[:80])
                    _save_and_respond(session, msg)
                    _db_update_bot(user_msg_id, msg)
                    _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                    _log_query_summary()
                    return _with_quota({
                        "type": "clarification",
                        "response": msg,
                        "options": route_clar.get("options") or [],
                        "field": "route",
                        "allow_free_text": route_clar.get("allow_free_text", False),
                        "input_locked": route_clar.get("input_locked", True),
                        "disable_input_until_choice": route_clar.get("disable_input_until_choice", True),
                        "selection_required": route_clar.get("selection_required", True),
                        "choice_input_mode": route_clar.get("choice_input_mode", "buttons_only"),
                        "lock_reason": route_clar.get("lock_reason", ""),
                        "conversation_id": db_conv_id,
                        "message_id": user_msg_id,
                    })
                session.pending_route_clarification = None
                log.info("ROUTE CLARIFICATION SKIPPED: treating reply as new query '%s'", query[:80])
            elif choice in ("db_query", "pdf_query"):
                original_query = route_clar.get("original_query") or query
                session.pending_route_clarification = None
                query = original_query
                _skip_route_clarification = True
                if choice == "pdf_query" and pdf_rag_service.is_available:
                    log.info("ROUTE CLARIFICATION RESOLVED: pdf_query for '%s'", original_query)
                    pdf_result = await asyncio.to_thread(
                        pdf_rag_service.query,
                        original_query,
                        chat_history=[],
                        is_domain_switch=True,
                        documentation_mode=True,
                    )
                    if pdf_result.get("type") == "clarification":
                        session.pending_pdf_clarification = {
                            "original_query": original_query,
                            "options": pdf_result["options"],
                        }
                        _save_and_respond(session, pdf_result["response"])
                        _db_update_bot(user_msg_id, pdf_result["response"])
                        _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                        _log_query_summary()
                        pdf_result["conversation_id"] = db_conv_id
                        pdf_result["message_id"] = user_msg_id
                        return _with_quota(pdf_result)

                    session.last_intent = "PDF_QUERY"
                    session.last_pdf_query = original_query
                    _pdf_section = pdf_result.get("section")
                    _pdf_topic = pdf_result.get("topic")
                    _pdf_summary = PDFRAGService._summarize_for_history(pdf_result.get("response", ""))
                    session.add_pdf_exchange(
                        original_query,
                        _pdf_summary,
                        _pdf_section,
                        _pdf_topic,
                        images=pdf_result.get("images", []),
                    )
                    _save_and_respond(session, pdf_result["response"])
                    _db_update_bot(
                        user_msg_id,
                        pdf_result["response"],
                        pdf_images=pdf_result.get("images", []),
                        ui_controls=pdf_result.get("ui_controls", []),
                        navigation_actions=pdf_result.get("navigation_actions", []),
                    )
                    _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                    _log_query_summary()
                    pdf_result["conversation_id"] = db_conv_id
                    pdf_result["message_id"] = user_msg_id
                    return _with_quota(pdf_result)
                _route_choice_override = choice
                log.info(
                    "ROUTE CLARIFICATION RESOLVED: %s for '%s'",
                    choice,
                    original_query,
                )
                if choice == "db_query":
                    session.last_intent = None
            else:
                msg = _format_route_clarification_message(route_clar)
                log.info("ROUTE CLARIFICATION UNRESOLVED: '%s'", query[:60])
                _save_and_respond(session, msg)
                _db_update_bot(user_msg_id, msg)
                _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                _log_query_summary()
                return _with_quota({
                    "type": "clarification",
                    "response": msg,
                    "options": route_clar.get("options") or [],
                    "field": "route",
                    "allow_free_text": route_clar.get("allow_free_text", False),
                    "input_locked": route_clar.get("input_locked", True),
                    "disable_input_until_choice": route_clar.get("disable_input_until_choice", True),
                    "selection_required": route_clar.get("selection_required", True),
                    "choice_input_mode": route_clar.get("choice_input_mode", "buttons_only"),
                    "lock_reason": route_clar.get("lock_reason", ""),
                    "conversation_id": db_conv_id,
                    "message_id": user_msg_id,
                })

        # ── Step 4-pre: Product refinement — user entered a specific product name/code ──
        # Triggered after a "too many products" aggregate result was shown.
        if session.pending_product_refinement:
            refinement = session.pending_product_refinement
            typed_product = query.strip()

            # Use LLM to decide: is this a new query or a product selection?
            _search_ref = refinement.get("search_ref", "")
            _ref_orig = refinement.get("original_query", "")
            _clar_result = classify_clarification_response(
                typed_product,
                f"select a product matching '{_search_ref}'",
                _ref_orig,
                groq_client,
            )
            if _clar_result == "CANCEL_RESET":
                session.pending_product_refinement = None
                msg = "Okay, I cleared that pending clarification. What would you like to check next?"
                log.info("PRODUCT REFINEMENT CANCELLED: '%s'", typed_product[:60])
                _save_and_respond(session, msg)
                _db_update_bot(user_msg_id, msg)
                _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                _log_query_summary()
                return _with_quota({"type": "text", "response": msg,
                                    "conversation_id": db_conv_id, "message_id": user_msg_id})
            if _clar_result == "NEW_QUERY":
                session.pending_product_refinement = None
                log.info("PRODUCT REFINEMENT SKIPPED: '%s' detected as new query by LLM", typed_product)
            else:
                product_col = entity_extractor._product_col

                # First check: is the typed input already a valid ProductCode?
                # If YES, use it directly as exact filter — skip fuzzy matching
                typed_upper = typed_product.upper()
                if entity_extractor.is_product_code(typed_upper):
                    log.info("PRODUCT REFINEMENT: detected ProductCode '%s' -> exact filter", typed_upper)
                    _code = typed_upper
                    original_q = refinement["original_query"]
                    session.pending_product_refinement = None
                    query = resolve_clarification(_code,
                                                  ClarificationRequest(
                                                      question="", options=[], field="product_code",
                                                      original_query=original_q,
                                                  ),
                                                  original_q)
                    log.info("PRODUCT REFINEMENT RESOLVED: code='%s', new query='%s'", _code, query)
                    skip_clarification = True
                else:
                    # Try to resolve the typed name/code against known products
                    raw_matches = entity_extractor.resolve_product_multiple(typed_product)
                    # Keep only matches that actually contain the typed term as a substring
                    ref_upper = typed_product.upper()
                    product_matches = [m for m in raw_matches if ref_upper in m.upper()]
                    if not product_matches:
                        product_matches = raw_matches  # fallback: use fuzzy results as-is

                    if len(product_matches) == 0:
                        session.pending_product_refinement = refinement  # keep state
                        msg = (
                            f"No product found matching **{typed_product}**. "
                            f"Please check the name or product code and try again."
                        )
                        _save_and_respond(session, msg)
                        _db_update_bot(user_msg_id, msg)
                        _log_query_summary()
                        return _with_quota({"type": "text", "response": msg,
                                            "conversation_id": db_conv_id, "message_id": user_msg_id})

                    elif len(product_matches) == 1:
                        # Exact product found — rebuild original query using ProductCode
                        specific_product = product_matches[0]
                        _code = entity_extractor.get_product_code(specific_product)
                        original_q = refinement["original_query"]
                        session.pending_product_refinement = None
                        if _code:
                            query = resolve_clarification(_code,
                                                          ClarificationRequest(
                                                              question="", options=[], field="product_code",
                                                              original_query=original_q,
                                                          ),
                                                          original_q)
                        else:
                            query = resolve_clarification(specific_product,
                                                          ClarificationRequest(
                                                              question="", options=[], field="product",
                                                              original_query=original_q,
                                                          ),
                                                          original_q)
                        log.info("PRODUCT REFINEMENT RESOLVED: '%s' -> product='%s' code='%s', new query='%s'",
                                 typed_product, specific_product, _code or 'N/A', query)
                        skip_clarification = True

                    else:
                        # Multiple matches — show options as clarification with ProductCode
                        session.pending_product_refinement = None
                        top_matches = product_matches[:5]
                        _match_codes = [entity_extractor.get_product_code(m) for m in top_matches]
                        _has_codes = any(_match_codes)
                        clar_question = f"Multiple products match '{typed_product}'. Which one did you mean?"
                        _field = "product_code" if _has_codes else "product"
                        _values = [c if c else m for c, m in zip(_match_codes, top_matches)]
                        session.pending_clarification = ClarificationRequest(
                            question=clar_question,
                            options=[ClarificationOption(label=m, value=v)
                                     for m, v in zip(top_matches, _values)],
                            field=_field,
                            original_query=refinement["original_query"],
                            allow_multiple=False,
                        )
                        _save_and_respond(session, clar_question)
                        _db_update_bot(user_msg_id, clar_question)
                        _log_query_summary()
                        return _with_quota({
                            "type": "clarification",
                            "response": clar_question,
                            "options": [{"label": m, "value": v}
                                        for m, v in zip(top_matches, _values)],
                            "field": _field,
                            "conversation_id": db_conv_id,
                            "message_id": user_msg_id,
                        })

                if session.pending_clarification:
                    clarification = session.pending_clarification

            # ── Standard clarification resolution ──
            if not skip_clarification:
                _clar_q = clarification.question if hasattr(clarification, 'question') else ""
                _clar_orig = clarification.original_query if hasattr(clarification, 'original_query') else ""
                _clar_result = classify_clarification_response(query, _clar_q, _clar_orig, groq_client)
                if _clar_result == "CANCEL_RESET":
                    session.pending_clarification = None
                    msg = "Okay, I cleared that pending clarification. What would you like to check next?"
                    log.info("CLARIFICATION CANCELLED: '%s'", query[:60])
                    _save_and_respond(session, msg)
                    _db_update_bot(user_msg_id, msg)
                    _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                    _log_query_summary()
                    return _with_quota({"type": "text", "response": msg,
                                        "conversation_id": db_conv_id, "message_id": user_msg_id})
                if _clar_result == "NEW_QUERY":
                    session.pending_clarification = None
                    log.info("CLARIFICATION SKIPPED: '%s' detected as new query", query[:60])
                else:
                    # ── Cross-column short-circuit ──
                    # When user picks "__col__:<col>:<ref>" and we already have the
                    # per-column matches stashed, emit the follow-up clarification
                    # directly from those matches instead of rewriting the query
                    # and re-running NL2SQL (which would silently pick one).
                    _short_circuited = False
                    if (
                        clarification.field == "cross_column"
                        and isinstance(query, str)
                        and query.startswith("__col__:")
                        and clarification.matches_by_col
                    ):
                        try:
                            _, _col_type, _ref = query.split(":", 2)
                        except ValueError:
                            _col_type = ""
                            _ref = ""
                        _col_opts = (clarification.matches_by_col or {}).get(_col_type) or []
                        if len(_col_opts) >= 2:
                            _field_name = _col_type if _col_type in ("customer", "salesman", "product") else _col_type
                            _ref_label = _ref or clarification.cross_ref
                            _question = (
                                f"Multiple {_col_type}s match '{_ref_label}'. "
                                f"Which one did you mean?"
                            )
                            _allow_multi = _col_type in ("customer", "product")
                            new_clar = ClarificationRequest(
                                question=_question,
                                options=[ClarificationOption(label=o["label"], value=o["value"])
                                         for o in _col_opts],
                                field=_field_name,
                                original_query=clarification.original_query,
                                allow_multiple=_allow_multi,
                            )
                            session.pending_clarification = new_clar
                            log.info(
                                "CROSS-COLUMN FOLLOWUP: field=%s, %d options",
                                _field_name, len(new_clar.options),
                            )
                            _save_and_respond(session, _question)
                            _db_update_bot(user_msg_id, _question)
                            _log_query_summary()
                            _charge_tokens()
                            _short_circuited = True
                            return _with_quota({
                                "type": "clarification",
                                "response": _question,
                                "options": [{"label": o.label, "value": o.value}
                                            for o in new_clar.options],
                                "field": _field_name,
                                "show_all": _allow_multi,
                                "allow_multiple": _allow_multi,
                                "conversation_id": db_conv_id,
                                "message_id": user_msg_id,
                            })
                        elif len(_col_opts) == 1:
                            # Only one match after the cross-column pick — resolve
                            # directly to that entity so NL2SQL runs with the right filter.
                            session.pending_clarification = None
                            resolved_query = resolve_clarification(
                                _col_opts[0]["value"],
                                ClarificationRequest(
                                    question="", options=[], field=_col_type,
                                    original_query=clarification.original_query,
                                ),
                                clarification.original_query,
                            )
                            log.info("CROSS-COLUMN SINGLE MATCH: '%s' -> '%s'", query, resolved_query)
                            query = resolved_query
                            skip_clarification = True
                            _short_circuited = True

                    if not _short_circuited:
                        session.pending_clarification = None

                        # When the clarification field is "product" with no options (too_many case)
                        # and the user typed what looks like a product code, treat it as product_code
                        # so the pipeline generates an exact filter instead of a brand LIKE.
                        _eff_clarification = clarification
                        if (
                            clarification.field == "product"
                            and not clarification.options
                            and entity_extractor.is_product_code(query.strip().upper())
                        ):
                            _eff_clarification = ClarificationRequest(
                                question="",
                                options=[],
                                field="product_code",
                                original_query=clarification.original_query,
                            )
                            log.info("CLARIFICATION: user typed product code '%s' — promoting to product_code field", query.strip())

                        resolved_query = resolve_clarification(query, _eff_clarification, clarification.original_query)
                        log.info("CLARIFICATION RESOLVED: '%s' -> '%s'", query, resolved_query)
                        query = resolved_query
                        skip_clarification = True
            else:
                session.pending_clarification = None

        # -- Step 4b: PDF clarification resolution --
        if session.pending_pdf_clarification:
            pdf_clar = session.pending_pdf_clarification
            session.pending_pdf_clarification = None

            _pdf_clar_question = pdf_clar.get("question", "Which section did you mean?")
            _pdf_clar_original = pdf_clar.get("original_query", "")
            _pdf_clar_result = classify_clarification_response(
                query, _pdf_clar_question, _pdf_clar_original, groq_client
            )
            if _pdf_clar_result == "CANCEL_RESET":
                msg = "Okay, I cleared that pending clarification. What would you like to check next?"
                log.info("PDF CLARIFICATION CANCELLED: '%s'", query[:60])
                _save_and_respond(session, msg)
                _db_update_bot(user_msg_id, msg)
                _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                _log_query_summary()
                return _with_quota({"type": "text", "response": msg,
                                    "conversation_id": db_conv_id, "message_id": user_msg_id})

            # Match user response to an option by value, label, or numeric index
            chosen_section = None
            user_lower = query.strip().lower()
            for i, opt in enumerate(pdf_clar["options"]):
                if user_lower == opt["value"] or user_lower == opt["label"].lower() or user_lower == str(i + 1):
                    chosen_section = opt["value"]
                    break

            if not chosen_section:
                # Fuzzy: check if any option value is contained in user response
                for opt in pdf_clar["options"]:
                    if opt["value"] in user_lower or opt["label"].lower() in user_lower:
                        chosen_section = opt["value"]
                        break

            if chosen_section and pdf_rag_service.is_available:
                original_query = pdf_clar["original_query"]
                log.info("PDF CLARIFICATION RESOLVED: section='%s' for query='%s'", chosen_section, original_query)
                pdf_result = await asyncio.to_thread(
                    pdf_rag_service.query,
                    original_query,
                    force_section=chosen_section,
                    chat_history=session.pdf_chat_history or [],
                    conversation_memory=session.pdf_conversation_memory or {},
                )

                # If the re-query itself returns clarification (shouldn't happen), just use it
                if pdf_result.get("type") == "clarification":
                    session.pending_pdf_clarification = {
                        "original_query": original_query,
                        "options": pdf_result["options"],
                    }
                    _save_and_respond(session, pdf_result["response"])
                    _db_update_bot(user_msg_id, pdf_result["response"])
                    _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                    _log_query_summary()
                    pdf_result["conversation_id"] = db_conv_id
                    pdf_result["message_id"] = user_msg_id
                    return _with_quota(pdf_result)

                session.last_intent = "PDF_QUERY"
                session.last_pdf_query = original_query
                _pdf_section = pdf_result.get("section")
                _pdf_topic = pdf_result.get("topic")
                _pdf_summary = PDFRAGService._summarize_for_history(pdf_result.get("response", ""))
                session.add_pdf_exchange(
                    original_query,
                    _pdf_summary,
                    _pdf_section,
                    _pdf_topic,
                    images=pdf_result.get("images", []),
                )
                _save_and_respond(session, pdf_result["response"])
                _db_update_bot(
                    user_msg_id,
                    pdf_result["response"],
                    pdf_images=pdf_result.get("images", []),
                    ui_controls=pdf_result.get("ui_controls", []),
                    navigation_actions=pdf_result.get("navigation_actions", []),
                )
                _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                _log_query_summary()
                pdf_result["conversation_id"] = db_conv_id
                pdf_result["message_id"] = user_msg_id
                return _with_quota(pdf_result)
            # If no match found, fall through to normal query processing

        # -- Step 4b: Global DB/documentation source gate (BEFORE continuity) --
        _source_route = _route_choice_override
        _source_route_authority = "user_choice" if _route_choice_override else None
        _source_route_confidence = 1.0 if _route_choice_override else 0.0
        _pdf_request_plan = None
        if not _skip_route_clarification and not getattr(session, "pending_agent_clarification", False):
            try:
                from pipeline.embedding_router import classify_with_scores as _route_embed_classify

                _route_intent, _route_conf, _route_scores = await asyncio.to_thread(
                    _route_embed_classify,
                    query,
                )
                _route_min_margin = getattr(config, "ROUTER_EMBEDDING_MARGIN_MIN", 0.06)
                _route_policy = assess_route_evidence(
                    _route_scores,
                    candidate_min_score=config.ROUTER_CLARIFICATION_MIN_SCORE,
                    auto_accept_score=config.ROUTER_CONFIDENCE_SKIP,
                    min_margin=_route_min_margin,
                )
                _source_route = _route_policy.route
                if _source_route:
                    _source_route_authority = "embedding"
                    _source_route_confidence = float(
                        _route_scores.get(_source_route, _route_conf) or 0.0
                    )
                log.info(
                    "GLOBAL SOURCE GATE: query=%r winner=%s confidence=%.3f "
                    "selected=%s policy=%s scores=%s",
                    query[:100],
                    _route_intent,
                    _route_conf,
                    _source_route,
                    _route_policy.reason,
                    {key: round(float(value), 3) for key, value in _route_scores.items()},
                )
                _route_needs_resolution = _route_policy.needs_adjudication
                _active_pdf_plan_needed = bool(
                    _source_route == "pdf_query"
                    and session.last_intent == "PDF_QUERY"
                    and pdf_rag_service.is_available
                    and not _pdf_request_plan
                )
                if (
                    (_route_needs_resolution or _active_pdf_plan_needed)
                    and getattr(config, "ROUTER_LLM_ADJUDICATION_ENABLED", True)
                ):
                    try:
                        _route_session_context = (
                            session_manager.get_context(conversation_id)
                            if has_context
                            else None
                        )
                        _route_planning_evidence = (
                            pdf_rag_service.source_route_planning_evidence(
                                query,
                                active_module_title=(
                                    session.last_pdf_section
                                    if session.last_intent == "PDF_QUERY"
                                    else None
                                ),
                            )
                            if pdf_rag_service.is_available
                            else {
                                "module_candidates": [],
                                "grounded_module": None,
                                "workflow_candidates": [],
                            }
                        )
                        _route_judgment = await asyncio.to_thread(
                            adjudicate_source_route,
                            query,
                            client=groq_client,
                            model=getattr(
                                config,
                                "ROUTER_LLM_ADJUDICATION_MODEL",
                                config.AGENT_MODEL_FAST,
                            ),
                            session_context=_route_session_context,
                            min_confidence=getattr(
                                config,
                                "ROUTER_LLM_ADJUDICATION_MIN_CONFIDENCE",
                                0.80,
                            ),
                            documentation_candidates=_route_planning_evidence.get(
                                "module_candidates", []
                            ),
                            grounded_documentation_module=(
                                _route_planning_evidence.get("grounded_module")
                            ),
                            workflow_candidates=_route_planning_evidence.get(
                                "workflow_candidates", []
                            ),
                            max_tokens=getattr(
                                config,
                                "ROUTER_LLM_ADJUDICATION_MAX_TOKENS",
                                320,
                            ),
                        )
                        log.info(
                            "GLOBAL SOURCE ADJUDICATOR: status=%s route=%s "
                            "confidence=%.3f basis=%s interaction=%s "
                            "grounded_module=%s reason=%s",
                            _route_judgment.status,
                            _route_judgment.route,
                            _route_judgment.confidence,
                            _route_judgment.basis,
                            _route_judgment.requested_interaction,
                            _route_planning_evidence.get("grounded_module"),
                            _route_judgment.reason,
                        )
                        log_json(
                            "source_route_adjudication",
                            trace_id=trace_id,
                            embedding_winner=_route_intent,
                            embedding_confidence=round(float(_route_conf), 4),
                            embedding_scores={
                                key: round(float(value), 4)
                                for key, value in _route_scores.items()
                            },
                            status=_route_judgment.status,
                            selected_route=_route_judgment.route,
                            llm_confidence=round(_route_judgment.confidence, 4),
                            basis=_route_judgment.basis,
                            requested_interaction=(
                                _route_judgment.requested_interaction
                            ),
                            grounded_documentation_module=(
                                _route_planning_evidence.get("grounded_module")
                            ),
                        )
                        if _route_judgment.resolved:
                            _source_route = _route_judgment.route
                            _source_route_authority = "llm_adjudicator"
                            _source_route_confidence = _route_judgment.confidence
                            if _source_route == "pdf_query":
                                _pdf_request_plan = (
                                    _route_judgment.documentation_plan
                                )
                            _route_needs_resolution = False
                            log.info(
                                "GLOBAL SOURCE ADJUDICATOR: reusable_pdf_plan=%s",
                                bool(_pdf_request_plan),
                            )
                    except Exception as _adjudication_exc:
                        log.warning(
                            "GLOBAL SOURCE ADJUDICATOR integration failed; "
                            "retaining user clarification: %s",
                            _adjudication_exc,
                        )

                if _route_needs_resolution and _route_policy.clarify_if_unresolved:
                    route_clar = build_route_clarification(query, _route_scores)
                    session.pending_route_clarification = route_clar
                    msg = _format_route_clarification_message(route_clar)
                    log.info(
                        "ROUTE CLARIFICATION ASKED: query=%r scores=%s",
                        query[:100],
                        route_clar.get("scores"),
                    )
                    _save_and_respond(session, msg)
                    _db_update_bot(user_msg_id, msg)
                    _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                    _log_query_summary()
                    return _with_quota({
                        "type": "clarification",
                        "response": msg,
                        "options": route_clar.get("options") or [],
                        "field": "route",
                        "allow_free_text": route_clar.get("allow_free_text", False),
                        "input_locked": route_clar.get("input_locked", True),
                        "disable_input_until_choice": route_clar.get("disable_input_until_choice", True),
                        "selection_required": route_clar.get("selection_required", True),
                        "choice_input_mode": route_clar.get("choice_input_mode", "buttons_only"),
                        "lock_reason": route_clar.get("lock_reason", ""),
                        "conversation_id": db_conv_id,
                        "message_id": user_msg_id,
                    })
            except Exception as _route_gate_exc:
                log.warning("GLOBAL SOURCE GATE failed: %s", _route_gate_exc)

        # A confident live-data request starts a DB turn even when the previous
        # exchange used PDF documentation.
        if session.last_intent == "PDF_QUERY" and _source_route == "db_query":
            log.info("GLOBAL SOURCE GATE: live-data request overrides prior PDF context")
            session.last_intent = None

        # -- Step 4c: Context-aware PDF turn resolution (BEFORE routers) --
        if session.last_intent == "PDF_QUERY" and pdf_rag_service.is_available:
            _step4c_session_ctx = session_manager.get_context(conversation_id) if has_context else None
            _pdf_turn = pdf_rag_service.resolve_precomputed_pdf_turn(
                query,
                _pdf_request_plan,
                session.last_pdf_section,
            )
            if _pdf_turn:
                log.info(
                    "PDF TURN: reused source plan relation=%s module=%r",
                    _pdf_turn.get("relation"),
                    _pdf_turn.get("force_section"),
                )
            else:
                _pdf_turn = await asyncio.to_thread(
                    pdf_rag_service.resolve_pdf_turn,
                    query,
                    _step4c_session_ctx,
                )
            _pdf_relation = _pdf_turn.get("relation", "unknown")
            _pdf_standalone = _pdf_turn.get("standalone_query") or query

            # Retain the existing signal/router path only as an availability fallback
            # if the structured continuity resolver cannot produce a valid decision.
            if _pdf_relation == "unknown":
                _signal_followup = _is_pdf_followup(query, session, pdf_rag_service)
                _followup_route = await asyncio.to_thread(
                    pdf_rag_service.classify_query,
                    query,
                    session_context=_step4c_session_ctx,
                )
                if _signal_followup:
                    _pdf_relation = "pdf_followup"
                    _pdf_standalone = _rewrite_pdf_query(query, session, groq_client)
                elif _followup_route == "pdf":
                    _pdf_relation = "pdf_new"
                else:
                    _pdf_relation = "db"
                log.info(
                    "PDF TURN FALLBACK: %r -> relation=%s signal=%s route=%s",
                    query[:80],
                    _pdf_relation,
                    _signal_followup,
                    _followup_route,
                )

            if _pdf_relation in ("pdf_followup", "pdf_new"):
                _is_pdf_continuation = _pdf_relation == "pdf_followup"
                rewritten = _pdf_standalone
                force_section = (
                    _pdf_turn.get("force_section")
                    or (
                        session.last_pdf_section
                        if _is_pdf_continuation
                        else None
                    )
                )
                topic_hint_override = session.last_pdf_topic if _is_pdf_continuation else None
                pdf_history = (session.pdf_chat_history or []) if _is_pdf_continuation else []
                pdf_memory = (session.pdf_conversation_memory or {}) if _is_pdf_continuation else {}
                if not _is_pdf_continuation:
                    session.clear_pdf_context(clear_memory=False)
                log.info(
                    "PDF TURN: relation=%s query=%r standalone=%r force_section=%r topic=%r",
                    _pdf_relation,
                    query,
                    rewritten,
                    force_section,
                    topic_hint_override,
                )
                pdf_result = await asyncio.to_thread(
                    pdf_rag_service.query,
                    rewritten,
                    force_section=force_section,
                    chat_history=pdf_history,
                    conversation_memory=pdf_memory,
                    is_domain_switch=not _is_pdf_continuation,
                    request_plan=_pdf_request_plan,
                )

                # Intercept ambiguity clarification
                if pdf_result.get("type") == "clarification":
                    session.pending_pdf_clarification = {
                        "original_query": rewritten,
                        "options": pdf_result["options"],
                    }
                    _save_and_respond(session, pdf_result["response"])
                    _db_update_bot(user_msg_id, pdf_result["response"])
                    _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                    _log_query_summary()
                    pdf_result["conversation_id"] = db_conv_id
                    pdf_result["message_id"] = user_msg_id
                    return _with_quota(pdf_result)

                session.last_intent = "PDF_QUERY"
                session.last_pdf_query = rewritten
                _pdf_section = pdf_result.get("section") or force_section
                _pdf_topic = pdf_result.get("topic") or topic_hint_override
                _pdf_summary = PDFRAGService._summarize_for_history(pdf_result.get("response", ""))
                session.add_pdf_exchange(
                    rewritten,
                    _pdf_summary,
                    _pdf_section,
                    _pdf_topic,
                    images=pdf_result.get("images", []),
                )
                _save_and_respond(session, pdf_result["response"])
                _db_update_bot(
                    user_msg_id,
                    pdf_result["response"],
                    pdf_images=pdf_result.get("images", []),
                    ui_controls=pdf_result.get("ui_controls", []),
                    navigation_actions=pdf_result.get("navigation_actions", []),
                )
                _save_log(db_conv_id, user_msg_id, intent=Intent.PDF_QUERY, session=session)
                _log_query_summary()
                pdf_result["conversation_id"] = db_conv_id
                pdf_result["message_id"] = user_msg_id
                return _with_quota(pdf_result)
            elif _pdf_relation == "db":
                log.info("PDF TURN: live-data request detected; continuing to SQL pipeline")
                session.last_intent = None

        # ── Step 5-A: LangGraph Multi-Agent Graph ────────────────────────────
        _use_graph = config.USE_AGENT_GRAPH
        _graph_loaded = agent_graph is not None
        log.info("ROUTING DECISION: USE_AGENT_GRAPH=%s, agent_graph=%s (id=%s)",
                 _use_graph, "None" if not _graph_loaded else "loaded", id(agent_graph) if agent_graph else "N/A")
        if _use_graph and _graph_loaded:
            log.info("ENTERING AGENT GRAPH PATH")
            from agents.state import make_initial_state

            _thread_config = {"configurable": {"thread_id": session_key}}

            # Check whether we are resuming a LangGraph interrupt (entity clarification).
            # If the user sent a genuinely new query instead of answering the clarification,
            # discard the old checkpoint and run a fresh invocation.
            _pending_agent_clar = getattr(session, "pending_agent_clarification", False)
            _should_resume_graph = False
            _validated_pdf_module_reply = None
            if _pending_agent_clar:
                _agent_clar_original = (
                    _pending_agent_clar.get("original_query", "")
                    if isinstance(_pending_agent_clar, dict) else ""
                )
                # Fast-path: when the pending clarification is cross_column, a bare
                # column-type keyword ("salesman", "customer", "product", "location")
                # is always a selection.
                _stored_cp = (
                    _pending_agent_clar.get("clarification_payload") or {}
                    if isinstance(_pending_agent_clar, dict) else {}
                )
                _clar_field = (_stored_cp.get("field") or "") if isinstance(_stored_cp, dict) else ""
                _CROSS_COL_KEYWORDS = {
                    "customer", "customers", "client", "clients",
                    "salesman", "salesmen", "salesperson", "salespeople",
                    "product", "products", "item", "items",
                    "location", "locations", "city", "cities", "branch", "branches",
                }
                _query_norm = (query or "").strip().lower()
                _is_cross_col_keyword = (
                    _clar_field == "cross_column" and _query_norm in _CROSS_COL_KEYWORDS
                )
                _is_pdf_module_reply = _clar_field == "pdf_module"
                if _is_pdf_module_reply:
                    _pdf_module_options = (
                        _stored_cp.get("options") or []
                        if isinstance(_stored_cp, dict)
                        else []
                    )
                    _pdf_module_allow_free_text = bool(
                        _stored_cp.get("allow_free_text", False)
                    )
                    _option_selected_module = None
                    try:
                        _option_index = int((query or "").strip()) - 1
                        if 0 <= _option_index < len(_pdf_module_options):
                            _option = _pdf_module_options[_option_index]
                            _option_selected_module = str(
                                _option.get("value")
                                or _option.get("label")
                                or ""
                            ).strip()
                    except (TypeError, ValueError):
                        _reply_norm = " ".join(
                            (query or "").strip().lower().split()
                        )
                        for _option in _pdf_module_options:
                            _label_norm = " ".join(
                                str(_option.get("label") or "")
                                .strip()
                                .lower()
                                .split()
                            )
                            _value_norm = " ".join(
                                str(_option.get("value") or "")
                                .strip()
                                .lower()
                                .split()
                            )
                            if (
                                _reply_norm
                                and _reply_norm in {_label_norm, _value_norm}
                            ):
                                _option_selected_module = str(
                                    _option.get("value")
                                    or _option.get("label")
                                    or ""
                                ).strip()
                                break
                    _reply_norm = " ".join(
                        (query or "").strip().lower().split()
                    )
                    _cancel_terms = {
                        "cancel",
                        "cancel option",
                        "clear",
                        "reset",
                        "nevermind",
                        "never mind",
                        "ignore",
                    }
                    if (
                        _reply_norm in _cancel_terms
                        or str(_option_selected_module or "").strip().lower()
                        == "cancel"
                    ):
                        log.info(
                            "PDF MODULE CLARIFICATION: cancelled by user"
                        )
                        session.pending_agent_clarification = False
                        msg = (
                            "Okay, I cleared that pending clarification. "
                            "What would you like to check next?"
                        )
                        _save_and_respond(session, msg)
                        _db_update_bot(user_msg_id, msg)
                        _save_log(
                            db_conv_id,
                            user_msg_id,
                            intent=Intent.UNKNOWN,
                            session=session,
                        )
                        _log_query_summary()
                        _charge_tokens()
                        return _with_quota({
                            "type": "text",
                            "response": msg,
                            "input_locked": False,
                            "conversation_id": db_conv_id,
                            "message_id": user_msg_id,
                        })
                    if (
                        not _option_selected_module
                        and not _pdf_module_allow_free_text
                    ):
                        _clarification_question = _stored_cp.get(
                            "question",
                            "Which form or module are you referring to?",
                        )
                        log.info(
                            "PDF MODULE CLARIFICATION: free text blocked "
                            "while choices are locked query=%r",
                            query[:100],
                        )
                        _save_and_respond(session, _clarification_question)
                        _db_update_bot(
                            user_msg_id,
                            _clarification_question,
                        )
                        _save_log(
                            db_conv_id,
                            user_msg_id,
                            intent=Intent.UNKNOWN,
                            session=session,
                        )
                        _log_query_summary()
                        _charge_tokens()
                        return _with_quota({
                            "type": "clarification",
                            "response": _clarification_question,
                            "options": _pdf_module_options,
                            "field": "pdf_module",
                            "allow_free_text": False,
                            "input_locked": _stored_cp.get(
                                "input_locked",
                                True,
                            ),
                            "disable_input_until_choice": _stored_cp.get(
                                "disable_input_until_choice",
                                True,
                            ),
                            "selection_required": _stored_cp.get(
                                "selection_required",
                                True,
                            ),
                            "choice_input_mode": _stored_cp.get(
                                "choice_input_mode",
                                "buttons_only",
                            ),
                            "lock_reason": _stored_cp.get(
                                "lock_reason",
                                "",
                            ),
                            "conversation_id": db_conv_id,
                            "message_id": user_msg_id,
                        })
                    if _option_selected_module and pdf_rag_service.is_available:
                        _validated_pdf_module_reply = (
                            pdf_rag_service.canonical_module_title(
                                _option_selected_module
                            )
                            or pdf_rag_service.resolve_explicit_module_title(
                                _option_selected_module
                            )
                            or _option_selected_module
                        )
                    elif _pdf_module_allow_free_text:
                        _validated_pdf_module_reply = (
                            pdf_rag_service.resolve_explicit_module_title(query)
                            if pdf_rag_service.is_available
                            else None
                        )
                    else:
                        _validated_pdf_module_reply = None
                    if not _validated_pdf_module_reply:
                        _clarification_question = _stored_cp.get(
                            "question",
                            "Which form or module are you referring to?",
                        )
                        log.info(
                            "PDF MODULE CLARIFICATION: reply=%r did not "
                            "resolve to one indexed module; asking again",
                            query[:100],
                        )
                        _save_and_respond(session, _clarification_question)
                        _db_update_bot(
                            user_msg_id,
                            _clarification_question,
                        )
                        _save_log(
                            db_conv_id,
                            user_msg_id,
                            intent=Intent.UNKNOWN,
                            session=session,
                        )
                        _log_query_summary()
                        _charge_tokens()
                        return _with_quota({
                            "type": "clarification",
                            "response": _clarification_question,
                            "options": _pdf_module_options,
                            "field": "pdf_module",
                            "allow_free_text": _pdf_module_allow_free_text,
                            "input_locked": _stored_cp.get(
                                "input_locked",
                                False,
                            ),
                            "disable_input_until_choice": _stored_cp.get(
                                "disable_input_until_choice",
                                False,
                            ),
                            "selection_required": _stored_cp.get(
                                "selection_required",
                                False,
                            ),
                            "choice_input_mode": _stored_cp.get(
                                "choice_input_mode",
                                "free_text",
                            ),
                            "lock_reason": _stored_cp.get("lock_reason", ""),
                            "conversation_id": db_conv_id,
                            "message_id": user_msg_id,
                        })
                    log.info(
                        "PDF MODULE CLARIFICATION: reply resolved to %r",
                        _validated_pdf_module_reply,
                    )
                    session.pending_agent_clarification = False
                    _should_resume_graph = True
                elif _is_cross_col_keyword:
                    log.info("AGENT CLARIFICATION: '%s' fast-path cross-column keyword → SELECTION", query)
                    session.pending_agent_clarification = False
                    _should_resume_graph = True
                else:
                    _clar_question = _stored_cp.get("question", "") if isinstance(_stored_cp, dict) else ""
                    _clar_result = classify_clarification_response(query, _clar_question, _agent_clar_original, groq_client)
                    if _clar_result == "CANCEL_RESET":
                        log.info("AGENT CLARIFICATION: '%s' cancelled/reset by user", query[:60])
                        session.pending_agent_clarification = False
                        msg = "Okay, I cleared that pending clarification. What would you like to check next?"
                        _save_and_respond(session, msg)
                        _db_update_bot(user_msg_id, msg)
                        _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                        _log_query_summary()
                        _charge_tokens()
                        return _with_quota({"type": "text", "response": msg,
                                            "conversation_id": db_conv_id, "message_id": user_msg_id})
                    if _clar_result == "NEW_QUERY":
                        log.info("AGENT CLARIFICATION: '%s' → NEW_QUERY, clearing pending", query[:60])
                        session.pending_agent_clarification = False
                    elif _clar_result == "FUSED_RESPONSE":
                        # Answer to the clarification — fuse it with the original query
                        # so full context is preserved before graph processing.
                        fused = _fuse_clarification_response(
                            original_query=_agent_clar_original,
                            clarifier_question=_clar_question,
                            user_answer=query,
                            groq_client=groq_client,
                        )
                        if fused and fused != query:
                            log.info(
                                "CLARIFICATION FUSED: original=%r answer=%r → fused=%r",
                                _agent_clar_original, query, fused,
                            )
                            query = fused
                        else:
                            log.info(
                                "AGENT CLARIFICATION SKIPPED: '%s' — fusion unchanged",
                                query[:60],
                            )
                        session.pending_agent_clarification = False
                    else:
                        # SELECTION — user picked from options, resume graph
                        session.pending_agent_clarification = False
                        _should_resume_graph = True

            if _should_resume_graph:
                # State-based clarification (Python<3.11): schema_entity returned
                # needs_clarification=True without using interrupt(). Apply the
                # user's choice and run a fresh graph invocation.
                _is_state_clar = (
                    isinstance(_pending_agent_clar, dict)
                    and _pending_agent_clar.get("is_state_clarification")
                )
                if _is_state_clar:
                    _stored_cp = _pending_agent_clar.get("clarification_payload") or {}
                    _original_q = _pending_agent_clar.get("original_query") or query
                    _resolved_from_clar = {}
                    _preprocessed_q = _original_q  # default: re-run with original query
                    _pdf_module_clarification = False
                    try:
                        from agents.schema_entity import _apply_clarification_choice
                        from pipeline.clarification import (
                            ClarificationRequest, ClarificationOption, resolve_clarification,
                        )
                        _cr_opts = [
                            ClarificationOption(label=o.get("label", ""), value=o.get("value", ""))
                            for o in _stored_cp.get("options", [])
                        ]
                        _cr_obj = ClarificationRequest(
                            question=_stored_cp.get("question", ""),
                            options=_cr_opts,
                            field=_stored_cp.get("field", ""),
                            original_query=_original_q,
                            allow_multiple=_stored_cp.get("allow_multiple", False),
                            cross_ref=_stored_cp.get("cross_ref") or "",
                            matches_by_col=_stored_cp.get("matches_by_col") or None,
                        )
                        # Apply the user's clarification choice structurally — produce
                        # resolved entities (e.g. _brand_filters) instead of mutating
                        # the query string. The graph re-runs on the TRUE original
                        # query with these entities pre-resolved, so SQL generation
                        # gets a hard LIKE filter on the chosen column.
                        _ee = getattr(_agent_deps, "entity_extractor", None) if "_agent_deps" in dir() else None
                        _resolved_from_clar = _apply_clarification_choice(
                            query, {}, _cr_obj, entity_extractor=_ee,
                        )
                        if _stored_cp.get("field") == "pdf_module":
                            _selected_pdf_module = str(
                                _validated_pdf_module_reply
                                or _resolved_from_clar.get("pdf_module")
                                or ""
                            ).strip()
                            if _selected_pdf_module:
                                _preprocessed_q = (
                                    f"{_original_q} in the "
                                    f"{_selected_pdf_module} form"
                                )
                                _resolved_from_clar = {}
                                _pdf_module_clarification = True
                                log.info(
                                    "PDF MODULE CLARIFICATION: scoped original "
                                    "request to module=%r",
                                    _selected_pdf_module,
                                )
                        # For cross_column resumes, stash a collision marker so the
                        # presenter can produce a "no rows + alternatives" message
                        # if the chosen column returns 0 rows.
                        if _stored_cp.get("field") == "cross_column" and _cr_obj.cross_ref:
                            _matches_by_col = _stored_cp.get("matches_by_col") or {}
                            _bf = _resolved_from_clar.get("_brand_filters") or {}
                            _chosen_col_name = next(iter(_bf.keys()), None) if _bf else None
                            _col_type_map = {}
                            if _ee is not None:
                                _col_type_map = {
                                    getattr(_ee, "_customer_col", None) or "Customer Name": "customer",
                                    getattr(_ee, "_product_col", None) or "Product Name": "product",
                                    getattr(_ee, "_salesman_col", None) or "Salesman": "salesman",
                                    getattr(_ee, "_location_col", None) or "Location Name": "location",
                                }
                            _chosen_col_type = _col_type_map.get(_chosen_col_name) if _chosen_col_name else None
                            _all_cols = list(_matches_by_col.keys()) if _matches_by_col else []
                            _other_cols = [c for c in _all_cols if c != _chosen_col_type]
                            _resolved_from_clar["_cross_column_collision"] = {
                                "ref": _cr_obj.cross_ref,
                                "chosen": _chosen_col_type,
                                "chosen_col_name": _chosen_col_name,
                                "other_cols": _other_cols,
                                "all_cols": _all_cols,
                            }
                        log.info("STATE CLAR RESUME: resolved=%s", list(_resolved_from_clar.keys()))
                    except Exception as _clar_apply_err:
                        log.warning("STATE CLAR apply failed: %s", _clar_apply_err)
                    _clar_initial_state = make_initial_state(
                        user_query=_original_q,
                        preprocessed_query=_preprocessed_q,
                        session_id=session_key,
                        base_question=getattr(session, "base_question", None),
                        last_standalone_query=getattr(session, "last_standalone_query", None),
                        base_sql=getattr(session, "base_sql", None),
                        base_structural=getattr(session, "base_structural", {}) or {},
                        base_result_summary=getattr(session, "base_result_summary", None),
                        last_intent=getattr(session, "last_intent", None),
                        has_session_context=has_context,
                        pre_resolved_entities=_resolved_from_clar or {},
                        is_followup=False,
                        recent_turns=list(getattr(session, "message_history", [])[-4:]),
                        last_result_top_entity=getattr(session, "last_result_top_entity", None),
                        last_result_shape=getattr(session, "last_result_shape", None),
                        query_chain=getattr(session, "query_chain", None),
                        prior_query_frame=getattr(session, "query_frame", {}) or {},
                        query_frame_action=getattr(session, "query_frame_action", None),
                        query_frame_confidence=getattr(session, "query_frame_confidence", 0.0),
                        query_frame_rationale=getattr(session, "query_frame_rationale", None),
                        company_country=session.entity_slots.get("company_country", ""),
                        pdf_chat_history=getattr(session, "pdf_chat_history", []) or [],
                        pdf_conversation_memory=getattr(session, "pdf_conversation_memory", {}) or {},
                        source_route_override=(
                            "pdf_query"
                            if _pdf_module_clarification
                            else None
                        ),
                        source_route_confidence=(
                            1.0 if _pdf_module_clarification else 0.0
                        ),
                        source_route_authority=(
                            "user_clarification"
                            if _pdf_module_clarification
                            else None
                        ),
                    )
                    try:
                        _result_state = await agent_graph.ainvoke(
                            _clar_initial_state, config=_thread_config
                        )
                    except Exception as _clar_resume_err:
                        log.warning("AGENT GRAPH state-clar resume failed: %s", _clar_resume_err)
                        _result_state = {
                            "final_response": _build_runtime_error_message(
                                query,
                                reason="I couldn't finish the clarification update.",
                                base_question=getattr(session, "base_question", ""),
                                query_frame=getattr(session, "query_frame", None),
                            ),
                            "final_intent": None, "final_sql": None, "rows": [],
                            "needs_clarification": False,
                        }
                else:
                    # Real LangGraph interrupt (Python 3.11+): resume via Command
                    try:
                        from langgraph.types import Command as _LGCommand
                        _result_state = await agent_graph.ainvoke(
                            _LGCommand(resume=query), config=_thread_config
                        )
                    except Exception as _resume_err:
                        log.warning("AGENT GRAPH resume failed: %s", _resume_err)
                        _result_state = {
                            "final_response": _build_runtime_error_message(
                                query,
                                reason="I couldn't resume the pending clarification cleanly.",
                                base_question=getattr(session, "base_question", ""),
                                query_frame=getattr(session, "query_frame", None),
                            ),
                            "final_intent": None, "final_sql": None, "rows": [],
                            "needs_clarification": False,
                        }
                # Multi-step clarification: graph may interrupt again after resume
                _ag_interrupts = _result_state.get("__interrupt__") or []
                if _ag_interrupts:
                    _cp = _ag_interrupts[0]
                    _clarif_payload = _cp.value if hasattr(_cp, "value") else _cp
                    if not isinstance(_clarif_payload, dict):
                        _clarif_payload = {"question": str(_clarif_payload)}
                    _clarif_q = _clarif_payload.get("question", "Please clarify your selection.")
                    _clarif_opts = _clarif_payload.get("options", [])
                    _clarif_field = _clarif_payload.get("field", "entity")
                    _clarif_col_groups = _clarif_payload.get("column_groups")
                    session.pending_agent_clarification = {
                        "original_query": query,
                        "clarification_payload": _clarif_payload,
                        "is_state_clarification": True,
                    }
                    _save_and_respond(session, _clarif_q)
                    _db_update_bot(user_msg_id, _clarif_q)
                    _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                    _log_query_summary()
                    _charge_tokens()
                    _clarif_resp = {
                        "type": "clarification",
                        "response": _clarif_q,
                        "options": _clarif_opts,
                        "field": _clarif_field,
                        "conversation_id": db_conv_id,
                        "message_id": user_msg_id,
                    }
                    if _clarif_col_groups:
                        _clarif_resp["column_groups"] = _clarif_col_groups
                    return _with_quota(_clarif_resp)
            else:
                # Fresh invocation
                _initial_agent_state = make_initial_state(
                    user_query=user_query,
                    preprocessed_query=query,
                    session_id=session_key,
                    base_question=getattr(session, "base_question", None),
                    last_standalone_query=getattr(session, "last_standalone_query", None),
                    base_sql=getattr(session, "base_sql", None),
                    base_structural=getattr(session, "base_structural", {}) or {},
                    base_result_summary=getattr(session, "base_result_summary", None),
                    last_intent=getattr(session, "last_intent", None),
                    has_session_context=has_context,
                    pre_resolved_entities=getattr(session, "last_resolved_entities", None),
                    is_followup=getattr(session, "is_followup", False),
                    recent_turns=list(getattr(session, "message_history", [])[-4:]),
                    last_result_top_entity=getattr(session, "last_result_top_entity", None),
                    last_result_shape=getattr(session, "last_result_shape", None),
                    query_chain=getattr(session, "query_chain", None),
                    prior_query_frame=getattr(session, "query_frame", {}) or {},
                    query_frame_action=getattr(session, "query_frame_action", None),
                    query_frame_confidence=getattr(session, "query_frame_confidence", 0.0),
                    query_frame_rationale=getattr(session, "query_frame_rationale", None),
                    company_country=session.entity_slots.get("company_country", ""),
                    last_date_keyword=getattr(session, "last_date_keyword", None),
                    last_date_from=getattr(session, "last_date_from", None),
                    last_date_to=getattr(session, "last_date_to", None),
                    last_result_rows_compact=getattr(session, "last_result_rows_compact", None),
                    pdf_chat_history=getattr(session, "pdf_chat_history", []) or [],
                    pdf_conversation_memory=getattr(session, "pdf_conversation_memory", {}) or {},
                    source_route_override=_source_route,
                    source_route_confidence=_source_route_confidence,
                    source_route_authority=_source_route_authority,
                    pdf_request_plan=_pdf_request_plan,
                )
                try:
                    _result_state = await agent_graph.ainvoke(
                        _initial_agent_state, config=_thread_config
                    )
                except Exception as _gi:
                    log.error("AGENT GRAPH error: %s\n%s", _gi, traceback.format_exc())
                    _result_state = {
                        "final_response": _build_runtime_error_message(
                            query,
                            reason="Temporary processing issue.",
                            base_question=getattr(session, "base_question", ""),
                            query_frame=getattr(session, "query_frame", None),
                        ),
                        "final_intent": None, "final_sql": None, "rows": [],
                        "needs_clarification": False,
                    }
                # LangGraph 0.2.76+ stores interrupt payload in state instead of raising
                _ag_interrupts = _result_state.get("__interrupt__") or []
                if _ag_interrupts:
                    _cp = _ag_interrupts[0]
                    _clarif_payload = _cp.value if hasattr(_cp, "value") else _cp
                    if not isinstance(_clarif_payload, dict):
                        _clarif_payload = {"question": str(_clarif_payload)}
                    _clarif_q = _clarif_payload.get("question", "Please clarify your selection.")
                    _clarif_opts = _clarif_payload.get("options", [])
                    _clarif_field = _clarif_payload.get("field", "entity")
                    _clarif_col_groups = _clarif_payload.get("column_groups")
                    _prev_pending_for_orig = _pending_agent_clar if isinstance(_pending_agent_clar, dict) else None
                    _true_orig_q = (_prev_pending_for_orig or {}).get("original_query") or query
                    session.pending_agent_clarification = {
                        "original_query": _true_orig_q,
                        "clarification_payload": _clarif_payload,
                        "is_state_clarification": True,
                    }
                    _save_and_respond(session, _clarif_q)
                    _db_update_bot(user_msg_id, _clarif_q)
                    _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                    _log_query_summary()
                    _charge_tokens()
                    _clarif_resp = {
                        "type": "clarification",
                        "response": _clarif_q,
                        "options": _clarif_opts,
                        "field": _clarif_field,
                        "conversation_id": db_conv_id,
                        "message_id": user_msg_id,
                    }
                    if _clarif_col_groups:
                        _clarif_resp["column_groups"] = _clarif_col_groups
                    return _with_quota(_clarif_resp)

            # ── Extract results from agent graph state ──
            _ag_msg = _result_state.get("final_response") or _build_runtime_error_message(
                query,
                reason="The agent graph didn't return a usable final response.",
                base_question=getattr(session, "base_question", ""),
                query_frame=getattr(session, "query_frame", None),
            )
            _ag_sql = _result_state.get("final_sql") or _result_state.get("generated_sql")
            _ag_rows = _result_state.get("rows", [])
            _ag_columns = _result_state.get("columns", [])
            _ag_intent_str = _result_state.get("final_intent") or "UNKNOWN"
            _ag_is_followup = _result_state.get("is_followup", False)
            _ag_warnings = _result_state.get("warnings", [])
            _ag_suggestions = _result_state.get("suggestions", [])
            _ag_reasoning = _result_state.get("sql_reasoning")
            _ag_execution_error = _result_state.get("execution_error")
            _ag_pdf_images = _result_state.get("pdf_images") or []
            _ag_pdf_ui_controls = _result_state.get("pdf_ui_controls") or []
            _ag_pdf_navigation_actions = (
                _result_state.get("pdf_navigation_actions") or []
            )
            session.last_trace_state = {
                "trace_id": trace_id,
                "intent": _result_state.get("intent"),
                "final_intent": _ag_intent_str,
                "is_followup": _result_state.get("is_followup", False),
                "followup_kind": _result_state.get("followup_kind"),
                "clear_context": _result_state.get("clear_context", False),
                "topic_shifted": _result_state.get("topic_shifted", False),
                "standalone_query": _result_state.get("standalone_query"),
                "query_frame_action": _result_state.get("query_frame_action"),
                "query_frame_confidence": _result_state.get("query_frame_confidence"),
                "query_frame_rationale": _result_state.get("query_frame_rationale"),
                "query_frame": _result_state.get("query_frame") or {},
                "frame_transition": _result_state.get("frame_transition") or {},
                "frame_delta": _result_state.get("frame_delta") or {},
                "reference_bindings": _result_state.get("reference_bindings") or [],
                "transition_type": _result_state.get("transition_type"),
                "transition_confidence": _result_state.get("transition_confidence"),
                "transition_authority": _result_state.get("transition_authority"),
                "execution_shape": _result_state.get("execution_shape"),
                "semantic_contract_issues": _result_state.get("semantic_contract_issues") or [],
                "failure_stage": _result_state.get("failure_stage"),
                "response_class": _result_state.get("response_class"),
                "router_rationale": _result_state.get("router_rationale"),
                "inherited_entities": _result_state.get("inherited_entities") or {},
                "inherited_period_keyword": _result_state.get("inherited_period_keyword"),
                "date_keyword": _result_state.get("date_keyword"),
                "verifier_result": _result_state.get("verifier_result"),
                "verifier_issues": _result_state.get("verifier_issues") or [],
                "confidence": _result_state.get("confidence"),
                "replan_hint": _result_state.get("replan_hint"),
                "row_count": len(_ag_rows),
                "execution_error": _ag_execution_error,
            }
            _debug_trace = None
            if config.CHAT_DEBUG_TRACE:
                _debug_trace = {
                    "trace_id": trace_id,
                    "trace_state": session.last_trace_state,
                    "query_frame": _result_state.get("query_frame") or {},
                    "warnings": _ag_warnings,
                    "suggestions": _ag_suggestions,
                    "confidence": _result_state.get("confidence"),
                    "verifier_result": _result_state.get("verifier_result"),
                    "verifier_issues": _result_state.get("verifier_issues") or [],
                    "replan_hint": _result_state.get("replan_hint"),
                    "standalone_query": _result_state.get("standalone_query"),
                    "final_sql": _ag_sql,
                }
            log.info(
                "TRACE STATE %s: intent=%s final=%s followup=%s kind=%s clear=%s topic_shift=%s transition_type=%s rows=%d conf=%s verifier=%s frame_action=%s transition=%s rationale=%s frame=%s inherited_period=%s effective_period=%s failure_stage=%s response_class=%s reroute=%s",
                trace_id,
                session.last_trace_state["intent"],
                _ag_intent_str,
                session.last_trace_state["is_followup"],
                session.last_trace_state["followup_kind"],
                session.last_trace_state["clear_context"],
                session.last_trace_state["topic_shifted"],
                session.last_trace_state["transition_type"],
                len(_ag_rows),
                session.last_trace_state["confidence"],
                session.last_trace_state["verifier_result"],
                session.last_trace_state["query_frame_action"],
                session.last_trace_state["frame_transition"],
                session.last_trace_state["query_frame_rationale"],
                session.last_trace_state["query_frame"],
                session.last_trace_state["inherited_period_keyword"],
                session.last_trace_state["date_keyword"],
                session.last_trace_state["failure_stage"],
                session.last_trace_state["response_class"],
                _result_state.get("restart_with_query"),
            )

            # Map intent string to Intent enum
            try:
                _ag_intent = Intent[_ag_intent_str] if _ag_intent_str in Intent.__members__ else Intent.UNKNOWN
            except (KeyError, AttributeError):
                _ag_intent = Intent.UNKNOWN

            # Handle state-based clarifications (schema_entity or knowledge agent).
            # Stores full payload so the resume handler can apply the user's choice.
            if _result_state.get("needs_clarification") and _result_state.get("clarification_payload"):
                _cp = _result_state["clarification_payload"]
                _q = _cp.get("question", "Please clarify:")
                session.pending_agent_clarification = {
                    "original_query": query,
                    "clarification_payload": _cp,
                    "is_state_clarification": True,
                    "pending_frame_delta": _result_state.get("frame_delta") or {},
                }
                _save_and_respond(session, _q)
                _db_update_bot(user_msg_id, _q)
                _save_log(db_conv_id, user_msg_id, intent=Intent.UNKNOWN, session=session)
                _log_query_summary()
                _charge_tokens()
                _clarification_response = {
                    "type": "clarification",
                    "response": _q,
                    "options": _cp.get("options", []),
                    "field": _cp.get("field", "entity"),
                    "conversation_id": db_conv_id,
                    "message_id": user_msg_id,
                }
                for _clarification_key in (
                    "allow_free_text",
                    "input_locked",
                    "disable_input_until_choice",
                    "selection_required",
                    "choice_input_mode",
                    "lock_reason",
                ):
                    if _clarification_key in _cp:
                        _clarification_response[_clarification_key] = _cp[
                            _clarification_key
                        ]
                return _with_quota(_clarification_response)

            # ── Update session state ──
            session.last_intent = _ag_intent_str
            session.last_access = datetime.now()
            if _ag_sql and not _ag_execution_error and not _result_state.get("needs_clarification"):
                session.last_sql = _ag_sql
                _stored_q = query
                session.last_question = _stored_q
                # Persist the rewritten standalone_query so subsequent follow-ups
                # in the same chain can see what was ACTUALLY executed (e.g.
                # "total sales excluding GST for last month"), not just the raw
                # user input ("excluding gst amount how much sales").
                _ag_standalone = _result_state.get("standalone_query") or query
                session.last_standalone_query = _ag_standalone
                _ag_query_frame = _result_state.get("query_frame") or {}
                if not _ag_query_frame:
                    try:
                        from pipeline.query_frame import seed_query_frame_from_turn
                        _ag_query_frame = seed_query_frame_from_turn(
                            query=_ag_standalone,
                            sql=_ag_sql,
                            date_keyword=_result_state.get("date_keyword"),
                            resolved_entities=_result_state.get("resolved_entities", {}) or {},
                        )
                        if _ag_query_frame:
                            log.info("[Session] query_frame seeded from executed turn: %s", _ag_query_frame)
                    except Exception as _frame_seed_err:
                        log.warning("[Session] query_frame seed failed: %s", _frame_seed_err)
                if _ag_query_frame and not _ag_query_frame.get("limit") and _ag_sql:
                    try:
                        from pipeline.structural_extractor import extract_structural as _frame_extract_structural
                        _frame_structural = _frame_extract_structural(_ag_sql)
                        _frame_top_n = _frame_structural.get("top_n")
                        if _frame_top_n and _ag_query_frame.get("intent") in {"top", "bottom"}:
                            _ag_query_frame = dict(_ag_query_frame)
                            _ag_query_frame["limit"] = int(_frame_top_n)
                            log.info(
                                "[Session] query_frame enriched from executed SQL: limit=%s",
                                _frame_top_n,
                            )
                    except Exception as _frame_enrich_err:
                        log.warning("[Session] query_frame limit enrich failed: %s", _frame_enrich_err)
                if _ag_query_frame:
                    session.query_frame = _ag_query_frame
                    log.info("[Session] query_frame updated: %s", _ag_query_frame)
                session.query_frame_action = _result_state.get("query_frame_action")
                qf_conf = _result_state.get("query_frame_confidence")
                try:
                    session.query_frame_confidence = float(qf_conf or 0.0)
                except Exception:
                    session.query_frame_confidence = 0.0
                session.query_frame_rationale = _result_state.get("query_frame_rationale")
                # Always update the session anchor to reflect the most recently
                # executed query. This prevents stale context (e.g. "last month")
                # from leaking into follow-up turns after the user changed the
                # time period (e.g. "sales in january" → "excluding gst").
                # base_question is set to the standalone_query when the current
                # turn is a follow-up (so it reflects the actual resolved period),
                # otherwise the raw user query is used as the anchor.
                from pipeline.structural_extractor import extract_structural as _extract_structural
                if _ag_is_followup:
                    session.base_question = _ag_standalone
                else:
                    session.base_question = _stored_q
                session.base_sql = _ag_sql
                session.base_structural = _extract_structural(_ag_sql)
                session.base_result_summary = _build_result_summary(
                    _ag_rows, _result_state.get("columns", [])
                )
                session.clear_pdf_context(clear_memory=False)
                # Store resolved entities for follow-up continuity (agent graph path).
                # Two reasons to wipe the inherited session slots:
                #   1. clear_context=true — router saw an explicit reject phrase
                #      ("i am not asking about X", "ignore that", "forget that").
                #   2. topic_shifted=true — schema_entity's deterministic gate
                #      detected the user moved away from the prior subject (no
                #      continuation signal AND no entity name in raw query).
                # Without (2), Turn N's clean aggregate query (no entity in rows)
                # leaves last_resolved_entities and last_result_top_entity holding
                # stale subject from Turn N-2, and Turn N+1's harmless "of that"
                # demonstrative re-inherits that stale subject via continuity gate
                # OR last_result_top_entity synthesis.
                _ag_clear_context = bool(_result_state.get("clear_context", False))
                _ag_topic_shifted = bool(_result_state.get("topic_shifted", False))
                _ag_resolved = _result_state.get("resolved_entities", {})
                if _ag_clear_context or _ag_topic_shifted:
                    session.last_table = None
                    session.last_customer = None
                    session.last_product = None
                    session.last_salesman = None
                    session.last_date_from = None
                    session.last_date_to = None
                    session.last_rows = None
                    session.last_intent = None
                    session.clear_pdf_context(clear_memory=_ag_clear_context)
                    session.pending_clarification = None
                    session.pending_agent_clarification = False
                    session.pending_pdf_clarification = None
                    session.pending_route_clarification = None
                    session.pending_product_refinement = None
                    session.last_resolved_entities = {}
                    session.last_result_top_entity = None
                    session.last_result_rows_compact = []
                    session.last_date_keyword = None
                    session.last_standalone_query = None
                    session.last_question = None
                    session.base_question = None
                    session.base_sql = None
                    session.base_intent = None
                    session.base_structural = {}
                    session.base_result_summary = None
                    session.query_chain = []
                    session.query_frame = {}
                    session.query_frame_action = None
                    session.query_frame_confidence = 0.0
                    session.query_frame_rationale = None
                    session.last_result_shape = None
                    session.rolling_summary = ""
                    if hasattr(session, "message_history") and isinstance(session.message_history, list):
                        # Keep only the current turn's user message as the new
                        # baseline so a topic shift does not drag old transcript
                        # history into the next prompt. The current bot reply is
                        # added later in the normal flow.
                        session.message_history = session.message_history[-1:]
                    if hasattr(session, "context") and session.context is not None:
                        session.context.clear()
                        if hasattr(session.context, "history") and session.context.history is not None:
                            session.context.history.clear()
                        session.context.rolling_summary = None
                    if hasattr(session, "entity_slots") and isinstance(session.entity_slots, dict):
                        for _slot_key in ("customer", "product", "salesman", "date_from", "date_to", "metric", "table", "last_topic"):
                            session.entity_slots[_slot_key] = None
                        session.entity_slots["intent_history"] = []
                    log.info(
                        "[Session] %s — wiped last_resolved_entities / top_entity / rows_compact",
                        "clear_context=true" if _ag_clear_context else "topic_shifted=true",
                    )
                elif _ag_resolved:
                    session.last_resolved_entities = _ag_resolved
                    if _ag_resolved.get("salesman"):
                        session.last_salesman = _ag_resolved.get("salesman")

                # Persist this turn's date keyword so the next turn can inherit it
                # when the user says "in this", "his date", etc. (date_from/date_to
                # are intentionally NOT extracted here — schema_entity re-resolves
                # the keyword against last_standalone_query on the next turn.)
                _ag_date_kw = _result_state.get("date_keyword")
                if _ag_date_kw:
                    session.last_date_keyword = _ag_date_kw
                elif "period_keyword" in (
                    (_result_state.get("frame_delta") or {}).get("clear_slots") or []
                ):
                    session.last_date_keyword = None
                    session.last_date_from = None
                    session.last_date_to = None
                    log.info("[Session] active period explicitly cleared")

                # Snapshot the prior result rows (top 10, key cols only) so
                # "in this" / "among those" can resolve to concrete values.
                if _ag_rows:
                    session.last_result_rows_compact = [
                        {k: v for k, v in list(row.items())[:4]}
                        for row in _ag_rows[:10]
                    ]
                else:
                    session.last_result_rows_compact = []

                # Extract and store top-ranked entity for pronoun resolution.
                # Only store query_explicit / query_aggregate entities — never
                # result_incidental (entities that appeared incidentally in a
                # filter/list result without being the query's subject).
                if _ag_rows:
                    top_entity = session.extract_top_entity(
                        _ag_rows, None, question=_ag_standalone or _stored_q or "",
                        query_frame=session.query_frame,
                    )
                    if top_entity and top_entity.get("source") != "result_incidental":
                        session.last_result_top_entity = top_entity
                        if (top_entity.get("type") or "").lower().rstrip("s") == "salesman":
                            session.last_salesman = top_entity.get("name")
                        log.info(
                            "[Session] Top entity: [%d] %s='%s' (source=%s)",
                            top_entity["rank"], top_entity["type"], top_entity["name"],
                            top_entity["source"],
                        )
                    elif top_entity:
                        log.info(
                            "[Session] Skipping result_incidental entity '%s' — not stored as context anchor",
                            top_entity["name"],
                        )
                        top_entity = None  # normalise for query_chain below

                    # Build query chain entry (max 3 turns)
                    _result_summary = ", ".join(
                        f"{k}={v}" for k, v in list(_ag_rows[0].items())[:4]
                    ) if _ag_rows else ""
                    _chain_entry = {
                        "question": _stored_q,
                        "sql_shape": (_ag_sql or "")[:400],
                        "result_summary": _result_summary,
                        "top_entity": top_entity,
                    }
                    session.query_chain.append(_chain_entry)
                    if len(session.query_chain) > 3:
                        session.query_chain = session.query_chain[-3:]
                    log.info("[Session] Query chain: %d entries", len(session.query_chain))
            elif _ag_intent_str in ("pdf_query", "PDF_QUERY"):
                session.last_intent = "PDF_QUERY"
                # Persist PDF context so _is_pdf_followup can detect pronouns ("this",
                # "that", "it") on the very next turn.  Without this, last_pdf_query
                # stays None and the signal-based guard returns False immediately,
                # forcing every follow-up through classify_query_micro which has no
                # session context and defaults to DB.
                session.last_pdf_query = user_query
                session.last_pdf_section = _result_state.get("pdf_section")
                session.last_pdf_topic = _result_state.get("pdf_topic")
                _pdf_summary = PDFRAGService._summarize_for_history(_ag_msg)
                session.add_pdf_exchange(
                    user_query,
                    _pdf_summary,
                    session.last_pdf_section,
                    session.last_pdf_topic,
                    images=_ag_pdf_images,
                )

            # ── Persist and respond ──
            _save_and_respond(session, _ag_msg)
            _db_update_bot(
                user_msg_id,
                _ag_msg,
                pdf_images=_ag_pdf_images if _ag_intent_str in ("pdf_query", "PDF_QUERY") else None,
                ui_controls=_ag_pdf_ui_controls if _ag_intent_str in ("pdf_query", "PDF_QUERY") else None,
                navigation_actions=(
                    _ag_pdf_navigation_actions
                    if _ag_intent_str in ("pdf_query", "PDF_QUERY")
                    else None
                ),
            )
            if _ag_sql and user_msg_id and db_conv_id:
                chat_repository.save_chat_query(db_conv_id, user_msg_id, _ag_sql)
            _save_log(db_conv_id, user_msg_id,
                      intent=_ag_intent, sql=_ag_sql, rows_count=len(_ag_rows), session=session,
                      reasoning=_ag_reasoning)
            _log_query_summary(sql=_ag_sql, rows_count=len(_ag_rows))
            _charge_tokens()
            if _quota.get("blocked"):
                _block_msg = "You have reached your token limit. Please contact your administrator."
                _db_update_bot(user_msg_id, _block_msg)
                return {"type": "text", "response": _block_msg, "quota_blocked": True,
                        "conversation_id": db_conv_id, "message_id": user_msg_id}

            # ── Build final HTTP response ──
            _data_intents = {
                "AGGREGATION", "RANKING", "LIST", "FILTER", "COMPARISON",
                "TREND", "ENTITY_LOOKUP", "FOLLOWUP",
            }
            if not _ag_rows or _ag_intent_str not in _data_intents:
                _hints = _search_hints(user_query) if not _ag_rows and _ag_sql else []
                _is_pdf_response = _ag_intent_str in ("pdf_query", "PDF_QUERY")
                _resp = _with_quota({
                    "type": "pdf" if _is_pdf_response else "text", "response": _ag_msg,
                    "conversation_id": db_conv_id, "message_id": user_msg_id,
                    "generated_query": _ag_sql,
                    "hint_suggestions": _hints,
                    "images": _ag_pdf_images if _is_pdf_response else [],
                    "ui_controls": _ag_pdf_ui_controls if _is_pdf_response else [],
                    "navigation_actions": (
                        _ag_pdf_navigation_actions if _is_pdf_response else []
                    ),
                })
                if _is_pdf_response:
                    _resp["section"] = _result_state.get("pdf_section")
                    _resp["topic"] = _result_state.get("pdf_topic")
                for err_key in ("failure_stage", "response_class", "execution_error"):
                    _err_val = _result_state.get(err_key)
                    if _err_val is not None:
                        _resp[err_key] = _err_val
                _resp = _sanitize_outgoing_response(_resp)
                return StreamingResponse(
                    _sse_stream(_resp),
                    media_type="text/event-stream",
                    headers={
                        "Cache-Control": "no-cache",
                        "X-Accel-Buffering": "no",
                    },
                )
            log.info("DIAG SSE response='%s' (%d chars)", _ag_msg, len(_ag_msg))
            _resp = _with_quota(_build_response(
                _ag_msg, _ag_rows, user_query, db_conv_id, user_msg_id,
                intent=_ag_intent, entities=None,
                plan=_result_state.get("plan_steps"),
                context=None, sql=_ag_sql,
                debug_trace=_debug_trace,
            ))
            for err_key in ("failure_stage", "response_class", "execution_error"):
                _err_val = _result_state.get(err_key) or session.last_trace_state.get(err_key)
                if _err_val is not None:
                    _resp[err_key] = _err_val
            log.info("DIAG SSE _resp response='%s' (%d chars)", _resp.get("response",""), len(_resp.get("response","")))
            return StreamingResponse(
                _sse_stream(_resp),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

    except Exception as e:
        log.error("CHAT ERROR:\n%s", traceback.format_exc())
        try:
            _log_query_summary()
            if "_charge_tokens" in locals():
                _charge_tokens()
        except Exception as token_exc:
            log.warning("CHAT ERROR token finalization failed: %s", token_exc)
        error_msg = _build_runtime_error_message(
            query if "query" in locals() else "",
            reason="I hit a server-side issue while handling the chat turn.",
            base_question=getattr(session, "base_question", "") if "session" in locals() else "",
            query_frame=getattr(session, "query_frame", None) if "session" in locals() else None,
        )
        return {"type": "text", "response": error_msg}


# ====================== HELPERS ======================


def _search_hints(user_query: str, limit: int = 3) -> list:
    """Return up to `limit` hint questions from tblhints matching keywords in user_query."""
    try:
        stop_words = {
            'show', 'me', 'get', 'list', 'give', 'find', 'what', 'how', 'many', 'much',
            'the', 'for', 'all', 'and', 'are', 'did', 'has', 'have', 'this', 'last',
            'any', 'our', 'can', 'with', 'my', 'by', 'of', 'in', 'is', 'a', 'an', 'do'
        }
        keywords = [w.lower() for w in user_query.split()
                    if len(w) > 2 and w.lower() not in stop_words]
        if not keywords:
            return []
        with get_cursor() as cursor:
            cursor.execute("SELECT id, hintquestion FROM tblhints ORDER BY id")
            rows = cursor.fetchall()
        scored = []
        for row in rows:
            q = row[1].lower()
            score = sum(1 for kw in keywords if kw in q)
            if score > 0:
                scored.append((score, row[1]))
        scored.sort(key=lambda x: -x[0])
        return [q for _, q in scored[:limit]]
    except Exception:
        return []


def _log_query_summary(sql=None, rows_count=None):
    token_data = get_query_token_data()
    log.info("-" * 60)
    if sql:
        log.info("FINAL SQL: %s", sql)
    if rows_count is not None:
        log.info("ROWS: %d", rows_count)
    log.info("TOKEN USAGE:\n%s", get_query_summary())
    log_json(
        "chat_query_summary",
        request_id=token_data.get("request_id"),
        provider=token_data.get("provider"),
        model=token_data.get("model"),
        company_id=token_data.get("company_id"),
        user_id=token_data.get("user_id"),
        rows_count=rows_count,
        llm_calls=token_data.get("llm_calls"),
        input_tokens=token_data.get("input_tokens"),
        output_tokens=token_data.get("output_tokens"),
        total_tokens=token_data.get("total_tokens"),
    )
    log.info("=" * 60)


def _build_runtime_error_message(query: str, *, reason: str = "", base_question: str = "", query_frame: dict = None) -> str:
    """Create a professional fallback for top-level chat/runtime failures."""
    return (
        "I couldn't complete this request because of a temporary processing issue. "
        "Please try again or rephrase the question."
    )


def _api_server_error(message: str = "I hit a temporary issue while handling that request. Please try again.") -> JSONResponse:
    """Return a user-friendly generic 500 response for non-chat API routes."""
    return JSONResponse({"error": format_pipeline_error(message)}, status_code=500)


def _save_and_respond(session, msg):
    session.add_message("bot", msg)


def _db_update_bot(
    user_msg_id,
    msg: str,
    pdf_images: list = None,
    ui_controls: list = None,
    navigation_actions: list = None,
) -> None:
    if not user_msg_id:
        return
    chat_repository.update_bot_message(
        user_msg_id,
        msg,
        pdf_images=pdf_images,
        ui_controls=ui_controls,
        navigation_actions=navigation_actions,
    )


def _restore_pending_clarification(session) -> None:
    """Rebuild persisted clarification dataclasses after a conversation restore."""
    payload = getattr(getattr(session, "context", None), "pending_clarification", None)
    if not isinstance(payload, dict) or not payload.get("question"):
        return
    try:
        options = [
            ClarificationOption(label=o.get("label", ""), value=o.get("value", ""))
            for o in (payload.get("options") or [])
            if isinstance(o, dict)
        ]
        session.pending_clarification = ClarificationRequest(
            question=payload.get("question", ""),
            options=options,
            field=payload.get("field", "entity"),
            original_query=payload.get("original_query", ""),
            allow_multiple=bool(payload.get("allow_multiple", False)),
            context_text=payload.get("context_text", ""),
            column_groups=payload.get("column_groups"),
            matches_by_col=payload.get("matches_by_col"),
            cross_ref=payload.get("cross_ref", ""),
        )
        log.info("SESSION RESTORED pending clarification: field=%s", session.pending_clarification.field)
    except Exception as exc:
        log.warning("Pending clarification restore skipped: %s", exc)

_MONTH_NAMES = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}


def _build_result_summary(rows: list, columns: list) -> str:
    """Build a compact 'col=val, ...' string from the first result row.

    Month-numbered columns (name contains 'month') get their month name appended
    so the router can embed 'April' instead of '4' in the followup rewrite.
    """
    if not rows:
        return ""
    row = rows[0]
    parts = []
    for col in (columns or list(row.keys()))[:6]:
        val = row.get(col)
        if val is None:
            continue
        # Convert Decimal / float to plain number string
        try:
            from decimal import Decimal
            if isinstance(val, Decimal):
                val = float(val)
        except Exception:
            pass
        val_str = str(val)
        # Month column: append name so router/nl2sql can use "April" not "4"
        if "month" in col.lower():
            try:
                month_name = _MONTH_NAMES.get(int(val))
                if month_name:
                    val_str = f"{int(val)} ({month_name})"
            except (TypeError, ValueError):
                pass
        parts.append(f"{col}={val_str}")
    summary = ", ".join(parts)
    return summary[:200]  # keep compact


#log statements printing in terminal
def _save_log(db_conv_id, user_msg_id, intent=None, sql=None, rows_count=None, session=None, reasoning=None) -> None:
    if not db_conv_id or not user_msg_id:
        return
    try:
        token_data = get_query_token_data()
        log_data = {
            "trace_id": getattr(session, "current_trace_id", None) if session is not None else None,
            "request_id": token_data.get("request_id"),
            "provider": token_data.get("provider"),
            "model": token_data.get("model"),
            "company_id": token_data.get("company_id"),
            "user_id": token_data.get("user_id"),
            "intent": intent.value if intent else None,
            "sql": sql,
            "rows_count": rows_count,
            "llm_calls": token_data["calls"],
            "input_tokens": token_data["input_tokens"],
            "output_tokens": token_data["output_tokens"],
            "total_tokens": token_data["total_tokens"],
        }
        if session is not None and getattr(session, "current_request_started_at", None):
            log_data["duration_ms"] = int((time.perf_counter() - session.current_request_started_at) * 1000)
        if session is not None:
            log_data["slim_state"] = getattr(session, "last_parsed_slim", None) or ""
            log_data["last_customer"] = getattr(session, "last_customer", None)
            log_data["last_product"] = getattr(session, "last_product", None)
            log_data["last_date_from"] = getattr(session, "last_date_from", None)
            log_data["last_date_to"] = getattr(session, "last_date_to", None)
            log_data["last_table"] = getattr(session, "last_table", None)
            log_data["last_intent"] = getattr(session, "last_intent", None)
            log_data["last_pdf_section"] = getattr(session, "last_pdf_section", None)
            log_data["last_pdf_topic"] = getattr(session, "last_pdf_topic", None)
            log_data["last_pdf_query"] = getattr(session, "last_pdf_query", None)
            log_data["pdf_chat_history"] = getattr(session, "pdf_chat_history", [])
            log_data["pdf_conversation_memory"] = getattr(session, "pdf_conversation_memory", {}) or {}
            log_data["base_question"] = getattr(session, "base_question", None)
            log_data["base_sql"] = getattr(session, "base_sql", None)
            log_data["base_intent"] = getattr(session, "base_intent", None)
            log_data["base_structural"] = getattr(session, "base_structural", {}) or {}
            log_data["base_result_summary"] = getattr(session, "base_result_summary", None)
            log_data["last_standalone_query"] = getattr(session, "last_standalone_query", None)
            log_data["last_resolved_entities"] = getattr(session, "last_resolved_entities", {}) or {}
            log_data["last_date_keyword"] = getattr(session, "last_date_keyword", None)
            log_data["last_result_top_entity"] = getattr(session, "last_result_top_entity", None)
            log_data["last_result_rows_compact"] = getattr(session, "last_result_rows_compact", []) or []
            log_data["query_chain"] = getattr(session, "query_chain", []) or []
            log_data["query_frame"] = getattr(session, "query_frame", {}) or {}
            log_data["recent_turns"] = [
                {
                    "role": m.get("role"),
                    "content": m.get("content"),
                    "timestamp": m.get("timestamp"),
                    "metadata": m.get("metadata", {}),
                }
                for m in (getattr(session, "message_history", []) or [])[-4:]
                if isinstance(m, dict)
            ]
            log_data["pending_agent_clarification"] = (
                getattr(session, "pending_agent_clarification", None)
                if isinstance(getattr(session, "pending_agent_clarification", None), dict) else None
            )
            log_data["pending_pdf_clarification"] = getattr(session, "pending_pdf_clarification", None)
            log_data["pending_route_clarification"] = getattr(session, "pending_route_clarification", None)
            log_data["pending_product_refinement"] = getattr(session, "pending_product_refinement", None)
            if getattr(session, "last_trace_state", None):
                log_data["trace_state"] = getattr(session, "last_trace_state")
            # Conversational Intelligence Upgrade (Phase A): persist rolling summary
            # and entity slots so DB-restored conversations resume with full context.
            _rs = getattr(session, "rolling_summary", None) or ""
            if _rs:
                log_data["rolling_summary"] = _rs
            _es = getattr(session, "entity_slots", None)
            if _es and any(v not in (None, "", [], {}) for v in _es.values()):
                log_data["entity_slots"] = _es
            # Structured SessionContext (Phase 1.5 — PR 1). Refresh the typed
            # snapshot from the loose attributes we just wrote, then persist it
            # alongside them. Restored on the next turn by `get_last_session_context`.
            try:
                if hasattr(session, "sync_context"):
                    session.sync_context()
                ctx_obj = getattr(session, "context", None)
                if ctx_obj is not None:
                    log_data["active_period"] = getattr(ctx_obj, "active_period", None)
                    log_data["active_customer"] = getattr(ctx_obj, "active_customer", None)
                    log_data["active_product"] = getattr(ctx_obj, "active_product", None)
                    log_data["active_salesman"] = getattr(ctx_obj, "active_salesman", None)
                    log_data["active_metric"] = getattr(ctx_obj, "active_metric", None)
                    log_data["active_module"] = getattr(ctx_obj, "active_module", None)
                    log_data["top_entity"] = getattr(ctx_obj, "top_entity", None)
                    log_data["last_result_shape"] = getattr(ctx_obj, "last_result_shape", None)
                    _ctx_dict = ctx_obj.to_dict()
                    log_data["history"] = _ctx_dict.get("history", [])
                    log_data["session_context"] = _ctx_dict
            except Exception as _ctx_exc:  # never break a turn on dual-write
                log.warning("session_context dual-write skipped: %s", _ctx_exc)
        chat_repository.save_message_log(
            db_conv_id, user_msg_id, log_data, token_data["total_tokens"], reasoning=reasoning
        )
        log_json(
            "message_log_saved",
            trace_id=log_data.get("trace_id"),
            request_id=log_data.get("request_id"),
            conversation_id=db_conv_id,
            message_id=user_msg_id,
            intent=log_data.get("intent"),
            rows_count=rows_count,
            provider=log_data.get("provider"),
            model=log_data.get("model"),
            llm_calls=token_data.get("llm_calls"),
            total_tokens=token_data.get("total_tokens"),
        )
    except Exception as e:
        log.error("DB: _save_log failed: %s", e)


def _entity_col_to_plural(col: str) -> str:
    c = (col or "").lower()
    if "customer" in c or "client" in c:
        return "Customers"
    if "salesman" in c or "salesrep" in c:
        return "Salesmen"
    if "product" in c or "item" in c:
        return "Products"
    if "city" in c:
        return "Cities"
    if "invoice" in c:
        return "Invoices"
    return "Records"


def _infer_label_from_columns(columns: list) -> str:
    if not columns:
        return "ERP Data Report"
    cols_lower = " ".join(columns).lower()
    if any(w in cols_lower for w in ["sales return no", "return no", "salesreturn"]):
        return "Sales Return Details"
    if any(w in cols_lower for w in ["customer", "custname", "customername"]):
        return "Customer Details"
    if any(w in cols_lower for w in ["salesman", "salesrep"]):
        return "Salesman Details"
    if any(w in cols_lower for w in ["product", "item", "productname"]):
        return "Product Details"
    if any(w in cols_lower for w in ["invoice", "invno", "docno"]):
        return "Invoice Details"
    if any(w in cols_lower for w in ["balance", "receivable", "outstanding"]):
        return "Receivables Details"
    if any(w in cols_lower for w in ["collection", "receipt"]):
        return "Collections Details"
    if any(w in cols_lower for w in ["ledger"]):
        return "Ledger Details"
    if any(w in cols_lower for w in ["sale", "amount", "total", "netsales"]):
        return "Sales Details"
    return "ERP Data Report"


TABLE_DOMAIN_LABEL = {
    "V_SLRETURN_HEAD":   "Sales Return",
    "V_SLRETURN_DET":    "Sales Return Line",
    "V_InvoiceHeader":   "Sales",
    "V_InvoiceDetail":   "Sales Line",
    "V_InquiryHeader":   "Inquiry",
    "V_InquiryDetail":   "Inquiry Line",
    "V_QuotationHeader": "Quotation",
    "V_QuotationDetail": "Quotation Line",
}


def _primary_table_from_sql(sql: str):
    if not sql:
        return None
    m = re.search(r"\bFROM\s+\[?([A-Za-z_][A-Za-z0-9_]*)\]?", sql, re.IGNORECASE)
    return m.group(1) if m else None


def _domain_label_from_sql(sql: str):
    tbl = _primary_table_from_sql(sql)
    if not tbl:
        return None
    for k, v in TABLE_DOMAIN_LABEL.items():
        if k.lower() == tbl.lower():
            return v
    return None


#it builds the title in the excel page result based on the intent
def _build_excel_title(user_query: str, columns: list = None,
                       intent=None, entities=None, plan=None, context=None,
                       sql: str = None) -> str:
    from datetime import date, timedelta
    from pipeline.intent_classifier import Intent

    # The agent graph stores plan_steps as a List[Dict], not the old Plan object.
    # All attribute accesses below (plan.view, plan.filters, etc.) assume the old
    # Plan object interface — guard by clearing plan when it's a plain list.
    if isinstance(plan, list):
        plan = None

    q = user_query.lower()
    today = date.today()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    def fmt_date(d):
        return f"{d.day} {month_names[d.month - 1]} {d.year}"

    def fmt_month(d):
        return f"{month_names[d.month - 1]} {d.year}"

    period_kw = None
    if context and context.time_period:
        period_kw = context.time_period
    else:
        if "today" in q:           period_kw = "today"
        elif "yesterday" in q:     period_kw = "yesterday"
        elif "this week" in q:     period_kw = "this week"
        elif "last week" in q:     period_kw = "last week"
        elif "this month" in q:    period_kw = "this month"
        elif "last month" in q:    period_kw = "last month"
        elif "this year" in q:     period_kw = "this year"
        elif "last year" in q:     period_kw = "last year"

    if period_kw == "today":
        period = fmt_date(today)
    elif period_kw == "yesterday":
        period = fmt_date(today - timedelta(days=1))
    elif period_kw == "this week":
        day = today.weekday()
        mon = today - timedelta(days=day)
        sun = mon + timedelta(days=6)
        period = f"{fmt_date(mon)} - {fmt_date(sun)}"
    elif period_kw == "last week":
        day = today.weekday()
        mon = today - timedelta(days=day + 7)
        sun = mon + timedelta(days=6)
        period = f"{fmt_date(mon)} - {fmt_date(sun)}"
    elif period_kw == "this month":
        period = fmt_month(today)
    elif period_kw == "last month":
        first = today.replace(day=1)
        lm = first - timedelta(days=1)
        period = fmt_month(lm)
    elif period_kw == "this year":
        period = str(today.year)
    elif period_kw == "last year":
        period = str(today.year - 1)
    elif period_kw and " to " in period_kw:
        period = period_kw
    elif period_kw:
        period = period_kw
    else:
        period = None

    domain_label = _domain_label_from_sql(sql)

    def _view_subject():
        if not plan:
            return None
        v = (plan.view or "").lower()
        if "aged" in v or "receivable" in v:
            return "Receivables"
        if "collection" in v:
            return "Collections"
        if "ledger" in v:
            return "Ledger"
        if "reminder" in v:
            return "Reminders"
        return None

    def _entity_name_from_context():
        def _join_names(names: list) -> str:
            if len(names) == 1:
                return names[0]
            if len(names) == 2:
                return f"{names[0]} & {names[1]}"
            if len(names) == 3:
                return f"{names[0]}, {names[1]} & {names[2]}"
            return f"{names[0]}, {names[1]} & {len(names) - 2} more"

        _entity_cols = schema_registry.get_entity_columns() if schema_registry else {}
        # column_name → display label (e.g. CustomerName → Customer)
        _col_label = {v: k.capitalize() for k, v in _entity_cols.items()}
        _pk = schema_registry.get_primary_key() if schema_registry else ""
        if _pk:
            _col_label.setdefault(_pk, "Invoice")

        # ── 1. Ground truth: parse the executed SQL's WHERE clause ──────
        # The SQL is what actually ran, so any names found here are the
        # real filters — never stale session entities from earlier turns.
        if sql:
            for col, label in _col_label.items():
                col_re = re.escape(col)
                names = []
                # IN ( 'a', 'b', ... )
                for m in re.finditer(
                    rf"(?:\w+\.)?{col_re}\s+IN\s*\(([^)]*)\)",
                    sql, re.IGNORECASE,
                ):
                    for v in re.findall(r"'([^']*)'", m.group(1)):
                        v = v.strip().strip("%")
                        if v and v not in names:
                            names.append(v)
                # = 'value'   or   LIKE '%value%'
                for m in re.finditer(
                    rf"(?:\w+\.)?{col_re}\s*(?:=|LIKE)\s*'([^']*)'",
                    sql, re.IGNORECASE,
                ):
                    v = m.group(1).strip().strip("%")
                    if v and v not in names:
                        names.append(v)
                if names:
                    return label, _join_names(names)

        # ── 2. plan.filters fallback (already-validated executed plan) ──
        if plan and plan.filters:
            for f in plan.filters:
                label = _col_label.get(f.column)
                if not label:
                    continue
                if f.operator == "IN" and isinstance(f.value, list):
                    names = [str(v).strip().strip("%") for v in f.value if v]
                    if names:
                        return label, _join_names(names)
                else:
                    raw = f.value if isinstance(f.value, str) else ""
                    name = raw.strip().strip("%")
                    if name:
                        return label, name

        # ── 3. entities.* fallback — but ONLY names that appear in SQL.
        # This drops stale fuzzy matches that were never actually filtered.
        def _filter_to_sql(names):
            if not sql:
                return []
            sql_lower = sql.lower()
            return [n for n in names if n and n.lower() in sql_lower]

        if entities:
            if entities.customer_names:
                kept = _filter_to_sql(entities.customer_names)
                if kept:
                    return "Customer", _join_names(kept)
            if entities.product_names:
                kept = _filter_to_sql(entities.product_names)
                if kept:
                    return "Product", _join_names(kept)
            if entities.salesman:
                kept = _filter_to_sql([entities.salesman])
                if kept:
                    return "Salesman", kept[0]
        return None, None



    def _detail_type_from_plan():
        if not plan or not plan.select_columns:
            return "Details"
        cols = " ".join(plan.select_columns).lower()
        if "invoiceno" in cols or "invoicedate" in cols:
            return "Transactions"
        if "address" in cols or "city" in cols or "state" in cols:
            return "Info"
        if "balance" in cols or "receivable" in cols or "outstanding" in cols:
            return "Balance"
        if "mobile" in cols or "email" in cols or "telephone" in cols:
            return "Contact Info"
        return "Details"

    label = None
    view_subj = _view_subject()

    if intent is not None:

        if intent == Intent.COMPARISON:
            label = f"{view_subj or domain_label or 'Sales'} Comparison"

        elif intent == Intent.TREND:
            grp = (plan.group_by[0] if plan and plan.group_by else "MONTH")
            gran = {"MONTH": "Monthly", "WEEK": "Weekly", "DAY": "Daily"}.get(grp, "")
            label = f"{gran} {view_subj or domain_label or 'Sales'} Trend".strip()

        elif intent == Intent.RANKING:
            rank_pos = plan.rank_position if plan else None
            limit = (getattr(entities, "limit", None) or
                     (plan.limit if plan else None))
            grp = (getattr(entities, "group_by_entity", None) or
                   (plan.group_by[0] if plan and plan.group_by else None) or
                   (context.dimension if context else None))
            plural = _entity_col_to_plural(grp) if grp else (view_subj or domain_label or "Records")
            if rank_pos and rank_pos > 0:
                _SINGULAR = {"Customers": "Customer", "Products": "Product",
                             "Salesmen": "Salesman", "Cities": "City",
                             "Invoices": "Invoice", "Records": "Record"}
                singular = _SINGULAR.get(plural, plural.rstrip("s") if plural.endswith("s") else plural)
                label = f"#{rank_pos} {singular}"
            else:
                top_n = f"Top {limit}" if limit else "Top"
                label = f"{top_n} {plural}"

        elif intent == Intent.AGGREGATION:
            subj, name = _entity_name_from_context()
            if not subj and context and context.dimension:
                _entity_cols = schema_registry.get_entity_columns() if schema_registry else {}
                _DIM_SUBJ = {v: k.capitalize() for k, v in _entity_cols.items()}
                subj = _DIM_SUBJ.get(context.dimension)
            base = view_subj or (f"{subj} {domain_label or 'Sales'}" if subj else (domain_label or "Sales"))
            if context and context.agg_fn and context.agg_fn.upper() != "SUM":
                _agg_map = {"COUNT": "Count", "AVG": "Average", "MAX": "Maximum", "MIN": "Minimum"}
                agg_prefix = _agg_map.get(context.agg_fn.upper(), "")
                if agg_prefix:
                    base = f"{agg_prefix} {base}"
            label = f"{name} - {base} Summary" if name else f"{base} Summary"

        elif intent in (Intent.ENTITY_LOOKUP, Intent.FOLLOWUP):
            subj, name = _entity_name_from_context()
            detail = _detail_type_from_plan()
            base = f"{subj or 'Record'} {detail}"
            label = f"{base} - {name}" if name else base

        elif intent == Intent.FILTER:
            subj, name = _entity_name_from_context()
            base = view_subj or (f"{subj} {domain_label or 'Sales'} Report" if subj else f"{domain_label or 'Sales'} Report")
            label = f"{base} - {name}" if name else base

        elif intent == Intent.LIST:
            # Guard against stale session entities: only inject entity name
            # if the current SQL actually filters by an entity column.
            _entity_cols_map = schema_registry.get_entity_columns() if schema_registry else {}
            _sql_lower = (sql or "").lower()
            _has_sql_entity = any(
                col.lower() in _sql_lower for col in _entity_cols_map.values()
            ) and "where" in _sql_lower
            _has_plan_entity = bool(
                plan and plan.filters and any(
                    f.column in _entity_cols_map.values() for f in plan.filters
                )
            )
            if _has_sql_entity or _has_plan_entity:
                subj, name = _entity_name_from_context()
            else:
                subj, name = None, None
            _entity_cols2 = _entity_cols_map
            _DIM_LABEL = {v: k.capitalize() for k, v in _entity_cols2.items()}
            dim_label = _DIM_LABEL.get(context.dimension, None) if context and context.dimension else None
            if view_subj:
                label = f"{view_subj} Report" + (f" - {name}" if name else "")
            elif dim_label:
                label = f"{dim_label} List" + (f" - {name}" if name else "")
            elif subj:
                label = f"{subj} Transactions" + (f" - {name}" if name else "")
            else:
                label = f"{domain_label or 'Sales'} Report"

    if not label:
        is_top = any(w in q for w in ["top", "best", "highest", "most", "leading", "largest"])
        is_return_query = (
            any(w in q for w in ["sales return", "return invoice", "returned invoice",
                                 "credit note", "sale return"])
            or ("return" in q and "invoice" in q)
            or domain_label == "Sales Return"
        )
        if "compare" in q or " vs " in q or "versus" in q:
            label = "Comparison Report"
        elif "trend" in q:
            label = "Trend Analysis"
        elif is_return_query:
            label = "Sales Return Report"
        elif any(w in q for w in ["receivable", "outstanding", "aged"]):
            label = "Receivables Report"
        elif "collection" in q:
            label = "Collections Report"
        elif "ledger" in q:
            label = "Ledger Report"
        elif is_top and any(w in q for w in ["customer", "client"]):
            label = "Top Customers"
        elif is_top and any(w in q for w in ["salesman", "sales rep", "salesrep"]):
            label = "Top Salesmen"
        elif is_top and any(w in q for w in ["product", "item"]):
            label = "Top Products"
        elif is_top and any(w in q for w in ["sale", "revenue", "invoice"]):
            label = f"Top {domain_label or 'Sales'}"
        elif any(w in q for w in ["salesman", "sales rep", "salesrep"]):
            label = "Salesman Report"
        elif any(w in q for w in ["customer", "client"]):
            label = "Customer Report"
        elif any(w in q for w in ["product", "item"]):
            label = "Product Report"
        elif any(w in q for w in ["sale", "revenue", "invoice"]):
            label = f"{domain_label or 'Sales'} Report"
        elif domain_label:
            label = f"{domain_label} Report"
        else:
            label = _infer_label_from_columns(columns)

    return f"{label} - {period}" if period else label


def _build_response(msg, rows, user_query, db_conv_id=None, msg_id=None,
                    intent=None, entities=None, plan=None, context=None, sql=None,
                    debug_trace=None):
    response = {"type": "text", "response": msg}
    if sql:
        response["generated_query"] = sql
    if db_conv_id is not None:
        response["conversation_id"] = db_conv_id
    if msg_id is not None:
        response["message_id"] = msg_id
    if rows:
        # Strip internal metadata columns before generating Excel
        _meta_cols = frozenset({"_result_set"})
        _excel_columns = []
        for row in rows:
            for k in row:
                if k not in _meta_cols and k not in _excel_columns:
                    _excel_columns.append(k)
        _excel_rows = [
            {k: v for k, v in row.items() if k not in _meta_cols}
            for row in rows
        ] if _excel_columns else rows
        col_count = len(_excel_columns)
        row_count = len(_excel_rows)
        # Multi-step comparison results often have just 1 row × 2 cols
        # (e.g. top vs bottom customer). Always emit Excel for them so the
        # user can download the side-by-side view.
        _multi_step = isinstance(plan, list) and sum(
            1 for s in plan if isinstance(s, dict) and s.get("kind") == "sql"
        ) >= 2
        if row_count > 3 or (col_count > 2 and row_count > 1) or _multi_step:
            try:
                title = _build_excel_title(
                    user_query,
                    columns=_excel_columns,
                    intent=intent,
                    entities=entities,
                    plan=plan,
                    context=context,
                    sql=sql,
                )
                filename = generate_excel_file(_excel_rows, _excel_columns, title=title)
                download_url = f"/download/{filename}"
                response["type"] = "excel"
                response["download_url"] = download_url
                if msg_id:
                    try:
                        chat_repository.update_download_url(msg_id, download_url)
                    except Exception as e:
                        log.error("DB: update_download_url failed: %s", e)
            except Exception as e:
                log.error("Excel generation failed: %s", e)

    if config.CHAT_DEBUG_TRACE and isinstance(debug_trace, dict):
        response["debug_trace"] = debug_trace
    return _sanitize_outgoing_response(response)


# ====================== SSE STREAMING HELPERS ======================

def _sse_event(event: str, data) -> str:
    """Format a single Server-Sent Event frame."""
    payload = json.dumps(data, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


async def _sse_stream(data: dict):
    """
    Convert a completed chat response dict into a streaming SSE response.
    Streams the response text word-by-word for a ChatGPT-like effect,
    then sends table / download / hints / done events.
    """
    text = data.get("response", "")

    # 1. Stream response text word by word
    if text:
        words = text.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == len(words) - 1 else word + " "
            yield _sse_event("token", chunk)
            await asyncio.sleep(0.018)   # ~55 words/sec — fast but visible

    # 2. Send inline table rows (small results not exported to Excel)
    cols = data.get("columns", [])
    rows = data.get("rows", [])
    if cols and rows:
        yield _sse_event("table", {"columns": cols, "rows": rows})
        await asyncio.sleep(0)

    # 3. Send hint suggestions as followup chips
    hints = data.get("hint_suggestions", [])
    if hints:
        yield _sse_event("followups", hints)
        await asyncio.sleep(0)

    # 4. Final done frame — carries metadata the frontend needs
    done_payload = {
        "conversation_id": data.get("conversation_id"),
        "message_id":      data.get("message_id"),
        "type":            data.get("type", "text"),
        "download_url":    data.get("download_url"),
        "generated_query": data.get("generated_query"),
        "images":          data.get("images") or [],
        "ui_controls":     data.get("ui_controls") or [],
        "navigation_actions": data.get("navigation_actions") or [],
    }
    # Include error information when present
    for err_key in ("failure_stage", "response_class", "execution_error"):
        if err_key in data and data[err_key] is not None:
            done_payload[err_key] = data[err_key]
    if "debug_trace" in data:
        done_payload["debug_trace"] = data.get("debug_trace")
    yield _sse_event("done", done_payload)


# it stores feedback in the table for thumbs up as 1 and for thumbs down as 2
@app.post("/feedback")
async def feedback(body: FeedbackRequest):
    if body.feedback not in (1, 2):
        raise HTTPException(status_code=400, detail="feedback must be 1 or 2")

    try:
        chat_repository.update_feedback(body.message_id, body.feedback)
        log.info("FEEDBACK: msg=%s val=%s", body.message_id, body.feedback)
        return {"success": True}
    except Exception as e:
        log.error("FEEDBACK ERROR: %s", e)
        raise HTTPException(status_code=500, detail="Failed to save feedback")

#history showing only 50 then scroll down and click on loadmore for more history using offset
@app.get("/history")
async def get_history(offset: int = 0, limit: int = 50):
    try:
        PAGE = 50
        offset = max(0, offset)
        conversations = chat_repository.get_conversations(limit=PAGE, offset=offset)
        result = []
        for conv in conversations:
            created = conv.get("CreatedAt")
            result.append({
                "conversation_id": conv["ConversationId"],
                "created_at": created.isoformat() if created else None,
                "title": conv.get("Title"),
                "is_pinned": bool(conv.get("IsPinned")),
                "first_message": conv.get("FirstUserMessage") or "Conversation",
                "message_count": conv.get("MessageCount", 0),
            })
        return {"conversations": result, "has_more": len(result) == PAGE}
    except Exception as e:
        log.error("GET /history failed: %s", e)
        return JSONResponse(status_code=500, content={"conversations": [], "has_more": False})

#route for the particular chats in the history page 
@app.get("/history/{conversation_id}")
async def get_history_conversation(conversation_id: int):
    try:
        messages = chat_repository.get_conversation_messages(conversation_id)
        result = []
        import json as _json
        for msg in messages:
            created = msg.get("CreatedAt")
            raw_images = msg.get("PdfImages") or ""
            try:
                pdf_images = _json.loads(raw_images) if raw_images else []
            except Exception:
                pdf_images = []
            response_metadata = chat_repository.parse_response_metadata(
                msg.get("ResponseMetadata")
            )
            if not pdf_images:
                pdf_images = response_metadata["pdf_images"]
            ui_controls = response_metadata["ui_controls"]
            navigation_actions = response_metadata["navigation_actions"]
            if msg.get("BotMessage"):
                ui_controls = pdf_rag_service.enrich_ui_controls(
                    ui_controls,
                    msg["BotMessage"],
                )
            result.append({
                "message_id": msg["MessageId"],
                "user_message": msg.get("UserMessage"),
                "bot_message": msg.get("BotMessage"),
                "download_url": msg.get("DownloadUrl"),
                "pdf_images": pdf_images,
                "ui_controls": ui_controls,
                "navigation_actions": navigation_actions,
                "created_at": created.isoformat() if created else None,
            })
        return {"messages": result}
    except Exception as e:
        log.error("GET /history/%d failed: %s", conversation_id, e)
        return JSONResponse(status_code=500, content={"messages": []})


@app.get("/message-logs")
async def get_message_logs(username: str = "", limit: int = 200):
    try:
        user_id = chat_repository.get_user_keycode(username) if username else None
        rows = chat_repository.get_message_logs(limit=limit, user_id=user_id)
        result = []
        for row in rows:
            log_data = {}
            raw_log = row.get("LogData") or ""
            if raw_log:
                try:
                    log_data = json.loads(raw_log)
                except Exception:
                    log_data = {"raw": raw_log}
            created = row.get("CreatedAt")
            generated_result = row.get("BotMessage") or log_data.get("answer") or log_data.get("response") or ""
            result.append({
                "conversation_id": row.get("ConversationId"),
                "message_id": row.get("MessageId"),
                "question": row.get("UserMessage") or "",
                "generated_query": log_data.get("sql") or "",
                "generated_result": generated_result,
                "bot_message": generated_result,
                "answer": generated_result,
                "log_messages": log_data,
                "total_tokens": row.get("TotalTokens") or log_data.get("total_tokens") or 0,
                "llm_reasoning": row.get("LlmReasoning") or "",
                "duration_ms": log_data.get("duration_ms"),
                "created_at": created.isoformat() if created else None,
            })
        return {"logs": result}
    except Exception as e:
        log.error("GET /message-logs failed: %s", e)
        return JSONResponse(status_code=500, content={"logs": []})


class RenameRequest(BaseModel):
    title: str

@app.put("/history/{conversation_id}/rename")
async def rename_history_conversation(conversation_id: int, body: RenameRequest):
    try:
        success = chat_repository.rename_conversation(conversation_id, body.title)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to rename")
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as e:
        log.error("PUT /history/%d/rename failed: %s", conversation_id, e)
        raise HTTPException(status_code=500, detail="Failed to rename")

class PinRequest(BaseModel):
    is_pinned: bool

@app.put("/history/{conversation_id}/pin")
async def pin_history_conversation(conversation_id: int, body: PinRequest):
    try:
        success = chat_repository.toggle_pin_conversation(conversation_id, body.is_pinned)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to update pin")
        return {"ok": True}
    except HTTPException:
        raise
    except Exception as e:
        log.error("PUT /history/%d/pin failed: %s", conversation_id, e)
        raise HTTPException(status_code=500, detail="Failed to update pin")

#showing all the hints in the chat from the table
@app.get("/hints")
async def get_hints():
    try:
        with get_cursor() as cursor:
            cursor.execute("SELECT id, hintquestion FROM tblhints ORDER BY id")
            rows = cursor.fetchall()
        questions = [{"id": row[0], "question": row[1]} for row in rows]
        return {"questions": questions}
    except Exception as e:
        log.error("GET /hints failed: %s", e)
        return JSONResponse(status_code=500, content={"questions": []})


# ====================== DASHBOARD ROUTES ======================

def validate_and_parse_dates(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    selected_date: Optional[str] = None
) -> Tuple[Optional[datetime], Optional[datetime]]:
    try:
        if selected_date:
            selected_dt = datetime.strptime(selected_date, '%Y-%m-%d')
            if selected_dt > datetime.now():
                raise ValueError('Selected date cannot be in the future')
            if not start_date and not end_date:
                start_dt = selected_dt.replace(day=1)
                end_dt = (start_dt.replace(day=1) + timedelta(days=32)).replace(day=1) - timedelta(days=1)
                return start_dt, end_dt
        start_dt = datetime.strptime(start_date, '%Y-%m-%d') if start_date else None
        end_dt = datetime.strptime(end_date, '%Y-%m-%d') if end_date else None
        if not start_dt and not end_dt:
            end_dt = datetime.now()
            start_dt = end_dt - timedelta(days=30)
        elif not start_dt:
            start_dt = end_dt - timedelta(days=30)
        elif not end_dt:
            end_dt = datetime.now()
        if start_dt > end_dt:
            raise ValueError('Start date cannot be after end date')
        if end_dt > datetime.now():
            end_dt = datetime.now()
            log.warning('End date adjusted to current date')
        return start_dt, end_dt
    except ValueError as e:
        log.error(f'Date validation error: {str(e)}')
        raise ValueError('Invalid date format. Please provide dates in YYYY-MM-DD format.')


def parse_sb_xml(raw_body):
    try:
        xml_text = raw_body.decode("utf-16", errors="ignore")
        if xml_text.startswith("\ufeff"):
            xml_text = xml_text.replace("\ufeff", "")
        root = ET.fromstring(xml_text)
        event = root.find("LogEvent")
        if event is None:
            return None
        return {
            "log_id": event.findtext("ID"),
            "type": event.findtext("Type"),
            "summary": event.findtext("Summary"),
            "timestamp": event.findtext("Date"),
            "document_type": event.findtext("DocumentType"),
            "transaction_type": event.findtext("TransactionType"),
            "change_type": event.findtext("ChangeType"),
        }
    except Exception as e:
        log.error(f"XML Parse Error: {e}")
        return None


def process_service_broker_events_safe(sio_instance):
    """Background task for processing Service Broker events"""
    log.info("[REALTIME] SB listener started.")
    global event_loop
    while True:
        conn = None
        cursor = None
        try:
            conn = get_db_connection()
            log.debug("[SB] Got DB connection.")
            try:
                conn.autocommit = False
            except:
                pass
            check_cursor = conn.cursor()
            check_cursor.execute("""
                SELECT is_receive_enabled
                FROM sys.service_queues
                WHERE name='LogEventQueue';
            """)
            queue_status = check_cursor.fetchone()
            check_cursor.close()
            if not queue_status or queue_status[0] == 0:
                log.warning("[SB] LogEventQueue is DISABLED. Attempting to re-enable...")
                try:
                    fix_cursor = conn.cursor()
                    fix_cursor.execute("ALTER QUEUE LogEventQueue WITH STATUS = ON;")
                    conn.commit()
                    fix_cursor.close()
                    log.info("[SB] Queue re-enabled successfully.")
                except Exception as fix_err:
                    log.error(f"[SB] Failed to re-enable queue: {fix_err}")
                time.sleep(2)
                continue
            cursor = conn.cursor()
            cursor.execute("""
                WAITFOR (
                    RECEIVE TOP(1)
                        conversation_handle,
                        message_type_name,
                        message_body
                    FROM LogEventQueue
                ), TIMEOUT 300000;
            """)
            row = cursor.fetchone()
            if not row:
                conn.commit()
                cursor.close()
                close_db_connection(conn)
                log.debug("[SB] No message in 5min, recycling connection.")
                continue
            conversation_handle, message_type_name, message_body = row
            log.info(f"[SB] Received message type: {message_type_name}")
            if message_type_name != "LogEventMessage":
                conn.commit()
                cursor.close()
                close_db_connection(conn)
                continue
            data = parse_sb_xml(message_body)
            if not data:
                log.warning("[SB] Failed to parse XML message body.")
                conn.commit()
                cursor.close()
                close_db_connection(conn)
                continue
            log.info(f"[SB] Emitting realtime_update: log_id={data.get('log_id')}, change_type={data.get('change_type')}")
            with _sids_lock:
                sids_count = len(CONNECTED_SIDS)
                sids_list = list(CONNECTED_SIDS)
            log.info(f"[SB] Socket.IO connected clients: {sids_count} -> {sids_list}")
            try:
                if sids_count > 0:
                    future = asyncio.run_coroutine_threadsafe(
                        sio_instance.emit("realtime_update", data),
                        event_loop
                    )
                    future.result(timeout=5.0)
                    log.info("[SB] Emit successful.")
                else:
                    log.warning("[SB] No connected Socket.IO clients — skipping emit")
            except Exception as emit_err:
                log.error(f"[SB EMIT] Failed: {emit_err}")
            conn.commit()
            cursor.close()
            close_db_connection(conn)
        except Exception as e:
            log.error(f"[SB ERROR] {e}", exc_info=True)
            try:
                if cursor:
                    cursor.close()
                if conn:
                    close_db_connection(conn)
            except:
                pass
            time.sleep(2)


@app.get('/api/company-start-date')
async def company_start_date():
    try:
        date_str = get_company_start_date()
        if not date_str:
            return JSONResponse({"error": "StartDate not found"}, status_code=404)
        return JSONResponse({"start_date": date_str})
    except Exception as e:
        return _api_server_error()


@app.get('/api/company-country')
async def company_country():
    try:
        country = get_company_country()
        if not country:
            return JSONResponse({"error": "Country not found"}, status_code=404)
        return JSONResponse({"country": country})
    except Exception as e:
        return _api_server_error()


@app.get('/api/recent-activity')
async def recent_activity(
    filter: str = Query('today'),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10),
    offset: int = Query(0),
    transaction_type: Optional[str] = Query(None)
):
    try:
        data = get_recent_activity(filter, start_date, end_date, limit, offset, transaction_type)
        return JSONResponse(data)
    except Exception as e:
        log.error(f"Recent Activity API Error: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/summary-metrics')
async def summary_metrics(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        metrics = get_summary_metrics(start_date, end_date)
        return JSONResponse(metrics)
    except Exception as e:
        log.error(f"Error in summary_metrics: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/pending-orders')
async def pending_orders_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_pending_orders(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in pending_orders: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/total-invoices')
async def total_invoices_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_total_invoices(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in total_invoices: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/returned-orders')
async def returned_orders_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_returned_orders(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in returned_orders: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/total-customers')
async def total_customers_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_total_customers(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in total_customers: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/total-quotations')
async def total_quotations_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_total_quotations(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in total_quotations: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/open-quotations')
async def open_quotations_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_pending_orders(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in open_quotations: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/total-enquiries-detailed')
async def total_enquiries_detailed_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_total_enquiries_detailed(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in total_enquiries_detailed: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/top-customers')
async def top_customers_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_top_customers(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in top_customers: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/top-products')
async def top_products_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        result = get_top_products(start_date, end_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in top_products: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-shortfall')
async def inventory_shortfall_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    filter: str = Query('today')
):
    try:
        result = get_inventory_shortfall(filter, start_date, end_date)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_shortfall: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/sales-trend')
async def sales_trend(
    period_type: str = Query("D"),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None)
):
    try:
        try:
            if start_date or end_date or selected_date:
                start_dt, end_dt = validate_and_parse_dates(start_date, end_date, selected_date)
                start_date = start_dt.strftime('%Y-%m-%d')
                end_date = end_dt.strftime('%Y-%m-%d')
            else:
                start_date = None
                end_date = None
        except ValueError:
            return JSONResponse(
                {'error': 'Invalid input data. Please check your parameters and try again.'},
                status_code=400
            )

        df = get_sales_trend_data(start_date, end_date)
        log.info(f"sales-trend: start_date={start_date}, end_date={end_date}, rows_from_db={len(df)}")

        MIN_MONTHS_FOR_ML = 5
        MIN_MONTHS_FOR_FORECAST = 1

        company_code = get_company_code()
        if not company_code:
            raise HTTPException(status_code=500, detail="Company code not found")

        if df.empty:
            log.info("sales-trend: no data in selected date range")
            response_data = {
                'actual': {'periods': [], 'sales': []},
                'predicted': {'periods': [], 'sales': []},
                'forecast': {'periods': [], 'sales': []},
                'accuracy_metrics': {},
                'period_type': period_type,
                'forecast_available': False,
                'message': 'No data available for the selected period.'
            }
            return Response(content=json.dumps(response_data), media_type="application/json")

        actual_df = df.copy()
        actual_df['ds'] = pd.to_datetime(actual_df['ds'], errors='coerce')

        try:
            forecast_periods = int(period_type)
        except (ValueError, TypeError):
            period_map = {
                'D': 7, 'W': 4, 'M': 12, 'MS': 12, 'MONTHLY': 12,
                'QUARTERLY': 4, 'YEARLY': 12
            }
            forecast_periods = period_map.get(str(period_type).upper(), 6)

        if len(df) < MIN_MONTHS_FOR_ML:
            log.info(f"sales-trend: {len(df)} months available, using simple forecast")
            simple_periods = min(forecast_periods, 3)
            try:
                in_sample_df, forecast_data, metrics = await asyncio.to_thread(
                    simple_forecast, df, simple_periods
                )
            except Exception as e:
                log.error(f"Simple forecast failed: {str(e)}", exc_info=True)
                return JSONResponse(
                    {'error': 'Forecasting unavailable. Please contact support.'},
                    status_code=500
                )
            forecast_data['ds'] = pd.to_datetime(forecast_data['ds'], errors='coerce')
            response_data = {
                'actual': {
                    'periods': actual_df['ds'].dt.strftime('%Y-%m-%d').tolist(),
                    'sales': [round(float(v), 2) for v in actual_df['y'].tolist()]
                },
                'predicted': {'periods': [], 'sales': []},
                'forecast': {
                    'periods': forecast_data['ds'].dt.strftime('%Y-%m-%d').tolist(),
                    'sales': [round(float(v), 2) for v in forecast_data['yhat'].tolist()]
                },
                'accuracy_metrics': metrics,
                'period_type': period_type,
                'forecast_available': True
            }
            return Response(content=json.dumps(response_data), media_type="application/json")

        num_months = len(df)
        if num_months <= 7:
            smart_periods = 3
        else:
            last_data_month = pd.to_datetime(df['ds'].max()).month
            remaining = 12 - last_data_month
            smart_periods = max(remaining, 3)

        forecast_periods = smart_periods
        log.info(f"sales-trend: {num_months} months data, smart forecast_periods={forecast_periods}")

        try:
            cache = get_model_cache()
            model, feature_cols, metrics = await asyncio.to_thread(
                cache.get_or_train, company_code, df
            )
        except Exception as e:
            log.error(f"Failed to get/train model for '{company_code}': {str(e)}", exc_info=True)
            return JSONResponse(
                {'error': 'Forecasting model unavailable. Please contact support.'},
                status_code=500
            )

        in_sample_df, forecast_data = await asyncio.to_thread(
            forecast_with_model, df, model, feature_cols, forecast_periods
        )
        predicted_data = in_sample_df.sort_values('ds')
        predicted_data['ds'] = pd.to_datetime(predicted_data['ds'], errors='coerce')
        forecast_data['ds'] = pd.to_datetime(forecast_data['ds'], errors='coerce')

        response_data = {
            'actual': {
                'periods': actual_df['ds'].dt.strftime('%Y-%m-%d').tolist(),
                'sales': [round(float(v), 2) for v in actual_df['y'].tolist()]
            },
            'predicted': {
                'periods': predicted_data['ds'].dt.strftime('%Y-%m-%d').tolist(),
                'sales': [round(float(v), 2) for v in predicted_data['yhat'].tolist()]
            },
            'forecast': {
                'periods': forecast_data['ds'].dt.strftime('%Y-%m-%d').tolist(),
                'sales': [round(float(v), 2) for v in forecast_data['yhat'].tolist()]
            },
            'accuracy_metrics': metrics,
            'period_type': period_type,
            'forecast_available': True
        }
        return Response(content=json.dumps(response_data), media_type="application/json")

    except Exception as e:
        log.error(f"Error in sales_trend: {str(e)}", exc_info=True)
        return Response(
            content=json.dumps({"error": "I hit a temporary issue while handling that request. Please try again."}),
            media_type="application/json",
            status_code=500
        )


@app.get('/api/regions')
async def get_regions_endpoint():
    try:
        result = get_regions()
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in get_regions: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/sales-by-region')
async def sales_by_region(
    region_label: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        if selected_date:
            result = get_sales_by_region(
                region_label=region_label,
                start_date=None,
                end_date=None,
                selected_date=selected_date
            )
        else:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date)
            result = get_sales_by_region(
                region_label=region_label,
                start_date=start_dt.strftime('%Y-%m-%d') if start_dt else None,
                end_date=end_dt.strftime('%Y-%m-%d') if end_dt else None,
                selected_date=None
            )
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error: {str(e)}", exc_info=True)
        return JSONResponse({'error': 'Failed to load data'}, status_code=500)


@app.get('/api/sales-funnel')
async def sales_funnel_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None)
):
    try:
        try:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date, selected_date)
            if start_dt is None and end_dt is None:
                result = get_sales_funnel(None, None)
            else:
                start_str = start_dt.strftime('%Y-%m-%d')
                end_str = (end_dt + timedelta(days=1)).strftime('%Y-%m-%d')
                result = get_sales_funnel(start_str, end_str)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in sales_funnel: {str(e)}", exc_info=True)
        return JSONResponse({'error': 'Unable to fetch sales funnel data'}, status_code=500)


@app.get('/api/sales-by-customer')
async def sales_by_customer_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None)
):
    try:
        try:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date, selected_date)
            start_date_str = start_dt.strftime('%Y-%m-%d')
            end_date_str = end_dt.strftime('%Y-%m-%d')
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_sales_by_customer(start_date_str, end_date_str, selected_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in sales_by_customer: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/sales-by-salesperson')
async def sales_by_salesperson_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date)
            start_date_str = start_dt.strftime('%Y-%m-%d')
            end_date_str = end_dt.strftime('%Y-%m-%d')
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_sales_by_salesperson(start_date_str, end_date_str)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in sales_by_salesperson: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/sales-by-category')
async def sales_by_category_endpoint(
    period_type: str = Query('MS'),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None)
):
    try:
        try:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date, selected_date)
            start_date_str = start_dt.strftime('%Y-%m-%d')
            end_date_str = end_dt.strftime('%Y-%m-%d')
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_sales_by_category(start_date_str, end_date_str, period_type, selected_date)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in sales_by_category: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/repeat-vs-new-sales')
async def repeat_vs_new_sales_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    selected_date: Optional[str] = Query(None)
):
    try:
        try:
            start_dt, end_dt = validate_and_parse_dates(start_date, end_date, selected_date)
            start_date_str = start_dt.strftime('%Y-%m-%d')
            end_date_str = end_dt.strftime('%Y-%m-%d')
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_repeat_vs_new_sales(start_date_str, end_date_str)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error in repeat_vs_new_sales: {str(e)}", exc_info=True)
        return _api_server_error()




def _parse_inventory_date_range(start_date: Optional[str] = None, end_date: Optional[str] = None):
    if not start_date and not end_date:
        return None, None
    start_dt, end_dt = validate_and_parse_dates(start_date, end_date)
    return (
        start_dt.strftime('%Y-%m-%d') if start_dt else None,
        end_dt.strftime('%Y-%m-%d') if end_dt else None,
    )


@app.get('/api/inventory-locations')
async def inventory_locations_endpoint():
    try:
        result = get_inventory_locations()
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_locations: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-summary')
async def inventory_summary_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    dead_days: int = Query(90)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_summary(location_key, start_date_str, end_date_str, dead_days)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_summary: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-stock-by-category')
async def inventory_stock_by_category_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_stock_by_category(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_stock_by_category: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-top-value-products')
async def inventory_top_value_products_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_top_value_products(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_top_value_products: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-fast-moving-items')
async def inventory_fast_moving_items_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_fast_moving_items(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_fast_moving_items: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-value-trend')
async def inventory_value_trend_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_value_trend(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_value_trend: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-stock-in-out')
async def inventory_stock_in_out_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_stock_in_out(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_stock_in_out: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-aging')
async def inventory_aging_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_aging(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_aging: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/inventory-stock-value-by-location')
@app.get('/api/inventory-purchase-vs-consumption')
async def inventory_stock_value_by_location_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_stock_value_by_location(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in inventory_stock_value_by_location: {str(e)}", exc_info=True)
        return _api_server_error()



@app.get('/api/inventory-card-details')
async def inventory_card_details_endpoint(
    card: str = Query(...),
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(500),
    offset: int = Query(0),
    search: Optional[str] = Query(None),
    product_key: Optional[str] = Query(None),
    product_code: Optional[str] = Query(None),
    product_name: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    aging_bucket: Optional[str] = Query(None),
    dead_days: int = Query(90)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_inventory_card_details(
            card,
            location_key,
            start_date_str,
            end_date_str,
            limit,
            dead_days,
            offset,
            search,
            product_key,
            product_code,
            product_name,
            category,
            aging_bucket
        )
        return JSONResponse(jsonable_encoder(result))
    except ValueError as e:
        return JSONResponse({'error': str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Error in inventory_card_details: {str(e)}", exc_info=True)
        return _api_server_error()

# --------------- Purchase Dashboard ---------------

@app.get('/api/purchase-locations')
async def purchase_locations_endpoint():
    try:
        result = get_inventory_locations()
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_locations: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-summary')
async def purchase_summary_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_summary(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_summary: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-by-vendor')
async def purchase_by_vendor_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_by_vendor(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_by_vendor: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-value-trend')
async def purchase_value_trend_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_value_trend(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_value_trend: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-by-category')
async def purchase_by_category_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_by_category(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_by_category: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-received-products')
async def purchase_received_products_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_received_products(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_received_products: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-value-by-location')
async def purchase_value_by_location_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_value_by_location(location_key, start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_value_by_location: {str(e)}", exc_info=True)
        return _api_server_error()

@app.get('/api/purchase-payables-period-metric')
async def purchase_payables_period_metric_endpoint(
    period: str = Query('all')
):
    try:
        result = get_purchase_payables_period_metric(period)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_payables_period_metric: {str(e)}", exc_info=True)
        return _api_server_error()

@app.get('/api/purchase-ap-aging')
async def purchase_ap_aging_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_ap_aging(start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_ap_aging: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-recent-updates')
async def purchase_recent_updates_endpoint(limit: int = Query(12)):
    try:
        result = get_purchase_recent_updates(limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_recent_updates: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-exceptions')
async def purchase_exceptions_endpoint(
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_exception_panels(start_date_str, end_date_str)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_exceptions: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-outstanding-by-supplier')
async def purchase_outstanding_by_supplier_endpoint(
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(10)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_purchase_outstanding_by_supplier(location_key, start_date_str, end_date_str, limit)
        return JSONResponse(jsonable_encoder(result))
    except Exception as e:
        log.error(f"Error in purchase_outstanding_by_supplier: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/sales-card-details')
async def sales_card_details_endpoint(
    detail_type: str = Query(...),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    region: Optional[str] = Query(None),
    limit: int = Query(100),
    offset: int = Query(0),
    search: Optional[str] = Query(None),
    scope_value: Optional[str] = Query(None),
    period_start: Optional[str] = Query(None),
    period_end: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
            period_start_str, period_end_str = (None, None)
            if period_start or period_end:
                period_start_str, period_end_str = _parse_inventory_date_range(period_start, period_end)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        result = get_sales_card_details(
            detail_type, start_date_str, end_date_str, region, limit, offset,
            search, scope_value, period_start_str, period_end_str
        )
        return JSONResponse(jsonable_encoder(result))
    except ValueError as e:
        return JSONResponse({'error': str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Error in sales_card_details: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get('/api/purchase-card-details')
async def purchase_card_details_endpoint(
    card: str = Query(...),
    location_key: Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date: Optional[str] = Query(None),
    limit: int = Query(100),
    offset: int = Query(0),
    search: Optional[str] = Query(None),
    vendor_name: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    product_code: Optional[str] = Query(None),
    product_name: Optional[str] = Query(None),
    location_name: Optional[str] = Query(None),
    aging_bucket: Optional[str] = Query(None),
    period_start: Optional[str] = Query(None),
    period_end: Optional[str] = Query(None)
):
    try:
        try:
            start_date_str, end_date_str = _parse_inventory_date_range(start_date, end_date)
        except ValueError as e:
            return JSONResponse({'error': str(e)}, status_code=400)
        period_start_str, period_end_str = (None, None)
        if period_start or period_end:
            period_start_str, period_end_str = _parse_inventory_date_range(period_start, period_end)
        result = get_purchase_card_details(
            card, location_key, start_date_str, end_date_str, limit, offset, search,
            vendor_name, category, product_code, product_name, location_name,
            aging_bucket, period_start_str, period_end_str
        )
        return JSONResponse(jsonable_encoder(result))
    except ValueError as e:
        return JSONResponse({'error': str(e)}, status_code=400)
    except Exception as e:
        log.error(f"Error in purchase_card_details: {str(e)}", exc_info=True)
        return _api_server_error()


@app.get("/api/dashboard-settings/{username}")
async def api_get_dashboard_settings(username: str, dashboard_name: str = Query("sales")):
    result = get_dashboard_settings(username, dashboard_name)
    return JSONResponse(result)


@app.post("/api/dashboard-settings/save")
async def api_save_dashboard_settings(request: Request):
    body = await request.json()
    username = body.get("username")
    items = body.get("items", [])
    dashboard_name = body.get("dashboard_name") or body.get("dashboardName") or "sales"
    if not username:
        return JSONResponse({"error": "Missing username"}, status_code=400)
    result = save_dashboard_settings(username, items, dashboard_name)
    return JSONResponse(result)


@app.post("/chat/feedback")
async def submit_feedback(request: Request):
    """
    Receive user feedback on a query result.
    Body: {"conversation_id": int, "message_id": int, "feedback": "positive"|"negative", "correction": str|null}
    """
    try:
        data = await request.json()
        message_id = data.get("message_id")
        feedback = data.get("feedback")
        correction = data.get("correction")

        # Frontend sends 1 (thumbs up) or 2 (thumbs down)
        is_positive = feedback in (1, "1", "positive")
        is_negative = feedback in (2, "2", "negative")

        if message_id:
            try:
                message_record = chat_repository.get_message(message_id)
                question = message_record.get("query", "") if message_record else ""
                sql = message_record.get("sql", "") if message_record else ""
            except Exception:
                question = ""
                sql = ""

            if is_positive and question and sql:
                query_learning_store.store(
                    question=question,
                    sql=sql,
                    feedback="user_confirmed",
                )
                log.info("Positive feedback stored for message %s", message_id)
            elif is_negative:
                query_learning_store.record_failure(
                    question=question or "unknown",
                    sql=sql or "",
                    error=correction or "User reported incorrect result",
                    error_type="user_reported",
                )
                log.info("Negative feedback stored for message %s", message_id)

        return {"status": "ok"}
    except Exception as e:
        log.error("Feedback endpoint error: %s", e)
        return {"status": "error", "message": str(e)}


# ====================== SCHEDULER ======================

def _job_reset_usage():
    log.info("SCHEDULER: token usage reset triggered (%s)", USAGE_RESET_SCHEDULE)
    try:
        count = usage_limit_repository.reset_all_usage()
        log.info("SCHEDULER: reset complete - %d row(s) updated", count)
    except Exception as e:
        log.error("SCHEDULER: reset failed: %s", e)


def _check_startup_reset():
    try:
        from datetime import datetime, timedelta
        with get_cursor() as cursor:
            cursor.execute(
                "SELECT TOP 1 last_reset_date FROM tblusage_limit"
            )
            row = cursor.fetchone()

        if not row:
            return

        last_reset = row[0]
        now = datetime.now()

        needs_reset = False
        if last_reset is None:
            log.info("SCHEDULER: last_reset_date is NULL - resetting now")
            needs_reset = True
        elif USAGE_RESET_SCHEDULE == "test":
            if (now - last_reset) > timedelta(minutes=10):
                log.info("SCHEDULER: last reset was %s (>10min ago) - resetting now", last_reset)
                needs_reset = True
        elif USAGE_RESET_SCHEDULE == "month":
            if last_reset.month != now.month or last_reset.year != now.year:
                log.info("SCHEDULER: last reset was %s (different month) - resetting now", last_reset)
                needs_reset = True
        else:  # "day"
            if last_reset.date() < now.date():
                log.info("SCHEDULER: last reset was %s (previous day) - resetting now", last_reset)
                needs_reset = True

        if needs_reset:
            _job_reset_usage()
        else:
            log.info("SCHEDULER: last_reset_date=%s - no reset needed", last_reset)

    except Exception as e:
        log.error("SCHEDULER: startup reset check failed: %s", e)


_scheduler = BackgroundScheduler(daemon=True, timezone="Asia/Kuala_Lumpur")

if USAGE_RESET_SCHEDULE == "test":
    _trigger = IntervalTrigger(minutes=10)
elif USAGE_RESET_SCHEDULE == "month":
    _trigger = CronTrigger(day=1, hour=0, minute=0)
else:  # default: "day"
    _trigger = CronTrigger(hour=0, minute=0)

_scheduler.add_job(_job_reset_usage, _trigger,
                   id="reset_usage", replace_existing=True, misfire_grace_time=300)


def _job_cleanup_sessions():
    """Remove expired in-memory sessions to free RAM."""
    session_manager.cleanup_old_sessions()


_scheduler.add_job(_job_cleanup_sessions, IntervalTrigger(hours=1),
                   id="cleanup_sessions", replace_existing=True, misfire_grace_time=300)

_scheduler.start()
log.info("SCHEDULER: started - reset schedule=%s", USAGE_RESET_SCHEDULE)

_check_startup_reset()


# ====================== MAIN ======================

if __name__ == "__main__":
    import uvicorn
    from config import APP_HOST, APP_PORT
    log.warning("Starting ERP Unified App on %s:%s ...", APP_HOST, APP_PORT)
    # Local transformer models are process-scoped. Keep one worker here so a
    # deployment cannot multiply model RAM accidentally.
    uvicorn.run(socket_app, host=APP_HOST, port=APP_PORT, workers=1)









