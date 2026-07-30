import os

try:
    from dotenv import load_dotenv
except Exception:
    def load_dotenv(*args, **kwargs):  # type: ignore[no-redef]
        return False

load_dotenv(override=True)

# Anchor all file-system paths to the directory where this config file lives.
# This ensures paths work correctly regardless of the working directory —
# NSSM services, Docker containers, running from a different folder, etc.
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _project_relative_path(env_name: str, default_path: str) -> str:
    configured = os.getenv(env_name, default_path)
    configured = os.path.expandvars(os.path.expanduser(configured))
    if os.path.isabs(configured):
        return os.path.normpath(configured)
    return os.path.normpath(os.path.join(_BASE_DIR, configured))

# ====================== DATABASE ======================
# All connection values MUST be set in .env — no hardcoded fallbacks.
# Missing values will raise a clear error at startup rather than silently
# connecting to the wrong server.
_db_host = os.getenv("SQL_SERVER_HOST") or ""
_db_name = os.getenv("SQL_SERVER_DATABASE") or ""
_db_uid  = os.getenv("SQL_SERVER_UID") or ""
if not _db_host:
    raise EnvironmentError(
        "SQL_SERVER_HOST is not set. Add it to your .env file."
    )
if not _db_name:
    raise EnvironmentError(
        "SQL_SERVER_DATABASE is not set. Add it to your .env file."
    )
if not _db_uid:
    raise EnvironmentError(
        "SQL_SERVER_UID is not set. Add it to your .env file."
    )
SQL_SERVER_UID = _db_uid

SQL_SERVER_CONNECTION_STRING = (
    f"DRIVER={{{os.getenv('SQL_SERVER_DRIVER', 'ODBC Driver 17 for SQL Server')}}};"
    f"SERVER={_db_host};"
    f"DATABASE={_db_name};"
    f"UID={_db_uid};"
    f"PWD={os.getenv('SQL_SERVER_PWD', '')};"
    f"Connection Timeout={os.getenv('SQL_SERVER_TIMEOUT', '30')};"
    f"Min Pool Size={os.getenv('SQL_SERVER_MIN_POOL_SIZE', '5')};"
    f"Max Pool Size={os.getenv('SQL_SERVER_MAX_POOL_SIZE', '100')};"
)

_report_host = os.getenv("SQL_SERVER_REPORTING_HOST") or _db_host
_report_name = os.getenv("SQL_SERVER_REPORTING_DATABASE") or _db_name
_report_uid = os.getenv("SQL_SERVER_REPORTING_UID") or _db_uid
_report_pwd = os.getenv("SQL_SERVER_REPORTING_PWD")
if _report_pwd is None:
    _report_pwd = os.getenv("SQL_SERVER_PWD", "")
SQL_SERVER_REPORTING_UID = _report_uid
SQL_SERVER_REPORTING_CONNECTION_STRING = (
    f"DRIVER={{{os.getenv('SQL_SERVER_REPORTING_DRIVER', os.getenv('SQL_SERVER_DRIVER', 'ODBC Driver 17 for SQL Server'))}}};"
    f"SERVER={_report_host};"
    f"DATABASE={_report_name};"
    f"UID={_report_uid};"
    f"PWD={_report_pwd};"
    f"Connection Timeout={os.getenv('SQL_SERVER_REPORTING_TIMEOUT', os.getenv('SQL_SERVER_TIMEOUT', '30'))};"
    f"Min Pool Size={os.getenv('SQL_SERVER_REPORTING_MIN_POOL_SIZE', os.getenv('SQL_SERVER_MIN_POOL_SIZE', '5'))};"
    f"Max Pool Size={os.getenv('SQL_SERVER_REPORTING_MAX_POOL_SIZE', os.getenv('SQL_SERVER_MAX_POOL_SIZE', '100'))};"
)

DB_POOL_TIMEOUT = int(os.getenv('DB_POOL_TIMEOUT', '10'))

# ====================== LLM ======================
def _env_str(name: str, default: str = "") -> str:
    """Read string env vars safely; deployment .env files often contain spaces."""
    return (os.getenv(name, default) or "").strip()


def _env_float(name: str, default: float) -> float:
    """Read a finite float without making a malformed deployment value fatal."""
    raw_value = _env_str(name)
    if not raw_value:
        return default
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        return default
    return value if value == value and value not in (float("inf"), float("-inf")) else default


LLM_PROVIDER = _env_str("LLM_PROVIDER", "groq").lower()

GROQ_API_KEY = _env_str("GROQ_API_KEY", "")
GROQ_MODEL = _env_str("GROQ_MODEL", "")
GROQ_BASE_URL = _env_str("GROQ_BASE_URL", _env_str("LLM_BASE_URL", "https://api.groq.com/openai/v1"))

# ChatGPT/OpenAI production switch. Keep commented in .env until billing/API key
# is ready, then set LLM_PROVIDER=openai and these OPENAI_* values.
OPENAI_API_KEY = _env_str("OPENAI_API_KEY", "")
OPENAI_MODEL = _env_str("OPENAI_MODEL", "")
OPENAI_BASE_URL = _env_str("OPENAI_BASE_URL", "https://api.openai.com/v1")

# Optional generic OpenAI-compatible provider override for OpenRouter or a gateway.
CUSTOM_LLM_API_KEY = _env_str("LLM_API_KEY", "")
CUSTOM_LLM_MODEL = _env_str("LLM_MODEL", "")
CUSTOM_LLM_BASE_URL = _env_str("LLM_BASE_URL", "")

# Fallback model for the entity gate when the primary model is rate-limited (429)
ENTITY_GATE_FALLBACK_MODEL = _env_str("ENTITY_GATE_FALLBACK_MODEL", "")

# Unified aliases used by all pipeline files. Do not remove Groq config: it
# remains the default provider and can be restored by setting LLM_PROVIDER=groq.
if LLM_PROVIDER == "openai":
    LLM_API_KEY = OPENAI_API_KEY
    LLM_BASE_URL = OPENAI_BASE_URL
    LLM_MODEL = OPENAI_MODEL
elif LLM_PROVIDER == "custom":
    LLM_API_KEY = CUSTOM_LLM_API_KEY
    LLM_BASE_URL = CUSTOM_LLM_BASE_URL
    LLM_MODEL = CUSTOM_LLM_MODEL
else:
    LLM_PROVIDER = "groq"
    LLM_API_KEY = GROQ_API_KEY
    LLM_BASE_URL = GROQ_BASE_URL
    LLM_MODEL = GROQ_MODEL

# Keep SSL verification enabled for OpenAI production by default. Groq/custom
# preserve the previous local behaviour unless overridden by LLM_VERIFY_SSL.
_default_verify_ssl = "true" if LLM_PROVIDER == "openai" else "false"
LLM_VERIFY_SSL = _env_str("LLM_VERIFY_SSL", _default_verify_ssl).lower() == "true"

# ====================== LANGSMITH ======================
LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "erp-chatbot")

# ====================== SERVER ======================
APP_HOST = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("APP_PORT", "5001"))

# ====================== PATHS ======================
DOWNLOADS_DIR = os.path.join(_BASE_DIR, "downloads")
METADATA_FILE = os.path.join(_BASE_DIR, "metadata.json")
RELATIONSHIPS_FILE = os.path.join(_BASE_DIR, "relationships.json")

# ====================== LIMITS ======================
USAGE_RESET_SCHEDULE = "day"    # "day" = reset daily at midnight; "month" = 1st of each month
QUOTA_MIN_BUFFER     = 1000     # Block query if remaining < this (must exceed max single-query LLM cost ~800 tokens)
MAX_CHAT_HISTORY_MESSAGES = 10
SESSION_MAX_AGE_HOURS = 24
MAX_ROWS_DEFAULT = int(os.getenv("MAX_ROWS_DEFAULT", "10"))  # Broad LIST/FILTER cap
QUERY_TIMEOUT_SECONDS = int(os.getenv("QUERY_TIMEOUT_SECONDS", "30"))  # Kill queries running longer than this
CHAT_DEBUG_TRACE = os.getenv("CHAT_DEBUG_TRACE", "false").lower() == "true"
QUOTA_SCOPE = os.getenv("QUOTA_SCOPE", "company").strip().lower()  # "company" or "user"
QUOTA_FAIL_CLOSED = os.getenv("QUOTA_FAIL_CLOSED", "false").lower() == "true"
QUOTA_MISSING_ROW_POLICY = os.getenv("QUOTA_MISSING_ROW_POLICY", "allow").strip().lower()  # "allow" or "block"

# ====================== NL2SQL TOKEN OPTIMIZATION ======================
# Modular prompt: only inject domain rule blocks (CONVERSION/PENDING/DELIVERY/RETURNS)
# when query keywords match. Today: is in user prompt for system-prompt prefix caching.
MAX_FEWSHOT_EXAMPLES = int(os.getenv("MAX_FEWSHOT_EXAMPLES", "0"))
MAX_KNOWN_VALUES_PER_COL = int(os.getenv("MAX_KNOWN_VALUES_PER_COL", "5"))

# ====================== SCHEMA ======================
PRIMARY_VIEW = "V_InvoiceHeader"
ALL_VIEWS = {"V_InvoiceHeader", "V_InvoiceDetail", "V_QuotationHeader", "V_QuotationDetail", "V_CustomerJournalTransactions"}

# Important columns are now defined in metadata.json under
# column_roles.important_columns and accessed via
# schema_registry.get_important_columns(). The previous IMPORTANT_COLUMNS
# constant has been removed (it had no remaining callers).

# Product drill-down: trigger hierarchy narrowing when fuzzy matches exceed this
PRODUCT_DRILLDOWN_THRESHOLD = 5

# Customer/Salesman drill-down: show all matches up to this threshold
CUSTOMER_DRILLDOWN_THRESHOLD = 10
SALESMAN_DRILLDOWN_THRESHOLD = 10

# ====================== NL2SQL ======================
NL2SQL_MAX_RETRIES = 1           # Self-correction retries for invalid SQL
NL2SQL_SAFETY_ROW_LIMIT = int(os.getenv("NL2SQL_SAFETY_ROW_LIMIT", "1000"))
NL2SQL_MAX_TABLES = 5            # Max tables in schema prompt

# Embedding-based example selection (same model as PDF RAG: BAAI/bge-base-en-v1.5)
NL2SQL_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
NL2SQL_EMBEDDING_ENABLED = True               # False → keyword-only fallback

# Schema selection strategy (flip to True when scaling to 30+ tables)
USE_EMBEDDING_SCHEMA = True

# ====================== BACKEND CONTEXT RESOLVER (PR 1+) ======================
# Phase 1.5/1: deterministic backend resolution of followup/period/entity inheritance
# and reset detection, replacing the LLM-driven rules currently inside the Router
# prompt. Default OFF in PR 1 (dataclass only); flipped ON in PR 4 once the
# resolver, slim Router prompt, and adaptive 3-tier dispatch all ship together.
BACKEND_CONTEXT_RESOLVER_ENABLED = os.getenv(
    "BACKEND_CONTEXT_RESOLVER_ENABLED", "true"
).lower() == "true"

# Frame-v2 keeps a canonical active conversation frame and derives continuation
# from validated slot deltas instead of trusting a free-form router decision.
# Shadow mode logs the v2 decision without changing runtime behaviour.
FRAME_V2_ENABLED: bool = os.getenv("FRAME_V2_ENABLED", "true").lower() == "true"
FRAME_V2_SHADOW: bool = os.getenv("FRAME_V2_SHADOW", "true").lower() == "true"
FRAME_ROUTER_MERGED_ENABLED: bool = os.getenv(
    "FRAME_ROUTER_MERGED_ENABLED", "true"
).lower() == "true"
PREEXEC_SEMANTIC_CONTRACT_ENABLED: bool = os.getenv(
    "PREEXEC_SEMANTIC_CONTRACT_ENABLED", "true"
).lower() == "true"
EMBEDDING_LOCAL_FILES_ONLY: bool = os.getenv(
    "EMBEDDING_LOCAL_FILES_ONLY", "true"
).lower() == "true"

# ====================== LOCAL MODEL RUNTIME ======================
# One process-wide embedding model is shared by DB routing, schema search,
# semantic guards, query learning, and PDF retrieval. CPU inference is bounded
# so concurrent requests cannot oversubscribe a small production host.
MODEL_INFERENCE_DEVICE: str = os.getenv("MODEL_INFERENCE_DEVICE", "cpu")
MODEL_CPU_THREADS: int = max(1, int(os.getenv("MODEL_CPU_THREADS", "2")))
MODEL_CPU_INTEROP_THREADS: int = max(
    1, int(os.getenv("MODEL_CPU_INTEROP_THREADS", "1"))
)
MODEL_MAX_CONCURRENT_INFERENCE: int = max(
    1, int(os.getenv("MODEL_MAX_CONCURRENT_INFERENCE", "1"))
)
MODEL_RUNTIME_MONITORING_ENABLED: bool = os.getenv(
    "MODEL_RUNTIME_MONITORING_ENABLED", "false"
).lower() == "true"
MODEL_RUNTIME_METRICS_INTERVAL_SECONDS: int = max(
    5, int(os.getenv("MODEL_RUNTIME_METRICS_INTERVAL_SECONDS", "60"))
)
MODEL_SLOW_INFERENCE_MS: float = max(
    0.0, float(os.getenv("MODEL_SLOW_INFERENCE_MS", "2000"))
)

# Confidence thresholds for adaptive 3-tier Router dispatch (Phase 2).
# resolver_confidence >= SKIP   → no Router LLM call at all
# resolver_confidence >= FAST   → Router on AGENT_MODEL_FAST (Groq 8B)
# resolver_confidence  < FAST   → Router on AGENT_MODEL_MAIN
ROUTER_CONFIDENCE_SKIP = float(os.getenv("ROUTER_CONFIDENCE_SKIP", "0.90"))
ROUTER_EMBEDDING_MARGIN_MIN = float(os.getenv("ROUTER_EMBEDDING_MARGIN_MIN", "0.06"))
ROUTER_CONFIDENCE_FAST = float(os.getenv("ROUTER_CONFIDENCE_FAST", "0.70"))
ROUTER_CLARIFICATION_MIN_SCORE = float(os.getenv("ROUTER_CLARIFICATION_MIN_SCORE", "0.58"))
ROUTER_LLM_ADJUDICATION_ENABLED = os.getenv(
    "ROUTER_LLM_ADJUDICATION_ENABLED", "true"
).lower() == "true"
ROUTER_LLM_ADJUDICATION_MIN_CONFIDENCE = float(os.getenv(
    "ROUTER_LLM_ADJUDICATION_MIN_CONFIDENCE", "0.80"
))
ROUTER_LLM_ADJUDICATION_MAX_TOKENS = int(os.getenv(
    "ROUTER_LLM_ADJUDICATION_MAX_TOKENS", "420"
))

# ====================== SCHEMA VECTOR SEARCH (PR 3) ======================
# Phase 4: hybrid keyword + cosine-similarity scoring for table selection.
# Default OFF in PR 1; flipped ON in PR 3 alongside the FAISS index build.
SCHEMA_VECTOR_HYBRID_ENABLED = os.getenv(
    "SCHEMA_VECTOR_HYBRID_ENABLED", "true"
).lower() == "true"

# Max tables passed into the SQL Author prompt. Dropped from 5 to 3 in Phase 4
# because hybrid scoring sharpens the head of the distribution. JOIN-sibling
# expansion can still add up to 1 extra table (worst case 4).
SCHEMA_MAX_TABLES = int(os.getenv("SCHEMA_MAX_TABLES", "3"))

# Weighted blend: final_score = KW_WEIGHT * keyword_score + COS_WEIGHT * (cosine * 100)
SCHEMA_VECTOR_KW_WEIGHT = float(os.getenv("SCHEMA_VECTOR_KW_WEIGHT", "0.6"))
SCHEMA_VECTOR_COS_WEIGHT = float(os.getenv("SCHEMA_VECTOR_COS_WEIGHT", "0.4"))

# Where the FAISS schema index lives on disk; keyed on sha256(metadata.json).
SCHEMA_VECTOR_INDEX_DIR = os.path.join(
    _BASE_DIR, "memory_storage", "schema_index"
)

# ====================== SQL AUTHOR PROMPT SLIMMING (PR 5) ======================
# Phase 5: post-hybrid-narrowing, the SQL Author user prompt can drop schema DDL,
# few-shot examples, and known-values listings. These caps make the slim path
# tunable per-deployment without code changes.
SQL_AUTHOR_FEWSHOT_K = int(os.getenv("SQL_AUTHOR_FEWSHOT_K", "1"))
SQL_AUTHOR_MAX_KNOWN_VALUES = int(os.getenv("SQL_AUTHOR_MAX_KNOWN_VALUES", "3"))

# LLM-based entity intent gate: skip fuzzy matching when query has no named entity.
# Set to False to bypass the gate and always run entity extraction (old behaviour).
ENTITY_INTENT_DETECTION_ENABLED = os.getenv("ENTITY_INTENT_DETECTION_ENABLED", "true").lower() == "true"

# ====================== NON-ERP FILTER ======================
NON_ERP_KEYWORDS = {
    "weather", "joke", "news", "song", "movie",
    "recipe", "capital of", "president",
    "poem", "story", "essay", "sports", "celebrity",
    "politics", "horoscope", "lyrics", "translate",
    "math",
}

ERP_KEYWORDS = {
    "customer", "client", "invoice", "sales", "order", "balance",
    "payment", "receipt", "ledger", "collection", "product",
    "supplier", "stock", "receivable", "pending", "due",
    "outstanding", "top", "total", "detail", "details",
    "quotation", "quote", "proposal", "approved", "unapproved",
    "gst", "tax", "amount", "today", "yesterday", "month", "year",
    "revenue", "profit", "expense", "purchase", "bill", "credit",
    "debit", "account", "voucher", "entry", "transaction",
}

# ====================== PDF RAG ======================
PDF_FAISS_INDEX_DIR = os.path.join(_BASE_DIR, "pdf_storage", "faiss_index")
# PDF_IMAGES_DIR: set in .env. Relative values are resolved from the project root.
PDF_IMAGES_DIR = _project_relative_path("PDF_IMAGES_DIR", os.path.join("Images", "chatbotimages"))
PDF_IMAGE_API_PREFIX = "/pdf-images"
PDF_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
PDF_SIMILARITY_K = 4
PDF_LLM_MAX_TOKENS_GUIDE = 1100
PDF_LLM_MAX_TOKENS_DEFAULT = 400
PDF_LLM_MAX_TOKENS_SIMPLE = 300
PDF_LLM_MAX_TOKENS_COMPARISON = 600
PDF_LLM_MAX_TOKENS_EXTRACT = 700        # Two-stage extraction (Phase 4)
MAX_CONTEXT_TOKENS_GUIDE = 4500
MAX_CONTEXT_TOKENS_DEFAULT = 2500
MAX_CONTEXT_TOKENS_SIMPLE = 800
MAX_CONTEXT_TOKENS_COMPARISON = 2500
MAX_CONTEXT_DOCS = 5
PDF_LLM_TEMPERATURE = max(
    0.0,
    min(2.0, _env_float("PDF_LLM_TEMPERATURE", 0.0)),
)
PDF_MODULE_RESOLVER_MAX_TOKENS = 128     # Includes intent, module, and visual response-contract JSON

# Bounded multi-turn PDF memory. Recent exchanges stay verbatim while older
# context is retained as compact, module-aware state.
PDF_RECENT_HISTORY_MAX = int(os.getenv("PDF_RECENT_HISTORY_MAX", "3"))
PDF_MEMORY_MAX_DOCUMENTS = int(os.getenv("PDF_MEMORY_MAX_DOCUMENTS", "12"))
PDF_MEMORY_MAX_TOPICS_PER_DOCUMENT = int(os.getenv("PDF_MEMORY_MAX_TOPICS_PER_DOCUMENT", "6"))
PDF_MEMORY_MAX_TURNS_PER_DOCUMENT = int(os.getenv("PDF_MEMORY_MAX_TURNS_PER_DOCUMENT", "6"))
PDF_MEMORY_TRAIL_MAX = int(os.getenv("PDF_MEMORY_TRAIL_MAX", "16"))

# Context compression (Phase 2)
COMPRESSION_MIN_RATIO = 0.7              # Don't compress below 70% of original
COMPRESSION_MIN_CHARS = 200              # Don't compress below 200 chars

# Chunk expansion caps (Phase 5 — post-testing fixes)
MAX_GUIDE_SUPPLEMENT_CHUNKS = 8
MAX_REASSEMBLY_SIBLINGS = 2

# Two-stage generation (Phase 4)
TWO_STAGE_GENERATION = True
PDF_KEYWORDS = {
    "how to", "how can", "how do", "how to see", "how to view",
    "where can", "where to", "how can i", "how do i",
    "explain", "what is", "definition", "steps",
    "procedure", "guide", "overview", "documentation", "manual",
    "screenshot", "image", "diagram", "erp module", "workflow",
    "setup", "configure", "create a", "credit note", "debit note",
}

STRONG_PDF_SIGNALS = {
    "how to", "how can", "how do", "how can i", "how do i",
    "where can i", "where to find", "steps to", "steps for",
    "explain", "what is", "what are", "procedure", "guide",
    "setup", "configure", "workflow", "overview",
}

# ====================== PDF RERANKER ======================
PDF_RERANKER_MODEL = os.getenv("PDF_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
PDF_RERANKER_TOP_K = 5
PDF_RERANKER_ENABLED: bool = os.getenv("PDF_RERANKER_ENABLED", "true").lower() == "true"
PDF_RERANKER_CANDIDATE_K = int(os.getenv("PDF_RERANKER_CANDIDATE_K", "10"))
PDF_RERANKER_AGREEMENT_SKIP_ENABLED: bool = os.getenv(
    "PDF_RERANKER_AGREEMENT_SKIP_ENABLED", "true"
).lower() == "true"
PDF_RERANKER_AGREEMENT_DEPTH = int(os.getenv(
    "PDF_RERANKER_AGREEMENT_DEPTH", "5"
))
PDF_RERANKER_MIN_MODULE_SUPPORT = float(os.getenv(
    "PDF_RERANKER_MIN_MODULE_SUPPORT", "0.60"
))
PDF_RERANKER_MIN_DOCUMENT_OVERLAP = float(os.getenv(
    "PDF_RERANKER_MIN_DOCUMENT_OVERLAP", "0.40"
))
MODEL_RERANKER_CACHE_SIZE = int(os.getenv("MODEL_RERANKER_CACHE_SIZE", "512"))

# ====================== AGENTIC MODE ======================
AGENTIC_MODE = os.getenv("AGENTIC_MODE", "false").lower() == "true"
AGENT_MODEL = os.getenv("AGENT_MODEL", LLM_MODEL)
AGENT_MAX_ITERATIONS = int(os.getenv("AGENT_MAX_ITERATIONS", "4"))
AGENT_TIMEOUT = int(os.getenv("AGENT_TIMEOUT", "45"))  # seconds

# ====================== LANGGRAPH MULTI-AGENT ======================
# USE_AGENT_GRAPH=true activates the LangGraph multi-agent system.
# When enabled, the linear NL2SQLPipeline is replaced by the supervisor graph.
USE_AGENT_GRAPH: bool = os.getenv("USE_AGENT_GRAPH", "true").lower() == "true"

# Main model: Router, Schema/Entity, SQL Author, Knowledge agents
AGENT_MODEL_MAIN: str = os.getenv("AGENT_MODEL_MAIN", LLM_MODEL)

# Fast/small model: Critic, Supervisor routing decisions
# Single-model setup on OpenRouter: same model used for fast tier.
AGENT_MODEL_FAST: str = os.getenv("AGENT_MODEL_FAST", LLM_MODEL)

# Called when local DB/documentation embedding evidence is plausible but not
# strong enough for the high-confidence zero-token route.
ROUTER_LLM_ADJUDICATION_MODEL: str = os.getenv(
    "ROUTER_LLM_ADJUDICATION_MODEL", AGENT_MODEL_FAST
)

# LangGraph checkpoint storage (in-memory by default; swap to SqliteSaver for persistence)
LANGGRAPH_CHECKPOINT_BACKEND: str = os.getenv("LANGGRAPH_CHECKPOINT_BACKEND", "memory")

# Per-query agent budget caps (enforced by graph edge guards)
AGENT_MAX_REPLANS: int = int(os.getenv("AGENT_MAX_REPLANS", "1"))      # Max SQL Author replans via Critic
AGENT_MAX_CORRECTIONS: int = int(os.getenv("AGENT_MAX_CORRECTIONS", "1"))  # Max LLM SQL corrections

# ====================== SEMANTIC GUARDS (router + critic) ======================
# Embedding-based invariants that replace keyword-driven polarity/topic heuristics.
# Implementation: pipeline/semantic_guard.py. Model is reused from NL2SQL pool.
#
# SEMANTIC_GUARD_MODEL   — sentence-transformer name. Defaults to NL2SQL_EMBEDDING_MODEL
#                          so the model is loaded once and shared across the app.
# SEMANTIC_TOPIC_SHIFT_THRESHOLD   — cosine floor below which the current turn is
#                          considered a topic pivot relative to the base_question
#                          anchor (router drops inherited entities).
# SEMANTIC_METRIC_INTENT_MARGIN    — minimum cosine gap by which the SQL's
#                          canonical description must match the OPPOSITE pole of
#                          the user's query before the critic flags polarity drift.
# ROUTER_SELF_CONSISTENCY_VOTES    — number of Stage-A continuation classifier
#                          samples to take before accepting a CONTINUATION verdict.
#                          Disagreement → safe NEW_TOPIC fallback. Set to 1 to
#                          disable the second sample (cost-sensitive deployments).
SEMANTIC_GUARD_MODEL: str = os.getenv("SEMANTIC_GUARD_MODEL", NL2SQL_EMBEDDING_MODEL)
SEMANTIC_TOPIC_SHIFT_THRESHOLD: float = float(os.getenv("SEMANTIC_TOPIC_SHIFT_THRESHOLD", "0.50"))
SEMANTIC_METRIC_INTENT_MARGIN: float = float(os.getenv("SEMANTIC_METRIC_INTENT_MARGIN", "0.10"))
ROUTER_SELF_CONSISTENCY_VOTES: int = int(os.getenv("ROUTER_SELF_CONSISTENCY_VOTES", "2"))

# Long-term memory storage
VERIFIED_QUERIES_PATH = os.path.join(_BASE_DIR, "memory_storage")
FAILURE_LOG_PATH = os.path.join(_BASE_DIR, "memory_storage", "failure_log.json")

# ====================== FISCAL YEAR ======================
# First month of the fiscal year (1=Jan … 12=Dec). Default 4 = April (Apr–Mar).
# Set FISCAL_YEAR_START_MONTH=1 to use calendar year.
FISCAL_YEAR_START_MONTH: int = int(os.getenv("FISCAL_YEAR_START_MONTH", "4"))

# ====================== PERIOD LABEL MAP (deterministic, no LLM) ======================
# Keys: output of detect_date_keyword(). Values: (human_label, alternatives[]).
# EXPLICIT is intentionally absent — those fall back to _resolve_period_display or LLM.
PERIOD_LABEL_MAP: dict = {
    "TODAY":        ("today",         ["yesterday", "this week", "last 7 days"]),
    "YESTERDAY":    ("yesterday",     ["today", "this week", "last 7 days"]),
    "THIS_WEEK":    ("this week",     ["last week", "this month", "last 7 days"]),
    "LAST_WEEK":    ("last week",     ["this week", "last month", "last 14 days"]),
    "THIS_MONTH":   ("this month",    ["last month", "last 3 months", "this year"]),
    "LAST_MONTH":   ("last month",    ["this month", "last 3 months", "this year"]),
    "THIS_YEAR":    ("this year",     ["last year", "last 6 months", "last 12 months"]),
    "LAST_YEAR":    ("last year",     ["this year", "last 2 years", "last 3 years"]),
    "LAST_7_DAYS":  ("last 7 days",   ["last 14 days", "last 30 days", "this month"]),
    "LAST_30_DAYS": ("last 30 days",  ["this month", "last 3 months", "last 7 days"]),
}

# ====================== EMBEDDING ROUTER ======================
# When True, an embedding centroid classifier runs before the Stage-0 LLM
# call. Queries with cosine similarity >= ROUTER_CONFIDENCE_SKIP skip the
# LLM entirely (~80 % of typical ERP queries are unambiguous).
# Uses BAAI/bge-base-en-v1.5 — already loaded for schema vector search.
# Set to "false" to disable and revert to full LLM routing.
EMBEDDING_ROUTER_ENABLED: bool = os.getenv("EMBEDDING_ROUTER_ENABLED", "true").lower() == "true"

# Compare the query with individual class examples as well as class centroids,
# then use whichever semantic view separates the classes more clearly.
EMBEDDING_ROUTER_PROTOTYPE_ENABLED: bool = os.getenv(
    "EMBEDDING_ROUTER_PROTOTYPE_ENABLED", "true"
).lower() == "true"

# ====================== TIER B FEATURE FLAGS ======================
# Defaults are now False → micro-prompts are active.
# Set env var to "true" to revert to legacy LLM path (escape hatch).
USE_PDF_ROUTER_LEGACY: bool = os.getenv("USE_PDF_ROUTER_LEGACY", "false").lower() == "true"
USE_LLM_ROUTER_LEGACY: bool = os.getenv("USE_LLM_ROUTER_LEGACY", "false").lower() == "true"

# Shadow validation — set "true" for 48 h after flip to log any micro/legacy disagreements.
# Runs both paths synchronously; adds ~1 extra LLM call while enabled.
# Flip back to "false" once disagreement rate is confirmed <2%.
SHADOW_VALIDATE_ROUTER: bool = os.getenv("SHADOW_VALIDATE_ROUTER", "false").lower() == "true"

# ====================== PHASE 1: SCHEMA RICHNESS ======================
# LLM-assisted semantic annotation of new columns in index_schema.py.
# When True, index_schema.py calls the LLM to generate semantic_meaning
# for columns that have no description yet (low token cost — only fires on new columns).
SCHEMA_AUTO_ANNOTATE: bool = os.getenv("SCHEMA_AUTO_ANNOTATE", "true").lower() == "true"
SCHEMA_ANNOTATION_MODEL: str = os.getenv("SCHEMA_ANNOTATION_MODEL", LLM_MODEL)

# Auto schema change detection. When True, app.py fingerprints INFORMATION_SCHEMA
# on startup and triggers index_schema.py silently when schema differs from stored hash.
SCHEMA_AUTO_DETECT: bool = os.getenv("SCHEMA_AUTO_DETECT", "false").lower() == "true"
SCHEMA_FINGERPRINT_FILE: str = os.path.join(_BASE_DIR, "memory_storage", "schema_hash.json")

# ====================== PHASE 2: STRUCTURED SQL PLANNING ======================
# Backward-compatible flag name. When True, complex queries return a concise
# {reasoning, tables_needed, sql} plan without requesting private chain-of-thought.
NL2SQL_COT_ENABLED: bool = os.getenv("NL2SQL_COT_ENABLED", "true").lower() == "true"

# Read-uncommitted table hints trade correctness for reduced blocking. Keep
# disabled by default; deployments may opt in after an explicit consistency review.
SQL_USE_NOLOCK: bool = os.getenv("SQL_USE_NOLOCK", "false").lower() == "true"

# ====================== PHASE 3: ESCALATION LOOP ======================
# Max LLM-based SQL correction attempts (escalating context per level).
# Level 1: error only. Level 2: error + full DDL. Level 3: everything + examples.
NL2SQL_MAX_CORRECTIONS: int = int(os.getenv("NL2SQL_MAX_CORRECTIONS", "1"))

# ====================== PHASE 4: PATTERN LIBRARY ======================
# When True, a pattern_matcher node runs after schema_entity. If a verified
# pattern matches with confidence >= PATTERN_MIN_CONFIDENCE, sql_author is
# bypassed and the template SQL is used directly (near-zero LLM cost).
PATTERN_LIBRARY_ENABLED: bool = os.getenv("PATTERN_LIBRARY_ENABLED", "true").lower() == "true"
PATTERN_MIN_CONFIDENCE: float = float(os.getenv("PATTERN_MIN_CONFIDENCE", "0.90"))
PATTERN_LIBRARY_FILE: str = os.path.join(_BASE_DIR, "memory_storage", "patterns", "pattern_library.json")

# ====================== PHASE 5: VERIFIER AGENT ======================
# When True, a verifier node runs BEFORE the critic agent. It performs a
# semantic cross-check of the result (column correctness, row count sanity,
# date filter presence) and feeds issues into the critic's replan decision.
VERIFIER_ENABLED: bool = os.getenv("VERIFIER_ENABLED", "true").lower() == "true"
VERIFIER_MODEL: str = os.getenv("VERIFIER_MODEL", LLM_MODEL)  # OpenRouter — single-model setup

# ====================== AGENTIC INTELLIGENCE UPGRADE ======================
PLANNER_ENABLED: bool = os.getenv("PLANNER_ENABLED", "true").lower() == "true"

# ====================== TOKEN/CALL OPTIMIZATION (Tier 1 + 2) ======================
# 1.1 — Prompt prefix caching on the static NL2SQL system prompt. Discounts the
#       ~3.5k-token schema block by ~90% on cache hits (OpenRouter/Anthropic).
#       Auto-disables for the session on first 400 response from the provider.
PROMPT_CACHE_ENABLED: bool = os.getenv("PROMPT_CACHE_ENABLED", "true").lower() == "true"

# 1.3 — Use the deterministic response formatter for trivial result shapes
#       (single scalar, COUNT/SUM with one value). LLM formatter still runs for
#       ranked lists, trends, multi-column tables, and follow-ups.
LLM_FORMATTER_FOR_SCALARS: bool = os.getenv("LLM_FORMATTER_FOR_SCALARS", "false").lower() == "true"

# 2.1 — Merge the router-intent and planner LLM calls into a single structured
#       JSON call. Saves one LLM round-trip per DB query.
MERGE_ROUTER_PLANNER: bool = os.getenv("MERGE_ROUTER_PLANNER", "true").lower() == "true"

# ====================== NODE TIMEEOUTS (seconds) ======================
# Per-node timeouts for LangGraph agents. If a node exceeds its timeout,
# it returns an error that triggers a replan. Configurable via env vars.
NODE_TIMEOUT_ROUTER: int = int(os.getenv("NODE_TIMEOUT_ROUTER", "8"))
NODE_TIMEOUT_PLANNER: int = int(os.getenv("NODE_TIMEOUT_PLANNER", "10"))
NODE_TIMEOUT_SCHEMA_ENTITY: int = int(os.getenv("NODE_TIMEOUT_SCHEMA_ENTITY", "10"))
NODE_TIMEOUT_PATTERN_MATCHER: int = int(os.getenv("NODE_TIMEOUT_PATTERN_MATCHER", "5"))
NODE_TIMEOUT_SQL_AUTHOR: int = int(os.getenv("NODE_TIMEOUT_SQL_AUTHOR", "15"))
NODE_TIMEOUT_VERIFIER: int = int(os.getenv("NODE_TIMEOUT_VERIFIER", "8"))
NODE_TIMEOUT_CRITIC: int = int(os.getenv("NODE_TIMEOUT_CRITIC", "10"))
NODE_TIMEOUT_KNOWLEDGE: int = int(os.getenv("NODE_TIMEOUT_KNOWLEDGE", "20"))
NODE_TIMEOUT_GENERAL_CHAT: int = int(os.getenv("NODE_TIMEOUT_GENERAL_CHAT", "15"))
NODE_TIMEOUT_CLARIFIER: int = int(os.getenv("NODE_TIMEOUT_CLARIFIER", "10"))
NODE_TIMEOUT_PRESENTER: int = int(os.getenv("NODE_TIMEOUT_PRESENTER", "5"))
PLANNER_MODEL: str = os.getenv("PLANNER_MODEL", LLM_MODEL)
MAX_PLAN_STEPS: int = int(os.getenv("MAX_PLAN_STEPS", "3"))
PLANNER_CONFIDENCE_THRESHOLD: float = float(os.getenv("PLANNER_CONFIDENCE_THRESHOLD", "0.6"))
CLARIFIER_IMPLICIT_PICK: bool = os.getenv("CLARIFIER_IMPLICIT_PICK", "true").lower() == "true"
GENERAL_CHAT_ENABLED: bool = os.getenv("GENERAL_CHAT_ENABLED", "true").lower() == "true"
VERIFIED_QUERIES_LEARNING: bool = os.getenv("VERIFIED_QUERIES_LEARNING", "true").lower() == "true"
VERIFIED_QUERIES_MAX_ROWS: int = int(os.getenv("VERIFIED_QUERIES_MAX_ROWS", "500"))
VERIFIED_QUERIES_FILE: str = os.path.join(_BASE_DIR, "memory_storage", "verified_queries.json")

# ====================== CONVERSATIONAL INTELLIGENCE UPGRADE ======================
# Phase 0: Metadata correctness. When True, schema_registry runs metadata_validator
# on load and raises on hard errors; when False, warnings only.
STRICT_METADATA_VALIDATION: bool = os.getenv("STRICT_METADATA_VALIDATION", "false").lower() == "true"

# Phase D: Server-Sent Events streaming. When True, /chat returns text/event-stream
# and tokens are pushed to the frontend incrementally. /chat/sync remains as the
# non-streaming fallback for clients that can't handle SSE.
STREAMING_ENABLED: bool = os.getenv("STREAMING_ENABLED", "false").lower() == "true"

# CORS origin for the XAMPP-hosted frontend (slidedashboard.html). Empty disables CORS.
CHAT_CORS_ORIGIN: str = os.getenv("CHAT_CORS_ORIGIN", "")
