"""
AgentDependencies: Container for all shared pipeline objects.

Built once at startup in app.py and passed to build_graph().
Each agent node receives it through a closure.
"""

from dataclasses import dataclass, field
from typing import Any, Optional
from config import AGENT_MODEL_MAIN, AGENT_MODEL_FAST, PLANNER_MODEL


@dataclass
class AgentDependencies:
    """All pipeline objects needed by agent nodes."""
    groq_client: Any                   # OpenAI-compatible client (Groq/OpenAI/OpenRouter)
    schema_registry: Any               # schema.schema_registry.SchemaRegistry
    entity_extractor: Any              # pipeline.entity_extractor.EntityExtractor
    schema_linker: Any                 # pipeline.schema_linker.SchemaLinker
    example_store: Any                 # pipeline.example_store.ExampleStore
    nl2sql_generator: Any              # pipeline.nl2sql_generator.NL2SQLGenerator
    pdf_rag_service: Any               # pipeline.pdf_rag.PDFRAGService
    llm_model_main: str = field(default_factory=lambda: AGENT_MODEL_MAIN)
    llm_model_fast: str = field(default_factory=lambda: AGENT_MODEL_FAST)
    max_replans: int = 0
    max_corrections: int = 1           # Phase 3: escalation cap (config.NL2SQL_MAX_CORRECTIONS)
    planner_model: str = field(default_factory=lambda: PLANNER_MODEL)
    # Phase 4: Pattern Library — lazy, None if PATTERN_LIBRARY_ENABLED=False
    pattern_library: Optional[Any] = None  # memory.pattern_library.PatternLibrary
