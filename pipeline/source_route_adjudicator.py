"""LLM fallback for uncertain DB-versus-documentation source routing.

The local embedding router remains the primary, zero-token classifier. This
module is called when its evidence is plausible but below the strict local
auto-accept standard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from pipeline.route_clarification import DB_LABEL, PDF_LABEL
from utils.logger import log
from utils.prompt_contracts import (
    UNTRUSTED_DATA_RULES,
    create_structured_chat_completion,
    extract_json_object,
)
from utils.token_tracker import track_response_usage


AMBIGUOUS_LABEL = "ambiguous"

_VALID_ROUTES = frozenset({DB_LABEL, PDF_LABEL, AMBIGUOUS_LABEL})
_VALID_BASES = frozenset({"current_request", "conversation_followup", "mixed_or_unclear"})
_VALID_DOCUMENTATION_INTENTS = frozenset({
    "view_list",
    "create",
    "edit",
    "delete",
    "global_action",
    "item_action",
    "field_info",
    "navigate",
    "report",
    "compare",
})

_SYSTEM_PROMPT = """\
You are the source-routing adjudicator for an ERP assistant. Decide which
information source is required to answer the user's current request.

Available decisions:
- db_query: the answer requires current ERP database records, values, rows,
  counts, totals, balances, rankings, statuses, dates, or report results.
- pdf_query: the answer requires product documentation, such as how a screen
  works, instructions, workflow steps, field meanings, purpose, setup, or
  navigation.
- ambiguous: the request genuinely permits both interpretations, combines
  independent database and documentation needs, or lacks enough information.

Decision rules:
- Classify the requested answer, not isolated ERP nouns. A document name such
  as invoice, quotation, or order can occur in either source.
- Procedural or explanatory requests use pdf_query even when they mention a
  database-backed business document.
- Requests to retrieve, calculate, filter, compare, or rank actual records use
  db_query.
- Interpret ordinary spelling and grammar mistakes semantically.
- Use previous-turn context only when the current request depends on it. A
  self-contained current request overrides an unrelated previous route.
- Do not guess when the request truly needs both sources or remains unclear.

Confidence is confidence in the source decision, not confidence that the
answer itself exists. Use high confidence only when the requested source is
clear from the current request or an explicit conversational dependency.
"""

_ROUTE_ONLY_OUTPUT_PROMPT = """\
Return only one JSON object with this exact shape:
{"route":"db_query|pdf_query|ambiguous","confidence":0.0,"basis":"current_request|conversation_followup|mixed_or_unclear","reason":"short audit reason"}
"""

_UNIFIED_OUTPUT_PROMPT = """\
When route is pdf_query, also prepare the documentation request in the same
call. The documentation plan must:
- Select only an exact title from candidate_modules, or use NONE.
- Return every explicitly requested intent from: view_list, create, edit,
  delete, global_action, item_action, field_info, navigate, report, compare.
- Include only requested answer aspects from: overview, purpose, fields,
  procedure, navigation, report, comparison.
- Use brief detail by default; use standard or detailed only when requested.
- Set visual_support to required only for an explicit request to see an image,
  screenshot, or visual example of appearance; set it to helpful only for a
  spatial interface question; otherwise use none.
- Set screen_action to open when the user explicitly asks to open, show,
  display, or visualize the actual ERP page, screen, or form. Copy the
  shortest exact supporting quote into screen_evidence. Otherwise use none
  and an empty screen_evidence.
- A live-screen request is navigation, not an image request. Include navigate
  and the navigation aspect, and use visual_support none unless the user also
  explicitly asks for an image or screenshot.
- Treat a source-to-target workflow as true only when both document roles are
  explicit in the current request. Select only a listed workflow route_id and
  copy separate target_evidence and source_evidence verbatim from the request.

When route is db_query or ambiguous, documentation_plan must be null.

Return only one JSON object with this exact shape:
{"route":"db_query|pdf_query|ambiguous","confidence":0.0,"basis":"current_request|conversation_followup|mixed_or_unclear","reason":"short audit reason","documentation_plan":{"intents":["<intent>"],"module":"<exact candidate or NONE>","response_contract":{"aspects":["<aspect>"],"detail_level":"brief|standard|detailed","visual_support":"none|helpful|required","visual_need":"none|explicit_visual_request|spatial_interface_question","visual_evidence":"<exact quote or empty>","screen_action":"none|open","screen_evidence":"<exact quote or empty>"},"workflow":{"is_workflow":false,"route_id":"","confidence":0.0,"target_evidence":"","source_evidence":""}}}
"""


@dataclass(frozen=True)
class SourceRouteJudgment:
    """Validated result of the LLM source-routing fallback."""

    route: Optional[str]
    confidence: float
    basis: str
    reason: str
    status: str
    raw_route: str = ""
    documentation_plan: Optional[dict[str, Any]] = None

    @property
    def resolved(self) -> bool:
        return self.route in {DB_LABEL, PDF_LABEL}


def _unresolved(
    status: str,
    *,
    confidence: float = 0.0,
    basis: str = "",
    reason: str = "",
    raw_route: str = "",
) -> SourceRouteJudgment:
    return SourceRouteJudgment(
        route=None,
        confidence=confidence,
        basis=basis,
        reason=reason,
        status=status,
        raw_route=raw_route,
        documentation_plan=None,
    )


def _build_system_prompt(include_documentation_plan: bool) -> str:
    output_contract = (
        _UNIFIED_OUTPUT_PROMPT
        if include_documentation_plan
        else _ROUTE_ONLY_OUTPUT_PROMPT
    )
    return _SYSTEM_PROMPT + output_contract + UNTRUSTED_DATA_RULES


def _normalize_documentation_plan(
    raw_plan: Any,
    *,
    query: str,
    module_candidates: list[str],
    workflow_candidates: list[Mapping[str, Any]],
) -> Optional[dict[str, Any]]:
    """Validate the reusable PDF plan against server-provided index candidates."""
    if not isinstance(raw_plan, Mapping):
        return None

    module_lookup = {
        " ".join(str(title or "").casefold().split()): str(title).strip()
        for title in module_candidates
        if str(title or "").strip()
    }
    raw_module = str(raw_plan.get("module") or "").strip()
    module = module_lookup.get(" ".join(raw_module.casefold().split()))
    if raw_module and raw_module.casefold() != "none" and not module:
        return None

    raw_intents = raw_plan.get("intents")
    if not isinstance(raw_intents, list):
        raw_intents = [raw_plan.get("intent")]
    intents = []
    for value in raw_intents:
        intent = str(value or "").strip().lower()
        if intent in _VALID_DOCUMENTATION_INTENTS and intent not in intents:
            intents.append(intent)
    if not intents:
        return None

    response_contract = raw_plan.get("response_contract")
    if not isinstance(response_contract, Mapping):
        response_contract = {}

    workflow = raw_plan.get("workflow")
    if not isinstance(workflow, Mapping):
        workflow = {}

    candidate_workflow_ids = []
    for candidate in workflow_candidates:
        route_id = str(candidate.get("route_id") or "").strip()
        if route_id and route_id not in candidate_workflow_ids:
            candidate_workflow_ids.append(route_id)

    return {
        "planned_query": query,
        "intents": intents,
        "module": module,
        "response_contract": dict(response_contract),
        "workflow": dict(workflow),
        "_candidate_modules": list(module_candidates),
        "_candidate_workflow_ids": candidate_workflow_ids,
    }


def _compact_context(session_context: Optional[Mapping[str, Any]]) -> dict[str, str]:
    """Keep only the previous source and question needed for route continuity."""
    if not isinstance(session_context, Mapping):
        return {}

    last_intent = str(session_context.get("last_intent") or "").strip()
    if last_intent in {"PDF_QUERY", PDF_LABEL}:
        prior_route = PDF_LABEL
        prior_request = str(session_context.get("last_pdf_query") or "").strip()
    else:
        prior_request = str(
            session_context.get("base_question")
            or session_context.get("last_standalone_query")
            or ""
        ).strip()
        prior_route = DB_LABEL if prior_request else ""

    context: dict[str, str] = {}
    if prior_route:
        context["prior_route"] = prior_route
    if prior_request:
        context["prior_request"] = prior_request[:500]
    return context


def adjudicate_source_route(
    query: str,
    *,
    client,
    model: str,
    session_context: Optional[Mapping[str, Any]] = None,
    min_confidence: float = 0.80,
    documentation_candidates: Optional[list[str]] = None,
    workflow_candidates: Optional[list[Mapping[str, Any]]] = None,
    max_tokens: int = 320,
) -> SourceRouteJudgment:
    """Resolve an uncertain DB/PDF embedding decision with a validated LLM call.

    Any provider error, malformed response, unsupported decision, or confidence
    below ``min_confidence`` returns an unresolved judgment. The caller can then
    retain its existing user clarification flow instead of guessing.
    """
    clean_query = str(query or "").strip()
    clean_model = str(model or "").strip()
    if not clean_query or client is None or not clean_model:
        return _unresolved("invalid_input")

    clean_documentation_candidates = [
        str(title).strip()
        for title in (documentation_candidates or [])
        if str(title or "").strip()
    ]
    clean_workflow_candidates = [
        {
            "route_id": str(route.get("route_id") or "").strip(),
            "target": str(route.get("target") or "").strip(),
            "source": str(route.get("source") or "").strip(),
            "button": str(route.get("button") or "").strip(),
            "action": str(route.get("action") or "").strip(),
        }
        for route in (workflow_candidates or [])
        if isinstance(route, Mapping) and str(route.get("route_id") or "").strip()
    ]
    include_documentation_plan = bool(clean_documentation_candidates)
    system_prompt = _build_system_prompt(include_documentation_plan)

    payload = {
        "current_request": clean_query[:1200],
        "conversation_context": _compact_context(session_context),
    }
    if include_documentation_plan:
        payload["candidate_modules"] = clean_documentation_candidates
        payload["candidate_workflows"] = clean_workflow_candidates
    user_content = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
    call_arguments = {
        "model": clean_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": (
            max(120, int(max_tokens))
            if include_documentation_plan
            else 120
        ),
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }

    try:
        response = create_structured_chat_completion(
            client,
            call_arguments,
            caller="SOURCE ROUTE ADJUDICATOR",
        )

        raw = str(response.choices[0].message.content or "").strip()
        track_response_usage(
            response,
            system_prompt + user_content,
            raw,
            caller="source_route_adjudicator",
        )
        data = extract_json_object(raw)
        if not data:
            return _unresolved("invalid_json")

        raw_route = str(data.get("route") or "").strip().lower()
        basis = str(data.get("basis") or "").strip().lower()
        reason = " ".join(str(data.get("reason") or "").split())[:300]

        try:
            confidence_value = data.get("confidence")
            if isinstance(confidence_value, bool):
                raise ValueError("boolean confidence is invalid")
            confidence = float(confidence_value)
        except (TypeError, ValueError):
            return _unresolved(
                "invalid_confidence",
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )

        if confidence < 0.0 or confidence > 1.0:
            return _unresolved(
                "invalid_confidence",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )
        if raw_route not in _VALID_ROUTES:
            return _unresolved(
                "invalid_route",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )
        if basis not in _VALID_BASES:
            return _unresolved(
                "invalid_basis",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )
        if raw_route == AMBIGUOUS_LABEL:
            return _unresolved(
                "ambiguous",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )
        if confidence < max(0.0, min(float(min_confidence), 1.0)):
            return _unresolved(
                "low_confidence",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
            )

        documentation_plan = None
        if raw_route == PDF_LABEL and include_documentation_plan:
            documentation_plan = _normalize_documentation_plan(
                data.get("documentation_plan"),
                query=clean_query,
                module_candidates=clean_documentation_candidates,
                workflow_candidates=clean_workflow_candidates,
            )

        return SourceRouteJudgment(
            route=raw_route,
            confidence=confidence,
            basis=basis,
            reason=reason,
            status="resolved",
            raw_route=raw_route,
            documentation_plan=documentation_plan,
        )
    except Exception as exc:
        log.warning(
            "SOURCE ROUTE ADJUDICATOR failed (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return _unresolved("provider_error", reason=str(exc)[:300])
