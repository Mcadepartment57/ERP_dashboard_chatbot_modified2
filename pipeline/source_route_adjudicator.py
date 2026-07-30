"""LLM fallback for uncertain DB-versus-documentation source routing.

The local embedding router remains the primary, zero-token classifier. This
module is called when its evidence is plausible but below the strict local
auto-accept standard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Mapping, Optional

from pipeline.route_clarification import DB_LABEL, PDF_LABEL
from pipeline.document_elements import normalize_requested_entities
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
_VALID_REQUESTED_INTERACTIONS = frozenset({
    "live_data",
    "documentation",
    "unspecified",
})
_VALID_INTERACTION_TARGETS = frozenset({
    "documentation_content",
    "live_screen",
    "saved_records",
})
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
- Classify requested_interaction independently:
  - live_data: the request explicitly asks for current records, values, rows,
    totals, balances, rankings, statuses, dates, filters, or generated results.
  - documentation: the request explicitly asks for meaning, purpose, fields,
    instructions, workflow, setup, navigation, or the ERP interface artifact
    itself, such as a named form, screen, page, window, or module.
  - unspecified: the request names an ERP feature or report but does not say
    whether the user wants live results or documentation.
- Treat a request for a named form, screen, page, window, or module as
  documentation even when it uses a generic verb such as give, show, or view.
  These nouns identify the ERP interface/documentation target. Use live_data
  only when the request also explicitly asks for records, rows, values,
  totals, filters, dates, rankings, balances, or generated report results.
- Apply this interaction-object precedence before considering the generic
  request verb or the module title:
  1. An explicitly requested interface object (form, screen, page, window, or
     module) means documentation.
  2. Explicit business-result objects (records, rows, data, values, totals,
     balances, rankings, dates, filtered results, or generated results) mean
     live_data.
  3. A bare ERP feature or report title with neither kind of object remains
     unspecified.
- Generic contrastive examples:
  - "give me <named summary> form" -> documentation
  - "give me details about <named report> screen" -> documentation
  - "give me <named summary> records" -> live_data
  - "give me <named summary>" -> unspecified
- Do not classify an explicit form, screen, page, window, or module request as
  unspecified merely because it does not contain words such as explain, steps,
  purpose, or fields. The requested interface object is sufficient evidence.
- A grounded_documentation_module is an indexed module title named by the
  request. It proves that documentation is available, but does not by itself
  prove that documentation is what the user wants.
- A bare request such as "give me <named report>" has requested_interaction
  unspecified. When that named report is also a grounded documentation module,
  choose ambiguous rather than guessing that the user wants live data. This
  bare-report rule does not apply when the user explicitly requests the report
  form, screen, page, window, or module.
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
{"route":"db_query|pdf_query|ambiguous","requested_interaction":"live_data|documentation|unspecified","confidence":0.0,"basis":"current_request|conversation_followup|mixed_or_unclear","reason":"short audit reason"}
"""

_UNIFIED_OUTPUT_PROMPT = """\
When route is pdf_query, also prepare the documentation request in the same
call. The documentation plan must:
- Classify interaction_target before choosing intents:
  - documentation_content: explanation, purpose, fields, procedures, comparison,
    or details about a named form, screen, page, window, or module.
  - live_screen: opening, showing, displaying, or visualizing the actual ERP
    page, screen, or form.
  - saved_records: listing, searching, or viewing saved business records or entries.
- Merely mentioning a form, screen, page, window, or module does not request
  navigation. Requests for details or explanations about that interface use
  documentation_content. Use live_screen only when the user explicitly asks
  to open, show, display, visit, go to, or visualize the actual interface.
- Preserve every clause in a compound request. When one clause asks for
  documentation details and another distinct clause asks to provide, open,
  show, display, visit, go to, or visualize that interface itself, classify
  interaction_target as live_screen and include both the content intent and
  navigate. Do not let the documentation clause erase the screen action.
- Distinguish the grammatical target of the request:
  - "give me details about <named form>" requests documentation_content.
  - "give me details about <named report> and give/show that form" requests
    live_screen together with the requested documentation details.
- Copy the shortest exact quote that proves live_screen or saved_records into
  interaction_evidence. Use an empty value for documentation_content.
- Select only an exact title from candidate_modules, or use NONE.
- When conversation_context contains active_document_title and the current
  request depends on that active documentation screen, select that exact title
  from candidate_modules. A self-contained current request naming another
  candidate remains authoritative.
- Return every explicitly requested intent from: view_list, create, edit,
  delete, global_action, item_action, field_info, navigate, report, compare.
- Use view_list only when the user requests saved business records or entries.
  Showing, opening, displaying, or visualizing the live ERP page itself is
  navigate, never view_list.
- Include only requested answer aspects from: overview, purpose, fields,
  procedure, navigation, report, comparison.
- For field_info requests, extract every explicitly named field, button,
  toggle, tab, icon, or other UI element into response_contract.requested_entities.
  Use one object per requested element, preserve a concise name, classify its
  entity_type as field, control, button, toggle, tab, icon, ui_element, or
  unknown, and copy the shortest exact current-request span into evidence.
  Do not add elements merely because they are likely to exist. Return an empty
  list when the request asks generally about a form without naming elements.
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
{"route":"db_query|pdf_query|ambiguous","requested_interaction":"live_data|documentation|unspecified","confidence":0.0,"basis":"current_request|conversation_followup|mixed_or_unclear","reason":"short audit reason","documentation_plan":{"interaction_target":"documentation_content|live_screen|saved_records","interaction_evidence":"<exact quote or empty>","intents":["<intent>"],"module":"<exact candidate or NONE>","response_contract":{"aspects":["<aspect>"],"detail_level":"brief|standard|detailed","visual_support":"none|helpful|required","visual_need":"none|explicit_visual_request|spatial_interface_question","visual_evidence":"<exact quote or empty>","screen_action":"none|open","screen_evidence":"<exact quote or empty>","requested_entities":[{"name":"<concise UI element name>","entity_type":"field|control|button|toggle|tab|icon|ui_element|unknown","evidence":"<exact current-request quote>"}]},"workflow":{"is_workflow":false,"route_id":"","confidence":0.0,"target_evidence":"","source_evidence":""}}}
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
    requested_interaction: str = ""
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
    requested_interaction: str = "",
) -> SourceRouteJudgment:
    return SourceRouteJudgment(
        route=None,
        confidence=confidence,
        basis=basis,
        reason=reason,
        status=status,
        raw_route=raw_route,
        requested_interaction=requested_interaction,
        documentation_plan=None,
    )


def _build_system_prompt(include_documentation_plan: bool) -> str:
    output_contract = (
        _UNIFIED_OUTPUT_PROMPT
        if include_documentation_plan
        else _ROUTE_ONLY_OUTPUT_PROMPT
    )
    return _SYSTEM_PROMPT + output_contract + UNTRUSTED_DATA_RULES


def _candidate_title(
    raw_title: Any,
    module_candidates: list[str],
) -> Optional[str]:
    """Resolve harmless model spelling variations to one indexed candidate."""
    value = " ".join(str(raw_title or "").casefold().split())
    if not value or value == "none":
        return None

    lookup = {
        " ".join(str(title or "").casefold().split()): str(title).strip()
        for title in module_candidates
        if str(title or "").strip()
    }
    exact = lookup.get(value)
    if exact:
        return exact

    ranked = sorted(
        (
            SequenceMatcher(None, value, candidate_key).ratio(),
            candidate,
        )
        for candidate_key, candidate in lookup.items()
    )
    if not ranked:
        return None

    best_score, best_candidate = ranked[-1]
    runner_up_score = ranked[-2][0] if len(ranked) > 1 else 0.0
    if best_score < 0.84 or best_score - runner_up_score < 0.08:
        return None
    return best_candidate


def _normalize_documentation_plan(
    raw_plan: Any,
    *,
    query: str,
    module_candidates: list[str],
    workflow_candidates: list[Mapping[str, Any]],
    grounded_module: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Validate the reusable PDF plan against server-provided index candidates."""
    if not isinstance(raw_plan, Mapping):
        return None

    interaction_target = str(
        raw_plan.get("interaction_target") or ""
    ).strip().lower()
    if interaction_target not in _VALID_INTERACTION_TARGETS:
        return None

    interaction_evidence = " ".join(
        str(raw_plan.get("interaction_evidence") or "").split()
    )
    normalized_query = " ".join(str(query or "").casefold().split())
    normalized_evidence = " ".join(interaction_evidence.casefold().split())
    evidence_is_verbatim = bool(
        normalized_evidence
        and normalized_query
        and f" {normalized_evidence} " in f" {normalized_query} "
    )
    if interaction_target == "documentation_content":
        # This value is irrelevant for content-only requests. Some structured
        # output models echo a harmless quote despite the output contract.
        interaction_evidence = ""
    elif not evidence_is_verbatim:
        return None

    raw_module = str(raw_plan.get("module") or "").strip()
    module = _candidate_title(raw_module, module_candidates)
    if raw_module and raw_module.casefold() != "none" and not module:
        module = _candidate_title(grounded_module, module_candidates)
        if not module:
            return None
    if not module:
        module = _candidate_title(grounded_module, module_candidates)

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
    else:
        response_contract = dict(response_contract)
    response_contract["requested_entities"] = normalize_requested_entities(
        response_contract.get("requested_entities"),
        query,
    )

    if interaction_target == "documentation_content":
        intents = [
            intent
            for intent in intents
            if intent not in {"navigate", "view_list"}
        ]
        raw_aspects = response_contract.get("aspects")
        if isinstance(raw_aspects, list):
            response_contract["aspects"] = [
                value
                for value in raw_aspects
                if str(value or "").strip().lower() != "navigation"
            ]
        response_contract["screen_action"] = "none"
        response_contract["screen_evidence"] = ""
    elif interaction_target == "live_screen":
        intents = [intent for intent in intents if intent != "view_list"]
        if "navigate" not in intents:
            intents.append("navigate")
        raw_aspects = response_contract.get("aspects")
        aspects = list(raw_aspects) if isinstance(raw_aspects, list) else []
        if "navigation" not in {
            str(value or "").strip().lower() for value in aspects
        }:
            aspects.append("navigation")
        response_contract["aspects"] = aspects
        response_contract["screen_action"] = "open"
        response_contract["screen_evidence"] = interaction_evidence
        response_contract["visual_support"] = "none"
        response_contract["visual_need"] = "none"
        response_contract["visual_evidence"] = ""
    elif interaction_target == "saved_records":
        intents = [intent for intent in intents if intent != "navigate"]
        if "view_list" not in intents:
            intents.append("view_list")
        response_contract["screen_action"] = "none"
        response_contract["screen_evidence"] = ""

    if not intents:
        return None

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
        "interaction_target": interaction_target,
        "interaction_evidence": interaction_evidence,
        "intents": intents,
        "module": module,
        "response_contract": response_contract,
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
    active_document_title = str(
        session_context.get("last_pdf_section") or ""
    ).strip()
    if prior_route == PDF_LABEL and active_document_title:
        context["active_document_title"] = active_document_title[:200]
    return context


def adjudicate_source_route(
    query: str,
    *,
    client,
    model: str,
    session_context: Optional[Mapping[str, Any]] = None,
    min_confidence: float = 0.80,
    documentation_candidates: Optional[list[str]] = None,
    grounded_documentation_module: Optional[str] = None,
    workflow_candidates: Optional[list[Mapping[str, Any]]] = None,
    max_tokens: int = 480,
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
    module_lookup = {
        " ".join(title.casefold().split()): title
        for title in clean_documentation_candidates
    }
    clean_grounded_module = module_lookup.get(
        " ".join(str(grounded_documentation_module or "").casefold().split())
    )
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
    if clean_grounded_module:
        payload["grounded_documentation_module"] = clean_grounded_module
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
        requested_interaction = str(
            data.get("requested_interaction") or ""
        ).strip().lower()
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
                requested_interaction=requested_interaction,
            )

        if confidence < 0.0 or confidence > 1.0:
            return _unresolved(
                "invalid_confidence",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
                requested_interaction=requested_interaction,
            )
        if raw_route not in _VALID_ROUTES:
            return _unresolved(
                "invalid_route",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
                requested_interaction=requested_interaction,
            )
        if basis not in _VALID_BASES:
            return _unresolved(
                "invalid_basis",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
                requested_interaction=requested_interaction,
            )
        if clean_grounded_module:
            if requested_interaction not in _VALID_REQUESTED_INTERACTIONS:
                return _unresolved(
                    "invalid_requested_interaction",
                    confidence=confidence,
                    basis=basis,
                    reason=reason,
                    raw_route=raw_route,
                    requested_interaction=requested_interaction,
                )
            if requested_interaction == "unspecified":
                return _unresolved(
                    "dual_source_ambiguity",
                    confidence=confidence,
                    basis="mixed_or_unclear",
                    reason=reason or (
                        f"Request names indexed module '{clean_grounded_module}' "
                        "without selecting live data or documentation."
                    ),
                    raw_route=raw_route,
                    requested_interaction=requested_interaction,
                )

            expected_route = (
                DB_LABEL
                if requested_interaction == "live_data"
                else PDF_LABEL
            )
            if raw_route not in {expected_route, AMBIGUOUS_LABEL}:
                return _unresolved(
                    "inconsistent_requested_interaction",
                    confidence=confidence,
                    basis=basis,
                    reason=reason,
                    raw_route=raw_route,
                    requested_interaction=requested_interaction,
                )
        if raw_route == AMBIGUOUS_LABEL:
            return _unresolved(
                "ambiguous",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
                requested_interaction=requested_interaction,
            )
        if confidence < max(0.0, min(float(min_confidence), 1.0)):
            return _unresolved(
                "low_confidence",
                confidence=confidence,
                basis=basis,
                reason=reason,
                raw_route=raw_route,
                requested_interaction=requested_interaction,
            )

        documentation_plan = None
        if raw_route == PDF_LABEL and include_documentation_plan:
            documentation_plan = _normalize_documentation_plan(
                data.get("documentation_plan"),
                query=clean_query,
                module_candidates=clean_documentation_candidates,
                workflow_candidates=clean_workflow_candidates,
                grounded_module=clean_grounded_module,
            )

        return SourceRouteJudgment(
            route=raw_route,
            confidence=confidence,
            basis=basis,
            reason=reason,
            status="resolved",
            raw_route=raw_route,
            requested_interaction=requested_interaction,
            documentation_plan=documentation_plan,
        )
    except Exception as exc:
        log.warning(
            "SOURCE ROUTE ADJUDICATOR failed (%s: %s)",
            type(exc).__name__,
            exc,
        )
        return _unresolved("provider_error", reason=str(exc)[:300])
