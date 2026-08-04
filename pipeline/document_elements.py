"""Structured UI-element extraction and matching for documentation retrieval.

The functions in this module are intentionally domain-neutral. They derive
field/control facts from documented list definitions and match user-requested
elements against the resulting live catalog without ERP-specific name maps.
"""

from __future__ import annotations

import json
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping


_BULLET_MARKERS = ("-", "*", "\u2022", "\uf0b7")
_VALID_ENTITY_TYPES = frozenset({
    "field",
    "control",
    "button",
    "toggle",
    "tab",
    "icon",
    "checkbox",
    "column",
    "filter",
    "label",
    "ui_element",
    "unknown",
})
_GENERIC_UI_LABEL_TYPES = _VALID_ENTITY_TYPES | frozenset({
    "element",
    "form",
    "link",
    "option",
    "page",
    "screen",
})
_ACTION_UI_LABEL_TYPES = frozenset({
    "button",
    "control",
    "icon",
    "link",
    "option",
})
_ROLE_ONLY_REQUEST_TERMS = frozenset({
    "button",
    "buttons",
    "checkbox",
    "checkboxes",
    "column",
    "columns",
    "control",
    "controls",
    "field",
    "fields",
    "filter",
    "filters",
    "icon",
    "icons",
    "label",
    "labels",
    "tab",
    "tabs",
    "toggle",
    "toggles",
})
_SCOPE_NOUNS = frozenset({
    "form",
    "forms",
    "module",
    "modules",
    "screen",
    "screens",
    "page",
    "pages",
    "report",
    "reports",
    "summary",
    "summaries",
})
_LAYOUT_QUALIFIER_TOKENS = frozenset({
    "footer",
    "header",
    "table",
    "grid",
    "section",
})
_DOCUMENT_META_LABELS = frozenset({
    "overview",
    "purpose",
    "related module",
    "related modules",
    "topic",
    "section",
    "module",
})


def compact_text(value: Any) -> str:
    """Collapse whitespace while preserving the source wording."""
    return " ".join(str(value or "").split())


def element_name_key(value: Any) -> str:
    """Return a punctuation-insensitive comparison key for a UI label."""
    normalized = unicodedata.normalize("NFKC", str(value or "")).casefold()
    normalized = normalized.replace("&", " and ")
    normalized = normalized.replace("%", " percent ")
    characters = [
        character if character.isalnum() else " "
        for character in normalized
    ]
    tokens = "".join(characters).split()
    tokens = ["inquiry" if token == "enquiry" else token for token in tokens]
    return " ".join(tokens)


def _is_generic_ui_label_type(token: str) -> bool:
    if token in _GENERIC_UI_LABEL_TYPES:
        return True
    return (
        token.endswith("s")
        and token[:-1] in _GENERIC_UI_LABEL_TYPES
    )


def _ui_label_tokens(value: Any) -> list[str]:
    original = element_name_key(value).split()
    tokens = list(original)
    while tokens and _is_generic_ui_label_type(tokens[-1]):
        tokens.pop()
    return tokens or original


def _ui_label_joined_identity(value: Any) -> str:
    """Return a spacing-insensitive identity for the same visible label.

    Some UI text is documented or queried with inconsistent word breaks
    (for example, "NetTotal" and "Net Total"). The normal element key keeps
    those distinct for matching, while this joined identity is used only for
    final de-duplication of already-resolved requested entities.
    """
    return "".join(_ui_label_tokens(value))


def _strip_markdown(value: str) -> str:
    cleaned = str(value or "")
    for marker in ("**", "__", "`", "#"):
        cleaned = cleaned.replace(marker, "")
    return compact_text(cleaned).strip(" :;-")


def _strip_line_emphasis(value: str) -> str:
    """Remove whole-line Markdown emphasis while preserving bullet markers."""
    cleaned = str(value or "").strip()
    changed = True
    while changed and cleaned:
        changed = False
        for marker in ("_", "*"):
            if (
                cleaned.startswith(marker)
                and cleaned.endswith(marker)
                and not cleaned.startswith(marker * 2)
                and len(cleaned) >= 2
            ):
                cleaned = cleaned[1:-1].strip()
                changed = True
    return cleaned


def _reasonable_label(value: str) -> bool:
    label = _strip_markdown(value)
    words = label.split()
    return bool(
        label
        and any(character.isalnum() for character in label)
        and len(label) <= 120
        and 1 <= len(words) <= 16
        and not label.startswith("[")
        and not label.endswith((".", "?", "!"))
    )


def _definition_positions(text: str) -> list[tuple[int, int, str, int]]:
    """Find Markdown-emphasized labels followed by a definition colon."""
    positions = []
    cursor = 0
    while True:
        start = text.find("**", cursor)
        if start < 0:
            break
        end = text.find("**", start + 2)
        if end < 0:
            break

        raw_label = text[start + 2:end].strip()
        after = end + 2
        remainder = text[after:]
        leading_spaces = len(remainder) - len(remainder.lstrip())
        colon_position = after + leading_spaces
        label_has_colon = raw_label.endswith(":")
        follows_with_colon = (
            colon_position < len(text)
            and text[colon_position] == ":"
        )
        if label_has_colon or follows_with_colon:
            description_start = (
                after
                if label_has_colon
                else colon_position + 1
            )
            positions.append((
                start,
                end + 2,
                raw_label.rstrip(":").strip(),
                description_start,
            ))
        cursor = end + 2
    return positions


def _parse_definition_block(block: str) -> list[dict[str, Any]]:
    text = compact_text(block)
    if not text:
        return []

    definitions = []
    positions = _definition_positions(text)
    if positions:
        for index, (start, _end, label, description_start) in enumerate(positions):
            description_end = (
                positions[index + 1][0]
                if index + 1 < len(positions)
                else len(text)
            )
            description = _strip_markdown(
                text[description_start:description_end]
            )
            if (
                _reasonable_label(label)
                and element_name_key(label) not in _DOCUMENT_META_LABELS
                and description
            ):
                definitions.append({
                    "canonical_name": _strip_markdown(label),
                    "description": description,
                })
        return definitions

    separator = text.find(":")
    if separator <= 0:
        return []
    label = text[:separator]
    description = _strip_markdown(text[separator + 1:])
    if not _reasonable_label(label) or not description:
        return []
    if element_name_key(label) in _DOCUMENT_META_LABELS:
        return []
    return [{
        "canonical_name": _strip_markdown(label),
        "description": description,
    }]


def _contains_emphasized_definition(value: str) -> bool:
    return bool(_definition_positions(str(value or "")))


def _looks_like_definition_boundary(value: str) -> bool:
    line = compact_text(value)
    if not line:
        return True
    lowered = line.casefold()
    if line.startswith("["):
        return True
    if lowered.startswith("image "):
        return True
    if ":" in line:
        return False
    if line.endswith((".", "?", "!")):
        return False
    words = line.split()
    if not (2 <= len(words) <= 8):
        return False
    title_like = all(
        word[:1].isupper() or word.isupper() or not any(ch.isalpha() for ch in word)
        for word in words
    )
    return title_like


def _bullet_payload(line: str) -> tuple[bool, str]:
    stripped = _strip_line_emphasis(str(line or "").lstrip())
    if not stripped:
        return False, ""
    for marker in _BULLET_MARKERS:
        if stripped == marker:
            return True, ""
        prefix = marker + " "
        if stripped.startswith(prefix):
            return True, stripped[len(prefix):].strip()
    return False, ""


def _name_aliases(canonical_name: str) -> list[str]:
    """Derive source-grounded aliases from grouped and typed UI labels."""
    aliases = []
    seen = set()

    def add(value: str) -> None:
        clean_value = compact_text(value).strip(" :;-")
        key = element_name_key(clean_value)
        if clean_value and key and key not in seen:
            seen.add(key)
            aliases.append(clean_value)

    def add_with_generic_suffix_alias(value: str) -> None:
        clean_value = compact_text(value).strip(" :;-")
        add(clean_value)
        if clean_value.endswith(")") and "(" in clean_value:
            qualifier_free = clean_value[:clean_value.rfind("(")].strip()
            if (
                qualifier_free.count("(") == qualifier_free.count(")")
                and _reasonable_label(qualifier_free)
            ):
                add(qualifier_free)
        words = clean_value.split()
        if len(words) < 2:
            return
        suffix_tokens = element_name_key(words[-1]).split()
        if (
            len(suffix_tokens) == 1
            and _is_generic_ui_label_type(suffix_tokens[0])
        ):
            suffix_free = " ".join(words[:-1]).strip()
            if (
                suffix_free.count("(") == suffix_free.count(")")
                and _reasonable_label(suffix_free)
            ):
                add(suffix_free)

    add_with_generic_suffix_alias(canonical_name)
    for component in str(canonical_name or "").split("/"):
        add_with_generic_suffix_alias(component)
    return aliases


def extract_documented_ui_elements(text: str) -> list[dict[str, Any]]:
    """Extract documented field/control facts from generic bullet definitions."""
    facts = []
    seen = set()
    active_parts: list[str] = []
    expecting_bullet_payload = False

    def flush() -> None:
        nonlocal active_parts
        if not active_parts:
            return
        block = " ".join(active_parts)
        active_parts = []
        for definition in _parse_definition_block(block):
            aliases = _name_aliases(definition["canonical_name"])
            identity = (
                element_name_key(definition["canonical_name"]),
                element_name_key(definition["description"]),
            )
            if not identity[0] or identity in seen:
                continue
            seen.add(identity)
            facts.append({
                **definition,
                "aliases": aliases,
                "entity_type": "ui_element",
            })

    for raw_line in str(text or "").splitlines():
        stripped = _strip_line_emphasis(raw_line.strip())
        is_bullet, payload = _bullet_payload(raw_line)
        if is_bullet:
            flush()
            expecting_bullet_payload = not bool(payload)
            if payload:
                active_parts = [payload]
            continue

        if expecting_bullet_payload:
            if stripped:
                active_parts = [stripped]
                expecting_bullet_payload = False
            continue

        if not stripped:
            flush()
            continue

        if not active_parts and _contains_emphasized_definition(stripped):
            active_parts = [stripped]
            flush()
            continue

        if not active_parts and _parse_definition_block(stripped):
            active_parts = [stripped]
            flush()
            continue

        if active_parts:
            if _looks_like_definition_boundary(stripped):
                flush()
                continue
            active_parts.append(stripped)

    flush()
    return _drop_redundant_layout_qualified_facts(facts)


def _layout_qualifier_base_name(value: str) -> str:
    words = compact_text(value).split()
    if len(words) < 2:
        return ""
    suffix_key = element_name_key(words[-1])
    if suffix_key not in _LAYOUT_QUALIFIER_TOKENS:
        return ""
    base_name = " ".join(words[:-1]).strip(" :;-")
    return base_name if _reasonable_label(base_name) else ""


def _drop_redundant_layout_qualified_facts(
    facts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Drop non-visible layout-qualified duplicates when base label exists."""
    visible_keys = {
        element_name_key(fact.get("canonical_name"))
        for fact in facts
        if not _layout_qualifier_base_name(fact.get("canonical_name"))
    }
    cleaned = []
    for fact in facts:
        base_name = _layout_qualifier_base_name(fact.get("canonical_name"))
        if base_name and element_name_key(base_name) in visible_keys:
            continue
        cleaned.append(fact)
    return cleaned


def serialize_element_names(values: Iterable[str]) -> str:
    names = [compact_text(value) for value in values if compact_text(value)]
    return json.dumps(names, ensure_ascii=True, separators=(",", ":"))


def deserialize_element_names(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        raw_values = list(value)
    else:
        try:
            parsed = json.loads(str(value or "[]"))
        except (TypeError, ValueError, json.JSONDecodeError):
            parsed = []
        raw_values = parsed if isinstance(parsed, list) else []

    names = []
    seen = set()
    for raw_value in raw_values:
        name = compact_text(raw_value)
        key = element_name_key(name)
        if name and key and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def render_ui_element_fact(fact: Mapping[str, Any]) -> str:
    canonical_name = compact_text(fact.get("canonical_name"))
    aliases = [
        alias
        for alias in fact.get("aliases", [])
        if element_name_key(alias) != element_name_key(canonical_name)
    ]
    lines = [f"UI element: {canonical_name}"]
    if aliases:
        lines.append(f"Source aliases: {', '.join(aliases)}")
    lines.append(f"Documented purpose: {compact_text(fact.get('description'))}")
    return "\n".join(lines)


def _evidence_spans(query: str, evidence: str) -> list[tuple[int, int]]:
    """Return every exact occurrence of grounded evidence in the query."""
    query_key = compact_text(query).casefold()
    evidence_key = compact_text(evidence).casefold()
    if not query_key or not evidence_key:
        return []

    spans = []
    search_from = 0
    while search_from < len(query_key):
        start = query_key.find(evidence_key, search_from)
        if start < 0:
            break
        spans.append((start, start + len(evidence_key)))
        search_from = start + 1
    return spans


def _prune_overlapping_entity_fragments(
    entities: list[dict[str, str]],
    query: str,
) -> list[dict[str, str]]:
    """Drop nested label fragments without losing independent mentions.

    A planner can split one compound control label into both the complete
    control and a shorter suffix. The suffix is removed only when all of its
    occurrences overlap a longer requested label whose identity contains it.
    """
    entity_details = []
    for index, entity in enumerate(entities):
        tokens = set(_ui_label_tokens(entity.get("name")))
        spans = _evidence_spans(query, entity.get("evidence"))
        entity_details.append((index, tokens, spans))

    nested_indices = set()
    for index, tokens, spans in entity_details:
        if not tokens or not spans:
            continue
        containing_spans = []
        for other_index, other_tokens, other_spans in entity_details:
            if other_index == index or not tokens < other_tokens:
                continue
            containing_spans.extend(other_spans)
        if not containing_spans:
            continue

        every_occurrence_overlaps = all(
            any(
                start < other_end and other_start < end
                for other_start, other_end in containing_spans
            )
            for start, end in spans
        )
        if every_occurrence_overlaps:
            nested_indices.add(index)

    return [
        entity
        for index, entity in enumerate(entities)
        if index not in nested_indices
    ]


def _dedupe_spacing_variants(
    entities: list[dict[str, str]],
    query: str,
) -> list[dict[str, str]]:
    """Collapse entities that differ only by word breaks or UI-role suffixes."""
    selected: list[dict[str, str]] = []
    selected_scores: dict[str, tuple[int, int, int]] = {}
    selected_indexes: dict[str, int] = {}

    for index, entity in enumerate(entities):
        identity = _ui_label_joined_identity(entity.get("name"))
        if not identity:
            continue
        evidence = compact_text(entity.get("evidence"))
        name_key = element_name_key(entity.get("name"))
        evidence_key = element_name_key(evidence)
        name_tokens = element_name_key(entity.get("name")).split()
        visible_label_score = int(
            bool(name_tokens)
            and not _is_generic_ui_label_type(name_tokens[-1])
        )
        exact_name_score = int(
            bool(name_key)
            and (
                name_key == evidence_key
                or evidence_key.startswith(f"{name_key} ")
            )
        )
        score = (
            exact_name_score,
            visible_label_score,
            len(_ui_label_tokens(entity.get("name"))),
            len(evidence),
        )
        previous = selected_scores.get(identity)
        if previous is None:
            selected_indexes[identity] = len(selected)
            selected_scores[identity] = score
            selected.append(entity)
            continue
        if score > previous:
            selected[selected_indexes[identity]] = entity
            selected_scores[identity] = score

    return selected


def _dedupe_same_evidence_variants(
    entities: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Collapse catalog synonyms that matched the same user-written span."""
    selected: list[dict[str, str]] = []
    selected_indexes: dict[str, int] = {}

    def score(entity: Mapping[str, str]) -> tuple[float, int]:
        name_key = element_name_key(entity.get("name"))
        evidence_key = element_name_key(entity.get("evidence"))
        if not name_key or not evidence_key:
            return (0.0, 0)
        exact = 1.0 if name_key == evidence_key else 0.0
        similarity = SequenceMatcher(None, name_key, evidence_key).ratio()
        return (exact + similarity, -len(name_key.split()))

    for entity in entities:
        evidence_key = element_name_key(entity.get("evidence"))
        if not evidence_key:
            selected.append(entity)
            continue
        previous_index = selected_indexes.get(evidence_key)
        if previous_index is None:
            selected_indexes[evidence_key] = len(selected)
            selected.append(entity)
            continue
        if score(entity) > score(selected[previous_index]):
            selected[previous_index] = entity
    return selected


def normalize_requested_entities(
    raw_entities: Any,
    query: str,
    *,
    limit: int = 24,
) -> list[dict[str, str]]:
    """Validate LLM-planned UI entities against exact current-query evidence."""
    if not isinstance(raw_entities, list):
        return []

    compact_query = compact_text(query)
    query_key = compact_query.casefold()
    scope_spans = _scope_phrase_spans(compact_query)
    normalized = []
    seen = set()
    for raw_entity in raw_entities:
        if not isinstance(raw_entity, Mapping):
            continue
        name = compact_text(raw_entity.get("name"))
        evidence = compact_text(raw_entity.get("evidence"))
        if not evidence and name and name.casefold() in query_key:
            start = query_key.find(name.casefold())
            evidence = compact_query[start:start + len(name)]
        if not name or not evidence or evidence.casefold() not in query_key:
            continue
        if _evidence_is_inside_scope_phrase(compact_query, evidence, scope_spans):
            continue

        entity_type = compact_text(
            raw_entity.get("entity_type")
        ).casefold()
        if entity_type not in _VALID_ENTITY_TYPES:
            entity_type = "unknown"

        identity = element_name_key(name)
        if not identity or identity in seen:
            continue
        seen.add(identity)
        normalized.append({
            "name": name,
            "entity_type": entity_type,
            "evidence": evidence,
        })
    normalized = _drop_role_only_requested_entities(normalized)
    pruned = _prune_overlapping_entity_fragments(
        normalized,
        compact_query,
    )
    same_span_deduped = _dedupe_same_evidence_variants(pruned)
    return _dedupe_spacing_variants(
        same_span_deduped,
        compact_query,
    )[:max(1, int(limit))]


def _drop_role_only_requested_entities(
    entities: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Drop bare UI-role qualifiers when specific requested labels exist."""
    if len(entities) < 2:
        return entities

    specific_entities = [
        entity
        for entity in entities
        if element_name_key(entity.get("name")) not in _ROLE_ONLY_REQUEST_TERMS
    ]
    if not specific_entities:
        return entities

    return [
        entity
        for entity in entities
        if element_name_key(entity.get("name")) not in _ROLE_ONLY_REQUEST_TERMS
    ]


def ui_element_name_score(
    requested_name: str,
    candidate_names: Iterable[str],
) -> float:
    """Score a requested UI label against source-derived candidate aliases."""
    requested_tokens = _ui_label_tokens(requested_name)
    requested_key = " ".join(requested_tokens)
    if not requested_tokens:
        return 0.0

    best = 0.0
    for candidate_name in candidate_names:
        candidate_tokens = _ui_label_tokens(candidate_name)
        candidate_key = " ".join(candidate_tokens)
        if not candidate_tokens:
            continue
        if requested_key == candidate_key:
            return 1.0
        if _same_length_abbreviation_match(
            requested_tokens,
            candidate_tokens,
        ):
            best = max(best, 0.97)
            continue

        requested_set = set(requested_tokens)
        candidate_set = set(candidate_tokens)
        if requested_set < candidate_set:
            best = max(best, 0.96)
            continue

        overlap = len(requested_set & candidate_set)
        if not overlap:
            token_f1 = 0.0
        else:
            precision = overlap / len(candidate_tokens)
            recall = overlap / len(requested_tokens)
            token_f1 = 2 * precision * recall / (precision + recall)
        sequence = SequenceMatcher(
            None,
            requested_key,
            candidate_key,
        ).ratio()
        best = max(
            best,
            sequence,
            0.65 * token_f1 + 0.35 * sequence,
        )
    return best


def ui_element_identity_compatible(
    requested_name: str,
    candidate_names: Iterable[str],
) -> bool:
    """Return whether a candidate preserves the requested label identity."""
    requested_tokens = _ui_label_tokens(requested_name)
    requested_key = " ".join(requested_tokens)
    requested_set = set(requested_tokens)
    if not requested_tokens:
        return False

    for candidate_name in candidate_names:
        candidate_tokens = _ui_label_tokens(candidate_name)
        candidate_key = " ".join(candidate_tokens)
        candidate_set = set(candidate_tokens)
        if not candidate_tokens:
            continue
        if requested_key == candidate_key:
            return True
        if _same_length_abbreviation_match(
            requested_tokens,
            candidate_tokens,
        ):
            return True
        if requested_set < candidate_set:
            return True
        if candidate_set < requested_set:
            continue
        if SequenceMatcher(
            None,
            requested_key,
            candidate_key,
        ).ratio() >= 0.88:
            return True
    return False


def _same_length_abbreviation_match(
    requested_tokens: list[str],
    candidate_tokens: list[str],
) -> bool:
    """Match equal-length labels when one side uses initial abbreviations."""
    if (
        not requested_tokens
        or len(requested_tokens) != len(candidate_tokens)
    ):
        return False
    has_abbreviation = False
    for requested_token, candidate_token in zip(
        requested_tokens,
        candidate_tokens,
    ):
        if requested_token == candidate_token:
            continue
        if len(requested_token) == 1 and candidate_token.startswith(
            requested_token
        ):
            has_abbreviation = True
            continue
        if len(candidate_token) == 1 and requested_token.startswith(
            candidate_token
        ):
            has_abbreviation = True
            continue
        return False
    return has_abbreviation


def ui_element_type_affinity(
    requested_name: str,
    candidate_names: Iterable[str],
) -> float:
    """Prefer controls or fields that preserve an explicitly requested UI type."""
    requested_types = {
        token
        for token in element_name_key(requested_name).split()
        if _is_generic_ui_label_type(token)
    }
    if not requested_types:
        return 1.0

    best = 0.0
    for candidate_name in candidate_names:
        candidate_types = {
            token
            for token in element_name_key(candidate_name).split()
            if _is_generic_ui_label_type(token)
        }
        if requested_types & candidate_types:
            best = max(best, 1.0)
            continue
        if (
            "button" in requested_types
            and candidate_types & _ACTION_UI_LABEL_TYPES
        ):
            best = max(best, 1.0)
            continue
        if (
            requested_types & _ACTION_UI_LABEL_TYPES
            and candidate_types & _ACTION_UI_LABEL_TYPES
        ):
            best = max(best, 0.8)
            continue
        if not candidate_types:
            best = max(best, 0.5)
    return best


def ui_element_variant_specificity(
    requested_name: str,
    candidate_names: Iterable[str],
) -> int:
    """Count source-defined label qualifiers beyond an unqualified request.

    A form can expose several controls with the same visible label and
    distinguish them in its documentation by icon, location, control type, or
    action. This measure lets retrieval retain those documented variants
    without encoding any product-specific control names.
    """
    requested_tokens = set(_ui_label_tokens(requested_name))
    if not requested_tokens:
        return 0

    best = 0
    for candidate_name in candidate_names:
        candidate_tokens = set(_ui_label_tokens(candidate_name))
        if requested_tokens.issubset(candidate_tokens):
            best = max(
                best,
                len(candidate_tokens - requested_tokens),
            )
    return best


def _normalized_text_with_offsets(value: str) -> tuple[str, list[int]]:
    normalized_characters = []
    source_offsets = []
    pending_space_offset = None

    for source_index, source_character in enumerate(str(value or "")):
        normalized_source = unicodedata.normalize(
            "NFKC",
            source_character,
        ).casefold()
        if normalized_source == "&":
            normalized_source = " and "
        elif normalized_source == "%":
            normalized_source = " percent "
        for character in normalized_source:
            if character.isalnum():
                if normalized_characters and pending_space_offset is not None:
                    normalized_characters.append(" ")
                    source_offsets.append(pending_space_offset)
                normalized_characters.append(character)
                source_offsets.append(source_index)
                pending_space_offset = None
            elif normalized_characters:
                pending_space_offset = source_index

    return "".join(normalized_characters), source_offsets


def _catalog_alias_evidence(
    query: str,
    alias: str,
) -> str:
    query_key, query_offsets = _normalized_text_with_offsets(query)
    alias_key = element_name_key(alias)
    if not query_key or not alias_key:
        return ""

    search_from = 0
    while True:
        start = query_key.find(alias_key, search_from)
        if start < 0:
            break
        end = start + len(alias_key)
        before_is_boundary = start == 0 or query_key[start - 1] == " "
        after_is_boundary = (
            end == len(query_key)
            or query_key[end] == " "
        )
        if before_is_boundary and after_is_boundary:
            source_start = query_offsets[start]
            source_end = query_offsets[end - 1] + 1
            while (
                source_end < len(query)
                and not query[source_end].isalnum()
                and not query[source_end].isspace()
            ):
                source_end += 1
            return query[source_start:source_end]
        search_from = start + 1

    alias_tokens = alias_key.split()
    if len(alias_tokens) < 2:
        return ""

    joined_alias = "".join(alias_tokens)
    for token, source_start, source_end in _normalized_token_spans(query):
        if token == joined_alias:
            return query[source_start:source_end]
    return ""


def _normalized_token_spans(value: str) -> list[tuple[str, int, int]]:
    """Return normalized tokens and their source-character boundaries."""
    normalized, source_offsets = _normalized_text_with_offsets(value)
    if not normalized:
        return []

    spans = []
    cursor = 0
    while cursor < len(normalized):
        while cursor < len(normalized) and normalized[cursor] == " ":
            cursor += 1
        if cursor >= len(normalized):
            break
        start = cursor
        while cursor < len(normalized) and normalized[cursor] != " ":
            cursor += 1
        end = cursor
        spans.append((
            normalized[start:end],
            source_offsets[start],
            source_offsets[end - 1] + 1,
        ))
    return spans


def _catalog_alias_fuzzy_evidence(
    query: str,
    alias: str,
    *,
    minimum_similarity: float = 0.90,
) -> tuple[str, float]:
    """Recover a typo-bearing multi-word catalog label from the query.

    The catalog remains authoritative: this only aligns a documented alias to
    an equally sized query token window. Single-word labels are intentionally
    excluded because fuzzy recovery would make short control names ambiguous.
    """
    alias_tokens = element_name_key(alias).split()
    query_tokens = _normalized_token_spans(query)
    token_count = len(alias_tokens)
    if token_count < 2 or len(query_tokens) < token_count:
        return "", 0.0

    alias_key = " ".join(alias_tokens)
    best_evidence = ""
    best_score = 0.0
    for start in range(len(query_tokens) - token_count + 1):
        window = query_tokens[start:start + token_count]
        window_tokens = [token for token, _source_start, _source_end in window]
        if not _abbreviation_tokens_are_compatible(alias_tokens, window_tokens):
            continue
        exact_token_overlap = len(set(alias_tokens) & set(window_tokens))
        if exact_token_overlap < max(1, token_count // 2):
            continue

        window_key = " ".join(window_tokens)
        score = SequenceMatcher(None, alias_key, window_key).ratio()
        if score < minimum_similarity or score <= best_score:
            continue
        source_start = window[0][1]
        source_end = window[-1][2]
        best_evidence = query[source_start:source_end]
        best_score = score
    return best_evidence, best_score


def _abbreviation_tokens_are_compatible(
    alias_tokens: list[str],
    query_tokens: list[str],
) -> bool:
    """Prevent one-letter abbreviations from fuzzy-matching unrelated words."""
    if len(alias_tokens) != len(query_tokens):
        return False
    for alias_token, query_token in zip(alias_tokens, query_tokens):
        if len(alias_token) == 1 and len(query_token) > 1:
            if not query_token.startswith(alias_token):
                return False
        if len(query_token) == 1 and len(alias_token) > 1:
            if not alias_token.startswith(query_token):
                return False
    return True


def _catalog_alias_single_token_fuzzy_evidence(
    query: str,
    alias: str,
    occupied_spans: Iterable[tuple[int, int]],
    *,
    minimum_similarity: float = 0.90,
) -> tuple[str, float]:
    """Recover typo-bearing long single-token labels outside matched spans."""
    alias_tokens = element_name_key(alias).split()
    if len(alias_tokens) != 1 or len(alias_tokens[0]) < 6:
        return "", 0.0

    alias_key = alias_tokens[0]
    occupied = [
        (start, end)
        for start, end in occupied_spans
        if start >= 0 and end >= start
    ]
    best_evidence = ""
    best_score = 0.0
    for token, source_start, source_end in _normalized_token_spans(query):
        if token == alias_key:
            continue
        if any(
            source_start < occupied_end and occupied_start < source_end
            for occupied_start, occupied_end in occupied
        ):
            continue
        if abs(len(token) - len(alias_key)) > 2:
            continue
        score = SequenceMatcher(None, alias_key, token).ratio()
        if score < minimum_similarity or score <= best_score:
            continue
        best_evidence = query[source_start:source_end]
        best_score = score
    return best_evidence, best_score


def _single_token_evidence_is_scope_phrase(query: str, evidence: str) -> bool:
    """Avoid treating a module-title token as a requested UI element."""
    evidence_key = element_name_key(evidence)
    if len(evidence_key.split()) != 1:
        return False
    spans = _normalized_token_spans(query)
    for index, (token, source_start, source_end) in enumerate(spans):
        if (
            token == evidence_key
            and query[source_start:source_end].casefold()
            == str(evidence or "").casefold()
        ):
            following = spans[index + 1][0] if index + 1 < len(spans) else ""
            if following in _SCOPE_NOUNS:
                return True
    return False


def _scope_phrase_spans(query: str) -> list[tuple[int, int]]:
    """Return source spans used as form/report scope rather than entities."""
    spans = _normalized_token_spans(query)
    scope_spans = []
    for index, (token, _source_start, source_end) in enumerate(spans):
        if token not in _SCOPE_NOUNS:
            continue

        start_index = index
        while start_index > 0:
            previous_token = spans[start_index - 1][0]
            if previous_token in _SCOPE_NOUNS or previous_token in _ROLE_ONLY_REQUEST_TERMS:
                break
            start_index -= 1
            if start_index > 0 and spans[start_index - 1][0] in {
                "in",
                "inside",
                "on",
                "of",
                "the",
                "this",
                "that",
                "related",
                "from",
                "for",
            }:
                break

        if start_index < index:
            scope_spans.append((spans[start_index][1], source_end))
    return scope_spans


def _evidence_is_inside_scope_phrase(
    query: str,
    evidence: str,
    scope_spans: Iterable[tuple[int, int]],
) -> bool:
    evidence = compact_text(evidence)
    if not evidence:
        return False
    query_key = query.casefold()
    start = query_key.find(evidence.casefold())
    if start < 0:
        return False
    end = start + len(evidence)
    return any(
        scope_start <= start and end <= scope_end
        for scope_start, scope_end in scope_spans
    )


def requested_entities_from_catalog(
    query: str,
    catalog: Iterable[Mapping[str, Any]],
    *,
    limit: int = 24,
    allow_single_token: bool = False,
) -> list[dict[str, str]]:
    """Recover source-catalog entity mentions when a planner omits them."""
    compact_query = compact_text(query)
    scope_spans = _scope_phrase_spans(compact_query)
    matches = []
    seen = set()
    for item in catalog:
        aliases = item.get("aliases") or []
        if not isinstance(aliases, (list, tuple)):
            aliases = deserialize_element_names(aliases)
        best_fuzzy_match = None
        for alias in aliases:
            clean_alias = compact_text(alias)
            alias_key = element_name_key(clean_alias)
            if (
                len(alias_key.split()) < 2
                and not allow_single_token
            ):
                continue
            evidence = _catalog_alias_evidence(
                compact_query,
                clean_alias,
            )
            if evidence and _evidence_is_inside_scope_phrase(
                compact_query,
                evidence,
                scope_spans,
            ):
                evidence = ""
            if not evidence:
                fuzzy_evidence, fuzzy_score = _catalog_alias_fuzzy_evidence(
                    compact_query,
                    clean_alias,
                )
                if fuzzy_evidence and _evidence_is_inside_scope_phrase(
                    compact_query,
                    fuzzy_evidence,
                    scope_spans,
                ):
                    fuzzy_evidence = ""
                if (
                    fuzzy_evidence
                    and (
                        best_fuzzy_match is None
                        or fuzzy_score > best_fuzzy_match[0]
                    )
                ):
                    best_fuzzy_match = (
                        fuzzy_score,
                        clean_alias,
                        fuzzy_evidence,
                    )
                continue
            if (
                len(alias_key.split()) == 1
                and _single_token_evidence_is_scope_phrase(
                    compact_query,
                    evidence,
                )
            ):
                continue
            identity = element_name_key(clean_alias)
            if identity in seen:
                break
            seen.add(identity)
            matches.append({
                "name": clean_alias,
                "entity_type": "ui_element",
                "evidence": evidence,
            })
            break
        else:
            if best_fuzzy_match is not None:
                _score, clean_alias, evidence = best_fuzzy_match
                identity = element_name_key(clean_alias)
                if identity not in seen:
                    seen.add(identity)
                    matches.append({
                        "name": clean_alias,
                        "entity_type": "ui_element",
                        "evidence": evidence,
                    })
        if len(matches) >= max(1, int(limit)):
            break

    query_casefold = compact_query.casefold()
    positioned = []
    for match in matches:
        evidence = compact_text(match.get("evidence"))
        start = query_casefold.find(evidence.casefold())
        positioned.append((
            start,
            start + len(evidence) if start >= 0 else -1,
            len(_ui_label_tokens(match.get("name"))),
            match,
        ))

    selected = []
    for start, end, token_count, match in positioned:
        nested_in_longer_match = any(
            other_start <= start
            and end <= other_end
            and (other_start < start or end < other_end)
            and other_token_count > token_count
            for (
                other_start,
                other_end,
                other_token_count,
                _other_match,
            ) in positioned
            if start >= 0 and other_start >= 0
        )
        if nested_in_longer_match and token_count == 1:
            fuzzy_evidence, _fuzzy_score = _catalog_alias_single_token_fuzzy_evidence(
                compact_query,
                match.get("name"),
                [
                    (other_start, other_end)
                    for (
                        other_start,
                        other_end,
                        other_token_count,
                        _other_match,
                    ) in positioned
                    if other_token_count > token_count
                ],
            )
            if fuzzy_evidence:
                adjusted_match = {
                    **match,
                    "evidence": fuzzy_evidence,
                }
                selected.append((
                    query_casefold.find(fuzzy_evidence.casefold()),
                    adjusted_match,
                ))
                continue
        if not nested_in_longer_match:
            selected.append((start, match))
    selected.sort(key=lambda item: item[0])
    pruned = _prune_overlapping_entity_fragments(
        [
            match
            for _start, match in selected
        ],
        compact_query,
    )
    same_span_deduped = _dedupe_same_evidence_variants(pruned)
    return _dedupe_spacing_variants(
        same_span_deduped,
        compact_query,
    )[:max(1, int(limit))]


def merge_requested_entities(
    query: str,
    planned_entities: Any,
    catalog_entities: Any,
    *,
    limit: int = 24,
) -> list[dict[str, str]]:
    """Merge a partial planner result with exact source-catalog mentions.

    Complete catalog labels replace planner fragments that occupy the same
    query span. Independently requested elements remain in their query order.
    """
    compact_query = compact_text(query)
    query_casefold = compact_query.casefold()
    planned = normalize_requested_entities(
        planned_entities,
        compact_query,
        limit=limit,
    )
    catalog = normalize_requested_entities(
        catalog_entities,
        compact_query,
        limit=limit,
    )

    catalog_spans = []
    for entity in catalog:
        evidence = compact_text(entity.get("evidence"))
        start = query_casefold.find(evidence.casefold())
        if start >= 0:
            catalog_spans.append(
                (
                    start,
                    start + len(evidence),
                    set(_ui_label_tokens(entity.get("name"))),
                )
            )

    merged = []
    for entity in planned:
        evidence = compact_text(entity.get("evidence"))
        start = query_casefold.find(evidence.casefold())
        end = start + len(evidence) if start >= 0 else -1
        entity_tokens = set(_ui_label_tokens(entity.get("name")))
        overlapping_catalog_spans = [
            (
                catalog_start,
                catalog_end,
                catalog_tokens,
            )
            for catalog_start, catalog_end, catalog_tokens in catalog_spans
            if (
                start >= 0
                and start < catalog_end
                and catalog_start < end
            )
        ]
        covered_by_catalog = any(
            catalog_start <= start
            and end <= catalog_end
            and (
                start > catalog_start
                or end < catalog_end
                or entity_tokens <= catalog_tokens
            )
            for catalog_start, catalog_end, catalog_tokens in catalog_spans
        )
        overlapping_catalog_tokens = {
            token
            for _catalog_start, _catalog_end, catalog_tokens
            in overlapping_catalog_spans
            for token in catalog_tokens
        }
        covered_by_catalog = bool(
            covered_by_catalog
            or (
                overlapping_catalog_tokens
                and entity_tokens <= overlapping_catalog_tokens
            )
            or len(overlapping_catalog_spans) > 1
        )
        if not covered_by_catalog:
            merged.append(entity)

    merged.extend(catalog)
    merged.sort(
        key=lambda entity: (
            query_casefold.find(
                compact_text(entity.get("evidence")).casefold()
            ),
            -len(compact_text(entity.get("evidence"))),
        )
    )

    deduplicated = []
    seen = set()
    for entity in merged:
        identity = element_name_key(entity.get("name"))
        if not identity or identity in seen:
            continue
        seen.add(identity)
        deduplicated.append(entity)
        if len(deduplicated) >= max(1, int(limit)):
            break
    pruned = _prune_overlapping_entity_fragments(
        deduplicated,
        compact_query,
    )
    return _dedupe_spacing_variants(pruned, compact_query)[:max(1, int(limit))]
