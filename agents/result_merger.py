"""
Result Merger — deterministic merge for multi-step SQL plans.

Supported merge_strategy values:
  side_by_side  — two result sets placed next to each other (interleaved rows)
  union         — append all rows from step 1 after step 0
  join_on_key   — inner-join on the first shared column name
  llm_summary   — returns a summary prompt; caller must invoke LLM (used rarely)

Returns: {"rows": [...], "columns": [...], "merge_note": str}
"""

from __future__ import annotations

from typing import List, Dict, Any, Optional

from utils.logger import log


def _public_keys(d: Dict[str, Any]) -> Dict[str, Any]:
    """Drop keys that start with '_'. These are internal markers stamped by
    upstream stages (e.g. executor adds `_result_set` to discriminate multiple
    batched result sets; the SQL author adds `_brand_filters`, `_raw`, etc.).
    They must never leak into a merged result that goes to the formatter."""
    return {k: v for k, v in d.items() if not (isinstance(k, str) and k.startswith("_"))}


def _public_cols(cols: List[str]) -> List[str]:
    return [c for c in (cols or []) if not (isinstance(c, str) and c.startswith("_"))]


def merge_step_results(
    step_results: List[Dict],
    plan_steps: List[Dict],
) -> Dict[str, Any]:
    """
    Merge multiple SQL step results into a single result set.

    Args:
        step_results: List of {"rows": [...], "columns": [...]} per step.
        plan_steps:   The plan_steps list (to read merge_strategy).

    Returns:
        {"rows": [...], "columns": [...], "merge_note": str}
    """
    if not step_results:
        return {"rows": [], "columns": [], "merge_note": "no results"}

    if len(step_results) == 1:
        sr = step_results[0]
        return {
            "rows": [_public_keys(r) for r in sr.get("rows", []) if isinstance(r, dict)],
            "columns": _public_cols(sr.get("columns", [])),
            "merge_note": "single step",
        }

    strategy = None
    for s in plan_steps:
        if s.get("merge_strategy"):
            strategy = s["merge_strategy"]
            break

    strategy = strategy or "union"

    if strategy == "side_by_side":
        return _merge_side_by_side(step_results, plan_steps)
    if strategy == "union":
        return _merge_union(step_results)
    if strategy == "join_on_key":
        return _merge_join(step_results)
    if strategy == "llm_summary":
        # Return raw rows with a note; caller can LLM-summarise if needed
        return _merge_union(step_results, note="llm_summary")

    return _merge_union(step_results)


def _merge_union(step_results: List[Dict], note: str = "union") -> Dict[str, Any]:
    all_rows: List[Dict] = []
    all_cols: List[str] = []
    seen_cols: set = set()
    for sr in step_results:
        for c in _public_cols(sr.get("columns", [])):
            if c not in seen_cols:
                all_cols.append(c)
                seen_cols.add(c)
        for r in sr.get("rows", []):
            if isinstance(r, dict):
                all_rows.append(_public_keys(r))
    log.info("[ResultMerger] union → %d rows, %d cols", len(all_rows), len(all_cols))
    return {"rows": all_rows, "columns": all_cols, "merge_note": note}


def _merge_side_by_side(
    step_results: List[Dict],
    plan_steps: List[Dict] = None,
) -> Dict[str, Any]:
    """Prefix column names with each step's semantic `label` (from the planner)
    and zip rows. Falls back to 'Q1_' / 'Q2_' if a step has no label.
    """
    plan_steps = plan_steps or []
    labels: List[str] = []
    seen: Dict[str, int] = {}
    for i, _ in enumerate(step_results):
        raw_label = ""
        if i < len(plan_steps):
            raw_label = (plan_steps[i].get("label") or "").strip()
        lab = raw_label or f"Q{i + 1}"
        # de-duplicate identical labels across steps
        if lab in seen:
            seen[lab] += 1
            lab = f"{lab} {seen[lab]}"
        else:
            seen[lab] = 1
        labels.append(lab)

    prefixed_steps = []
    for i, sr in enumerate(step_results):
        prefix = f"{labels[i]} "
        # Strip private markers (_result_set from executor, _raw / _brand_filters
        # etc. from upstream stages) BEFORE prefixing so they don't surface in
        # the merged UI rows as 'Top Customer _result_set'.
        public_cols = _public_cols(sr.get("columns", []))
        cols = [f"{prefix}{c}" for c in public_cols]
        rows = [
            {f"{prefix}{k}": v for k, v in _public_keys(row).items()}
            for row in sr.get("rows", []) if isinstance(row, dict)
        ]
        prefixed_steps.append({"cols": cols, "rows": rows})

    all_cols: List[str] = []
    for ps in prefixed_steps:
        all_cols.extend(ps["cols"])

    max_rows = max((len(ps["rows"]) for ps in prefixed_steps), default=0)
    merged_rows: List[Dict] = []
    for i in range(max_rows):
        merged: Dict = {}
        for ps in prefixed_steps:
            if i < len(ps["rows"]):
                merged.update(ps["rows"][i])
        merged_rows.append(merged)

    log.info(
        "[ResultMerger] side_by_side labels=%s → %d rows, %d cols",
        labels, len(merged_rows), len(all_cols),
    )
    return {"rows": merged_rows, "columns": all_cols, "merge_note": "side_by_side"}


def _merge_join(step_results: List[Dict]) -> Dict[str, Any]:
    """Inner-join on the first column name shared between result sets."""
    if len(step_results) < 2:
        return _merge_union(step_results, note="join_fallback")

    cols0 = set(_public_cols(step_results[0].get("columns", [])))
    cols1 = set(_public_cols(step_results[1].get("columns", [])))
    shared = list(cols0 & cols1)

    if not shared:
        log.warning("[ResultMerger] join: no shared column — falling back to union")
        return _merge_union(step_results, note="join_no_shared_col")

    key = shared[0]
    rows0 = [_public_keys(r) for r in step_results[0].get("rows", []) if isinstance(r, dict)]
    rows1 = [_public_keys(r) for r in step_results[1].get("rows", []) if isinstance(r, dict)]
    index = {row[key]: row for row in rows0 if key in row}

    all_cols = _public_cols(step_results[0].get("columns", []))
    for c in _public_cols(step_results[1].get("columns", [])):
        if c != key and c not in all_cols:
            all_cols.append(c)

    joined_rows: List[Dict] = []
    for row in rows1:
        k = row.get(key)
        if k in index:
            merged = {**index[k], **row}
            joined_rows.append(merged)

    log.info("[ResultMerger] join on '%s' → %d rows", key, len(joined_rows))
    return {"rows": joined_rows, "columns": all_cols, "merge_note": f"join_on_{key}"}