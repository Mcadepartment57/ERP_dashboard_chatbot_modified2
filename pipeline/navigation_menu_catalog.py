"""Validated document-module to ERP MenuName navigation catalog."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional


_CATALOG_PATH = Path(__file__).with_name("navigation_menu_catalog.json")


def _identity(value: object) -> str:
    """Normalize display punctuation without applying linguistic guesses."""
    text = str(value or "").replace("*", " ").replace("_", " ").replace("`", " ")
    return " ".join(
        "".join(character.lower() if character.isalnum() else " " for character in text)
        .split()
    )


@lru_cache(maxsize=1)
def load_navigation_menu_catalog() -> dict[str, str]:
    """Load and validate the deployment-independent MenuName catalog once."""
    with _CATALOG_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if payload.get("version") != 1 or not isinstance(payload.get("mappings"), list):
        raise ValueError("Unsupported navigation menu catalog format")

    catalog: dict[str, str] = {}
    menu_owners: dict[str, str] = {}
    for index, item in enumerate(payload["mappings"]):
        if not isinstance(item, dict):
            raise ValueError(f"Navigation mapping {index} must be an object")

        document_module = " ".join(str(item.get("document_module") or "").split())
        menu_name = " ".join(str(item.get("menu_name") or "").split())
        module_key = _identity(document_module)
        menu_key = _identity(menu_name)
        if not module_key or not menu_key:
            raise ValueError(f"Navigation mapping {index} has an empty value")
        if module_key in catalog:
            raise ValueError(f"Duplicate document module mapping: {document_module}")

        existing_owner = menu_owners.get(menu_key)
        if existing_owner and existing_owner != module_key:
            raise ValueError(
                f"MenuName '{menu_name}' is assigned to multiple document modules"
            )
        catalog[module_key] = menu_name
        menu_owners[menu_key] = module_key

    return catalog


def menu_name_for_document_module(module_title: object) -> Optional[str]:
    """Return the authoritative ERP MenuName for an indexed document module."""
    return load_navigation_menu_catalog().get(_identity(module_title))
