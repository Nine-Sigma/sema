"""The keys and identities the context states for an entity and its relation."""
from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from sema.log import logger
from sema.models.assertions import PROVEN, STATED_GRADES
from sema.models.context import SharedEntity
from sema.models.target.identity import EntityIdentity


def _entity_identity(ec: dict[str, Any]) -> dict[str, Any]:
    """The entity's key, its identity when coarser than a row, and its NULL-key row count,
    when the context states the edge."""
    if not _stated(ec):
        return {}
    return {
        "key_columns": list(ec.get("key_columns") or []),
        "identity": _parse_identity(ec.get("identity")),
        "null_key_rows": ec.get("null_key_rows"),
    }


def _stated(ec: dict[str, Any]) -> bool:
    """A proven edge whose relation holds no share, of any grade, of another relation's entity
    on columns within its key: a grouping of a child's rows by its parent's key holds one."""
    key = set(ec.get("key_columns") or [])
    return ec.get("verification") == PROVEN and not any(
        set(s.get("key_columns") or []) <= key
        for s in ec.get("shared_entities") or [] if s.get("entity") != ec.get("name"))


def withheld_entities(candidates: list[dict[str, Any]]) -> set[str]:
    """The entities whose graded edge the context does not state."""
    return {ec.get("name", "") for ec in candidates
            if ec.get("verification") is not None and not _stated(ec)}


def unstated_shares(ec: dict[str, Any]) -> set[str]:
    return {s["entity"] for s in ec.get("shared_entities") or []
            if s.get("verification") != PROVEN}


def _parse_identity(raw: Any) -> EntityIdentity | None:
    if raw is None:
        return None
    try:
        if isinstance(raw, str):
            return EntityIdentity.model_validate_json(raw)
        return EntityIdentity.model_validate(raw)
    except ValidationError as e:
        logger.warning("Unreadable entity identity {!r}: {}", raw, e)
        return None


def _asset_identity(ec: dict[str, Any]) -> dict[str, Any]:
    """The relation's key when its grade is stated, and the entities it shares."""
    graded = ec.get("table_key_verification") in STATED_GRADES
    return {
        "key_columns": list(ec.get("table_key_columns") or []) if graded else [],
        "shared_entities": [
            SharedEntity(
                entity=s["entity"],
                owner_table=f"{o.get('catalog') or ''}.{o.get('schema') or ''}.{o['table']}",
                key_columns=list(s["key_columns"]),
                identity=_parse_identity(s.get("identity")),
            )
            for s in ec.get("shared_entities") or []
            if s.get("verification") == PROVEN and (o := s.get("owner"))
        ],
    }
