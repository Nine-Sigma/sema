"""What the build keeps from intake's concept spec and its import: the stated domains, the code
lists and their roles, the reference columns, and each entity with its definitions, declared
join and inline list."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sema.binding.importer import import_concept_source
from sema.binding.mappings_utils import SssomMapping
from sema.binding.models import AuthoredValueMapping
from sema.binding.spec import ConceptSourceSpec, load_concept_source_spec
from sema.engine.coded_column_utils import StatedDomain
from sema.engine.declared_join_utils import DeclaredJoin, DictionaryEntity, InlineList
from sema.graph.cross_layer_bridge import write_value_bridge
from sema.graph.hierarchy_term import write_hierarchy_term
from sema.graph.loader import GraphLoader
from sema.ingest.duckdb_staging import Staging
from sema.intake.land.relations import RelationProvider
from sema.log import logger


@dataclass(frozen=True)
class Dictionary:
    """What intake's concept spec states: its domains, each code list's codes and labels, its
    code and display role columns, each foreign key's reference columns, and the import's
    entities, declared joins and inline value lists. `hierarchy` holds (vocabulary, parent,
    child), `hierarchy_labels` holds (vocabulary, code, label) for each hierarchy node the
    import names, and `concept_maps` holds (source vocabulary, source code, concept
    vocabulary, concept code)."""

    spec_id: str
    domains: tuple[StatedDomain, ...]
    code_lists: dict[str, dict[str, str | None]]
    roles: dict[str, tuple[str, str | None]]
    reference_keys: list[tuple[str, ...]]
    entities: tuple[DictionaryEntity, ...] = ()
    declared_joins: tuple[DeclaredJoin, ...] = ()
    inline_lists: tuple[InlineList, ...] = ()
    hierarchy: tuple[tuple[str, str, str], ...] = ()
    concept_maps: tuple[tuple[str, str, str, str], ...] = ()
    hierarchy_labels: tuple[tuple[str, str, str], ...] = ()


def read_dictionary(spec_path: str | None, staging_path: str | None) -> Dictionary | None:
    if spec_path is None:
        return None
    if staging_path is None:
        raise ValueError("concept_spec needs concept_staging, the file its relations live in")
    spec = _load_spec(Path(spec_path))
    with Staging(staging_path, schemas=()) as staging:
        provider = RelationProvider(warehouse=None, staging=staging)
        imported = import_concept_source(spec, provider, dataset_map={})
    manifest = imported.manifest
    code_lists: dict[str, dict[str, str | None]] = {}
    for term in manifest["terms"]:
        code_lists.setdefault(term["vocabulary"], {})[str(term["code"])] = term.get("display")
    # shortcut: domains are read from per-file entries' `domains` maps only; read a role
    # column's domain too once a source states its domains that way.
    entries = (spec.entity_model.entities or []) if spec.entity_model else []
    domains = [
        StatedDomain(entry.entity, prop, vocabulary)
        for entry in entries for prop, vocabulary in entry.domains.items()
    ]
    roles: dict[str, tuple[str, str | None]] = {
        entry.vocabulary_id: (entry.roles.code, entry.roles.display)
        for entry in spec.code_lists or []
    }
    reference_keys = [
        tuple(key.reference_columns) for entry in entries for key in entry.foreign_keys
    ]
    entities, joins, inline_lists = _entity_record(manifest.get("entities") or [])
    for item in inline_lists:
        name = f"{item.entity}.{item.property}"
        code_lists[name] = dict(item.codes)
        domains.append(StatedDomain(item.entity, item.property, name))
    hierarchy = _parent_pairs(manifest["relationships"])
    return Dictionary(spec.id, tuple(domains), code_lists, roles, reference_keys,
                      entities, joins, inline_lists, hierarchy,
                      _concept_maps(spec, manifest["entities"], imported.authored.value_mappings)
                      + _mapped_pairs(spec, imported.authored.mappings),
                      _hierarchy_labels(manifest, hierarchy))


def warn_unwritten_spec(spec_path: str | None) -> None:
    """A build that skips the coded-column step skips the spec's graph writes too: say so."""
    if spec_path is not None:
        logger.warning(
            "enable_fk_detection is off, so the concept spec's code-list value sets, its "
            "hierarchy (PARENT_OF, labeled Terms) and its value maps (MAPS_TO_CONCEPT) "
            "are not written"
        )


def write_dictionary_hierarchy(
    loader: GraphLoader, dictionary: Dictionary | None, source_schema: str,
) -> None:
    """The spec's hierarchy as `PARENT_OF`, in the namespace each row states; a node the
    graph lacks is created with its label from the import and is never embedded."""
    for vocabulary, code, label in dictionary.hierarchy_labels if dictionary else ():
        write_hierarchy_term(loader, code=code, label=label, vocabulary_name=vocabulary,
                             source_schema=source_schema)
    for vocabulary, parent, child in dictionary.hierarchy if dictionary else ():
        loader.add_term_hierarchy(parent_code=parent, child_code=child,
                                  source_schema=source_schema, vocabulary_name=vocabulary)


def write_member_maps(
    loader: GraphLoader, dictionary: Dictionary | None, vocabulary: str,
    written: dict[str, str], source_schema: str,
) -> None:
    """`MAPS_TO_CONCEPT` from each member a map of `vocabulary` names, under the vocabulary
    the member is written under (`written`: code to vocabulary), so the edge starts at the
    member's own Term."""
    for source_vocabulary, code, concept_vocabulary, concept_code in (
        dictionary.concept_maps if dictionary else ()
    ):
        if source_vocabulary == vocabulary and code in written:
            write_value_bridge(loader, source_vocabulary=written[code], source_code=code,
                               concept_vocabulary=concept_vocabulary, concept_code=concept_code,
                               source_schema=source_schema)


def _parent_pairs(relationships: list[dict[str, Any]]) -> tuple[tuple[str, str, str], ...]:
    """Each hierarchical row, `from` the child `to` the parent, in its own system."""
    return tuple(
        (row["to"]["system"], str(row["to"]["id"]), str(row["from"]["id"]))
        for row in relationships
        if row.get("hierarchical") is True and row["from"]["system"] == row["to"]["system"]
    )


def _hierarchy_labels(
    manifest: dict[str, Any], hierarchy: tuple[tuple[str, str, str], ...],
) -> tuple[tuple[str, str, str], ...]:
    """Each hierarchy node's label: its concept's name role, else its term's display."""
    names = {str(term["code"]): term["display"] for term in manifest["terms"]
             if term.get("display")}
    names.update({
        prop["concept_ref"]["id"]: prop["name"]
        for entity in manifest["entities"] for prop in entity.get("properties") or []
        if prop.get("concept_ref") and prop.get("name")
    })
    nodes = sorted({(vocabulary, code) for vocabulary, parent, child in hierarchy
                    for code in (parent, child)})
    return tuple((vocabulary, code, names[code]) for vocabulary, code in nodes if code in names)


def _concept_maps(
    spec: ConceptSourceSpec, manifest_entities: list[dict[str, Any]],
    value_mappings: list[AuthoredValueMapping],
) -> tuple[tuple[str, str, str, str], ...]:
    """Each approved value mapping: its source value under the vocabulary its concept binds,
    the key the coded-column step writes that code list's members under, to each mapped code
    in the spec's own system, the hierarchy's namespace. Another map relation adds its pairs
    here."""
    bound = {
        prop["concept_ref"]["id"]: prop["vocabulary_binding"]["vocabulary"]
        for entity in manifest_entities for prop in entity.get("properties") or []
        if prop.get("concept_ref") and prop.get("vocabulary_binding")
    }
    prefix = f"{spec.identity_system}:"
    maps: list[tuple[str, str, str, str]] = []
    for mapping in value_mappings:
        vocabulary = bound.get(mapping.concept_ref.removeprefix(prefix))
        if not mapping.approved or mapping.source_value is None or vocabulary is None:
            continue
        maps += [(vocabulary, mapping.source_value, spec.identity_system, code)
                 for code in mapping.codes]
    return tuple(maps)


def _mapped_pairs(
    spec: ConceptSourceSpec, mappings: list[SssomMapping],
) -> tuple[tuple[str, str, str, str], ...]:
    """Each exact map-relation row a term carries: (its vocabulary, its code), the key the
    coded-column step writes that member under, to its object in the spec's own system. A
    row whose predicate is not one of the spec's exact predicates is no map; a row whose
    subject a concept carries has no member key. Both are skipped."""
    exact = set(spec.mappings.exact_predicates) if spec.mappings else set()
    kept = [m for m in mappings if m.predicate_id in exact]
    pairs = tuple(
        (m.subject_vocabulary, m.subject_code or m.subject_id, spec.identity_system, m.object_id)
        for m in kept if m.subject_vocabulary is not None
    )
    if len(kept) < len(mappings):
        code_map = ("mappings", "code_map") in [(e.section, e.template) for e in spec.shape or []]
        reason = (" (the code_map predicate value was withheld under the value tier, so 0 "
                  "code_map edges are written)" if code_map and not kept else "")
        logger.warning(f"Map relation of {spec.id}: {len(mappings) - len(kept)} of "
                       f"{len(mappings)} rows have no exact predicate; no MAPS_TO_CONCEPT "
                       f"edge{reason}")
    if len(pairs) < len(kept):
        logger.info(f"Map relation of {spec.id}: {len(kept) - len(pairs)} of "
                    f"{len(kept)} rows name a concept, which has no member key; "
                    "they get no MAPS_TO_CONCEPT edge")
    return pairs


def _load_spec(path: Path) -> ConceptSourceSpec:
    """The `concept_source` form, or the bare JSON form an intake run leaves."""
    text = path.read_text(encoding="utf-8")
    raw: Any = yaml.safe_load(text)
    if isinstance(raw, dict) and "concept_source" in raw:
        return load_concept_source_spec(path)
    return ConceptSourceSpec.model_validate_json(text)


def _entity_record(
    manifest_entities: list[dict[str, Any]],
) -> tuple[tuple[DictionaryEntity, ...], tuple[DeclaredJoin, ...], tuple[InlineList, ...]]:
    entities: list[DictionaryEntity] = []
    joins: list[DeclaredJoin] = []
    inline_lists: list[InlineList] = []
    for entity in manifest_entities:
        name = entity["qualified_name"]
        properties = entity.get("properties") or []
        entities.append(DictionaryEntity(
            name, tuple(p["name"] for p in properties),
            tuple((p["name"], p["definition"]) for p in properties
                  if (p.get("definition") or "").strip()),
            _stated_description(entity.get("context_card") or {}),
        ))
        joins += [
            DeclaredJoin(name, join["referenced_entity"],
                         tuple((local, remote) for local, remote in join["join_keys"]))
            for join in [*(entity.get("joins") or []),
                         *(entity.get("obligation") or {}).get("foreign_keys", [])]
        ]
        inline_lists += [
            InlineList(name, p["name"], dict(p["decoded_values"]))
            for p in properties if p.get("decoded_values")
        ]
    return tuple(entities), tuple(joins), tuple(inline_lists)


def _stated_description(card: dict[str, Any]) -> str | None:
    """The card's description, unless it only repeats the entity's source name: the import
    writes that name when the dictionary states no description."""
    text = (card.get("description") or "").strip()
    return text if text and text not in (card.get("curated_synonyms") or []) else None
