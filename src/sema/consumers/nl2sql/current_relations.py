"""Current relations: a relation whose rows are versions of an entity, read at each key's
greatest non-NULL version (a key with no version keeps its one row), and each child joined to
it on the key and the version, read at that version.

Derive, compile and inline live here; the prompt renders the list with its other sections. A
relation compiles only from identities the context states (collapse gate items 2 and 3).
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sema.models.context import JoinPath, PhysicalAsset, ResolvedEntity, SemanticContextObject
from sema.models.target.identity import EntityIdentity, ResolutionRule


@dataclass(frozen=True)
class CurrentRelation:
    """`name` reads `table`'s rows whose `match` columns hold a key of `root` and that
    key's greatest `version`, NULL when the key has none. For a root, `table` is `root` and `match` is its key and
    version as it spells them."""

    name: str
    table: str
    root: str
    entity: str
    key: tuple[str, ...]
    version: str
    match: tuple[str, ...]
    query: exp.Select

    @property
    def is_root(self) -> bool:
        return self.table == self.root


def current_relations(sco: SemanticContextObject) -> list[CurrentRelation]:
    """Each root's relation, then its children's; none whose name a stored table or another
    relation of the context also takes, and no child of a root left out."""
    found: list[CurrentRelation] = []
    for entity in sco.entities:
        root = _root(entity, sco)
        if root is not None:
            found.append(root)
            found.extend(c for a in sco.physical_assets if (c := _child(a, root, sco)))
    taken = [a.table.lower() for a in sco.physical_assets] + [r.name.lower() for r in found]
    unique = [r for r in found if taken.count(r.name.lower()) == 1]
    roots = {r.root for r in unique if r.is_root}
    return [r for r in unique if r.root in roots]


def _fqn(asset: PhysicalAsset) -> str:
    return f"{asset.catalog}.{asset.schema}.{asset.table}"


def _root(entity: ResolvedEntity, sco: SemanticContextObject) -> CurrentRelation | None:
    """Gate item 2: a stated identity whose rule keeps the greatest value of one column, on
    an entity with no NULL-key rows, whose key and version are columns of its asset."""
    asset = next((a for a in sco.physical_assets if _fqn(a) == entity.physical_table), None)
    identity = entity.identity
    version = _ordering(identity) if identity is not None else None
    key = tuple(entity.key_columns or (identity.key_columns if identity else ()))
    if asset is None or version is None or entity.null_key_rows or not key:
        return None
    if not _holds(asset, (*key, version)):
        return None
    return CurrentRelation(f"cur_{asset.table}", _fqn(asset), _fqn(asset), entity.name, key,
                           version, (*key, version), _compile(asset, (*key, version), asset,
                                                             key, version))


def _ordering(identity: EntityIdentity) -> str | None:
    """The column the first discovered rule orders by, when it keeps the greatest value and
    prefers none; with no such rule a row pick is arbitrary."""
    for attribute in identity.attributes:
        if attribute.by is None or attribute.prefer is not None:
            continue
        return attribute.by if attribute.rule == ResolutionRule.MAX_BY else None
    return None


def _holds(asset: PhysicalAsset, columns: tuple[str, ...]) -> bool:
    listed = {c.lower() for c in asset.columns}
    return all(c.lower() in listed for c in columns)


def _child(
    asset: PhysicalAsset, root: CurrentRelation, sco: SemanticContextObject,
) -> CurrentRelation | None:
    """Gate item 3: a relation with a stated share of the root's entity and exactly one join
    path to the root, whose predicates pair the root's key and version with its columns."""
    owner = next(a for a in sco.physical_assets if _fqn(a) == root.root)
    shares = any(s.entity == root.entity and s.owner_table == root.root
                 for s in asset.shared_entities)
    if _fqn(asset) == root.root or not shares:
        return None
    paths = [p for p in sco.join_paths if _ends(p) == {asset.table.lower(), owner.table.lower()}]
    pairs = _pairs(paths[0], owner.table) if len(paths) == 1 else {}
    wanted = [c.lower() for c in (*root.key, root.version)]
    if sorted(pairs) != sorted(wanted) or not _holds(asset, tuple(pairs.values())):
        return None
    match = tuple(pairs[c] for c in wanted)
    return CurrentRelation(f"cur_{asset.table}", _fqn(asset), root.root, root.entity, root.key,
                           root.version, match, _compile(asset, match, owner, root.key,
                                                         root.version))


def _ends(path: JoinPath) -> set[str]:
    tables = {t for p in path.join_predicates for t in (p.left_table, p.right_table)}
    return {t.rsplit(".", 1)[-1].lower() for t in tables or {path.from_table, path.to_table}}


def _pairs(path: JoinPath, root_table: str) -> dict[str, str]:
    """Each root column the path's equalities name, with the other side's column; empty when
    a predicate is not an equality between the two relations."""
    pairs: dict[str, str] = {}
    for p in path.join_predicates:
        sides = {p.left_table.rsplit(".", 1)[-1].lower(): p.left_column,
                 p.right_table.rsplit(".", 1)[-1].lower(): p.right_column}
        if p.operator != "=" or len(sides) != 2 or root_table.lower() not in sides:
            return {}
        other = next(c for t, c in sides.items() if t != root_table.lower())
        pairs[sides[root_table.lower()].lower()] = other
    return pairs


def _compile(
    asset: PhysicalAsset, match: tuple[str, ...], root: PhysicalAsset,
    key: tuple[str, ...], version: str,
) -> exp.Select:
    """The asset's listed columns, on the rows whose `match` is a key of the root with its
    greatest version, or a NULL version where the root's key holds none: NULLs sort last, as
    in `compile.entity_identity`, and the Build gate leaves such a key one root row."""
    # shortcut: a row value IN is not BigQuery SQL; use a MAX join if a BigQuery runtime comes.
    keys = list(map(exp.column, key))
    grouped = exp.select(*keys).from_(_table(root)).group_by(*keys)
    latest = grouped.copy().select(exp.func("MAX", exp.column(version)))
    unversioned = grouped.having(exp.func("COUNT", exp.column(version)).eq(0))
    held = list(map(exp.column, match))
    return exp.select(*map(exp.column, asset.columns)).from_(_table(asset)).where(exp.or_(
        exp.In(this=exp.Tuple(expressions=held), query=latest.subquery()),
        exp.and_(held[-1].copy().is_(exp.null()), exp.In(
            this=exp.Tuple(expressions=[c.copy() for c in held[:-1]]),
            query=unversioned.subquery()))))


def _table(asset: PhysicalAsset) -> exp.Table:
    return exp.table_(asset.table, db=asset.schema or None, catalog=asset.catalog or None)


def inline(sql: str, relations: list[CurrentRelation], dialect: str) -> str:
    """The statement with a definition for each relation it reads by its bare name, ahead of
    its own; as written when it reads none it does not define itself."""
    try:
        parsed = sqlglot.parse_one(sql, dialect=dialect)
    except SqlglotError:
        return sql
    if not isinstance(parsed, exp.Query):
        return sql
    held = next((v for v in parsed.args.values() if isinstance(v, exp.With)), None)
    # A nested WITH scopes its own names, so only the statement's own WITH defines one.
    defined = {cte.alias_or_name.lower() for cte in (held.expressions if held else [])}
    bare = {t.name.lower() for t in parsed.find_all(exp.Table) if not t.db and not t.catalog}
    read = [r for r in relations if r.name.lower() in bare - defined]
    if not read:
        return sql
    ctes = [exp.CTE(this=r.query.copy(), alias=exp.TableAlias(this=exp.to_identifier(r.name)))
            for r in read]
    if held is None:
        for cte in ctes:
            parsed = parsed.with_(cte.alias, as_=cte.this, copy=False)
    else:
        held.set("expressions", [*ctes, *held.expressions])
    return parsed.sql(dialect=dialect)
