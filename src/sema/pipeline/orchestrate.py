from __future__ import annotations

from typing import Any

import click

# _get_embedder stays importable here: tests patch it on this module.
from sema.cli_factories import _get_embedder, _get_llm, _get_neo4j_driver  # noqa: F401
from sema.log import logger
from sema.models.config import (
    BuildConfig,
    QueryConfig,
)
from sema.models.domain import DomainContext, resolve_domain_context
from sema.models.extraction import ExtractedTable
from sema.pipeline.orchestrate_utils import (
    _collect_results,
    _compute_embeddings,
    _discover_tables,
    _log_result,
    _register_datasource,
    _retrieve_context,
    _spawn_workers,
    _spawn_workers_parallel,
    run_fk_detection,
)


def run_build(config: BuildConfig) -> dict[str, Any]:
    """Run the full build pipeline.

    Uses the new vertical per-table processing model:
    discover -> enqueue -> process (per table) -> commit -> materialize.

    Each table is processed through all stages on one thread.
    table_workers controls parallelism (default 1 = sequential).
    """
    from sema.circuit_breaker import CircuitBreaker
    from sema.graph.loader import GraphLoader
    from sema.pipeline.build import (
        LLMClientFactory,
        aggregate_report,
        resolve_connector_factory,
    )
    import uuid

    run_id = str(uuid.uuid4())
    driver = _get_neo4j_driver(config.neo4j)
    loader = GraphLoader(driver)

    connector_factory = resolve_connector_factory(config)
    discovery_connector = connector_factory.create()
    _register_datasource(discovery_connector, loader)
    work_items = _discover_tables(discovery_connector, config)

    if not work_items:
        driver.close()
        return aggregate_report([])

    # Create core constraints (incl. Assertion.id uniqueness) once, before
    # any table worker commits — backs the idempotent assertion MERGE and
    # blocks duplicate assertions even under transient-retry replays.
    loader.ensure_core_constraints()

    # Clean prior graph writes before re-materialization (finding L), but
    # scope the cleanup to what is actually being rebuilt (bug-368):
    #   - Fresh build: full per-schema wipe — also drops tables removed from
    #     the source since the last build.
    #   - Resume: clear ONLY tables with no cached assertions (the ones this
    #     run re-extracts). Tables that have assertions are left intact and
    #     re-materialized from the cache by process_table. The old code ran
    #     the schema-wide wipe on resume too, orphan-deleting every structural
    #     node; because resume then skips cached tables, those nodes were
    #     never rebuilt (or lost outright if the run was interrupted).
    if config.resume:
        for work_item in work_items:
            if not loader.has_assertions(work_item.fqn):
                loader.delete_table_scoped(
                    work_item.catalog,
                    work_item.schema,
                    work_item.table_name,
                    work_item.fqn,
                )
    else:
        for schema in sorted({wi.schema for wi in work_items}):
            loader.delete_study_scoped(
                schema, preserve_assertions=False,
            )

    circuit_breaker = CircuitBreaker(
        failure_threshold=config.circuit_breaker_threshold,
        recovery_timeout=float(config.circuit_breaker_timeout),
        success_threshold=config.circuit_breaker_success_threshold,
    )

    llm_factory = LLMClientFactory(
        llm_factory=lambda: _get_llm(config.llm),
        retry_max_attempts=config.retry_max_attempts,
        use_structured_output=config.llm.use_structured_output,
        circuit_breaker=circuit_breaker,
    )

    from sema.pipeline.profiler import WarehouseProfiler

    extracted_tables = [
        ExtractedTable(
            name=wi.table_name, catalog=wi.catalog, schema=wi.schema,
        )
        for wi in work_items
    ]
    profiler = WarehouseProfiler()
    datasource_ref, _, _ = discovery_connector.get_datasource_ref()
    profile = profiler.profile(
        tables=extracted_tables, columns=[],
        datasource_id=datasource_ref, run_id=run_id,
    )

    cli_domain = config.domain if config.domain_from_cli else None
    config_domain = config.domain if not config.domain_from_cli else None
    domain_context = resolve_domain_context(
        cli_domain=cli_domain,
        config_domain=config_domain,
        profile=profile,
    )

    results = _spawn_workers(
        work_items, config, connector_factory, llm_factory,
        loader, run_id,
        domain_context=domain_context,
    )

    from sema.pipeline.quality_budget import enforce_quality_budget
    try:
        enforce_quality_budget(results, config)
    except Exception:
        driver.close()
        raise

    report = _collect_results(results)

    from sema.graph.lifecycle_utils import deprecate_stale_from_results
    deprecate_stale_from_results(
        loader, results, work_items,
        full_coverage=not (config.slice_tables or config.table_pattern),
    )

    from sema.graph.join_materializer import materialize_schema_joins
    from sema.pipeline.coded_columns import run_coded_columns
    from sema.pipeline.column_facts import run_column_facts
    from sema.pipeline.declared_joins import run_declared_joins
    from sema.pipeline.definitions import run_definitions
    from sema.pipeline.identity import run_identity
    schemas = sorted({wi.schema for wi in work_items})
    detected = run_fk_detection(
        loader, discovery_connector, config, schemas, run_id=run_id,
    )
    coded = run_coded_columns(
        loader, discovery_connector, config, schemas, run_id=run_id,
    )
    declared = run_declared_joins(
        loader, discovery_connector, config, schemas, run_id=run_id,
    )
    # Joins wait for every table of the run: either end may be built last.
    for schema in schemas:
        materialize_schema_joins(loader, schema, [
            *detected.get(schema, []), *coded.get(schema, []), *declared.get(schema, []),
        ])
    run_definitions(loader, discovery_connector, config, schemas, run_id=run_id)
    # After the joins, so join-path entity links never see an edge this step writes.
    run_identity(loader, discovery_connector, config, schemas, run_id=run_id,
                 client=_identity_client(llm_factory))
    # After the identity step: it states the entity keys this one counts within.
    run_column_facts(loader, discovery_connector, config, schemas, run_id=run_id)

    _compute_embeddings(config, loader, skip_embeddings=config.skip_embeddings)

    driver.close()
    return report


def _identity_client(llm_factory: Any) -> Any:
    """The build's model client for the identity proposer, or None when no model can be made:
    the step then states keys only and the build goes on."""
    try:
        return llm_factory.create()
    except Exception as exc:  # each provider raises its own configuration errors
        logger.warning(f"Identity proposer has no model client: {type(exc).__name__}: {exc}")
        return None


def run_context(config: QueryConfig) -> dict[str, Any]:
    """Run retrieval and produce the SCO fitted to the query budget."""
    sco: dict[str, Any] = _retrieve_context(config).model_dump(mode="json")
    return sco


def run_query(config: QueryConfig) -> dict[str, Any]:
    """Run retrieval + consumer dispatch."""
    from sema.consumers import resolve_consumer
    from sema.consumers.base import ConsumerDeps, ConsumerRequest
    from sema.runtimes.databricks import DatabricksRuntime

    consumer = resolve_consumer(config.consumer, dialect=config.query_sql_dialect,
                                max_prompt_chars=config.query_max_chars)  # fmt: skip
    if config.operation not in consumer.capabilities:
        raise ValueError(
            f"Operation {config.operation!r} not supported by "
            f"{consumer.name!r}. "
            f"Supported: {sorted(consumer.capabilities)}"
        )
    needs_runtime = config.operation in ("explain", "execute")
    if needs_runtime:
        _require_databricks_dialect(config)

    llm = _get_llm(config.llm)
    sco = _retrieve_context(config)

    if config.verbose:
        click.echo(
            f"SCO: {len(sco.entities)} entities, "
            f"{len(sco.physical_assets)} tables, "
            f"{len(sco.join_paths)} joins"
        )

    runtime = (
        DatabricksRuntime(config.databricks)
        if needs_runtime else None
    )

    try:
        request = ConsumerRequest(question=config.question, operation=config.operation)
        deps = ConsumerDeps(llm=llm, sql_runtime=runtime)
        result = consumer.run(request, sco, deps)
    finally:
        if runtime is not None:
            runtime.close()

    response: dict[str, Any] = {
        "operation": config.operation,
        "sql": result.artifact,
        "columns": result.columns,
        "validation": {
            "valid": result.valid,
            "errors": result.errors,
        },
    }

    if result.data:
        response.update(result.data)
    if result.summary:
        response["summary"] = result.summary
    if config.verbose:
        response["sco"] = sco.model_dump(mode="json")

    return response


def _require_databricks_dialect(config: QueryConfig) -> None:
    """`explain` and `execute` run on the Databricks runtime, the only one `sema query` has."""
    if config.query_sql_dialect != "databricks":
        raise ValueError(
            f"Operation {config.operation!r} runs on the Databricks runtime only; "
            f"query_sql_dialect is {config.query_sql_dialect!r}, not 'databricks'"
        )
