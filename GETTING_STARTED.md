# Getting Started with Sema

This guide covers local setup, warehouse connections, ontology ingestion, CLI commands, and development workflows.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- Docker (for Neo4j 5.26+)
- An API key for your chosen LLM provider

## Install

```bash
git clone git@github.com:Nine-Sigma/sema.git
cd sema
uv sync
cp .env.example .env     # configure your LLM and embedding provider
docker compose up -d     # starts Neo4j 5.26 on bolt://localhost:7687
```

Sema requires Neo4j 5.26 or later.

## Build a Knowledge Graph

### Option A: Local DuckDB file (no cloud account required)

Point Sema at any local DuckDB file. The catalog name is the file name without its extension.

```bash
DUCKDB_PATH=./sales.duckdb uv run sema build --source duckdb --catalog sales --schemas main
```

### Option B: Databricks

Set `DATABRICKS_HOST`, `DATABRICKS_TOKEN`, and `DATABRICKS_HTTP_PATH` in `.env`, then run:

```bash
uv run sema build --catalog my_catalog --schemas sales,finance
```

## Query the Graph

```bash
uv run sema context --question "Which customers bought more than once last quarter?"
uv run sema query   --question "Which customers bought more than once last quarter?"
```

- `sema context` returns the grounded graph slice (tables, columns, verified joins, governed values) as JSON.
- `sema query` turns the question into SQL. Add `--operation execute` to run the generated SQL against your warehouse.

## Bring Your Own Ontology or Data Dictionary

Sema reads CSV and Excel dictionaries, OWL, OBO, and SKOS ontologies (through a [semantic-sql](https://github.com/INCATools/semantic-sql) file), PostgreSQL DDL, OMOP Athena bundles, DuckDB files, and live warehouse schemas.

```bash
uv run sema target discover path/to/dictionary.xlsx      # propose a spec from your metadata
uv run sema target review <run-id>                       # inspect open ambiguities
uv run sema target approve <run-id> --approver you       # approve the run
```

To include an approved intake run during a build, add `intake_run: .sema/intake/<run-id>` to a YAML config file and pass it with `--config`. The build verifies declared joins and code lists directly against live warehouse rows.

## Models & Providers

Sema is provider-agnostic. Configure `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`:

- **LLM:** `databricks` (default), `openrouter`, `anthropic`, `openai`, or `custom` for any OpenAI-compatible endpoint.
- **Embeddings:** the same options, plus `sentence-transformers` for fully local embeddings.

## CLI Reference

| Command | Description |
|---|---|
| `sema build` | Profile a warehouse, verify metadata against live data, and materialize the Neo4j graph |
| `sema context` | Retrieve a budgeted GraphRAG context slice for a natural-language question |
| `sema query` | Generate, validate, explain, or execute SQL grounded in the graph |
| `sema target` | Manage ontology intake and target fitting (`discover`, `review`, `approve`, `runs`, `import`, `load`, `project`) |
| `sema review` | Export low-confidence assertions for optional steward review |
| `sema eval` | Evaluate graph discovery quality and compare runs |

Run `uv run sema <command> --help` for full options.

## Development

```bash
uv run pytest -n auto              # unit tests (parallel)
uv run pytest -m integration       # integration tests (requires Neo4j)
uv run mypy src/sema/              # strict type check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Every commit requires a `Signed-off-by` line ([DCO](DCO)).
