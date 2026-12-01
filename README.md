<h1 align="center">Sema</h1>

<p align="center">
  <strong>A semantic layer that connects your ontology to your warehouse</strong>
</p>

<p align="center">
  <em>From Greek σῆμα — "sign" or "meaning"</em>
</p>

<p align="center">
  <img src="assets/sema-banner.png" alt="Sema" width="100%" />
</p>

Your warehouse knows its tables and columns. It doesn't know what they mean: which column holds a diagnosis code, which code list it draws from, how two tables join, or what one row stands for.

Sema works that out. Give it your warehouse and whatever metadata you have, such as a data dictionary, an ontology, a code list or a DDL file. Sema builds a knowledge graph that ties the meaning to the physical data. Agents, NL2SQL and other tools then ask the graph for the context they need to answer a question.

Sema works in any domain. Nothing in the core is specific to healthcare, finance or real estate.

## How it works

```
your ontology / dictionary ──► ingest ──► review ──┐
                                                   ├──► build ──► Neo4j graph ──► context / query
your warehouse ────────────────────────────────────┘
```

- **Ingest.** Sema reads your metadata in whatever shape it comes in and proposes a spec: which columns are codes, labels and keys, and how relations join. Where it can't decide, it asks you.
- **Build.** Sema reads the warehouse, checks the spec against the real data, adds what the data shows (keys, joins, code lists, entity grain), and writes the graph to Neo4j.
- **Retrieve.** For each question, Sema returns the slice of the graph that matters: tables, columns, joins and the exact values to filter on.

Every fact in the graph records where it came from and how well it was verified. You can review, pin or reject any fact.

## Quickstart

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, and an API key for an LLM provider.

```bash
git clone git@github.com:Nine-Sigma/sema.git
cd sema
uv sync
cp .env.example .env     # add your LLM and embedding settings
docker compose up -d     # Neo4j 5.26 on bolt://localhost:7687
```

Sema needs Neo4j 5.26 or later.

### Build a graph from a local DuckDB file

You don't need a cloud account for this path. Point Sema at any DuckDB file. The catalog name is the file name without its extension.

```bash
DUCKDB_PATH=./sales.duckdb uv run sema build --source duckdb --catalog sales --schemas main
```

### Build from Databricks

Set `DATABRICKS_HOST`, `DATABRICKS_TOKEN` and `DATABRICKS_HTTP_PATH` in `.env`, then run:

```bash
uv run sema build --catalog my_catalog --schemas sales,finance
```

### Ask a question

```bash
uv run sema context --question "Which customers bought more than once last quarter?"
uv run sema query   --question "Which customers bought more than once last quarter?"
```

`context` returns the graph slice as JSON. `query` turns the question into SQL. Add `--operation execute` to run the SQL.

## Bring your own ontology

Sema reads CSV and Excel dictionaries, OWL, OBO and SKOS ontologies (through a [semantic-sql](https://github.com/INCATools/semantic-sql) file), PostgreSQL DDL, OMOP Athena bundles, DuckDB files and live warehouse schemas.

```bash
uv run sema target discover path/to/dictionary.xlsx      # start a run
uv run sema target review <run-id>                       # see what needs a decision
uv run sema target approve <run-id> --approver you       # accept it
```

To use an approved run in a build, add `intake_run: .sema/intake/<run-id>` to a YAML config and pass it with `--config`. The build reads the run's declared joins and code lists and checks them against the data.

## Models

Sema doesn't lock you to one provider. Set `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`:

- **LLM:** `databricks` (default), `openrouter`, `anthropic`, `openai`, or `custom` for any OpenAI-compatible endpoint.
- **Embeddings:** the same options, plus `sentence-transformers` to run locally.

## Commands

| Command | What it does |
|---|---|
| `sema build` | Build the graph from a warehouse |
| `sema context` | Return the graph context for a question |
| `sema query` | Turn a question into SQL; plan, explain or run it |
| `sema target` | Ingest an ontology: `discover`, `review`, `approve`, `runs`, `import` |
| `sema review` | Export low-confidence facts for a human to check |
| `sema eval` | Score the graph and compare runs |

Run `uv run sema <command> --help` to see every option.

## Development

```bash
uv run pytest -n auto              # unit tests
uv run pytest -m integration       # needs Neo4j
uv run mypy src/sema/
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before you open a pull request. Every commit needs a `Signed-off-by` line ([DCO](DCO)).

## License

Apache License 2.0. See [LICENSE](LICENSE).
