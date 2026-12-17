# Sema Architecture Overview

A bird's-eye look at how Sema connects existing domain metadata and live warehouses into a governed knowledge graph — and how downstream AI agents, SQL generators, and target-model workflows consume it.

## Core Design Principles

- **Data-verified over LLM-assumed:** Live read-only warehouse profiling proves keys, joins, code lists, and entity grain before anything becomes trusted graph state. Metadata claims contradicted by actual rows are dropped.
- **Assertions with provenance:** Every semantic claim stored in Neo4j carries its origin, evidence tier, and confidence, making the semantic layer auditable and steward-reviewable rather than an opaque prompt blob.
- **The graph is the published contract:** Build owns writing to Neo4j; query-time consumers and target-fitting workflows only read from it. Business meaning stays decoupled from individual warehouses, metadata formats, and LLM vendors.
- **Domain- and vendor-agnostic core:** Zero industry-specific logic lives in Sema's core. Warehouses, LLM providers, and embedding models are all swappable behind thin interfaces.

## System Overview

Sema separates **build time** (run per catalog or when schemas and ontologies change) from **query time** (run per natural-language question). The curated **Neo4j knowledge graph** sits between them as the single governed contract.

<p align="center">
  <img src="assets/architecture-system-map.png" alt="Sema System Architecture — Build Time, Neo4j Knowledge Graph Contract, and Query Time" width="100%" />
</p>

| Boundary | Runs When | Input | Output Contract |
|---|---|---|---|
| **Automated Ingestion *(optional)*** | New ontology or dictionary | OWL/OBO/SKOS, CSV/Excel dictionaries, OMOP bundles, DDL, or schemas | Approved metadata specification (with human sign-off on ambiguities) |
| **Build & Verification** | Per catalog / schema update | Live warehouse (read-only) + optional approved spec | Data-verified assertions & hybrid indexes in Neo4j |
| **GraphRAG Retrieval** | Per question | Natural-language question | Bounded `SemanticContextObject` (SCO) |
| **Consumers** | Per question or batch | `SemanticContextObject` (or direct graph read for target fitting) | Validated SQL (`sema query`), JSON context (`sema context`), or target-schema mappings (`sema target`) |

## How It Works

### 1. Automated Ingestion *(Optional)*

Most teams already have domain knowledge scattered across spreadsheets, data dictionaries, DDL files, or standard ontologies. Instead of hand-authoring semantic models from scratch, `sema target discover` reads those artifacts, proposes a structured specification, and pauses only when it encounters genuine ambiguities.

A human steward inspects open items (`sema target review`) and approves the run (`sema target approve`). Intake is optional — you can also run `sema build` directly against a warehouse with zero prior metadata.

### 2. Build & Live Data Verification

`sema build` connects to your warehouse in read-only mode to reconcile metadata with reality:

- **Schema & semantic enrichment:** Extracts physical structure alongside semantic entity definitions, column roles, and domain vocabularies.
- **Empirical verification:** Checks candidate relationships, declared joins, coded columns, and low-cardinality fields directly against live warehouse rows. Joins and value mappings that the data contradicts are rejected rather than passed along to downstream agents.
- **Graph materialization:** Persists verified assertions with full provenance into Neo4j and builds hybrid graph and vector indexes ready for retrieval.

Low-confidence assertions can optionally be exported for steward review (`sema review`) without blocking the rest of the graph.

### 3. Retrieval & Grounded Execution

At query time, Sema never dumps an entire warehouse catalog into an LLM prompt.

- **Hybrid GraphRAG retrieval:** Combines semantic similarity, lexical matching, and graph traversal over verified relationships to pull only the subgraph relevant to the question.
- **Bounded `SemanticContextObject` (SCO):** Assembles a token-budgeted context package containing the relevant tables, columns, verified join paths, entity grain rules, and governed filter values. `sema context` exposes this JSON contract directly for external AI agents, MCP tools, or BI assistants.
- **Built-in NL2SQL (`sema query`):** Feeds the SCO into a grounded SQL consumer that generates, validates, and repairs queries — with optional warehouse `explain` and `execute` steps.

### 4. Beyond Q&A: Target-Model Fitting

Because the Neo4j graph captures verified business meaning independently of any single query engine, `sema target` workflows read the same curated graph off the query path to map source tables and values onto standardized target schemas (such as OMOP or enterprise canonical models).

## The Two-Layer Knowledge Graph

Neo4j bridges two distinct layers through **data-verified assertions**:

<p align="center">
  <img src="assets/architecture-graph-layers.png" alt="Sema Two-Layer Knowledge Graph — Semantic & Governance Layer bridged to Physical Warehouse Layer" width="100%" />
</p>

Separating **Semantic & Governance meaning** (entities, vocabularies, governed values, provenance) from **Physical Warehouse topology** (tables, columns, verified join paths) means:

- Multiple AI agents and analytics consumers share one source of truth instead of duplicating fragile prompt rules.
- Physical schema evolution only requires re-verifying affected bindings — the semantic model and its audit history persist.
- Every join and filter value handed to an LLM is traceable back to live warehouse evidence or an approved ontology.

## Deployment, Trust Boundaries & Extensibility

| Concern | How Sema Handles It |
|---|---|
| **Deployment footprint** | Lightweight Python 3.12 CLI/library + Neo4j 5.26+ (local Docker or managed cluster) + local state directory for optional intake runs. No proprietary SaaS control plane required. |
| **Warehouse access** | Read-only during build and profiling; query execution (`sema query --operation execute`) is explicit and opt-in. |
| **Data & LLM boundary** | Schema metadata, bounded samples, and questions go only to the LLM/embedding provider you configure — including self-hosted OpenAI-compatible endpoints and local `sentence-transformers` embeddings for air-gapped or strict-privacy deployments. |
| **Warehouse portability** | Pluggable connectors support Databricks, DuckDB (including attached catalogs such as PostgreSQL), and SQL-dialect-aware generation without vendor lock-in. |
| **Custom consumers** | Any downstream agent, API, or catalog tool can consume the `SemanticContextObject` via `sema context` or implement Sema's consumer interface directly. |

## Next Steps

- **[Getting Started & CLI Reference](GETTING_STARTED.md)** — install Sema, build your first graph on DuckDB or Databricks, and bring your own ontology.
- **[README](README.md)** — project overview, comparisons, and quickstart.
