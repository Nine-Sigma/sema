<h1 align="center">Sema</h1>

<p align="center">
  <strong>The open-source semantic layer that connects your ontologies to your warehouse — automatically</strong>
</p>

<p align="center">
  <em>From Greek σῆμα — "sign" or "meaning"</em>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-2196F3.svg" alt="License: Apache 2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.12+-1A3A5C.svg" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/Graph-Neo4j_5.26+-142D4C.svg" alt="Neo4j 5.26+" />
  <img src="https://img.shields.io/badge/Warehouses-Databricks_|_Postgres_|_DuckDB-0B1D33.svg" alt="Warehouses" />
</p>

<p align="center">
  <img src="assets/sema-banner.png" alt="Sema" width="100%" />
</p>

---

Data warehouses know their tables and columns — not what they mean. Without a shared semantic layer, AI agents guess joins, miss concept hierarchies, miscount entity grain, and silently return wrong numbers.

**Sema** solves this automatically. Point it at your warehouse and whatever metadata you already have (ontologies, data dictionaries, code lists, or DDL). Sema verifies every relationship against live data, builds a curated **Neo4j knowledge graph** with full provenance, and ships with **GraphRAG** and **NL2SQL agents** built in — under **Apache 2.0**, with zero vendor or LLM lock-in.

## Why Sema?

| Capability | Direct SQL / BI Spaces | Commercial Ontology Tools | Sema (Open Source) |
|---|---|---|---|
| **Ontology & Metadata Setup** | Manual text rules per space | Manual modeling & curation per data product | **Automated ingestion** + live data verification |
| **Built-In AI Stack** | Prompting over raw tables | SQL virtualization only | **GraphRAG (Neo4j) + NL2SQL agents built in** |
| **Beyond Q&A** | Querying only | Querying only | **Also automates source-to-target schema fitting** |
| **Governance & Auditability** | Siloed prompt instructions | Proprietary metadata store | **Full assertion provenance & evidence tiers** |
| **Ownership & Portability** | Platform-bound | Commercial license & lock-in | **Apache 2.0 · Model- & warehouse-agnostic** |

## How It Works

<p align="center">
  <img src="assets/readme-how-it-works.png" alt="How Sema Works — Automated Ingestion, Live Data Verification, Curated Neo4j Graph, and Consumers" width="100%" />
</p>

1. **Ingest automatically** — Reads CSV/Excel dictionaries, OWL/OBO/SKOS ontologies, OMOP Athena bundles, DDL, and warehouse schemas; surfaces only genuine ambiguities.
2. **Verify against live data** — Profiles real warehouse tables to prove keys, joins, code lists, and entity grain before writing them to the graph. Drops assumptions the data contradicts.
3. **Serve every consumer once** — Retrieves a compact, question-specific slice of the Neo4j graph (tables, verified joins, governed filter values, grain rules) for any agent, SQL consumer, or target model.

See the **[Architecture Overview](ARCHITECTURE.md)** for a bird's-eye view of system boundaries, the two-layer knowledge graph, and deployment topology.

## Built-In Capabilities

- **Automated Ontology & Dictionary Ingestion:** Bring existing domain dictionaries and standard vocabularies instead of hand-authoring semantic views from scratch.
- **Data-Verified Neo4j GraphRAG:** Hybrid vector, lexical, and graph retrieval returns only the relevant subgraph per question, keeping prompts compact and grounded.
- **Turnkey NL2SQL & Agent Context:** Built-in `sema context` and `sema query` consumers with token-budgeted context assembly, SQL validation, and automated repair loops.
- **Source-to-Target Fitting:** Uses the same curated graph to map and compile source warehouse tables into standardized target data models.

## Works Across Any Domain

Sema's core contains zero industry-specific logic. Point it at any warehouse and domain metadata to turn cryptic schemas into a governed knowledge graph:

| Industry | Standards & Metadata | What Sema Resolves Automatically |
|---|---|---|
| **Healthcare & Life Sciences** | OMOP, SNOMED, ICD-10, clinical registries | Patient/event grain, concept hierarchies, cohort joins |
| **Finance & Insurance** | NAICS, risk codes, ledgers, claims schemas | Multi-hop account links, currency/status code lists |
| **Real Estate & Public Data** | Property, zoning, parcel & deed registries | Versioned records, cross-table entity resolution |
| **Retail & Manufacturing** | SKU/UPC taxonomies, BOM & part hierarchies | Category rollups, supplier & part relationships |

## Built for Enterprise Reality

- **Deterministic first:** Physical schema, key uniqueness, and join containment are proven on live warehouse rows — never left to LLM guesswork alone.
- **Model-agnostic:** Works with Databricks endpoints, OpenAI, Anthropic, OpenRouter, custom OpenAI-compatible APIs, and local embeddings.
- **Warehouse-portable:** Connects to Databricks, PostgreSQL, and DuckDB with no proprietary SQL dialect lock-in.

## 2-Minute Try It

```bash
uv sync && docker compose up -d
DUCKDB_PATH=./sales.duckdb uv run sema build --source duckdb --catalog sales --schemas main
uv run sema query --question "Which customers bought more than once last quarter?"
```

## Documentation

- **[Architecture Overview](ARCHITECTURE.md)** — bird's-eye system architecture, build-time vs. query-time flow, two-layer knowledge graph, and trust boundaries
- **[Getting Started & CLI Reference](GETTING_STARTED.md)** — installation, Databricks & DuckDB setup, bringing your own ontology, model providers, CLI commands, and local dev workflow
- **[Contributing](CONTRIBUTING.md)** — contribution guidelines and [DCO](DCO) sign-off

## License

Apache License 2.0. See [LICENSE](LICENSE).
