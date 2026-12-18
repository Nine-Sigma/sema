import type { DocPage } from "../types";

export const START_PAGES: DocPage[] = [
  {
    slug: "overview",
    path: "/",
    group: "Start",
    title: "Sema documentation",
    eyebrow: "Overview",
    summary:
      "Sema connects ontologies and data dictionaries to live warehouses (Databricks and DuckDB natively, with pluggable connectors and DuckDB attached catalogs for other SQL engines), checks every mapping against actual rows, and writes one curated Neo4j knowledge graph.",
    blocks: [
      {
        type: "p",
        text: "Data warehouses store tables, columns, and types, but they rarely explain what a row represents or what coded values mean. When teams point AI agents straight at raw tables, those agents guess joins, ignore concept hierarchies, and miscount records.",
      },
      {
        type: "p",
        text: "Sema connects the domain knowledge you already maintain (OWL, OBO, SKOS, OMOP Athena bundles, CSV or Excel dictionaries, or database DDL) to your live warehouse data. Before writing anything to Neo4j, Sema checks declared joins, keys, and code lists against real rows and keeps a full record of where every fact came from.",
      },
      {
        type: "figure",
        figureId: "FIG. 00",
        src: "/images/readme-how-it-works.png",
        alt: "Overview of Sema connecting ontologies and warehouses through Sema Core into a curated Neo4j knowledge graph",
        caption: "End-to-end flow: read existing metadata, verify against live rows, and publish one Neo4j graph.",
      },
      {
        type: "callout",
        tone: "blue",
        label: "Supported platforms and formats",
        text: "Sema connects natively to **Databricks** (graph build plus SQL explain and execute) and **DuckDB** (local databases, with attached-catalog extensibility for lakehouses and databases such as Iceberg or PostgreSQL), backed by a pluggable connector interface for other SQL engines. For metadata, Sema reads OWL, OBO, SKOS, OMOP Athena bundles, CSV and Excel dictionaries, and PostgreSQL DDL.",
      },
      {
        type: "h2",
        id: "who-sema-is-for",
        text: "Start with your role",
      },
      {
        type: "p",
        text: "Sema is built for teams where domain experts and data engineers share responsibility for meaning. Pick the guide that matches what you want to evaluate first.",
      },
      {
        type: "cards",
        items: [
          {
            eyebrow: "For ontologists",
            title: "Knowledge graph model",
            description:
              "See how vocabularies, hierarchies, permissible values, and cross-ontology mappings live in Neo4j, with one concept traced end to end across every layer.",
            to: "/graph-model",
            tone: "amber",
          },
          {
            eyebrow: "For data stewards",
            title: "Verification and governance",
            description:
              "See how live data checks block bad mappings, how every fact tracks its origin and confidence, and where human review and sign-off sit.",
            to: "/governance",
            tone: "amber",
          },
          {
            eyebrow: "For tech leads",
            title: "Architecture overview",
            description:
              "Review build-time and query-time boundaries, deployment footprint, read-only warehouse access, and DuckDB, Databricks, and model portability.",
            to: "/architecture",
            tone: "blue",
          },
        ],
      },
      {
        type: "h2",
        id: "what-sema-does-not-do",
        text: "What Sema does not replace",
      },
      {
        type: "p",
        text: "Sema does not replace your ontology authoring tools, standard clinical terminologies, or your warehouse. Your team keeps modeling domain knowledge in the tools it already uses. Sema handles the operational bridge: linking those concepts to real tables, testing every link against live data, and giving downstream tools a clean, auditable view of that meaning.",
      },
    ],
  },
  {
    slug: "architecture",
    path: "/architecture",
    group: "Start",
    title: "Architecture overview",
    eyebrow: "System design",
    summary:
      "How Sema separates build-time discovery from query-time retrieval, what crosses each boundary, and how the system runs inside your environment.",
    blocks: [
      {
        type: "p",
        text: "Sema splits work into two phases. Build time runs per catalog or whenever schemas and ontologies change. Query time runs per user question and only reads from the curated graph. Keeping the two phases separate keeps answers fast and stops prompts from turning into oversized schema dumps.",
      },
      {
        type: "figure",
        figureId: "FIG. 01",
        src: "/images/architecture-system-map.png",
        alt: "Sema system architecture separating build time, Neo4j knowledge graph contract, and query time consumers",
        caption: "Build time writes verified facts into Neo4j; query-time retrieval and target mapping read from that graph.",
      },
      {
        type: "h2",
        id: "system-boundaries",
        text: "System boundaries",
      },
      {
        type: "table",
        data: {
          headers: ["Stage", "When it runs", "Input", "Output"],
          rows: [
            [
              "Automated ingestion (optional)",
              "When a new ontology or dictionary arrives",
              "OWL, OBO, SKOS, Athena bundles, CSV/Excel dictionaries, DDL, or schemas",
              "Approved metadata specification (staged in local DuckDB) after human review of open ambiguities",
            ],
            [
              "Build and verification",
              "Per catalog or schema update",
              "Read-only warehouse connection (Databricks or DuckDB natively, extensible to other catalogs) and optional approved spec",
              "Data-verified facts, graph structure, and search indexes in Neo4j",
            ],
            [
              "GraphRAG retrieval",
              "Per question",
              "Natural-language question",
              "Compact context package (`SemanticContextObject`) with relevant tables, joins, values, and row grain",
            ],
            [
              "Downstream consumers",
              "Per question or batch mapping",
              "Context package for query consumers, or direct graph reads for target-model mapping",
              "Validated SQL (`sema query`), JSON context (`sema context`), or target-schema mappings (`sema target`)",
            ],
          ],
        },
      },
      {
        type: "h2",
        id: "design-invariants",
        text: "Core rules",
      },
      {
        type: "p",
        text: "Four rules hold across the system. First, Sema checks metadata claims against live warehouse rows before accepting them; joins or code lists that contradict the data are dropped. Second, every stored fact links back to an assertion record carrying its origin, confidence score, and review state.",
      },
      {
        type: "p",
        text: "Third, Neo4j is the shared boundary between build and downstream tools, so agents and target-mapping workflows do not depend on a specific warehouse dialect or dictionary format. Fourth, Sema's core has no industry-specific or vendor-specific logic. Warehouses, LLM endpoints, and embedding models are all swappable.",
      },
      {
        type: "h2",
        id: "deployment-and-trust-boundaries",
        text: "Deployment and trust boundaries",
      },
      {
        type: "table",
        data: {
          headers: ["Area", "Behavior"],
          rows: [
            [
              "Runtime footprint",
              "Python 3.12 CLI and library, Neo4j 5.26 or later (local Docker or managed cluster), and local DuckDB staging for optional intake runs. No external SaaS control plane is required.",
            ],
            [
              "Warehouse permissions",
              "Read-only access during build and profiling. Running generated SQL via `sema query --operation execute` is opt-in.",
            ],
            [
              "Model and data boundary",
              "Metadata, bounded samples, and questions go only to the LLM and embedding providers you configure. Teams with strict data residency rules can use self-hosted OpenAI-compatible endpoints and local `sentence-transformers` embeddings.",
            ],
            [
              "Warehouse support",
              "Native connectors for Databricks (build plus SQL explain/execute) and DuckDB (local `.duckdb` files). A pluggable connector interface and DuckDB attached-catalog support extend Sema to other SQL warehouses and lakehouses (such as PostgreSQL or Iceberg).",
            ],
          ],
        },
      },
    ],
  },
];
