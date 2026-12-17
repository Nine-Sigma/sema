import type { DocPage } from "../types";

export const RUNTIME_PAGES: DocPage[] = [
  {
    slug: "serving",
    path: "/serving",
    group: "Runtime & CLI",
    title: "Serving semantics to consumers",
    eyebrow: "Query path and mapping",
    summary:
      "How curated ontologies drive accurate SQL, compact agent context, and standardized target schemas without re-authoring metadata for each tool.",
    blocks: [
      {
        type: "p",
        text: "An ontology pays off when downstream systems actually obey it. Sema serves the curated Neo4j graph in two ways: a question-driven retrieval path for agents and SQL tools, and a direct graph path for mapping source tables onto standard target schemas.",
      },
      {
        type: "h2",
        id: "semantic-context-object",
        text: "The context package (SemanticContextObject)",
      },
      {
        type: "p",
        text: "When someone asks a question, Sema never dumps the entire warehouse schema into an LLM prompt. Instead, `sema context` finds only the relevant subgraph across verified `JoinPath`, `Term`, and `ValueSet` links and returns a bounded JSON context package called a `SemanticContextObject`.",
      },
      {
        type: "code",
        language: "json",
        title: "Simplified context package (sema context)",
        code: `{
  "entities": [
    {
      "name": "Patient",
      "physical_table": "clinical.patients",
      "grain": "one row per unique patient"
    },
    {
      "name": "PathologyReport",
      "physical_table": "clinical.pathology",
      "grain": "one row per biopsy specimen"
    },
    {
      "name": "BiomarkerTest",
      "physical_table": "clinical.biomarkers",
      "grain": "one row per gene assay per specimen"
    }
  ],
  "join_paths": [
    {
      "from_table": "clinical.pathology",
      "to_table": "clinical.patients",
      "on": "patient_id",
      "cardinality": "many-to-one"
    },
    {
      "from_table": "clinical.biomarkers",
      "to_table": "clinical.pathology",
      "on": "specimen_id",
      "cardinality": "many-to-one"
    }
  ],
  "governed_values": [
    {
      "column": "clinical.pathology.histology_code",
      "values": [
        { "code": "8140/3", "label": "Adenocarcinoma, NOS" },
        { "code": "8070/3", "label": "Squamous cell carcinoma, NOS" },
        { "code": "8046/3", "label": "Non-small cell carcinoma, NOS" }
      ]
    },
    {
      "column": "clinical.pathology.stage_group",
      "values": [
        { "code": "IIIB", "label": "AJCC Stage IIIB" },
        { "code": "IVA", "label": "AJCC Stage IVA" }
      ]
    },
    {
      "column": "clinical.biomarkers.egfr_status",
      "values": [
        { "code": "MUT", "label": "Mutated" },
        { "code": "WT", "label": "Wild-type" }
      ]
    }
  ]
}`,
      },
      {
        type: "p",
        text: "Any external AI agent, MCP tool, or BI assistant can consume this JSON package directly without connecting to Neo4j or writing graph queries.",
      },
      {
        type: "h2",
        id: "built-in-nl2sql",
        text: "Built-in SQL generation",
      },
      {
        type: "p",
        text: "`sema query` feeds the context package into a SQL generator with built-in validation and automated repair. Because the generator receives verified join keys, row grain, and exact stored codes from the graph, it avoids invented columns, double-counted rows, and mismatched filter strings.",
      },
      {
        type: "p",
        text: "By default, `sema query` produces and validates SQL without running anything on your warehouse. Passing `--operation explain` or `--operation execute` sends the statement to the configured SQL runtime.",
      },
      {
        type: "h2",
        id: "target-model-fitting",
        text: "Source-to-target schema mapping",
      },
      {
        type: "p",
        text: "Teams that standardize source tables into a canonical model (such as OMOP or an internal enterprise standard) can reuse the same Neo4j graph via `sema target load`, `sema target import`, and `sema target project`. Target mapping reads `MAPS_TO_CONCEPT` bridges, verified `ValueSet` bindings, and entity mappings directly off the graph to compile target tables.",
      },
    ],
  },
  {
    slug: "quickstart",
    path: "/quickstart",
    group: "Runtime & CLI",
    title: "Quickstart and CLI reference",
    eyebrow: "Getting started",
    summary:
      "Install Sema locally, build a knowledge graph on DuckDB or Databricks, attach an ontology or data dictionary, and run context and SQL queries.",
    blocks: [
      {
        type: "h2",
        id: "prerequisites-and-install",
        text: "Prerequisites and install",
      },
      {
        type: "p",
        text: "Sema requires Python 3.12 or later, `uv`, Docker (for Neo4j 5.26+), and credentials for your chosen LLM provider.",
      },
      {
        type: "code",
        language: "bash",
        title: "Local setup",
        code: `git clone git@github.com:Nine-Sigma/sema.git
cd sema
uv sync
cp .env.example .env     # configure LLM_PROVIDER and EMBEDDING_PROVIDER
docker compose up -d     # starts Neo4j 5.26 on bolt://localhost:7687`,
      },
      {
        type: "h2",
        id: "build-a-graph",
        text: "Build a knowledge graph",
      },
      {
        type: "p",
        text: "Sema connects natively to Databricks (including SQL explain and execute) and local DuckDB files with no cloud account required. Other SQL warehouses and lakehouses (such as PostgreSQL or Iceberg) can be supported through DuckDB attached catalogs or a custom connector.",
      },
      {
        type: "code",
        language: "bash",
        title: "Local DuckDB or Databricks build",
        code: `# Option A: Local DuckDB file (catalog name = filename without extension)
DUCKDB_PATH=./clinical.duckdb uv run sema build --source duckdb --catalog clinical --schemas main

# Option B: Databricks (requires DATABRICKS_HOST, DATABRICKS_TOKEN, DATABRICKS_HTTP_PATH in .env)
uv run sema build --catalog my_catalog --schemas clinical,billing`,
      },
      {
        type: "h2",
        id: "attach-an-ontology",
        text: "Attach an ontology or data dictionary",
      },
      {
        type: "code",
        language: "bash",
        title: "Discover, review, and approve metadata",
        code: `uv run sema target discover path/to/dictionary.xlsx
uv run sema target review <run-id>
uv run sema target approve <run-id> --approver your-name`,
      },
      {
        type: "p",
        text: "Include the approved run in a build by adding `intake_run: .sema/intake/<run-id>` to a YAML config file and passing it with `sema build --config config.yaml`.",
      },
      {
        type: "h2",
        id: "query-the-graph",
        text: "Query the graph",
      },
      {
        type: "code",
        language: "bash",
        title: "Retrieve context or generate SQL",
        code: `uv run sema context --question "How many stage IIIB or IV NSCLC patients tested EGFR-positive?"
uv run sema query   --question "How many stage IIIB or IV NSCLC patients tested EGFR-positive?"`,
      },
      {
        type: "h2",
        id: "cli-reference",
        text: "CLI commands",
      },
      {
        type: "table",
        data: {
          headers: ["Command", "Purpose"],
          rows: [
            [
              "`sema build`",
              "Profile a warehouse (Databricks or DuckDB), verify metadata against live rows, and write the Neo4j graph.",
            ],
            [
              "`sema context`",
              "Return a compact JSON context package (`SemanticContextObject`) for a natural-language question.",
            ],
            [
              "`sema query`",
              "Generate, validate, explain, or execute SQL grounded in the graph.",
            ],
            [
              "`sema target`",
              "Manage ontology intake (`discover`, `review`, `approve`, `runs`) and target-model mapping (`import`, `load`, `project`).",
            ],
            [
              "`sema review`",
              "Export low-confidence assertions for steward review.",
            ],
            [
              "`sema eval`",
              "Measure graph discovery quality and compare build runs.",
            ],
          ],
        },
      },
      {
        type: "h2",
        id: "models-and-providers",
        text: "Model providers",
      },
      {
        type: "p",
        text: "Set `LLM_PROVIDER` and `EMBEDDING_PROVIDER` in `.env`. Supported LLM providers are `databricks` (default), `openrouter`, `anthropic`, `openai`, and `custom` for any OpenAI-compatible endpoint. Embeddings support the same providers plus `sentence-transformers` for fully local runs.",
      },
    ],
  },
];
