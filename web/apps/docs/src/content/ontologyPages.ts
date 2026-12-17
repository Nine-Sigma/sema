import type { DocPage } from "../types";

export const ONTOLOGY_PAGES: DocPage[] = [
  {
    slug: "ingestion",
    path: "/ingestion",
    group: "Ontology & Graph",
    title: "Ontology and metadata ingestion",
    eyebrow: "Intake",
    summary:
      "Bring existing ontologies, standard vocabularies, and messy data dictionaries without rewriting them by hand. Sema proposes a structured specification and pauses only where human judgment is needed.",
    blocks: [
      {
        type: "p",
        text: "Most teams already have years of domain work sitting in standard ontologies, OMOP vocabulary exports, spreadsheet data dictionaries, and SQL DDL files. Sema reads those files directly and stages them locally in DuckDB so ontologists do not have to maintain a second manual copy inside a BI tool.",
      },
      {
        type: "h2",
        id: "supported-formats",
        text: "Supported metadata sources",
      },
      {
        type: "table",
        data: {
          headers: ["Source type", "Formats accepted", "What Sema extracts"],
          rows: [
            [
              "Formal ontologies",
              "OWL, OBO, and SKOS (loaded via `semantic-sql`)",
              "Concept IDs, preferred labels, synonyms, parent-child hierarchies, and cross-ontology mappings",
            ],
            [
              "Clinical vocabularies",
              "OMOP Athena vocabulary bundles",
              "Standard concepts, vocabulary domains, code-to-label lookups, and concept relationships",
            ],
            [
              "Data dictionaries",
              "CSV and multi-sheet Excel workbooks",
              "Table and column descriptions, permissible code lists, stated domains, and documented table relationships",
            ],
            [
              "Database schemas",
              "DuckDB files, PostgreSQL DDL, and live warehouse schemas",
              "Declared primary keys, foreign keys, column types, and table comments",
            ],
          ],
        },
      },
      {
        type: "h2",
        id: "human-in-the-loop-intake",
        text: "How intake handles ambiguity",
      },
      {
        type: "p",
        text: "Real spreadsheets and legacy dictionaries are inconsistent. Column headers vary across teams, code tables mix multiple domains into one sheet, and documentation drifts from what is stored in the database. Rather than guessing silently or failing on the first messy workbook, Sema runs a step-by-step discovery workflow with checkpoints.",
      },
      {
        type: "code",
        language: "bash",
        title: "Intake workflow",
        code: `uv run sema target discover path/to/ontology-or-dictionary
uv run sema target review <run-id>
uv run sema target approve <run-id> --approver tatyana`,
      },
      {
        type: "p",
        text: "Discovery stages the source files in local DuckDB, proposes a structured metadata specification, and records genuine ambiguities as open review items. During `sema target review`, an ontologist or steward inspects only those open items instead of auditing every clean row. Approving the run locks the specification so future builds stay reproducible.",
      },
      {
        type: "callout",
        tone: "blue",
        label: "Intake is optional",
        text: "You can test Sema directly against a Databricks catalog or local DuckDB file with `sema build` before attaching any external ontologies. Adding an approved intake run later enriches the same graph with your curated vocabularies and code lists.",
      },
      {
        type: "h2",
        id: "keeping-upstream-tools",
        text: "Keeping your authoring workflow intact",
      },
      {
        type: "p",
        text: "Sema treats your upstream ontology files as the source of truth for domain vocabulary. When your team updates a taxonomy in its ontology authoring tool, refreshes an Athena release, or revises a dictionary workbook, you re-run intake and build. Sema reconciles the updated concepts against the warehouse and marks removed vocabulary entries as deprecated instead of leaving stale terms active.",
      },
    ],
  },
  {
    slug: "graph-model",
    path: "/graph-model",
    group: "Ontology & Graph",
    title: "Knowledge graph model",
    eyebrow: "Ontology storage",
    summary:
      "How Sema stores ontologies, vocabularies, permissible values, and physical schemas in Neo4j, why a property graph fits operational grounding alongside OWL and SKOS, and how a concept traces across every layer.",
    blocks: [
      {
        type: "p",
        text: "Many AI data tools flatten ontologies into plain text snippets inside a vector database. Once flattened, you lose parent-child hierarchies, exact code-to-label bindings, separate synonym tracking, and per-mapping provenance. Sema keeps all of those structures explicit inside a two-layer Neo4j knowledge graph.",
      },
      {
        type: "figure",
        figureId: "FIG. 02",
        src: "/images/architecture-graph-layers.png",
        alt: "Two-layer knowledge graph bridging semantic and governance meaning to physical warehouse tables through data-verified assertions",
        caption: "Business semantics and governance stay separate from physical tables, linked only by verified assertions.",
      },
      {
        type: "h2",
        id: "conceptual-metamodel",
        text: "Conceptual metamodel",
      },
      {
        type: "p",
        text: "The graph separates domain meaning (amber) from physical warehouse assets (blue). Provenance sits alongside both layers through `:Assertion` nodes so any steward or reader can inspect why a mapping or join exists.",
      },
      {
        type: "figure",
        figureId: "FIG. 03",
        src: "/images/architecture-graph-metamodel.png",
        alt: "Conceptual Neo4j graph metamodel showing Vocabulary, Term, ValueSet, Entity, Property, Alias, Table, Column, JoinPath, and Assertion nodes and relationships",
        caption: "Core node labels and relationships stored in Neo4j.",
      },
      {
        type: "table",
        data: {
          headers: ["Node label", "Layer", "Role in the graph"],
          rows: [
            [
              "`:Vocabulary`",
              "Semantic",
              "Authoritative coding system or ontology source (for example ICD-10-CM, ICD-O-3, SNOMED CT, NCIt, or an internal taxonomy).",
            ],
            [
              "`:Term`",
              "Semantic",
              "A single concept code and preferred label belonging to a `:Vocabulary`. Supports `PARENT_OF` hierarchies and `MAPS_TO_CONCEPT` cross-ontology bridges.",
            ],
            [
              "`:ValueSet`",
              "Semantic",
              "The permissible or empirically observed `:Term` codes valid for a specific physical `:Column`.",
            ],
            [
              "`:Entity`",
              "Semantic",
              "A canonical domain concept (such as `Patient` or `PathologyReport`) bound to physical tables with explicit row grain.",
            ],
            [
              "`:Property`",
              "Semantic",
              "A named semantic attribute belonging to an `:Entity`, mapped to a physical `:Column` and optionally classified against a `:Vocabulary`.",
            ],
            [
              "`:Alias`",
              "Semantic",
              "Alternate names, abbreviations, or business synonyms linked via `REFERS_TO` without changing canonical `:Entity` or `:Property` labels.",
            ],
            [
              "`:Table` and `:Column`",
              "Physical",
              "Warehouse tables, views, columns, data types, verified keys, and live profile statistics (read from Databricks, DuckDB, or any plugged-in SQL connector).",
            ],
            [
              "`:JoinPath`",
              "Physical",
              "A data-verified relationship between tables recording exact join columns and cardinality.",
            ],
            [
              "`:Assertion`",
              "Provenance",
              "Auditable evidence record storing origin, confidence score, verification grade, timestamp, and review status.",
            ],
          ],
        },
      },
      {
        type: "h2",
        id: "trace-a-concept",
        text: "Trace a concept end to end",
      },
      {
        type: "p",
        text: "Single-column lookups do not test a semantic layer. Real questions cross multiple coding systems, parent-child hierarchies, permissible value lists, synonyms, and multi-table joins with different row grain. Below is how one concept (Stage IIIB+ non-small cell lung cancer with an EGFR mutation) traces across every node and edge in Sema's graph model. The same graph structure applies unchanged to finance, retail, manufacturing, or public registries.",
      },
      {
        type: "concept-trace",
      },
      {
        type: "h2",
        id: "why-property-graph-not-rdf",
        text: "Why Neo4j instead of an RDF triplestore",
      },
      {
        type: "p",
        text: "Ontologists frequently ask why Sema stores its operational graph in Neo4j (a labeled property graph) instead of an RDF triplestore. The choice comes down to what happens at runtime:",
      },
      {
        type: "list",
        items: [
          "Sema does not run formal OWL reasoning at query time. Formal authoring and logical consistency checking stay in your upstream OWL, OBO, or SKOS tools.",
          "Grounding concepts to live database tables requires attaching confidence scores, verification grades, cardinality, and schema scope directly to individual relationships. Property graphs store attributes on edges cleanly without extra wrapper triples.",
          "When a user asks a question, Sema combines semantic search, exact code lookup, and multi-hop graph traversal in Neo4j to return a compact, grounded answer slice quickly.",
        ],
      },
      {
        type: "callout",
        tone: "amber",
        label: "No ontology lock-in",
        text: "Sema ingests OWL, OBO, and SKOS directly via `semantic-sql` and preserves concept codes, `PARENT_OF` hierarchies, and `MAPS_TO_CONCEPT` bridges. Your formal ontologies remain portable and authoritative outside Neo4j.",
      },
    ],
  },
  {
    slug: "governance",
    path: "/governance",
    group: "Ontology & Graph",
    title: "Verification, provenance, and governance",
    eyebrow: "Trust and stewardship",
    summary:
      "How Sema checks metadata claims against live warehouse rows, records lineage for every mapping, and keeps domain stewards in control of the graph.",
    blocks: [
      {
        type: "p",
        text: "Combining LLMs with enterprise ontologies carries a clear risk: an LLM guesses a join that duplicates row counts, invents a code label that never appears in the table, or overrides a curated definition. Sema treats every proposed mapping as a hypothesis until live warehouse data or a human steward confirms it.",
      },
      {
        type: "h2",
        id: "empirical-data-verification",
        text: "Verification against live data",
      },
      {
        type: "p",
        text: "During `sema build`, Sema runs read-only checks against actual warehouse rows before writing trusted relationships:",
      },
      {
        type: "list",
        items: [
          "Declared joins from dictionaries or DDL are checked against real key overlap. If the data contradicts a declared join, Sema drops it instead of writing a broken `JoinPath`.",
          "Candidate foreign keys are checked for overlap and uniqueness so cardinality and entity grain match actual tables, not guesswork from column names.",
          "Coded columns are matched against approved permissible value lists from intake. Low-cardinality columns without an external dictionary receive observed value sets directly from the table so SQL filters match real stored values.",
        ],
      },
      {
        type: "h2",
        id: "provenance-and-lifecycle",
        text: "Assertion provenance and lifecycle",
      },
      {
        type: "p",
        text: "Every fact written to Neo4j links to an `:Assertion` record storing its `source` (dictionary, warehouse schema, data profile, or semantic inference), `confidence` score, `run_id`, and `observed_at` timestamp.",
      },
      {
        type: "table",
        data: {
          headers: ["Dimension", "Values", "Meaning"],
          rows: [
            [
              "Verification grade",
              "`proven`, `supported`, `open`, `rejected`",
              "Separates verified facts from unresolved candidates. Downstream readers expose only `proven` and `supported` facts.",
            ],
            [
              "Value-set check",
              "`verified`, `unverified`",
              "Records whether a column's permissible code list matched live values in the warehouse.",
            ],
            [
              "Steward status",
              "`auto`, `accepted`, `rejected`, `pinned`, `superseded`",
              "Lets domain stewards confirm, block, or pin assertions so manual decisions survive future rebuilds.",
            ],
          ],
        },
      },
      {
        type: "h2",
        id: "steward-review-gates",
        text: "Two human review gates",
      },
      {
        type: "p",
        text: "Human sign-off sits at two clear points so ontologists review only what needs judgment:",
      },
      {
        type: "list",
        ordered: true,
        items: [
          "Before build (`sema target review` and `sema target approve`): resolve genuine ambiguities in incoming ontologies or dictionaries before they enter the graph.",
          "After build (`sema review`): export low-confidence assertions so stewards can accept, reject, or pin high-value definitions without blocking the rest of the catalog.",
        ],
      },
      {
        type: "h2",
        id: "multi-domain-hygiene",
        text: "Multi-domain isolation and cleanup",
      },
      {
        type: "p",
        text: "One shared graph often covers several business domains at once. Sema isolates relationships by source schema, marks removed vocabulary entries as deprecated when ontologies update, and cleans up unreferenced semantic records after deletions.",
      },
    ],
  },
];
