import { useState } from "react";

interface TraceRow {
  key: string;
  value: string;
  badge?: "proven" | "pinned" | "rejected" | "verified";
}

interface TraceStep {
  id: string;
  index: string;
  layer: "semantic" | "physical" | "provenance" | "runtime";
  title: string;
  nodesTouched: string[];
  edgesTouched: string[];
  explanation: string;
  rows: TraceRow[];
}

const STEPS: TraceStep[] = [
  {
    id: "hierarchy",
    index: "01",
    layer: "semantic",
    title: "Multi-level vocabulary hierarchy",
    nodesTouched: [":Vocabulary", ":Term"],
    edgesTouched: ["IN_VOCABULARY", "PARENT_OF"],
    explanation:
      "Authoritative coding systems stay intact as :Vocabulary nodes linked to :Term nodes. Parent-child relationships remain explicit PARENT_OF edges, so asking for a broad parent concept expands down to every matching leaf code stored in the warehouse.",
    rows: [
      { key: "Vocabularies", value: "ICD-10-CM (diagnosis), ICD-O-3 (histology), AJCC 8th Ed. (stage)" },
      { key: "Root concept", value: "ICD-10-CM: C34 (Malignant neoplasm of bronchus and lung)" },
      { key: "PARENT_OF (upper lobe)", value: "C34.1 (Upper lobe, bronchus or lung) -> C34.11 (Right upper lobe)" },
      { key: "PARENT_OF (unspecified)", value: "C34.9 (Unspecified site) -> C34.90 (Unspecified bronchus or lung)" },
      { key: "Histology hierarchy", value: "ICD-O-3: 8140 (Adenocarcinomas) -> 8140/3 (Adenocarcinoma, NOS)" },
    ],
  },
  {
    id: "crossmap",
    index: "02",
    layer: "semantic",
    title: "Cross-ontology concept bridges",
    nodesTouched: [":Vocabulary", ":Term"],
    edgesTouched: ["MAPS_TO_CONCEPT", "IN_VOCABULARY"],
    explanation:
      "Billing codes and local shorthand rarely match standard research ontologies. Sema preserves MAPS_TO_CONCEPT links across vocabularies without conflating separate axes: an ICD-10-CM site code maps to a lung malignancy concept in SNOMED CT, while ICD-O-3 histology codes identify non-small cell subtypes.",
    rows: [
      { key: "Site bridge", value: "ICD-10-CM: C34.11 -> SNOMED CT: 93880001 (Primary malignant neoplasm of lung)" },
      { key: "NSCLC morphology bridge", value: "ICD-O-3: 8046/3 -> SNOMED CT: 254637007 (Non-small cell lung cancer)" },
      { key: "Subtype bridge", value: "ICD-O-3: 8140/3 -> NCIt: C2852 (Adenocarcinoma)" },
      { key: "Stage bridge", value: "Local code 'IIIB' -> NCIt: C27978 (Stage IIIB)", badge: "pinned" },
    ],
  },
  {
    id: "valuesets",
    index: "03",
    layer: "semantic",
    title: "Permissible values and value sets",
    nodesTouched: [":ValueSet", ":Term", ":Column"],
    edgesTouched: ["HAS_VALUE_SET", "MEMBER_OF"],
    explanation:
      "Each coded column binds to a :ValueSet listing its permissible :Term members (code and human label). Sema checks dictionary lists against real column values and also captures observed value sets for repeating local codes that lack an external standard.",
    rows: [
      {
        key: "pathology.histology_code",
        value: "ValueSet [8140/3: Adenocarcinoma, NOS; 8070/3: Squamous cell carcinoma, NOS; 8046/3: Non-small cell carcinoma, NOS]",
        badge: "verified",
      },
      {
        key: "pathology.stage_group",
        value: "Permissible values [IA, IB, IIA, IIB, IIIA, IIIB, IIIC, IVA, IVB]",
        badge: "verified",
      },
      {
        key: "biomarkers.egfr_status",
        value: "Observed ValueSet [MUT: Mutated, WT: Wild-type, INDET: Indeterminate, NA: Not assessed]",
        badge: "verified",
      },
      {
        key: "Contradicted code check",
        value: "Dictionary listed 'III-B' (hyphenated), but live rows hold 'IIIB'; stale code is not marked verified",
        badge: "rejected",
      },
    ],
  },
  {
    id: "entities",
    index: "04",
    layer: "semantic",
    title: "Entities, properties, aliases, and grain",
    nodesTouched: [":Entity", ":Property", ":Alias", ":Vocabulary"],
    edgesTouched: ["HAS_PROPERTY", "CLASSIFIED_AS", "REFERS_TO"],
    explanation:
      "Multiple business entities participate in one clinical question, each with its own row grain. Properties declare which vocabulary classifies them, while business synonyms and shorthand live on :Alias nodes instead of overwriting canonical names.",
    rows: [
      { key: "Entity: Patient", value: "Grain: 1 row per unique patient (aliases: 'subject', 'case')" },
      { key: "Entity: Diagnosis", value: "Grain: 1 row per recorded diagnosis; Property diagnosis_code CLASSIFIED_AS ICD-10-CM" },
      { key: "Entity: PathologyReport", value: "Grain: 1 row per biopsy specimen; Properties histology_code (ICD-O-3), stage_group (AJCC)" },
      { key: "Entity: BiomarkerTest", value: "Grain: 1 row per gene assay per specimen; Property egfr_status" },
      { key: "Aliases (REFERS_TO)", value: "'NSCLC', 'lung ca' -> Diagnosis; 'TNM stage' -> stage_group; 'EGFR+' -> egfr_status" },
    ],
  },
  {
    id: "physical",
    index: "05",
    layer: "physical",
    title: "Physical tables and multi-hop join paths",
    nodesTouched: [":Table", ":Column", ":JoinPath"],
    edgesTouched: ["IN_TABLE", "ENTITY_ON_TABLE", "PROPERTY_ON_COLUMN", "USES"],
    explanation:
      "Semantic nodes bind down to physical warehouse tables and columns. Sema validates candidate and declared foreign keys on live rows before writing :JoinPath nodes with cardinality, rejecting declared joins that real data contradicts.",
    rows: [
      { key: "Hop 1 (proven)", value: "clinical.diagnoses.patient_id -> clinical.patients.patient_id (many-to-one)", badge: "proven" },
      { key: "Hop 2 (proven)", value: "clinical.pathology.patient_id -> clinical.patients.patient_id (many-to-one)", badge: "proven" },
      { key: "Hop 3 (proven)", value: "clinical.biomarkers.specimen_id -> clinical.pathology.specimen_id (many-to-one)", badge: "proven" },
      {
        key: "Dropped declared join",
        value: "Outdated workbook linked biomarkers.patient_id -> diagnoses.diagnosis_id; failed live overlap check",
        badge: "rejected",
      },
    ],
  },
  {
    id: "provenance",
    index: "06",
    layer: "provenance",
    title: "Assertion provenance and steward lifecycle",
    nodesTouched: [":Assertion", ":Table", ":Column"],
    edgesTouched: ["SUBJECT", "OBJECT"],
    explanation:
      "Every verified binding, value set, and join links to an :Assertion node recording its origin, confidence score, verification grade, and lifecycle state. Readers expose only proven and supported facts, while stewards can pin or reject individual assertions.",
    rows: [
      { key: "JoinPath assertion", value: "source: warehouse_profile | confidence: 0.99 | status: accepted", badge: "proven" },
      { key: "ValueSet assertion", value: "source: approved_intake + live_check | confidence: 0.96 | status: accepted", badge: "verified" },
      { key: "Cross-map assertion", value: "source: steward_review | confidence: 1.00 | status: pinned across rebuilds", badge: "pinned" },
      { key: "Failed join assertion", value: "source: workbook_ddl | confidence: 0.00 | withheld from query readers", badge: "rejected" },
    ],
  },
  {
    id: "runtime",
    index: "07",
    layer: "runtime",
    title: "Runtime payoff: query path and target fitting",
    nodesTouched: ["SemanticContextObject", "SQL / Target Tables"],
    edgesTouched: ["GraphRAG retrieval", "Direct graph read (fitting)"],
    explanation:
      "One curated graph serves both natural-language analytics and schema standardization. Ask 'How many stage IIIB or IV NSCLC patients tested EGFR-positive?' and Sema assembles exact codes, multi-hop joins, and grain guards. Run target fitting and the same MAPS_TO_CONCEPT bridges project source tables into a standard target model.",
    rows: [
      { key: "Hierarchy expansion", value: "icd_code IN ('C34', 'C34.1', 'C34.11', 'C34.9', 'C34.90') via PARENT_OF" },
      { key: "Permissible value filters", value: "histology_code IN ('8140/3', '8070/3', '8046/3'), stage_group IN ('IIIB', 'IIIC', 'IVA', 'IVB'), egfr_status = 'MUT'" },
      { key: "3-hop verified join", value: "patients <- diagnoses, patients <- pathology <- biomarkers (no guessed keys)" },
      { key: "Entity grain guard", value: "COUNT(DISTINCT patients.patient_id) prevents double-counting multi-biopsy patients" },
      { key: "Target-model fitting", value: "Reuses MAPS_TO_CONCEPT + ValueSet bindings to populate OMOP condition_occurrence and measurement tables" },
    ],
  },
];

function layerBadge(layer: TraceStep["layer"]): string {
  if (layer === "semantic") return "border-accent/50 text-accent bg-[var(--docs-amber-soft)]";
  if (layer === "physical") return "border-blue/50 text-blue bg-[var(--docs-blue-soft)]";
  return "border-rule-strong text-ink bg-[var(--docs-surface-raised)]";
}

function layerName(layer: TraceStep["layer"]): string {
  if (layer === "semantic") return "Semantic";
  if (layer === "physical") return "Physical";
  if (layer === "provenance") return "Provenance";
  return "Runtime";
}

function rowBadgeClass(badge: NonNullable<TraceRow["badge"]>): string {
  if (badge === "rejected") return "border-red-400/50 text-red-300 bg-red-950/40";
  if (badge === "pinned") return "border-accent/60 text-accent bg-[var(--docs-amber-soft)]";
  return "border-blue/50 text-blue bg-[var(--docs-blue-soft)]";
}

function StepPanel({ step, showHeading }: { step: TraceStep; showHeading: boolean }) {
  return (
    <div className="border-b border-rule p-5 last:border-b-0">
      {showHeading && (
        <div className="mb-3 flex items-center gap-2.5">
          <span className="font-mono text-xs text-accent">{step.index}</span>
          <h4 className="text-sm font-semibold text-ink">{step.title}</h4>
        </div>
      )}

      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`border px-2 py-0.5 font-mono text-[10px] uppercase tracking-[0.1em] ${layerBadge(
            step.layer,
          )}`}
        >
          {layerName(step.layer)}
        </span>
        {step.nodesTouched.map((n) => (
          <span
            key={n}
            className="border border-rule bg-[var(--docs-code-bg)] px-2 py-0.5 font-mono text-[10.5px] text-ink/90"
          >
            {n}
          </span>
        ))}
        {step.edgesTouched.map((e) => (
          <span
            key={e}
            className="border border-rule/70 px-2 py-0.5 font-mono text-[10.5px] text-muted"
          >
            {e}
          </span>
        ))}
      </div>

      <p className="mt-3.5 text-sm leading-relaxed text-ink/90">{step.explanation}</p>

      <div className="mt-4 border border-rule bg-[var(--docs-code-bg)]">
        {step.rows.map((row, idx) => (
          <div
            key={`${step.id}-${idx}`}
            className={`grid grid-cols-1 gap-1.5 px-4 py-3 sm:grid-cols-[220px_minmax(0,1fr)] sm:gap-5 ${
              idx < step.rows.length - 1 ? "border-b border-rule" : ""
            }`}
          >
            <div className="font-mono text-xs leading-relaxed text-muted">{row.key}</div>
            <div className="flex items-start justify-between gap-3 font-mono text-xs leading-relaxed text-ink">
              <span className="min-w-0 break-words">{row.value}</span>
              {row.badge && (
                <span
                  className={`shrink-0 border px-1.5 py-0.5 text-[10px] uppercase tracking-[0.08em] ${rowBadgeClass(
                    row.badge,
                  )}`}
                >
                  {row.badge}
                </span>
              )}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ConceptTrace() {
  const [activeId, setActiveId] = useState<string>("hierarchy");
  const [showAll, setShowAll] = useState<boolean>(false);
  const active = STEPS.find((s) => s.id === activeId) ?? STEPS[0];

  return (
    <div className="my-7 border border-rule-strong bg-[var(--docs-surface)]">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-4">
        <div>
          <div className="font-mono text-[11px] uppercase tracking-[0.12em] text-accent">
            Concept trace
          </div>
          <div className="mt-0.5 text-sm font-semibold text-ink">
            Stage IIIB+ Non-Small Cell Lung Cancer (NSCLC) with EGFR mutation
          </div>
          <div className="mt-1 font-mono text-[11px] text-muted">
            3 vocabularies · 4 tables · 3-hop joins · permissible value sets · provenance · query + target fitting
          </div>
        </div>
        <button
          type="button"
          onClick={() => setShowAll((v) => !v)}
          className="cursor-pointer border border-rule-strong px-3 py-1.5 font-mono text-[11px] uppercase tracking-[0.08em] text-ink transition-colors hover:border-accent hover:text-accent"
        >
          {showAll ? "Step-by-step view" : "Expand all 7 layers"}
        </button>
      </div>

      {!showAll ? (
        <>
          <div className="grid grid-cols-2 border-b border-rule sm:grid-cols-4">
            {STEPS.map((step) => {
              const selected = step.id === active.id;
              return (
                <button
                  key={step.id}
                  type="button"
                  onClick={() => setActiveId(step.id)}
                  className={`cursor-pointer border-b border-r border-rule px-3.5 py-3 text-left transition-colors ${
                    selected
                      ? "bg-[var(--docs-surface-raised)] text-ink"
                      : "bg-transparent text-muted hover:bg-[var(--docs-surface-raised)]/60 hover:text-ink"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span
                      className={`font-mono text-[11px] ${
                        selected ? "text-accent" : "text-muted"
                      }`}
                    >
                      {step.index}
                    </span>
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${
                        step.layer === "semantic"
                          ? "bg-accent"
                          : step.layer === "physical"
                            ? "bg-blue"
                            : "bg-ink"
                      }`}
                    />
                  </div>
                  <div className="mt-1.5 text-xs font-medium leading-snug">
                    {step.title}
                  </div>
                </button>
              );
            })}
          </div>
          <StepPanel step={active} showHeading={false} />
        </>
      ) : (
        <div>
          {STEPS.map((step) => (
            <StepPanel key={step.id} step={step} showHeading={true} />
          ))}
        </div>
      )}
    </div>
  );
}
