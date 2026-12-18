export type DocSectionGroup = "Start" | "Ontology & Graph" | "Runtime & CLI";

export interface TableData {
  headers: string[];
  rows: string[][];
}

export interface CardItem {
  eyebrow: string;
  title: string;
  description: string;
  to: string;
  tone?: "amber" | "blue" | "neutral";
}

export type DocBlock =
  | { type: "p"; text: string }
  | { type: "h2"; id: string; text: string }
  | { type: "h3"; id: string; text: string }
  | { type: "list"; ordered?: boolean; items: string[] }
  | { type: "table"; data: TableData }
  | { type: "code"; language: string; title?: string; code: string }
  | { type: "callout"; tone: "amber" | "blue"; label: string; text: string }
  | { type: "figure"; src: string; alt: string; caption: string; figureId: string }
  | { type: "cards"; items: CardItem[] }
  | { type: "concept-trace" };

export interface DocPage {
  slug: string;
  path: string;
  group: DocSectionGroup;
  title: string;
  eyebrow: string;
  summary: string;
  blocks: DocBlock[];
}
