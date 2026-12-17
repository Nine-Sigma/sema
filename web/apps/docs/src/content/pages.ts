import type { DocPage } from "../types";
import { ONTOLOGY_PAGES } from "./ontologyPages";
import { RUNTIME_PAGES } from "./runtimePages";
import { START_PAGES } from "./startPages";

export const DOC_PAGES: DocPage[] = [
  ...START_PAGES,
  ...ONTOLOGY_PAGES,
  ...RUNTIME_PAGES,
];

export function getPageByPath(pathname: string): DocPage {
  const normalized = pathname.replace(/\/+$/, "") || "/";
  return DOC_PAGES.find((page) => page.path === normalized) ?? DOC_PAGES[0];
}
