import { useEffect, useMemo, useRef, useState } from "react";
import type { DocPage, DocSectionGroup } from "../types";
import { DocRenderer } from "./DocRenderer";

interface DocsShellProps {
  pages: DocPage[];
  currentPage: DocPage;
  onNavigate: (path: string) => void;
}

const GROUPS: DocSectionGroup[] = ["Start", "Ontology & Graph", "Runtime & CLI"];

interface SearchHit {
  page: DocPage;
  snippet: string;
}

function searchPages(pages: DocPage[], query: string): SearchHit[] {
  const trimmed = query.trim().toLowerCase();
  if (!trimmed) return [];
  const hits: SearchHit[] = [];

  for (const page of pages) {
    if (
      page.title.toLowerCase().includes(trimmed) ||
      page.summary.toLowerCase().includes(trimmed)
    ) {
      hits.push({ page, snippet: page.summary });
      continue;
    }
    for (const block of page.blocks) {
      if (block.type === "h2" || block.type === "h3" || block.type === "p") {
        if (block.text.toLowerCase().includes(trimmed)) {
          hits.push({ page, snippet: block.text.slice(0, 110) });
          break;
        }
      } else if (block.type === "callout" && block.text.toLowerCase().includes(trimmed)) {
        hits.push({ page, snippet: block.text.slice(0, 110) });
        break;
      }
    }
  }
  return hits;
}

export function DocsShell({ pages, currentPage, onNavigate }: DocsShellProps) {
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [mobileOpen, setMobileOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [searchFocused, setSearchFocused] = useState(false);
  const searchInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "/" && document.activeElement?.tagName !== "INPUT") {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === "Escape") {
        setSearchFocused(false);
        setMobileOpen(false);
        searchInputRef.current?.blur();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const headings = useMemo(
    () =>
      currentPage.blocks
        .filter((b): b is { type: "h2" | "h3"; id: string; text: string } =>
          b.type === "h2" || b.type === "h3",
        )
        .map((b) => ({ id: b.id, text: b.text, level: b.type })),
    [currentPage],
  );

  const pageIndex = pages.findIndex((p) => p.slug === currentPage.slug);
  const prevPage = pageIndex > 0 ? pages[pageIndex - 1] : null;
  const nextPage = pageIndex < pages.length - 1 ? pages[pageIndex + 1] : null;
  const results = useMemo(() => searchPages(pages, query), [pages, query]);

  const navigateAndClose = (path: string) => {
    onNavigate(path);
    setMobileOpen(false);
    setQuery("");
    setSearchFocused(false);
  };

  return (
    <div className="min-h-screen bg-ground text-ink">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-rule bg-ground/95 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen((v) => !v)}
              className="cursor-pointer border border-rule px-2.5 py-1 font-mono text-xs text-muted hover:border-rule-strong hover:text-ink lg:hidden"
              aria-label="Toggle navigation"
            >
              {mobileOpen ? "Close" : "Menu"}
            </button>
            <a
              href="/"
              onClick={(e) => {
                e.preventDefault();
                navigateAndClose("/");
              }}
              className="flex items-center gap-2.5"
            >
              <span className="h-2 w-2 rounded-full bg-accent" />
              <span className="font-mono text-sm font-medium tracking-[0.14em] text-ink">
                SEMA
              </span>
              <span className="font-mono text-xs text-muted">/ DOCS</span>
            </a>
          </div>

          {/* Search */}
          <div className="relative hidden w-full max-w-xs sm:block">
            <input
              ref={searchInputRef}
              type="search"
              value={query}
              onFocus={() => setSearchFocused(true)}
              onBlur={() => window.setTimeout(() => setSearchFocused(false), 160)}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search docs  (/)"
              className="w-full border border-rule bg-[var(--docs-surface)] px-3 py-1.5 font-mono text-xs text-ink placeholder:text-muted focus:border-accent focus:outline-none"
            />
            {searchFocused && query.trim().length > 0 && (
              <div className="absolute right-0 left-0 top-full z-40 mt-1 border border-rule-strong bg-[var(--docs-surface)] shadow-xl">
                {results.length === 0 ? (
                  <div className="px-3.5 py-3 font-mono text-xs text-muted">
                    No matching sections.
                  </div>
                ) : (
                  results.map((hit) => (
                    <button
                      key={hit.page.slug}
                      type="button"
                      onMouseDown={() => navigateAndClose(hit.page.path)}
                      className="block w-full cursor-pointer border-b border-rule px-3.5 py-2.5 text-left last:border-b-0 hover:bg-[var(--docs-surface-raised)]"
                    >
                      <div className="text-xs font-semibold text-ink">{hit.page.title}</div>
                      <div className="mt-0.5 line-clamp-1 text-[11px] text-muted">
                        {hit.snippet}
                      </div>
                    </button>
                  ))
                )}
              </div>
            )}
          </div>

          {/* Right links + theme */}
          <div className="flex items-center gap-4 font-mono text-xs">
            <a
              href="https://withsema.ai"
              target="_blank"
              rel="noreferrer"
              className="hidden text-muted transition-colors hover:text-ink sm:inline"
            >
              withsema.ai
            </a>
            <a
              href="https://github.com/Nine-Sigma/sema"
              target="_blank"
              rel="noreferrer"
              className="text-muted transition-colors hover:text-ink"
            >
              GitHub
            </a>
            <button
              type="button"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="cursor-pointer border border-rule px-2.5 py-1 text-[11px] uppercase tracking-wider text-muted transition-colors hover:border-rule-strong hover:text-ink"
            >
              {theme === "dark" ? "Light" : "Dark"}
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Nav Drawer */}
      {mobileOpen && (
        <div className="border-b border-rule bg-[var(--docs-surface)] px-5 py-4 lg:hidden">
          {GROUPS.map((group) => (
            <div key={group} className="mb-4 last:mb-0">
              <div className="mb-2 font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                {group}
              </div>
              <div className="space-y-1">
                {pages
                  .filter((p) => p.group === group)
                  .map((p) => (
                    <a
                      key={p.slug}
                      href={p.path}
                      onClick={(e) => {
                        e.preventDefault();
                        navigateAndClose(p.path);
                      }}
                      className={`block py-1.5 text-sm ${
                        p.slug === currentPage.slug
                          ? "font-semibold text-accent"
                          : "text-ink/80 hover:text-ink"
                      }`}
                    >
                      {p.title}
                    </a>
                  ))}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Main 3-column layout */}
      <div className="mx-auto grid max-w-[1440px] grid-cols-1 lg:grid-cols-[248px_minmax(0,1fr)_216px]">
        {/* Left Sidebar */}
        <aside className="hidden border-r border-rule lg:block">
          <nav className="sticky top-14 max-h-[calc(100vh-3.5rem)] overflow-y-auto px-5 py-8">
            {GROUPS.map((group) => (
              <div key={group} className="mb-7 last:mb-0">
                <div className="mb-2.5 font-mono text-[10px] uppercase tracking-[0.14em] text-muted">
                  {group}
                </div>
                <ul className="space-y-1">
                  {pages
                    .filter((p) => p.group === group)
                    .map((page) => {
                      const active = page.slug === currentPage.slug;
                      return (
                        <li key={page.slug}>
                          <a
                            href={page.path}
                            onClick={(e) => {
                              e.preventDefault();
                              navigateAndClose(page.path);
                            }}
                            className={`block border-l-2 py-1.5 pl-3 text-sm transition-colors ${
                              active
                                ? "border-accent bg-[var(--docs-amber-soft)] font-medium text-ink"
                                : "border-transparent text-muted hover:border-rule-strong hover:text-ink"
                            }`}
                          >
                            {page.title}
                          </a>
                        </li>
                      );
                    })}
                </ul>
              </div>
            ))}
          </nav>
        </aside>

        {/* Center Article */}
        <main className="min-w-0 px-5 py-9 sm:px-10 lg:px-12">
          <article className="mx-auto max-w-[780px]">
            <div className="mb-8 border-b border-rule pb-7">
              <div className="font-mono text-[11px] uppercase tracking-[0.14em] text-accent">
                {currentPage.eyebrow}
              </div>
              <h1 className="font-display mt-2.5 text-4xl font-medium tracking-tight text-ink sm:text-[2.65rem]">
                {currentPage.title}
              </h1>
              <p className="mt-3.5 text-base leading-relaxed text-muted">
                {currentPage.summary}
              </p>
            </div>

            <DocRenderer blocks={currentPage.blocks} onNavigate={navigateAndClose} />

            {/* Prev / Next Footer */}
            <div className="mt-14 grid grid-cols-1 gap-4 border-t border-rule pt-7 sm:grid-cols-2">
              {prevPage ? (
                <a
                  href={prevPage.path}
                  onClick={(e) => {
                    e.preventDefault();
                    navigateAndClose(prevPage.path);
                  }}
                  className="border border-rule bg-[var(--docs-surface)] p-4 transition-colors hover:border-rule-strong"
                >
                  <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                    Previous
                  </div>
                  <div className="mt-1 text-sm font-semibold text-ink">{prevPage.title}</div>
                </a>
              ) : (
                <div />
              )}
              {nextPage ? (
                <a
                  href={nextPage.path}
                  onClick={(e) => {
                    e.preventDefault();
                    navigateAndClose(nextPage.path);
                  }}
                  className="border border-rule bg-[var(--docs-surface)] p-4 text-right transition-colors hover:border-rule-strong"
                >
                  <div className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted">
                    Next
                  </div>
                  <div className="mt-1 text-sm font-semibold text-ink">{nextPage.title}</div>
                </a>
              ) : (
                <div />
              )}
            </div>

            <footer className="mt-10 flex flex-wrap items-center justify-between gap-2 border-t border-rule pt-5 font-mono text-[11px] text-muted">
              <span>Sema Documentation · Apache License 2.0</span>
              <span>docs.withsema.ai</span>
            </footer>
          </article>
        </main>

        {/* Right TOC */}
        <aside className="hidden border-l border-rule lg:block">
          <div className="sticky top-14 max-h-[calc(100vh-3.5rem)] overflow-y-auto px-5 py-8">
            <div className="mb-3 font-mono text-[10px] uppercase tracking-[0.14em] text-muted">
              On this page
            </div>
            <ul className="space-y-2 text-xs">
              {headings.map((h) => (
                <li key={h.id} className={h.level === "h3" ? "pl-3" : ""}>
                  <a
                    href={`#${h.id}`}
                    className="block leading-snug text-muted transition-colors hover:text-accent"
                  >
                    {h.text}
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </aside>
      </div>
    </div>
  );
}
