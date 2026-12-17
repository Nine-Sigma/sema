import { useState } from "react";
import type { DocBlock } from "../types";
import { ConceptTrace } from "./ConceptTrace";
import { RichText } from "./RichText";

interface DocRendererProps {
  blocks: DocBlock[];
  onNavigate: (path: string) => void;
}

function CodeBlock({
  code,
  language,
  title,
}: {
  code: string;
  language: string;
  title?: string;
}) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="my-5 border border-rule bg-[var(--docs-code-bg)]">
      <div className="flex items-center justify-between border-b border-rule bg-[var(--docs-surface)] px-4 py-2">
        <span className="font-mono text-[11px] uppercase tracking-[0.1em] text-muted">
          {title ?? language}
        </span>
        <button
          type="button"
          onClick={handleCopy}
          className="cursor-pointer font-mono text-[11px] text-muted transition-colors hover:text-accent"
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="!m-0 !border-0">
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function DocRenderer({ blocks, onNavigate }: DocRendererProps) {
  const [zoomed, setZoomed] = useState<{ src: string; alt: string; caption: string } | null>(null);

  return (
    <div className="doc-prose">
      {blocks.map((block, index) => {
        switch (block.type) {
          case "p":
            return (
              <p key={index}>
                <RichText text={block.text} />
              </p>
            );

          case "h2":
            return (
              <h2
                key={index}
                id={block.id}
                className="mt-11 mb-4 border-b border-rule pb-2.5 text-xl font-semibold tracking-tight text-ink"
              >
                {block.text}
              </h2>
            );

          case "h3":
            return (
              <h3
                key={index}
                id={block.id}
                className="mt-7 mb-2.5 text-base font-semibold text-ink"
              >
                {block.text}
              </h3>
            );

          case "list": {
            const ListTag = block.ordered ? "ol" : "ul";
            return (
              <ListTag
                key={index}
                className={`mb-5 space-y-2 pl-5 text-[0.96rem] leading-relaxed text-ink/90 ${
                  block.ordered ? "list-decimal" : "list-disc"
                }`}
              >
                {block.items.map((item, i) => (
                  <li key={i} className="pl-1">
                    <RichText text={item} />
                  </li>
                ))}
              </ListTag>
            );
          }

          case "table":
            return (
              <div key={index} className="doc-table-wrap">
                <table className="doc-table">
                  <thead>
                    <tr>
                      {block.data.headers.map((header) => (
                        <th key={header}>{header}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {block.data.rows.map((row, rIdx) => (
                      <tr key={rIdx}>
                        {row.map((cell, cIdx) => (
                          <td
                            key={cIdx}
                            className={cIdx === 0 ? "font-medium text-ink" : "text-ink/85"}
                          >
                            <RichText text={cell} />
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            );

          case "code":
            return (
              <CodeBlock
                key={index}
                code={block.code}
                language={block.language}
                title={block.title}
              />
            );

          case "callout":
            return (
              <div
                key={index}
                className={`my-6 border-l-2 px-5 py-4 ${
                  block.tone === "amber"
                    ? "border-accent bg-[var(--docs-amber-soft)]"
                    : "border-blue bg-[var(--docs-blue-soft)]"
                }`}
              >
                <div
                  className={`font-mono text-[11px] uppercase tracking-[0.11em] ${
                    block.tone === "amber" ? "text-accent" : "text-blue"
                  }`}
                >
                  {block.label}
                </div>
                <p className="!mb-0 mt-1.5 text-sm leading-relaxed text-ink/90">
                  <RichText text={block.text} />
                </p>
              </div>
            );

          case "figure":
            return (
              <figure key={index} className="doc-figure">
                <button
                  type="button"
                  onClick={() =>
                    setZoomed({ src: block.src, alt: block.alt, caption: block.caption })
                  }
                  className="block w-full cursor-zoom-in text-left"
                  title="Click to inspect full size"
                >
                  <img src={block.src} alt={block.alt} loading="lazy" />
                </button>
                <figcaption>
                  <span>
                    <span className="text-accent">{block.figureId}</span> &nbsp;·&nbsp;{" "}
                    {block.caption}
                  </span>
                  <button
                    type="button"
                    onClick={() =>
                      setZoomed({ src: block.src, alt: block.alt, caption: block.caption })
                    }
                    className="shrink-0 cursor-pointer text-muted transition-colors hover:text-ink"
                  >
                    Expand
                  </button>
                </figcaption>
              </figure>
            );

          case "cards":
            return (
              <div key={index} className="my-7 grid grid-cols-1 gap-5 sm:grid-cols-3">
                {block.items.map((card) => {
                  const topBar =
                    card.tone === "amber"
                      ? "border-t-accent"
                      : card.tone === "blue"
                        ? "border-t-blue"
                        : "border-t-rule-strong";
                  const badgeClass =
                    card.tone === "amber"
                      ? "border-accent/50 bg-[var(--docs-amber-soft)] text-accent"
                      : card.tone === "blue"
                        ? "border-blue/50 bg-[var(--docs-blue-soft)] text-blue"
                        : "border-rule-strong bg-[var(--docs-surface-raised)] text-ink";
                  return (
                    <a
                      key={card.to}
                      href={card.to}
                      onClick={(e) => {
                        e.preventDefault();
                        onNavigate(card.to);
                      }}
                      className={`group flex flex-col justify-between border border-rule border-t-2 ${topBar} bg-[var(--docs-surface)] p-5 transition-colors hover:border-rule-strong hover:bg-[var(--docs-surface-raised)]`}
                    >
                      <div>
                        <span
                          className={`inline-block border px-2.5 py-1 font-mono text-[11px] font-medium uppercase tracking-[0.11em] ${badgeClass}`}
                        >
                          {card.eyebrow}
                        </span>
                        <div className="mt-4 text-lg font-semibold leading-snug text-ink group-hover:text-accent">
                          {card.title}
                        </div>
                        <p className="!mb-0 mt-2.5 text-sm leading-relaxed text-ink/80">
                          {card.description}
                        </p>
                      </div>
                      <div className="mt-5 border-t border-rule pt-3 font-mono text-xs text-muted transition-colors group-hover:text-accent">
                        Read guide -&gt;
                      </div>
                    </a>
                  );
                })}
              </div>
            );

          case "concept-trace":
            return <ConceptTrace key={index} />;
        }
      })}

      {/* Fullscreen figure zoom lightbox */}
      {zoomed && (
        <div
          role="dialog"
          aria-modal="true"
          onClick={() => setZoomed(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/88 p-4 sm:p-8"
        >
          <div
            className="max-h-[92vh] max-w-[1440px] border border-rule-strong bg-[#0a0d19]"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-rule px-4 py-2.5">
              <span className="font-mono text-xs text-muted">{zoomed.caption}</span>
              <button
                type="button"
                onClick={() => setZoomed(null)}
                className="cursor-pointer font-mono text-xs uppercase tracking-wider text-ink hover:text-accent"
              >
                Close [Esc]
              </button>
            </div>
            <img
              src={zoomed.src}
              alt={zoomed.alt}
              className="max-h-[82vh] w-auto max-w-full object-contain"
            />
          </div>
        </div>
      )}
    </div>
  );
}
