import { useEffect, useState } from "react";
import { DocsShell } from "./components/DocsShell";
import { DOC_PAGES, getPageByPath } from "./content/pages";

export function App() {
  const [path, setPath] = useState<string>(() => window.location.pathname || "/");

  useEffect(() => {
    const onPop = () => setPath(window.location.pathname || "/");
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const currentPage = getPageByPath(path);

  useEffect(() => {
    document.title =
      currentPage.slug === "overview"
        ? "Sema Documentation"
        : `${currentPage.title} | Sema Docs`;
    if (window.location.hash) {
      const target = document.getElementById(window.location.hash.slice(1));
      if (target) target.scrollIntoView({ behavior: "instant" });
    }
  }, [currentPage]);

  const handleNavigate = (nextPath: string) => {
    if (nextPath !== path) {
      window.history.pushState({}, "", nextPath);
      setPath(nextPath);
    }
    window.scrollTo({ top: 0, behavior: "instant" });
  };

  return (
    <DocsShell pages={DOC_PAGES} currentPage={currentPage} onNavigate={handleNavigate} />
  );
}
