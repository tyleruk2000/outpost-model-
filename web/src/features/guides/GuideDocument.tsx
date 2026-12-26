import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { Link, useLocation } from "react-router";
import type { GuideEntry } from "./catalogue";
import { GuideMarkdown } from "./GuideMarkdown";
import { guideHeadings } from "../../content/guideHeadings";
import { guideHref } from "../../content/guideSlugs";
import { decode } from "./links";

export function useReaderFocus(hash: string | undefined, page: string) {
  const reader = useRef<HTMLDivElement>(null);
  const { key } = useLocation();
  // A layout effect runs in the same commit that shows the page, before the browser
  // paints, so the reader never sees the top of the page with focus on the body first,
  // and nothing (a key press, a test's check) can run between the two.
  useLayoutEffect(() => {
    const container = reader.current;
    const anchor = [...(container?.querySelectorAll<HTMLElement>("[id]") ?? [])]
      .find(element => element.id === hash);
    const heading = container?.querySelector<HTMLHeadingElement>("h1");
    (anchor ?? heading)?.focus({ preventScroll: true });
    (anchor ?? container)?.scrollIntoView?.({ block: "start" });
  }, [hash, key, page]);
  return reader;
}

export function GuideDocument({ entry }: { entry: GuideEntry }) {
  const { hash } = useLocation();
  const reader = useReaderFocus(decode(hash.slice(1)), entry.slug);
  const headings = useMemo(() => guideHeadings(entry.text), [entry.text]);
  const sections = headings.filter(heading => heading.level !== 1 && !!heading.id && !!heading.title);
  useEffect(() => {
    document.title = `${entry.title} · Model lab`;
  }, [entry.title]);

  return <div className="page guide-reader" ref={reader}>
    <Link to="/guides">Guide contents</Link>
    <div className="guide-reader__layout">
      {sections.length > 0 && <aside className="guide-reader__contents">
        <details open={window.matchMedia?.("(min-width: 64rem)").matches ?? true}>
          <summary>On this page</summary>
          <nav aria-label="On this page">
            <ul>
              {sections.map(heading => <li key={heading.id} data-nested={heading.level > 2 || undefined}>
                <Link to={guideHref(entry.sourcePath, heading.id)}>{heading.title}</Link>
              </li>)}
            </ul>
          </nav>
        </details>
      </aside>}
      <article className="guide-reader__body" aria-label={entry.title}>
        <GuideMarkdown text={entry.text} sourcePath={entry.sourcePath} />
      </article>
    </div>
  </div>;
}
