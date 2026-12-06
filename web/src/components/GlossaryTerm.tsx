import { type ReactNode, useEffect, useState } from "react";
import { Link } from "react-router";
import { guideHref } from "../features/guides/guideSlugs";

/**
 * A word in teaching text, linked to its entry in `docs/glossary.md` so a newcomer is one
 * action from the definition. `term` is the entry's heading or one of its bracketed names;
 * the visible text defaults to it. The glossary is loaded from this app's own files only
 * when a term is drawn; until then, or if the term has no entry, the text stays plain.
 */
export function GlossaryTerm({ term, children }: { term: string; children?: ReactNode }) {
  const [anchor, setAnchor] = useState<string>();
  useEffect(() => {
    let current = true;
    import("../features/guides/guideGlossary")
      .then(glossary => { if (current) setAnchor(glossary.glossaryAnchor(term)); })
      .catch(() => undefined);
    return () => { current = false; };
  }, [term]);
  const text = children ?? term;
  return anchor ? <Link to={guideHref("docs/glossary.md", anchor)}>{text}</Link> : <>{text}</>;
}
