/**
 * lab-dka: in the grading browser test the focus sometimes left the grading heading
 * just after the private tick box. Opening the grading view remounts the corpus page
 * once its data arrives, and its heading took the focus in a passive effect, which
 * React runs after the browser paints. A tick in that gap focused the grading heading,
 * then React flushed the waiting effect before re-rendering and moved the focus back
 * to the corpus heading. Focus is now set in a layout effect, during the commit,
 * before paint. A probe rendered after the component reads the focus in its own
 * layout effect, which React runs in the same commit, before any passive effect.
 */
import { render } from "@testing-library/react";
import { useLayoutEffect, type ReactNode } from "react";
import { expect, it } from "vitest";
import { BundleHeading } from "./Bundle";
import { PassageInspector } from "./Passages";
import type { PassageDetail } from "./api";

function focusDuringCommit(node: ReactNode) {
  const seen: (Element | null)[] = [];
  function Probe() {
    useLayoutEffect(() => { seen.push(document.activeElement); }, []);
    return null;
  }
  render(<>{node}<Probe /></>);
  return seen[0] ?? null;
}

it("the corpus page heading takes the focus during its commit, before paint", () => {
  const focused = focusDuringCommit(<BundleHeading>My notes</BundleHeading>);
  expect(focused?.tagName).toBe("H2");
  expect(focused).toHaveTextContent("My notes");
});

it("an opened passage's heading takes the focus during its commit, before paint", () => {
  const passage = { id: "p", source_id: "s", source_path: "train/a/a.md", family_id: "a", split: "train", heading_path: ["A"],
    preview: "Text", exact_keys: [], text: "Text", text_sha256: "0".repeat(64), ranges: [[0, 4]],
    excerpt: { byte_start: 0, byte_end: 4, text: "Text" }, source_revision: null, source_licence: null,
    source_byte_sha256: "0".repeat(64), extraction_version: 1 } as unknown as PassageDetail;
  const focused = focusDuringCommit(<PassageInspector passage={passage} focus />);
  expect(focused?.tagName).toBe("H3");
  expect(focused).toHaveTextContent("Passage inspector");
});
