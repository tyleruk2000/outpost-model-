import { expect, it } from "vitest";
import { QUOTED, quotedText } from "./mcpSources";

it("shows a quotation only once it is verified, and the lab's own words until then", () => {
  for (const q of Object.values(QUOTED)) {
    // Phase 7 reads each page word for word, then sets verified and read.
    const shown = quotedText({ ...q, verified: false, read: null });
    expect(shown).toEqual({ text: q.plain, quoted: false, note: "the lab’s own words; the page has not yet been checked word for word" });
    expect(shown.text).not.toContain("“");
    expect(quotedText({ ...q, verified: true, read: "1 January 2027" })).toEqual({ text: `“${q.quote}”`, quoted: true, note: "read 1 January 2027" });
  }
});
