import { describe, expect, it } from "vitest";
import { glossaryAnchor } from "../features/guides/guideGlossary";
import { undefinedAtFirstUse } from "../test/glossaryFirstUse";
import { FIRST_USE_TERMS } from "./firstUseTerms";

describe("glossary at first use", () => {
  it("names a glossary entry for every first-use word", () => {
    expect(FIRST_USE_TERMS.filter(({ term }) => !glossaryAnchor(term)).map(({ term }) => term)).toEqual([]);
  });

  it("accepts a linked or explained first use and refuses a bare one", () => {
    document.body.innerHTML = `<main>
      <h1>Loss</h1>
      <p>The <a href="/guides/glossary#loss">loss</a> falls; loss again.</p>
      <label>Width <input></label>
      <details><summary>More</summary><p>Unexplained softmax hidden until opened.</p></details>
      <p>Each update averages its gradient over a batch.</p>
    </main>`;
    expect(undefinedAtFirstUse()).toEqual([
      'Batch ("Each update averages its gradient over a batch.")',
      'Gradient ("Each update averages its gradient over a batch.")',
    ]);
    document.querySelector("details")!.open = true;
    expect(undefinedAtFirstUse()).toContain('Softmax ("Unexplained softmax hidden until opened.")');
  });
});
