import { describe, expect, it } from "vitest";
import { type ExplainTopic, loadExplain } from "../../content/explain";

/** Topics that share a code excerpt but are different operations, so each needs its own card. */
const PAIRS: [ExplainTopic, ExplainTopic][] = [
  ["embeddings", "position"],
  ["logit_lens", "attribution"],
  ["residual_stream", "ablation"],
];

describe("Explore's 'what you are looking at' cards", () => {
  it.each(PAIRS)("gives %s and %s their own input, operation and output", async (one, other) => {
    const a = (await loadExplain(one)).context;
    const b = (await loadExplain(other)).context;
    expect(a && b).toBeTruthy();
    for (const field of ["input", "operation", "output", "next"] as const) {
      expect(a?.[field], `${one} and ${other}: ${field}`).not.toBe(b?.[field]);
    }
  });

  it("keeps the shared excerpt's code and worked example for each topic", async () => {
    const { excerptContexts } = await import("../../content/explain/contexts");
    const lens = await loadExplain("logit_lens");
    expect(lens.context?.example).toBe(excerptContexts.unembed.example);
    expect(lens.context?.location).toBe(excerptContexts.unembed.location);
  });

  it("names what the logit lens and attribution each do with the stream", async () => {
    expect((await loadExplain("logit_lens")).context?.operation).toMatch(/final norm and unembedding/);
    expect((await loadExplain("attribution")).context?.operation).toMatch(/scale/);
    expect((await loadExplain("ablation")).context?.input).toMatch(/zeros or their average/);
  });
});
