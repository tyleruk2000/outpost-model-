import { describe, expect, it } from "vitest";
import { FALLBACK_TEXT, sampleSentence } from "./sampleText";

describe("sampleSentence", () => {
  it("takes the first sentence of prose, past a heading", () => {
    expect(sampleSentence("# Being ready\n\nBeing ready is not the same as being afraid. A household keeps water.")).toBe(
      "Being ready is not the same as being afraid.",
    );
  });

  it("passes over lists and sentences cut off by the end of the preview", () => {
    expect(sampleSentence("- one item.\n- two.\n\nThis sentence is cut")).toBe(FALLBACK_TEXT);
  });

  it("joins a sentence that runs over a line break", () => {
    expect(sampleSentence("Water keeps for\nmonths if it is sealed.")).toBe("Water keeps for months if it is sealed.");
  });
});
