/**
 * The code step's explanations are written by hand for two pinned excerpts of library
 * code, stored byte for byte in `examples/hub_models/pinned/`. This test ties every
 * explanation to its exact upstream line numbers and text, so an explanation cannot
 * drift from the code it explains: it fails when an excerpt's bytes change (its SHA-256
 * and size are the manifest's, as `GET /api/hub-lesson` sends them), when a line an
 * explanation names changes, when a code line has no explanation, or when the printed
 * output line is explained as code.
 */
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import clipsegVerbatim from "../../../../examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt?raw";
import sam3Verbatim from "../../../../examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.txt?raw";
import status from "../../features/hubLesson/fixtures/status.json";
import { glossaryAnchor } from "../../features/guides/guideGlossary";
import { CLIPSEG_EXAMPLE, LAB_CHANGES } from "./clipsegExample";
import { displayLines, type ExplainedLine, type PinnedExample } from "./displayLines";
import { SAM3_EXAMPLE } from "./sam3Example";

const sha256 = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");

describe("the display rule", () => {
  it("drops the common indentation, then the prompt, and keeps the indentation after it", () => {
    const lines = displayLines("    >>> with x:\n    ...     y()\n\n    >>> print(1)\n    1\n", 10);
    expect(lines).toEqual([
      { text: "with x:", kind: "code", sourceLine: 10 },
      { text: "    y()", kind: "code", sourceLine: 11 },
      { text: "", kind: "blank", sourceLine: 12 },
      { text: "print(1)", kind: "code", sourceLine: 13 },
      { text: "1", kind: "output", sourceLine: 14 },
    ]);
  });

  it("turns a bare prompt into an empty line", () => {
    expect(displayLines(">>> a = (\n...\n... )\n>>>\n")).toEqual([
      { text: "a = (", kind: "code", sourceLine: 1 },
      { text: "", kind: "blank", sourceLine: 2 },
      { text: ")", kind: "code", sourceLine: 3 },
      { text: "", kind: "blank", sourceLine: 4 },
    ]);
  });
});

describe.each<[string, PinnedExample, string, string]>([
  ["CLIPSeg", CLIPSEG_EXAMPLE, clipsegVerbatim, "CIDAS/clipseg-rd64-refined"],
  ["SAM 3", SAM3_EXAMPLE, sam3Verbatim, "facebook/sam3"],
])("%s's pinned example", (_name, example, verbatim, repository) => {
  const recorded = (status.examples as Record<string, { tag: string; path: string; first_line: number; last_line: number; bytes: number; sha256: string }>)[repository]!;

  it("is the manifest's excerpt, byte for byte", () => {
    expect(example.verbatim).toBe(verbatim);
    expect(new TextEncoder().encode(verbatim).length).toBe(recorded.bytes);
    expect(sha256(verbatim)).toBe(recorded.sha256);
    expect([example.tag, example.path, example.firstLine, example.lastLine])
      .toEqual([recorded.tag, recorded.path, recorded.first_line, recorded.last_line]);
    const display = displayLines(verbatim, recorded.first_line);
    expect(display.at(-1)!.sourceLine).toBe(recorded.last_line);
    expect(example.display).toEqual(display);
  });

  it("explains every code line once, with the exact text of the lines it names", () => {
    const byLine = new Map(example.display.map((line) => [line.sourceLine, line]));
    const covered: number[] = [];
    for (const explained of example.explanations) {
      const [first, last] = explained.lines;
      expect(first, `${first}–${last}`).toBeLessThanOrEqual(last);
      const lines = Array.from({ length: last - first + 1 }, (_, i) => byLine.get(first + i));
      expect(lines.every(Boolean), `lines ${first}–${last} are in the excerpt`).toBe(true);
      expect(explained.text, `the text of lines ${first}–${last}`).toBe(lines.map((line) => line!.text).join("\n"));
      expect(lines.some((line) => line!.kind === "blank"), `lines ${first}–${last} hold no blank line`).toBe(false);
      covered.push(...lines.map((line) => line!.sourceLine));
    }
    const shown = example.display.filter((line) => line.kind !== "blank").map((line) => line.sourceLine);
    expect(covered).toEqual(shown);
  });

  it("explains a printed line as printed output and a code line as code", () => {
    const kinds = new Map(example.display.map((line) => [line.sourceLine, line.kind]));
    for (const explained of example.explanations) {
      const want = kinds.get(explained.lines[0]) === "output" ? "output" : "code";
      expect(explained.kind, `lines ${explained.lines.join("–")}`).toBe(want);
      for (let line = explained.lines[0]; line <= explained.lines[1]; line++) expect(kinds.get(line)).toBe(want);
    }
  });

  it("keeps the steps of every Hub example in order: load, prepare, call, use", () => {
    const order = ["load", "prepare", "call", "use"];
    const steps = example.explanations.map((explained) => order.indexOf(explained.step));
    expect(steps.every((step) => step >= 0)).toBe(true);
    expect(steps).toEqual([...steps].sort((a, b) => a - b));
  });

  it("says where each explanation was checked, and repeats no sentence between lines", () => {
    const sentences = new Map<string, string>();
    for (const explained of example.explanations) {
      expect(explained.source.trim(), `lines ${explained.lines.join("–")} name a source`).not.toBe("");
      for (const part of parts(explained)) {
        expect(part.trim(), `lines ${explained.lines.join("–")} have every part written`).not.toBe("");
        for (const sentence of part.split(/(?<=[.!?])\s+/)) {
          const seen = sentences.get(sentence);
          expect(seen, `"${sentence}" is written for lines ${seen} and ${explained.lines.join("–")}`).toBeUndefined();
          sentences.set(sentence, explained.lines.join("–"));
        }
      }
    }
  });

  it("links only words it uses to glossary entries that exist", () => {
    for (const explained of example.explanations) {
      const prose = parts(explained).join(" ").replace(/`[^`]*`/g, "");
      for (const [word, term] of explained.terms ?? []) {
        expect(glossaryAnchor(term), `glossary entry "${term}"`).toBeDefined();
        expect(prose.toLowerCase(), `lines ${explained.lines.join("–")} use "${word}"`).toContain(word.toLowerCase());
      }
    }
  });

  it("writes plain British spelling", () => {
    const text = example.explanations.map((explained) => parts(explained).join(" ")).join(" ").replace(/`[^`]*`/g, "");
    expect(text).not.toMatch(/\b(?:color|initialize|tokenizer|normalize|recognize|behavior|piece)s?\b/i);
  });
});

function parts(explained: ExplainedLine): string[] {
  return explained.kind === "code"
    ? [explained.why, explained.what, explained.goesIn, explained.comesOut]
    : [explained.what, explained.why];
}

describe("CLIPSeg's example", () => {
  it("ends with the printed shape, labelled as what the library's example prints", () => {
    const last = CLIPSEG_EXAMPLE.explanations.at(-1)!;
    expect(last).toMatchObject({ kind: "output", lines: [1269, 1269], text: "torch.Size([3, 352, 352])" });
    expect(last.what).toMatch(/^The library’s example prints this/);
  });

  it("names exactly three changes the lab makes to it, each tied to lines of the example", () => {
    expect(LAB_CHANGES.map((change) => change.lines)).toEqual([[1258, 1259], [1255, 1256], [1267, 1267]]);
    expect(LAB_CHANGES.map((change) => change.title)).toEqual([
      "The picture comes from a file on your computer",
      "The model is read from the lab’s checked folder, offline",
      "A sigmoid and a threshold turn the logits into masks",
    ]);
  });
});

describe("SAM 3's example", () => {
  it("runs from its import to the comment that lists the scores", () => {
    const code = SAM3_EXAMPLE.display.filter((line) => line.kind !== "blank");
    expect(code[0]!.text).toBe("from transformers import Sam3Processor, Sam3Model");
    expect(code.at(-1)!.text).toBe("# - scores: Confidence scores");
    expect(code.every((line) => line.kind === "code")).toBe(true);
  });

  it("claims no measured shape, as the lab has not run it", () => {
    expect(SAM3_EXAMPLE.explanations.every((explained) => explained.kind === "code" && explained.measuredKeys === undefined)).toBe(true);
  });
});
