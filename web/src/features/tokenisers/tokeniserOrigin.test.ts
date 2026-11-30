import { describe, expect, it } from "vitest";
import type { Merge } from "../../api/types";
import { buildRuleIndex, bytesOf, inputSpan, literalPiece, pieceLength } from "./tokeniserOriginModel";

const merge = (id: number, left: number, right: number): Merge => ({
  index: id - 256,
  left: { id: left, text: "left" },
  right: { id: right, text: "right" },
  new: { id, text: "piece" },
  count: 2,
});

describe("saved token origins", () => {
  it("keeps repeated ancestry bounded even when the expanded piece is enormous", () => {
    const rules = Array.from({ length: 7936 }, (_, index) =>
      merge(256 + index, index === 0 ? 65 : 255 + index, index === 0 ? 65 : 255 + index));
    const graph = buildRuleIndex(rules);
    expect(graph.rules.size).toBe(7936);
    expect(graph.rules.get(8191)?.left.id).toBe(8190);
    expect(graph.rules.get(8191)?.right.id).toBe(8190);
    expect(pieceLength(graph, 8191)).toBe(Number.MAX_SAFE_INTEGER);
    expect(bytesOf(graph, 8191, 64)).toEqual(new Uint8Array(64).fill(65));
    expect(literalPiece({ id: 8191, text: "AA" }, "bpe", graph)).toBeNull();
  });

  it("verifies all BPE bytes, links partial bytes to their enclosing character and retains Unicode literals", () => {
    const graph = buildRuleIndex([
      merge(256, 0xef, 0xbb), merge(257, 256, 0xbf),
      merge(258, 0xef, 0xbf), merge(259, 258, 0xbd),
    ]);
    const encoded = {
      revision: "current", text: "\uFEFFé�", unknown: [],
      tokens: [{ id: 257, text: "\uFEFF" }, { id: 195, text: "�" }, { id: 169, text: "�" }, { id: 259, text: "�" }],
    };
    expect(inputSpan(encoded, 1, "bpe", graph)).toEqual({
      characterStart: 1, characterEnd: 2, byteStart: 3, byteEnd: 4, enclosingByteStart: 3, partial: true,
    });
    expect(literalPiece(encoded.tokens[1]!, "bpe", graph)).toBeNull();
    expect(literalPiece(encoded.tokens[0]!, "bpe", graph)).toBe("\uFEFF");
    expect(literalPiece(encoded.tokens[3]!, "bpe", graph)).toBe("�");
    expect(literalPiece({ id: 32, text: " " }, "bpe", graph)).toBe(" ");
    expect(inputSpan({ ...encoded, text: "\uFEFFéx" }, 1, "bpe", graph)).toBeNull();
    expect(inputSpan({ ...encoded, text: "\uFEFFé\uFEFF" }, 1, "bpe", graph)).toBeNull();
  });

  it("uses Character code points and keeps the unknown glyph out of literal search", () => {
    const encoded = {
      revision: "current", text: "🌙\n�", unknown: [0],
      tokens: [{ id: 0, text: "�" }, { id: 7, text: "\n" }, { id: 8, text: "�" }],
    };
    expect(inputSpan(encoded, 0, "char")).toEqual({ characterStart: 0, characterEnd: 1 });
    expect(literalPiece(encoded.tokens[0]!, "char")).toBeNull();
    expect(literalPiece(encoded.tokens[2]!, "char")).toBe("�");
    expect(inputSpan({ ...encoded, unknown: [] }, 0, "char")).toBeNull();
  });
});
