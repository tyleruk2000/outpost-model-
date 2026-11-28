import { describe, expect, it } from "vitest";
import type { Merge } from "../../api/types";
import { chunks, encode, replayTokens, tokenBytes } from "./bpe";
import fixture from "./fixtures/bpe-sample.json";

function merge(index: number, left: [number, string], right: [number, string], text: string, count = 2): Merge {
  return {
    index,
    left: { id: left[0], text: left[1] },
    right: { id: right[0], text: right[1] },
    new: { id: 256 + index, text },
    count,
  };
}

const A = 97; // "a"
const B = 98; // "b"
const SPACE = 32;

describe("chunks", () => {
  it("cuts text as the server's pattern does, with Python's idea of whitespace", () => {
    // Expected value printed by the server's own CHUNK_PATTERN.findall on the same text.
    expect(chunks("a\x1cb \x85c\ufeffd  e\u3000f\n")).toEqual(["a", "\x1c", "b", " ", "\x85", "c\ufeffd", " ", " e", "\u3000", "f", "\n"]);
  });

  it("keeps every character, so joining the chunks gives the text back", () => {
    const text = "  Hello,\tworld!\n\n🙂 done ";
    expect(chunks(text).join("")).toBe(text);
  });
});

describe("encode", () => {
  const merges = [merge(0, [A, "a"], [B, "b"], "ab"), merge(1, [256, "ab"], [A, "a"], "aba"), merge(2, [SPACE, " "], [256, "ab"], " ab")];

  it("gives the UTF-8 bytes when no merges are used", () => {
    expect(encode("ab é", merges, 0)).toEqual([A, B, SPACE, 0xc3, 0xa9]);
  });

  it("applies only the first N merges, in learned order", () => {
    expect(encode("aba ab", merges, 1)).toEqual([256, A, SPACE, 256]);
    expect(encode("aba ab", merges, 2)).toEqual([257, SPACE, 256]);
    expect(encode("aba ab", merges)).toEqual([257, 258]);
  });

  it("never merges across chunks", () => {
    // "a b" is the chunks "a" and " b", so a learned "a" + " " cannot join them.
    const aSpace = [merge(0, [A, "a"], [SPACE, " "], "a ")];
    expect(encode("a b", aSpace)).toEqual([A, SPACE, B]);
    expect(encode("a  b", aSpace)).toEqual([A, SPACE, SPACE, B]);
  });

  it("matches the server's /encode for the same tokeniser and text", () => {
    const ids = encode(fixture.text, fixture.merges as Merge[]);
    expect(ids).toEqual(fixture.encoded.tokens.map((token) => token.id));
  });
});

describe("tokenBytes", () => {
  it("builds each learned token from its two halves", () => {
    const merges = [merge(0, [A, "a"], [B, "b"], "ab"), merge(1, [SPACE, " "], [256, "ab"], " ab")];
    const vocab = tokenBytes(merges);
    expect(vocab).toHaveLength(258);
    expect([...(vocab[257] ?? [])]).toEqual([SPACE, A, B]);
  });
});

describe("replayTokens", () => {
  it("gives each token's text as the server shows it", () => {
    const tokens = replayTokens(fixture.text, fixture.merges as Merge[], fixture.merges.length);
    expect(tokens).toEqual(fixture.encoded.tokens);
  });

  it("keeps a byte-order mark, as the server's decode does", () => {
    // U+FEFF is not whitespace, so it starts a chunk: EF BB BF, then "a".
    expect(replayTokens("\ufeffa", [], 0).map((token) => token.id)).toEqual([0xef, 0xbb, 0xbf, 97]);
    const bom = [merge(0, [0xef, "\ufffd"], [0xbb, "\ufffd"], "\ufffd"), merge(1, [256, "\ufffd"], [0xbf, "\ufffd"], "\ufeff")];
    expect(replayTokens("\ufeffa", bom, 2)).toEqual([
      { id: 257, text: "\ufeff" },
      { id: 97, text: "a" },
    ]);
  });

  it("merges a space with the first byte of a two-byte character", () => {
    // " é" is the bytes 20 C3 A9; the learned pair (20, C3) leaves A9 on its own.
    const spaceLead = [merge(0, [SPACE, " "], [0xc3, "\ufffd"], " \ufffd")];
    expect(encode(" é", spaceLead)).toEqual([256, 0xa9]);
    expect(replayTokens(" é", spaceLead, 1)).toEqual([
      { id: 256, text: " \ufffd" },
      { id: 0xa9, text: "\ufffd" },
    ]);
  });

  it("shows half a character as the replacement character", () => {
    expect(replayTokens("é", [], 0)).toEqual([
      { id: 0xc3, text: "\ufffd" },
      { id: 0xa9, text: "\ufffd" },
    ]);
  });
});
