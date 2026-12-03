import type { Token, TokeniserType } from "../../api/types";

export const examplePracticeText = "hello\nhello\nhello\nhelp help";
export const exampleNewText = "hello heloo";

// Recorded from the lab's fitted tokenisers for the guided lesson's default texts.
// The guided lesson uses up to six byte-pair merges. Whole-word uses its default limit.
export const exampleTokens: Record<TokeniserType, Token[]> = {
  char: [
    { id: 4, text: "h" }, { id: 3, text: "e" }, { id: 5, text: "l" },
    { id: 5, text: "l" }, { id: 6, text: "o" }, { id: 2, text: " " },
    { id: 4, text: "h" }, { id: 3, text: "e" }, { id: 5, text: "l" },
    { id: 6, text: "o" }, { id: 6, text: "o" },
  ],
  word: [{ id: 2, text: "hello" }, { id: 4, text: " " }, { id: 0, text: "�" }],
  bpe: [{ id: 259, text: "hello" }, { id: 32, text: " " }, { id: 257, text: "hel" }, { id: 111, text: "o" }, { id: 111, text: "o" }],
};
