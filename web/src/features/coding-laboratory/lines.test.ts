import { expect, it } from "vitest";
import { pythonLineCount } from "./lines";

// The server checks a breakpoint against `len(source.splitlines())`
// (server/modellab/coding_laboratory/commands.py); these are what Python returns.
it("counts lines as Python's str.splitlines does", () => {
  expect(pythonLineCount("")).toBe(0);
  expect(pythonLineCount("a")).toBe(1);
  expect(pythonLineCount("a\n")).toBe(1);
  expect(pythonLineCount("a\nb\n")).toBe(2);
  expect(pythonLineCount("a\n\n")).toBe(2);
  expect(pythonLineCount("\n")).toBe(1);
  expect(pythonLineCount("a\r\nb")).toBe(2);
  expect(pythonLineCount("a\rb\r")).toBe(2);
  expect(pythonLineCount("a\u2028b\x0cc\x1dd\x85e\vf")).toBe(6);
});
