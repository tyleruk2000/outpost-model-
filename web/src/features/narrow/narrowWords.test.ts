import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";
import { armName, armNameAfter, CONCLUSIONS, conclusionWords, sent } from "./narrowWords";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");

it("names every arm the server scores", () => {
  expect(armName("rule")).toBe("The rule");
  expect(armName("counted-new")).toBe("Counted corrector, new words");
  expect(armName("held-known-2")).toBe("GPT held to the list, known words, seed 2");
  expect(armName("free-new")).toBe("GPT free, new words");
  expect(armName("something")).toBe("something");
});

it("names an arm as it reads inside a sentence", () => {
  expect(armNameAfter("rule")).toBe("the rule");
  expect(armNameAfter("counted-new")).toBe("the counted corrector, new words");
  expect(armNameAfter("held-new-0")).toBe("the GPT held to the list, new words, seed 0");
  expect(armNameAfter("something")).toBe("something");
});

it("words each conclusion exactly as the server fixed it before the read", () => {
  const source = fs.readFileSync(path.join(root, "server/modellab/narrow/evaluate.py"), "utf8");
  for (const [key, words] of Object.entries(CONCLUSIONS)) expect(source).toContain(`"${key}": "${words}"`);
  expect(conclusionWords("worse", "held-new")).toBe("GPT held to the list, new words was worse than the rule on this test, by the rule written before the read.");
});

it("passes the server's interval on only when it may be shown", () => {
  const rate = { k: 3, n: 4, unit: "cases" as const, rate: 0.75, low: null, high: null, shown: false, reason: "too-few" as const };
  expect(sent(rate)).toBeUndefined();
  expect(sent({ ...rate, low: 0.2, high: 0.9, shown: true, reason: null, method: "wilson" })).toEqual({ low: 0.2, high: 0.9, method: "wilson" });
});
