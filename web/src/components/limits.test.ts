import { describe, expect, it } from "vitest";
import { LIMITS } from "../test/fakes";
import { checkNumber, compare, describeLimit, formatLimit } from "./limits";

const gpt = LIMITS.generation.gpt;

describe("checkNumber", () => {
  it("accepts the limits themselves and refuses just beyond, without clamping", () => {
    expect(checkNumber("0", gpt.temperature, { name: "temperature" })).toEqual({ ok: true, value: 0 });
    expect(checkNumber("100", gpt.temperature, { name: "temperature" })).toEqual({ ok: true, value: 100 });
    expect(checkNumber("100.5", gpt.temperature, { name: "temperature" })).toEqual({
      ok: false, problem: "The temperature must be from 0 to 100; the server refuses 100.5.",
    });
    expect(checkNumber("-1", gpt.max_new_tokens, { name: "number of new tokens" })).toMatchObject({ ok: false });
    expect(checkNumber("501", gpt.max_new_tokens, { name: "number of new tokens" })).toMatchObject({ ok: false });
  });

  it("asks for a value when the field is empty, and for a whole number where one is needed", () => {
    expect(checkNumber("", gpt.temperature, { name: "temperature" })).toEqual({ ok: false, problem: "Enter a temperature from 0 to 100." });
    expect(checkNumber("2.5", gpt.seed, { name: "seed", pageMaximum: { value: 100, reason: "test." } }))
      .toEqual({ ok: false, problem: "Enter a whole number from 0 to 100 for the seed." });
  });

  it("compares whole numbers beyond 2^53 − 1 exactly", () => {
    expect(compare("9223372036854775807", "9223372036854775808")).toBe(-1);
    expect(checkNumber("9223372036854775808", gpt.seed, { name: "seed" })).toMatchObject({ ok: false });
    expect(checkNumber("9223372036854775807", gpt.seed, { name: "seed" })).toMatchObject({ ok: true });
  });

  it("names a page's own lower ceiling and its reason separately from the server's", () => {
    const checked = checkNumber("9007199254740992", gpt.seed, { name: "seed", pageMaximum: { value: 9007199254740991, reason: "it must count on exactly." } });
    expect(checked).toEqual({ ok: false, problem: "This page takes a seed up to 9,007,199,254,740,991: it must count on exactly." });
  });

  it("describes a limit with no maximum", () => {
    expect(describeLimit(gpt.top_k)).toBe("0 or more");
    expect(formatLimit("9223372036854775807")).toBe("9,223,372,036,854,775,807");
    expect(formatLimit(0.0001)).toBe("0.0001");
  });
});
