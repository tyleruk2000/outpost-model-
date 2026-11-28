import { describe, expect, it } from "vitest";
import { ApiError } from "../../api/client";
import type { KindInfo } from "../../api/types";
import kindsFixture from "./fixtures/kinds.json";
import { buildConfig, formProblems, initialValue, isEditable, matchingPreset, parseField, refusalField } from "./form";

const kind = (kindsFixture as KindInfo[])[0] as KindInfo;
const fields = kind.settings.fields;
const field = (name: string) => fields.find((item) => item.name === name) as (typeof fields)[number];
const defaults = () => ({ ...Object.fromEntries(fields.map((item) => [item.name, initialValue(item)])), dataset_id: "d", tokeniser_id: "t" });

describe("parseField", () => {
  it("reads whole numbers and refuses fractions for an int field", () => {
    expect(parseField(field("n_layer"), " 4 ")).toEqual({ ok: true, value: 4 });
    expect(parseField(field("n_layer"), "4.5")).toEqual({ ok: false, problem: "A whole number, please." });
    expect(parseField(field("n_layer"), "")).toEqual({ ok: false, problem: "A whole number, please." });
  });

  it("reads numbers in any notation for a float field", () => {
    expect(parseField(field("learning_rate"), "3e-3")).toEqual({ ok: true, value: 0.003 });
    expect(parseField(field("learning_rate"), "1e-")).toEqual({ ok: false, problem: "A number, please." });
  });

  it("checks the field's limits", () => {
    expect(parseField(field("n_layer"), "0")).toEqual({ ok: false, problem: "At least 1." });
    expect(parseField(field("dropout"), "0.6")).toEqual({ ok: false, problem: "At most 0.5." });
  });

  it("keeps text as typed, and refuses it empty", () => {
    expect(parseField(field("sample_prompt"), "\n")).toEqual({ ok: true, value: "\n" });
    expect(parseField(field("sample_prompt"), "")).toEqual({ ok: false, problem: "This cannot be empty." });
  });
});

describe("formProblems and buildConfig", () => {
  it("finds nothing wrong with the defaults, and sends them as their types", () => {
    const values = defaults();
    expect(formProblems(fields, values)).toEqual({});
    const config = buildConfig(fields, values);
    expect(config).toMatchObject({ n_layer: 2, learning_rate: 0.003, dropout: 0, sample_prompt: "\n", device: "auto" });
    expect(Object.keys(config)).toHaveLength(fields.length);
  });

  it("says when the width does not divide between the heads", () => {
    expect(formProblems(fields, { ...defaults(), n_head: "5" })).toEqual({ n_head: "The width, 64, does not divide evenly between 5 heads." });
  });
});

describe("a field of a type the form has no control for", () => {
  const switchField = { ...field("dropout"), name: "use_mlp", label: "No MLP", type: "switch", default: true, min: null, max: null } as unknown as typeof fields[number];

  it("is never a problem and is left out of the settings sent, so the server uses its default", () => {
    const withSwitch = [...fields, switchField];
    const values = { ...defaults(), use_mlp: initialValue(switchField) };
    expect(isEditable(switchField)).toBe(false);
    expect(isEditable(field("n_layer"))).toBe(true);
    expect(formProblems(withSwitch, values)).toEqual({});
    expect(buildConfig(withSwitch, values)).not.toHaveProperty("use_mlp");
  });
});

describe("matchingPreset", () => {
  it("names the preset whose values the form holds", () => {
    expect(matchingPreset(kind.settings.presets, fields, defaults())).toBe("tiny");
    expect(matchingPreset(kind.settings.presets, fields, { ...defaults(), n_layer: "3" })).toBeNull();
  });
});

describe("refusalField", () => {
  const refusal = (code: string, message: string) => new ApiError({ status: 400, code, message });

  it("finds the setting a bad_config refusal names", () => {
    expect(refusalField(refusal("bad_config", "n_layer must be at most 12, not 13."), fields)).toBe("n_layer");
    expect(refusalField(refusal("bad_config", "n_embd (60) must divide evenly between n_head (7) attention heads."), fields)).toBe("n_embd");
    expect(refusalField(refusal("bad_config", "The setting seed is missing."), fields)).toBe("seed");
  });

  it("puts refusals about the data beside the setting they are about", () => {
    expect(refusalField(refusal("dataset_too_small", "The training split has 3 tokens."), fields)).toBe("block_size");
    expect(refusalField(refusal("tokeniser_not_ready", "Not ready."), fields)).toBe("tokeniser_id");
  });

  it("leaves refusals about the whole run to the Start button", () => {
    expect(refusalField(refusal("run_in_progress", "The run abc is still training."), fields)).toBeNull();
    expect(refusalField(refusal("bad_config", "Something odd."), fields)).toBeNull();
    expect(refusalField(new Error("boom"), fields)).toBeNull();
  });
});
