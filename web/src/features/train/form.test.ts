import { describe, expect, it } from "vitest";
import { ApiError } from "../../api/client";
import type { KindInfo } from "../../api/types";
import kindsFixture from "./fixtures/kinds.json";
import { buildConfig, formProblems, initialValue, isEditable, matchingPreset, parseField, refusalField, switchesOn, switchIsOn, switchValue, twentySnapshots } from "./form";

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

describe("switches", () => {
  const useMlp = field("use_mlp");

  it("reads a switch as true or false, and sends it", () => {
    expect(useMlp.type).toBe("switch");
    expect(parseField(useMlp, "false")).toEqual({ ok: true, value: false });
    expect(parseField(useMlp, "yes")).toEqual({ ok: false, problem: "On or off, please." });
    const config = buildConfig(fields, { ...defaults(), use_mlp: "false" });
    expect(config).toMatchObject({ use_mlp: false, use_position: true, tie_weights: true });
  });

  it("is on when it removes its part, so the value sent is false", () => {
    expect(useMlp.removes).toBe(true);
    expect(switchIsOn(useMlp, "true")).toBe(false);
    expect(switchIsOn(useMlp, switchValue(useMlp, true))).toBe(true);
    expect(switchValue(useMlp, true)).toBe("false");
  });

  it("names the switches a run turned on, and none for a run made before switches", () => {
    expect(switchesOn(fields, { use_mlp: false, use_position: true, use_layer_norm: false })).toEqual(["No layer norm", "No MLP"]);
    expect(switchesOn(fields, { n_layer: 2 })).toEqual([]);
    const timer = { ...useMlp, name: "measure_phases", label: "Measure training phases", removes: false, group: "Where it runs" };
    expect(switchesOn([...fields, timer], { measure_phases: true })).toEqual([]);
  });
});

describe("a field of a type the form has no control for", () => {
  const odd = { ...field("dropout"), name: "colour", label: "Colour", type: "colour" } as unknown as (typeof fields)[number];

  it("is never a problem and is left out of the settings sent, so the server uses its default", () => {
    const withOdd = [...fields, odd];
    const values = { ...defaults(), colour: "red" };
    expect(isEditable(odd)).toBe(false);
    expect(isEditable(field("n_layer"))).toBe(true);
    expect(formProblems(withOdd, values)).toEqual({});
    expect(buildConfig(withOdd, values)).not.toHaveProperty("colour");
  });
});

describe("twentySnapshots", () => {
  it("is a twentieth of the steps, rounded down, and at least 1", () => {
    expect(twentySnapshots(500)).toBe(25);
    expect(twentySnapshots(1999)).toBe(99);
    expect(twentySnapshots(19)).toBe(1);
    expect(twentySnapshots(1)).toBe(1);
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
