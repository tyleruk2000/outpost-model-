import { describe, expect, it } from "vitest";
import { appliedEffect, countApplied, fitOff, formatOff, isOff, MAX_SWITCHED_OFF, parseMode, parseOff, partName, readOff, resolveOff, toggle, toRequest } from "./ablation";

describe("parseOff and formatOff", () => {
  it("round-trip the address's list", () => {
    const text = "b0,h1.0,h1.3,m1,m2";
    expect(formatOff(parseOff(text))).toBe(text);
    expect(parseOff("h0.1,m2,b3")).toEqual([
      { kind: "head", layer: 0, head: 1 },
      { kind: "mlp", layer: 2 },
      { kind: "block", layer: 3 },
    ]);
  });

  it("put the parts in model order, once each, and leave out what they cannot read", () => {
    expect(formatOff(parseOff("m2,h0.1,x,h0.1,b,h1,,h0.0"))).toBe("h0.0,h0.1,m2");
    expect(parseOff(null)).toEqual([]);
    expect(parseOff("")).toEqual([]);
    expect(formatOff([])).toBe("");
  });

  it("read the mode, zero unless the address says mean", () => {
    expect(parseMode("mean")).toBe("mean");
    expect(parseMode("zero")).toBe("zero");
    expect(parseMode(null)).toBe("zero");
    expect(parseMode("other")).toBe("zero");
  });
});

describe("toggle", () => {
  it("switches a part off, then back on", () => {
    const off = toggle([], { kind: "head", layer: 0, head: 1 });
    expect(formatOff(off)).toBe("h0.1");
    expect(toggle(off, { kind: "head", layer: 0, head: 1 })).toEqual([]);
    expect(formatOff(toggle(off, { kind: "mlp", layer: 1 }))).toBe("h0.1,m1");
  });

  it("lets a whole block take the place of its own heads and MLP", () => {
    const parts = parseOff("h0.1,m0,h1.0");
    const block = toggle(parts, { kind: "block", layer: 0 });
    expect(formatOff(block)).toBe("b0,h1.0");
    expect(isOff(block, { kind: "head", layer: 0, head: 3 })).toBe(true);
    expect(isOff(block, { kind: "mlp", layer: 0 })).toBe(true);
    expect(isOff(block, { kind: "head", layer: 1, head: 1 })).toBe(false);
    expect(formatOff(toggle(block, { kind: "block", layer: 0 }))).toBe("h1.0");
  });

  it("does not change the list it is given", () => {
    const parts = parseOff("h0.1");
    toggle(parts, { kind: "mlp", layer: 0 });
    expect(formatOff(parts)).toBe("h0.1");
  });
});

describe("fitOff and toRequest", () => {
  it("keeps the parts a model has and sets aside the rest", () => {
    const arch = { n_layer: 2, n_head: 2, has_mlp: false };
    expect(fitOff(parseOff("h0.1,h0.2,h2.0,m0,b1"), arch)).toEqual({
      kept: [{ kind: "head", layer: 0, head: 1 }, { kind: "block", layer: 1 }],
      dropped: [{ kind: "head", layer: 0, head: 2 }, { kind: "mlp", layer: 0 }, { kind: "head", layer: 2, head: 0 }],
    });
  });

  it("asks for nothing when nothing is off", () => {
    expect(toRequest([], "zero")).toBeNull();
    expect(toRequest(parseOff("m1,h0.0"), "mean")).toEqual({ components: [{ kind: "head", layer: 0, head: 0 }, { kind: "mlp", layer: 1 }], mode: "mean" });
  });
});

describe("naming", () => {
  it("names parts counting from 0, and counts what the server applied", () => {
    expect(partName({ kind: "head", layer: 0, head: 1 })).toBe("Layer 0, head 1");
    expect(partName({ kind: "block", layer: 2 })).toBe("Block 2");
    expect(partName({ kind: "attn_bias", layer: 0, head: null })).toBe("Layer 0 attention bias");
    expect(
      countApplied([
        { kind: "head", layer: 0, head: 0 },
        { kind: "head", layer: 0, head: 1 },
        { kind: "attn_bias", layer: 0, head: null },
        { kind: "mlp", layer: 0, head: null },
      ]),
    ).toBe("2 heads, 1 attention bias and 1 MLP");
    expect(countApplied([{ kind: "mlp", layer: 1, head: null }])).toBe("1 MLP");
  });
});

describe("readOff and resolveOff", () => {
  const arch = { n_layer: 2, n_head: 2, has_mlp: true };

  it("lets a block in the address take the place of its own heads and MLP, so switching it back on restores them all", () => {
    const parts = parseOff("h1.0,b1,m1,h0.0");
    expect(formatOff(parts)).toBe("h0.0,b1");
    expect(formatOff(toggle(parts, { kind: "block", layer: 1 }))).toBe("h0.0");
  });

  it("says what it could not read or the model does not have, and sends the rest", () => {
    expect(readOff("h0.0,x1,h0")).toEqual({ parts: [{ kind: "head", layer: 0, head: 0 }], unreadable: ["x1", "h0"] });
    const resolved = resolveOff("h0.0,x1,h0.5", "zero", arch, true);
    expect(resolved.ablation).toEqual({ components: [{ kind: "head", layer: 0, head: 0 }], mode: "zero" });
    expect(resolved.notes).toEqual(["This model has no Layer 0, head 5: it is left out.", 'The address names "x1", which is not a part: left out.']);
  });

  it("sends nothing for a model that cannot switch parts off", () => {
    expect(resolveOff("h0.0", "zero", arch, false)).toEqual({ off: [], ablation: null, notes: [] });
  });

  it("sends nothing, and says why, when more parts are chosen than one request may carry", () => {
    const big = { n_layer: 12, n_head: 16, has_mlp: true };
    const all = Array.from({ length: 12 }, (_, layer) => [...Array.from({ length: 16 }, (__, head) => `h${layer}.${head}`), `m${layer}`]).flat().join(",");
    const resolved = resolveOff(all, "zero", big, true);
    expect(resolved.off).toHaveLength(204);
    expect(resolved.ablation).toBeNull();
    expect(resolved.notes[0]).toBe(`204 parts are chosen, and the server takes at most ${MAX_SWITCHED_OFF} at once, so nothing is switched off. Switch off whole blocks instead of their heads one by one.`);
  });
});

describe("appliedEffect", () => {
  const components = [
    { kind: "head" as const, layer: 1, head: 0 },
    { kind: "attn_bias" as const, layer: 1, head: null },
    { kind: "mlp" as const, layer: 1, head: null },
  ];

  it("counts an attention bias as left as it is in mean mode, where its average is itself", () => {
    expect(appliedEffect({ mode: "mean", components, count: 3, note: "" })).toEqual({ changed: [components[0], components[2]], unchanged: [components[1]] });
    expect(appliedEffect({ mode: "zero", components, count: 3, note: "" })).toEqual({ changed: components, unchanged: [] });
  });
});
