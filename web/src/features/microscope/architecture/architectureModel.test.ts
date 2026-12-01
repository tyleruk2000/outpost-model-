import { describe, expect, it } from "vitest";
import { catalogueFixture } from "./architectureFixtures";
import { buildArchitecture, type ArchitectureNode } from "./architectureModel";

function lookup(nodes: readonly ArchitectureNode[], id: string): ArchitectureNode | undefined {
  for (const node of nodes) {
    if (node.id === id) return node;
    const child = lookup(node.children, id);
    if (child) return child;
  }
}

describe("the saved GPT architecture", () => {
  it("shows all real blocks, counts the tied output once and maps an individual head to the exact QKV rows", () => {
    const model = buildArchitecture(catalogueFixture());
    expect(model.nodes.map(node => node.id)).toEqual(["input", "embedding", "block-0", "block-1", "final-norm", "output"]);
    expect(model.total).toEqual({ parameters: 4020, bytes: 16080 });
    expect(lookup(model.nodes, "block-1")?.total).toEqual({ parameters: 1884, bytes: 7536 });
    const output = lookup(model.nodes, "output");
    expect(output?.output).toContain("B × T × 11");
    expect(output?.total).toEqual({ parameters: 0, bytes: 0 });
    expect(output?.tensors[0]).toMatchObject({
      nativeName: "head.weight", tensor: { name: "tok_emb.weight", shape: [11, 12] }, shared: true,
    });
    const head = lookup(model.nodes, "block-1-head-1");
    expect(head?.output).toContain("B × T × 4");
    expect(head?.headRows).toEqual([[4, 7], [16, 19], [28, 31]]);
    expect(head?.tensors.map(({ tensor, shared }) => [tensor.name, shared])).toEqual([
      ["blocks.1.attn.qkv.weight", true], ["blocks.1.attn.qkv.bias", true],
    ]);
    expect(lookup(model.nodes, "block-1-head-3")).toBeUndefined();
    expect(lookup(model.nodes, "block-1-attention-join")?.join).toBe("add");
  });

  it("counts a stored but unused second norm while showing only the active attention path", () => {
    const model = buildArchitecture(catalogueFixture({
      use_position: false, use_mlp: false, use_residual: false, use_causal_mask: false,
      tie_weights: false, n_head: 2, head_size: 6,
    }));
    expect(model.total).toEqual({ parameters: 1632, bytes: 6528 });
    expect(lookup(model.nodes, "position")?.state).toBe("off");
    expect(lookup(model.nodes, "block-0-feed-forward")?.state).toBe("off");
    expect(lookup(model.nodes, "block-0-mlp-norm")).toMatchObject({
      state: "unused", total: { parameters: 24, bytes: 96 },
    });
    expect(lookup(model.nodes, "block-0-mlp-up")).toBeUndefined();
    expect(lookup(model.nodes, "block-0-mask")?.state).toBe("off");
    expect(lookup(model.nodes, "block-0-attention-join")?.join).toBe("replace");
    expect(lookup(model.nodes, "block-0-attention-dropout")?.what).toMatch(/before replacing the incoming rows/i);
    expect(lookup(model.nodes, "block-0-mlp-dropout")).toBeUndefined();
    expect(lookup(model.nodes, "block-0-mlp-join")).toBeUndefined();
    expect(lookup(model.nodes, "output")).toMatchObject({
      total: { parameters: 132, bytes: 528 },
      tensors: [{ nativeName: "head.weight", shared: false, tensor: { name: "head.weight", shape: [11, 12] } }],
    });
  });

  it("places dropout at each active branch output before the residual addition", () => {
    const model = buildArchitecture(catalogueFixture({ dropout: 0.375 }));
    const layer = lookup(model.nodes, "block-0")!;
    const attentionSteps = layer.children.map(node => node.id);
    expect(attentionSteps.slice(1, 4)).toEqual(["block-0-attention", "block-0-attention-dropout", "block-0-attention-join"]);
    const feedForward = lookup(layer.children, "block-0-feed-forward")!;
    expect(feedForward.children.slice(-3).map(node => node.id)).toEqual([
      "block-0-mlp-down", "block-0-mlp-dropout", "block-0-mlp-join",
    ]);
    for (const dropout of [lookup(layer.children, "block-0-attention-dropout"), lookup(layer.children, "block-0-mlp-dropout")]) {
      expect(dropout?.what).toMatch(/0\.375/);
      expect(dropout?.what).toMatch(/before adding the incoming rows/i);
      expect(dropout?.what).toMatch(/at inference.*passes/i);
      expect(dropout?.total).toEqual({ parameters: 0, bytes: 0 });
    }
  });

  it("uses pass-through normalisations only on reached paths when all options are disabled", () => {
    const model = buildArchitecture(catalogueFixture({
      use_position: false, use_mlp: false, use_residual: false, use_causal_mask: false,
      use_layer_norm: false, tie_weights: false, dropout: 0,
    }));
    expect(model.total).toEqual({ parameters: 1512, bytes: 6048 });
    expect(lookup(model.nodes, "block-1-attention-norm")?.state).toBe("pass-through");
    expect(lookup(model.nodes, "block-1-attention-dropout")?.state).toBe("pass-through");
    expect(lookup(model.nodes, "block-1-mlp-norm")).toBeUndefined();
    expect(lookup(model.nodes, "final-norm")?.state).toBe("pass-through");
    expect(lookup(model.nodes, "final-norm")?.tensors).toEqual([]);
  });

  it("refuses to fill in a missing native bias or an incorrectly shaped array", () => {
    const catalogue = catalogueFixture();
    catalogue.tensors = catalogue.tensors.filter(entry => entry.name !== "blocks.1.attn.qkv.bias");
    expect(() => buildArchitecture(catalogue)).toThrow(/parameter catalogue/i);
    const badShape = catalogueFixture();
    badShape.tensors.find(entry => entry.name === "blocks.1.mlp.proj.weight")!.shape.reverse();
    expect(() => buildArchitecture(badShape)).toThrow(/parameter catalogue/i);
  });
});
