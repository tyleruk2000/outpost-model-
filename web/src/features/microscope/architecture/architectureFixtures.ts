import type { SavedArchitecture } from "../modelState";
import type { TensorCatalogue, TensorInfo } from "../tensors/tensorApi";

export const runId = "0123456789ab";
export const revision = "a".repeat(64);

export function catalogueFixture(overrides: Partial<SavedArchitecture> = {}): TensorCatalogue {
  const architecture = {
    n_layer: 2, n_embd: 12, n_head: 3, head_size: 4, block_size: 8, vocab_size: 11,
    use_position: true, use_causal_mask: true, use_mlp: true, use_layer_norm: true,
    use_residual: true, tie_weights: true, dropout: 0.25,
    parameter_count: 0, parameter_bytes: 0,
    ...overrides,
  };
  const tensors: TensorInfo[] = [];
  const { n_embd: width, vocab_size: vocab } = architecture;
  function weight(name: string, shape: number[], aliases: string[] = []) {
    const elements = shape.reduce((count, axis) => count * axis, 1);
    tensors.push({ name, role: name, aliases, shape, elements, payload_bytes: elements * 4, dtype: "float32" });
  }
  weight("tok_emb.weight", [vocab, width], architecture.tie_weights ? ["head.weight"] : []);
  if (architecture.use_position) weight("pos_emb.weight", [architecture.block_size, width]);
  if (!architecture.tie_weights) weight("head.weight", [vocab, width]);
  if (architecture.use_layer_norm) {
    weight("ln_f.weight", [width]);
    weight("ln_f.bias", [width]);
  }
  for (let layer = 0; layer < architecture.n_layer; ++layer) {
    const prefix = `blocks.${layer}.`;
    if (architecture.use_layer_norm) {
      for (const norm of ["ln_1", "ln_2"]) {
        weight(`${prefix}${norm}.weight`, [width]);
        weight(`${prefix}${norm}.bias`, [width]);
      }
    }
    weight(`${prefix}attn.qkv.weight`, [3 * width, width]);
    weight(`${prefix}attn.qkv.bias`, [3 * width]);
    weight(`${prefix}attn.proj.weight`, [width, width]);
    weight(`${prefix}attn.proj.bias`, [width]);
    if (architecture.use_mlp) {
      weight(`${prefix}mlp.fc.weight`, [4 * width, width]);
      weight(`${prefix}mlp.fc.bias`, [4 * width]);
      weight(`${prefix}mlp.proj.weight`, [width, 4 * width]);
      weight(`${prefix}mlp.proj.bias`, [width]);
    }
  }
  architecture.parameter_count = tensors.reduce((sum, tensor) => sum + tensor.elements, 0);
  architecture.parameter_bytes = 4 * architecture.parameter_count;
  return {
    manifest: {
      run_id: runId, step: 0, revision, kind: "gpt", format: "checkpoint", file_bytes: 20093, architecture,
      settings: {
        seed: 71, batch_size: 2, steps: 3, learning_rate: 0.003, weight_decay: 0.1,
        warmup_steps: 0, grad_clip: 1, sampling: "random",
      },
      tokeniser: { id: "abcdef012345", type: "char", sha256: "b".repeat(64) },
      capabilities: ["attention", "logit_lens"],
    },
    tensors,
    optimiser: { status: "empty", algorithm: "AdamW", states: [], group_learning_rates: [0, 0], reason: null },
  };
}
