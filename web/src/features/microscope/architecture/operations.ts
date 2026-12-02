import type { Operation, PromptBuild } from "../prompt/promptApi";

interface OperationDescription {
  label: string;
  formula: string;
  from: string;
  next: string;
  axes?: [string, string, string];
}

const dot: [string, string, string] = ["Input feature", "Saved weight", "Product"];
const norm: [string, string, string] = ["Input feature", "Value minus mean", "Squared difference"];
const linear = "Add the products of the input and weight row, then add the bias.";
const normalise = "Subtract the mean, divide by the square root of variance plus epsilon, then apply the scale and shift.";

export const operationDescriptions: Record<Operation, OperationDescription> = {
  token_lookup: { label: "Token lookup", from: "Token ID", formula: "Read that ID’s row at this feature.", next: "Starting hidden row" },
  position_lookup: { label: "Position lookup", from: "Position within the model input", formula: "Read the saved position row at this feature.", next: "Starting hidden row" },
  embedding_sum: { label: "Combine token and position values", from: "Token and position rows", formula: "Add both feature values. If positions are off, use the token value alone.", next: "First transformer layer" },
  attention_norm: { label: "Attention normalisation", from: "Earlier hidden row", formula: normalise, next: "Query, key and value projection", axes: norm },
  qkv_projection: { label: "Query, key or value", from: "Normalised hidden row", formula: linear, next: "This attention head", axes: dot },
  attention_score: { label: "Attention score", from: "Query and key features", formula: "Add the query–key products and divide by the square root of the head width.", next: "Causal mask and softmax", axes: ["Query feature", "Key feature", "Product"] },
  attention_mask: { label: "Causal mask", from: "Score before masking", formula: "When the mask is on, exclude keys after the query from the softmax row.", next: "Softmax over the permitted keys" },
  attention_softmax: { label: "Attention weight", from: "Scores at permitted key positions", formula: "Subtract the largest permitted score, exponentiate, and divide by the sum across all permitted keys.", next: "Weighted value mix", axes: ["Score", "Row maximum", "Shifted exponential"] },
  attention_mix: { label: "Weighted value mix", from: "Attention weights and value features", formula: "Multiply each permitted value by its weight and add the products.", next: "Join the heads before the output projection", axes: ["Attention weight", "Value feature", "Product"] },
  attention_projection: { label: "Attention output projection", from: "Joined outputs of all heads", formula: linear, next: "Attention output dropout and row join", axes: dot },
  attention_residual: { label: "Attention row join", from: "Incoming feature and attention output", formula: "Add the attention output to the incoming value if the shortcut is on. Otherwise use the attention output alone.", next: "Feed-forward branch or the next stage" },
  mlp_norm: { label: "Feed-forward normalisation", from: "Output of attention and its row join", formula: normalise, next: "Feed-forward expansion", axes: norm },
  mlp_expand: { label: "Feed-forward expansion", from: "Feed-forward input row", formula: linear, next: "GELU", axes: dot },
  gelu: { label: "GELU", from: "Expanded feed-forward feature", formula: "Divide the input by √2 and take its Gaussian error function. Add one, then multiply by half the original input.", next: "Feed-forward output projection" },
  mlp_project: { label: "Feed-forward output projection", from: "Features after GELU", formula: linear, next: "Feed-forward output dropout and row join", axes: dot },
  mlp_residual: { label: "Feed-forward row join", from: "Incoming feature and feed-forward output", formula: "Add the branch output to the incoming value if the shortcut is on. Otherwise use the branch output alone.", next: "Next layer or final normalisation" },
  final_norm: { label: "Final normalisation", from: "Last hidden row", formula: normalise, next: "Vocabulary projection", axes: norm },
  vocabulary_logit: { label: "Vocabulary score", from: "Projection input and one saved vocabulary row", formula: "Add the products of the input and weight row. This projection has no bias.", next: "Next-token probabilities over the full vocabulary", axes: dot },
};

const top: Record<string, Operation[]> = {
  token: ["token_lookup"], position: ["position_lookup"], embedding: ["embedding_sum"],
  "final-norm": ["final_norm"], output: ["vocabulary_logit"],
};
const layerOperations: Record<string, Operation[]> = {
  "attention-norm": ["attention_norm"], qkv: ["qkv_projection"], mask: ["attention_mask"],
  attention: ["attention_score", "attention_mask", "attention_softmax", "attention_mix"],
  heads: ["attention_score", "attention_softmax", "attention_mix"], "attn-out": ["attention_projection"],
  "attention-join": ["attention_residual"], "mlp-norm": ["mlp_norm"], "mlp-up": ["mlp_expand"],
  gelu: ["gelu"], "mlp-down": ["mlp_project"], "mlp-join": ["mlp_residual"],
};

export function operationChoices(node: string) {
  const block = /^block-(\d+)-(.+)$/.exec(node);
  if (!block) return { operations: top[node] ?? [] };
  const layer = Number(block[1]);
  const head = /^head-(\d+)$/.exec(block[2]!);
  return head
    ? { layer, pinnedHead: Number(head[1]), operations: ["attention_score", "attention_mask", "attention_softmax", "attention_mix"] as Operation[] }
    : { layer, operations: layerOperations[block[2]!] ?? [] };
}

export function selectionLimits(operation: Operation, build: PromptBuild) {
  const withHead = ["qkv_projection", "attention_score", "attention_mask", "attention_softmax", "attention_mix"].includes(operation);
  const keyOnly = ["attention_score", "attention_mask", "attention_softmax"].includes(operation);
  const coordinateCount = keyOnly ? 0
    : operation === "vocabulary_logit" ? build.vocab_size
    : withHead ? build.n_embd / build.n_head
    : operation === "mlp_expand" || operation === "gelu" ? 4 * build.n_embd
    : build.n_embd;
  const paged = operationDescriptions[operation].axes !== undefined;
  return { withHead, keyOnly, coordinateCount, paged };
}
