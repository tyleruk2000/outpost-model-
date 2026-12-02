import type { Trace } from "./types";

const projections: Record<string, [string, string]> = {
  queries_keys_values: ["attention_input", "blocks.0.attn.qkv"],
  attention_output: ["weighted_values", "blocks.0.attn.proj"],
  mlp_pre_activation: ["mlp_input", "blocks.0.mlp.fc"],
  mlp_output: ["mlp_activation", "blocks.0.mlp.proj"],
  logits: ["final_normalised_stream", "tok_emb"],
};

/** Reconstruct one saved forward cell from the weights used BEFORE the update. */
export function projectionCalculation(trace: Trace, name: string, position: number, column: number) {
  const mapping = projections[name];
  if (!mapping) return null;
  const [inputName, parameterName] = mapping;
  const input = trace.forward?.[inputName];
  const output = trace.forward?.[name];
  const parameter = trace.parameters[`${parameterName}.weight`];
  const biasParameter = trace.parameters[`${parameterName}.bias`];
  if (!input || !output || !parameter?.before || (name !== "logits" && !biasParameter?.before)) return null;
  const [rows, width] = parameter.shape;
  if (!rows || !width || column < 0 || column >= rows || input.shape.at(-1) !== width) return null;
  const values = input.values.slice(position * width, (position + 1) * width);
  const weights = parameter.before.slice(column * width, (column + 1) * width);
  const recorded = output.values[position * rows + column];
  if (values.length !== width || weights.length !== width || recorded === undefined) return null;
  const bias = biasParameter?.before?.[column] ?? 0;
  const products = values.map((value, index) => value * weights[index]!);
  return { inputName, parameterName, values, weights, products, bias,
    sum: products.reduce((sum, value) => sum + value, 0) + bias, recorded };
}
