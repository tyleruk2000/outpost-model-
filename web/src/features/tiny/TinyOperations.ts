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

const sums: Record<string, [string, string]> = {
  block_input: ["token_embedding", "position_embedding"],
  stream_after_attention: ["block_input", "attention_output"],
  block_output: ["stream_after_attention", "mlp_output"],
};
const normalisations: Record<string, [string,string]> = {
  attention_input: ["block_input","blocks.0.ln_1"],
  mlp_input: ["stream_after_attention","blocks.0.ln_2"],
  final_normalised_stream: ["block_output","ln_f"],
};
function cell(trace: Trace, name: string, position: number, column: number) {
  const array = trace.forward?.[name], width = array?.shape.at(-1);
  return width && column >= 0 && column < width ? array?.values[position * width + column] : undefined;
}

// The dedicated Tiny recipe uses one example, zero dropout and both residuals.
export function residualCell(trace: Trace, name: string, position: number, column: number) {
  const sources = sums[name];
  if (!sources) return null;
  const left = cell(trace,sources[0],position,column), right = cell(trace,sources[1],position,column);
  const recorded = cell(trace,name,position,column);
  return left === undefined || right === undefined || recorded === undefined ? null
    : { sources, left, right, sum:left+right, recorded };
}

export function normalisedCell(trace: Trace, name: string, position: number, column: number) {
  const sources = normalisations[name];
  if (!sources) return null;
  const [inputName, prefix] = sources, input = trace.forward?.[inputName], width = input?.shape.at(-1);
  const scale = trace.parameters[prefix+".weight"]?.before?.[column], bias = trace.parameters[prefix+".bias"]?.before?.[column];
  const recorded = cell(trace,name,position,column);
  if (!input || !width || recorded === undefined || scale === undefined || bias === undefined) return null;
  const row = input.values.slice(position*width,(position+1)*width);
  if (row.length !== width || row[column] === undefined) return null;
  const mean = row.reduce((sum,x) => sum+x,0)/width;
  const variance = row.reduce((sum,x) => sum+(x-mean)**2,0)/width;
  const epsilon = 1e-5; // Native GPT constructs torch.nn.LayerNorm with its default epsilon.
  const centred = row[column]-mean;
  return { inputName, prefix, row, mean, variance, epsilon, scale, bias, centred, result:centred/Math.sqrt(variance+epsilon)*scale+bias, recorded };
}
