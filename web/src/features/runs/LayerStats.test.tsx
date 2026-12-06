import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import type { RunEvalRow } from "../../api/types";
import { LayerStats, parameterGloss } from "./LayerStats";

function evaluation(step: number, gradient: number | null): RunEvalRow {
  const hist = { min: 0, max: 1, counts: [1, 2, 1] };
  return {
    type: "run.eval", run_id: "run", step, train_loss: 2, val_loss: 3, sample: "",
    layers: [{ name: "tok_emb.weight", weight_norm: 1, grad_norm: gradient, weight_hist: hist, grad_hist: gradient === null ? null : hist }],
  };
}

it("labels the parameter and preceding update after clipping and shows the initial absence", () => {
  render(<LayerStats evals={[evaluation(0, null), evaluation(3, 0.4)]} />);
  expect(screen.getByText(/The gradient is from the preceding training update, after any clipping/)).toBeVisible();
  expect(screen.getByRole("figure", { name: /Gradient norm after clipping.*against step/ })).toHaveTextContent("0.4 at step 3");
  expect(screen.getByRole("img", { name: "Gradient of tok_emb.weight after clipping, update ending at step 3" })).toBeVisible();
  expect(within(screen.getByRole("table")).getByRole("columnheader", { name: "Preceding update's gradient norm after clipping" })).toBeVisible();
  fireEvent.change(screen.getByRole("slider"), { target: { value: "0" } });
  expect(screen.getByText("The initial weights have no preceding update or gradient.")).toBeVisible();
  expect(within(screen.getByRole("table")).getByText("No preceding update")).toBeVisible();
});

it("says in plain words what each raw parameter name is, under the picker and in the table", () => {
  const hist = { min: 0, max: 1, counts: [1, 2, 1] };
  const names = ["tok_emb.weight", "blocks.0.attn.qkv.weight", "blocks.1.mlp.fc.bias", "ln_f.weight"];
  const row: RunEvalRow = { type: "run.eval", run_id: "run", step: 3, train_loss: 2, val_loss: 3, sample: "",
    layers: names.map(name => ({ name, weight_norm: 1, grad_norm: 0.1, weight_hist: hist, grad_hist: hist })) };
  render(<LayerStats evals={[row]} />);
  expect(screen.getByTestId("parameter-gloss")).toHaveTextContent(
    "blocks.0.attn.qkv.weight: block 0, attention: the matrix that makes each position's query, key and value, all three in one.");
  const table = within(screen.getByRole("table"));
  expect(table.getByRole("rowheader", { name: /^tok_emb\.weight/ })).toHaveTextContent(
    "tok_emb.weightthe token embedding table: one row of numbers per vocabulary entry (with tied weights, also the output layer)");
  expect(table.getByRole("rowheader", { name: /^blocks\.1\.mlp\.fc\.bias/ })).toHaveTextContent(
    "blocks.1.mlp.fc.biasblock 1, feed-forward network (MLP): the numbers added after its first layer, which widens each vector to four times the width");
  expect(table.getByRole("rowheader", { name: /^ln_f\.weight/ })).toHaveTextContent("the final layer norm's scale, one number for each number in a token's vector");
});

it("says nothing about a parameter name it does not know", () => {
  expect(parameterGloss("transformer.h.0.attn.c_attn.weight")).toBeNull();
});
