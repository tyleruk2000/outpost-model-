import { fireEvent, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { renderWithApp } from "../../test/render";
import { LearningStory, ActivationLesson } from "./TinyTeaching";
import { projectionCalculation } from "./TinyOperations";
import type { Trace } from "./types";

const trace: Trace = {
  step: 1, run_id: "lesson", revision: "after", source_revision: "before", weight_bytes: 64,
  optimiser_bytes: 128, activation_bytes: 64, inputs: [0, 1], targets: [1, 0], vocabulary: ["a", "b"],
  position_loss: [2.302585, 0.693147], loss: 1.497866, after_loss: 0.713558,
  parameters: {
    "tok_emb.weight": { shape: [2, 2], before: [0.1, 0.2, 0.3, 0.4], after: [0.11, 0.2, 0.3, 0.4] },
    "blocks.0.attn.qkv.weight": { shape: [6, 2], before: [2, -1, 0, 1, 1, 0, 0, 2, -1, 1, 1, 1], after: Array(12).fill(999) },
    "blocks.0.attn.qkv.bias": { shape: [6], before: [0.5, 0, 0, 0, 0, 0], after: Array(6).fill(999) },
  },
  forward: {
    attention_input: { shape: [1, 2, 2], values: [3, 4, 5, 6] },
    queries_keys_values: { shape: [1, 2, 6], values: [2.5, 4, 3, 8, 1, 7, 4.5, 6, 5, 12, 1, 11] },
    probabilities: { shape: [1, 2, 2], values: [0.9, 0.1, 0.5, 0.5] },
  },
  after_probabilities: { shape: [1, 2, 2], values: [0.6, 0.4, 0.6, 0.4] },
};

it("follows the actual target and guesses without treating a changed cell as the only cause", () => {
  renderWithApp(<LearningStory trace={trace} position={0} />);
  const story=screen.getByRole("region", {name:"What happened in this learning step"});
  expect(story).toHaveTextContent('Expected next piece');
  expect(story).toHaveTextContent('10%');
  expect(story).toHaveTextContent('40%');
  expect(story).toHaveTextContent('all input positions');
  expect(story).toHaveTextContent('not the only reason');
  expect(story).toHaveTextContent('0.1');
  expect(story).toHaveTextContent('0.11');
});

it("opens a QKV cell as actual input times pre-update weights and bias", () => {
  const result=projectionCalculation(trace, "queries_keys_values", 0, 0)!;
  expect(result.products).toEqual([6, -4]);
  expect(result.bias).toBe(0.5);
  expect(result.sum).toBe(2.5);
  expect(result.recorded).toBe(2.5);
  renderWithApp(<ActivationLesson trace={trace} name="queries_keys_values" position={0} column={0} />);
  expect(screen.getByRole("region", {name:"What this array does"})).toHaveTextContent('One example');
  expect(screen.getByRole("region", {name:"What this array does"})).toHaveTextContent('Query');
  fireEvent.click(screen.getByText('How this selected number was made', {exact:true}));
  const table=screen.getByRole('table', {name:'Selected projection calculation'});
  expect(within(table).getByRole('row', {name:'0 3 2 6'})).toBeInTheDocument();
  expect(table).not.toHaveTextContent('999');
});

it("keeps a checkpoint without a capture honest", () => {
  renderWithApp(<LearningStory trace={{...trace, step:0, inputs:undefined, targets:undefined, forward:undefined}} position={0} />);
  expect(screen.getByText(/No learning update has happened/)).toBeInTheDocument();
  expect(screen.queryByText('10%')).not.toBeInTheDocument();
});

it("does not reconstruct an operation from post-update weights when the old weights are missing", () => {
  const changed = {...trace, parameters: {...trace.parameters, "blocks.0.attn.qkv.weight": {...trace.parameters["blocks.0.attn.qkv.weight"]!, before: undefined}}};
  expect(projectionCalculation(changed, "queries_keys_values", 0, 0)).toBeNull();
});

it("reads the selected after-prediction row even when before-probabilities were not retained", () => {
  const partial = {...trace, forward: {attention_input:trace.forward!.attention_input!}};
  renderWithApp(<LearningStory trace={partial} position={1}/>);
  const story=screen.getByRole("region",{name:"What happened in this learning step"});
  expect(story).toHaveTextContent('60%');
});
