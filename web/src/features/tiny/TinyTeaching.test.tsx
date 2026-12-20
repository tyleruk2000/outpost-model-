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
  expect(story).toHaveTextContent('Expected next token');
  expect(story).toHaveTextContent('10%');
  expect(story).toHaveTextContent('40%');
  expect(story).toHaveTextContent('all input positions');
  expect(story).toHaveTextContent('not the only reason');
  expect(story).toHaveTextContent('0.1');
  expect(story).toHaveTextContent('0.11');
});

it("links nats to the glossary where the story first measures a loss (lab-1tt)", async () => {
  renderWithApp(<LearningStory trace={trace} position={0} />);
  const story = screen.getByRole("region", { name: "What happened in this learning step" });
  const link = await within(story).findByRole("link", { name: "nats" });
  expect(link).toHaveAttribute("href", "/guides/glossary#nat-nats");
  expect(link.closest("span")).toHaveTextContent(/^Position 0 loss 2\.303 nats$/);
});

it("names a space, a line break and the unknown token in words in the story, where a symbol would be too small to read", () => {
  const spaced: Trace = { ...trace, inputs: [0, 1, 2], targets: [1, 2, 3], vocabulary: ["�", "\n", " ", "a"],
    forward: { probabilities: { shape: [1, 3, 4], values: [0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.6, 0.2, 0.25, 0.25, 0.25, 0.25] } },
    after_probabilities: undefined };
  renderWithApp(<LearningStory trace={spaced} position={1} />);
  const steps = within(screen.getByRole("region", { name: "What happened in this learning step" })).getAllByRole("listitem");
  // The glossary's word for ID 0 of a character tokeniser, as on every other screen.
  expect(steps[0]).toHaveTextContent(/unknown token.*line break/);
  expect(steps[1]).toHaveTextContent(/space/);
  expect(steps[1]).not.toHaveTextContent("␠");
  expect(steps[2]).toHaveTextContent(/Highest-scored token: space/);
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

it("matches a Tiny residual and population-variance layer normalisation using the pre-update affine parameters", async () => {
  const { residualCell, normalisedCell } = await import("./TinyOperations");
  const tensor = (values:number[]) => ({shape:[1,1,2],values});
  const value: Trace = {...trace, forward: {block_input:tensor([2,4]), attention_output:tensor([3,-1]),
    stream_after_attention:tensor([5,3]), attention_input:tensor([-1.49999,4.499985])},
    parameters: {"blocks.0.ln_1.weight":{shape:[2],before:[2,3],after:[7,8]},
      "blocks.0.ln_1.bias":{shape:[2],before:[.5,1.5],after:[-2,-3]}}};
  expect(residualCell(value,"stream_after_attention",0,1)).toMatchObject({left:4,right:-1,sum:3,recorded:3});
  expect(normalisedCell(value,"attention_input",0,1)).toMatchObject({mean:3,variance:1,scale:3,bias:1.5,epsilon:.00001});
  expect(normalisedCell(value,"attention_input",0,1)?.result).toBeCloseTo(4.499985,6);
  expect(normalisedCell(value,"mlp_input",0,1)).toBeNull();
});

it("shows the captured batch mean separately from the selected position’s loss", () => {
  const { rerender } = renderWithApp(<LearningStory trace={trace} position={0} />);
  const item = () => screen.getByText("4 · Measure the error").closest("li");
  expect(item()).toHaveTextContent("Position 0 loss 2.303 nats");
  expect(item()).toHaveTextContent("Batch mean 1.498 nats over all 2 input positions");
  const chance = trace.forward!.probabilities!.values[trace.targets![0]!]!;
  expect(item()).toHaveTextContent(`Check by hand: −ln(${Number(chance.toPrecision(4))}) ≈ ${(-Math.log(chance)).toFixed(3)}`);
  rerender(<LearningStory trace={{ ...trace, loss: undefined }} position={1} />);
  expect(item()).toHaveTextContent("Position 1 loss 0.6931 nats");
  expect(item()).not.toHaveTextContent("Batch mean");
});

it("rounds the story's numbers to four significant figures, with more only where a change would otherwise vanish", async () => {
  const { rounded, roundedPair } = await import("./format");
  expect(rounded(2.623674154281616)).toBe("2.624");
  expect(roundedPair(-0.00581269571557641, -0.0066788820549845695)).toEqual(["-0.005813", "-0.006679"]);
  expect(roundedPair(0.12345678, 0.12345679)).toEqual(["0.12345678", "0.12345679"]);
  expect(roundedPair(0.5, 0.5)).toEqual(["0.5", "0.5"]);
  const weights = {...trace, parameters: {...trace.parameters, "tok_emb.weight": {shape: [2, 2],
    before: [-0.00581269571557641, 0.2, 0.3, 0.4], after: [-0.0066788820549845695, 0.2, 0.3, 0.4]}}};
  renderWithApp(<LearningStory trace={weights} position={0} />);
  expect(screen.getByText("5 · Adjust stored numbers").closest("li")).toHaveTextContent("-0.005813 → -0.006679");
});
