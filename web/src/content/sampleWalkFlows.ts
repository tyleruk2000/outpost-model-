import type { FlowStep } from "../components/LearningFlow";
import walk from "./sampleWalk.json";

/**
 * The learning path's worked examples: one phrase of the built-in sample on its way through
 * the lab, with the course's 300-piece byte-pair tokeniser and the Train screen's Tiny preset.
 * Every number comes from `sampleWalk.json`, which `server/tests/test_sample_walk.py`
 * recomputes with the lab's own code. They are fixed illustrations, not measurements of the
 * learner's lab, and the figure says so.
 */
const count = (value: number) => value.toLocaleString("en-GB");
const { split, tiny, tokeniser } = walk;
const vocab = tokeniser.vocab_size;
const piece = (text: string) => text === " " ? "space" : `“${text}”`;
const pieces = walk.pieces;
const phrasePieces = pieces.map(entry => piece(entry.text)).join(" ");
const byText = (text: string) => pieces.find(entry => entry.text === text)!;
// "Being" is the pieces before the first space; " ready" is the space and every piece after it.
const firstSpace = pieces.findIndex(entry => entry.text === " ");
const being = pieces.slice(0, firstSpace);
const ready = pieces.slice(firstSpace);
const re = byText("re");
const equalChance = (100 / vocab).toFixed(2);
const heads = tiny.n_embd / tiny.n_head;

const step = (visual: NonNullable<FlowStep["visual"]>, label: string, detail: string): FlowStep => ({ visual, label, detail, why: "" });

export const SAMPLE_WALK_LABEL = `Worked example from the built-in sample: “${walk.phrase}”, an illustration, not a measurement of your lab`;

export const sampleWalkFlows: Record<string, FlowStep[]> = {
  "data-training-and-validation": [
    step("text", "Built-in sample", `${count(split.train_characters + split.val_characters)} characters of prepared text`),
    step("split", "Split", `The last tenth is held back: ${count(split.train_characters)} characters for practice, ${count(split.val_characters)} characters kept back`),
    step("pieces", "Tokenise", `With the course’s ${count(vocab)}-piece tokeniser: ${count(split.train_tokens)} tokens to practise on, ${count(split.val_tokens)} tokens to check with`),
    step("compare", "Train and check", `Updates use only the ${count(split.train_tokens)} tokens; validation scores the ${count(split.val_tokens)} without changing any weight`),
  ],
  embeddings: [
    step("pieces", "Token ID", `${piece(re.text)} in “${walk.phrase}” is ID ${re.id} of ${count(vocab)}`),
    step("lookup", "Token table", `A Tiny model’s table: ${count(vocab)} rows × ${tiny.n_embd} columns`),
    step("scores", "Vector", `Row ${re.id}: ${tiny.n_embd} numbers, random at the start and adjusted by training`),
    step("layers", "Model layers", `The ${tiny.n_embd} numbers go into the first of ${tiny.n_layer} blocks`),
  ],
  "attention-and-the-transformer": [
    step("scores", "Token vectors", `“${walk.phrase}” is ${pieces.length} pieces (${phrasePieces}): ${pieces.length} vectors of ${tiny.n_embd} numbers`),
    step("lookup", "Attention", `${piece(pieces.at(-1)!.text)} at position ${pieces.length - 1} draws on positions 0 to ${pieces.length - 1}; ${piece(pieces[0]!.text)} at position 0 only on itself. ${tiny.n_head} heads of ${heads} numbers each`),
    step("layers", "Feed-forward", `Each position on its own: ${tiny.n_embd} → ${tiny.mlp_width} → ${tiny.n_embd} numbers`),
    step("append", "Residual addition", `The result is added to the position’s ${tiny.n_embd}-number running vector; ${tiny.n_layer} blocks repeat this`),
  ],
  "loss-and-evaluation": [
    step("scores", "Prediction", `If all ${count(vocab)} pieces had the same chance: 1/${count(vocab)} = ${equalChance}% each`),
    step("text", "Known answer", `After “${being.map(entry => entry.text).join("")}” the text has a space, ID ${pieces[firstSpace]!.id}`),
    step("compare", "Loss", `−ln(1/${count(vocab)}) = ${walk.equal_chance_loss} nats`),
    step("inspect", "Compare", `A run whose validation loss is below ${walk.equal_chance_loss} nats does better than equal chances on held-back text`),
  ],
  "backpropagation-and-training": [
    step("layers", "Forward pass", `A Tiny model reads windows of up to ${tiny.block_size} pieces and scores ${count(vocab)} pieces at each position`),
    step("compare", "Loss", `One number for the batch: ${walk.equal_chance_loss} nats if every chance were equal`),
    step("repeat", "Backward pass", `One gradient per weight: ${count(tiny.parameters)} gradients for ${count(tiny.parameters)} weights`),
    step("adjust", "Optimiser", `AdamW scales each change by the learning rate: ${tiny.learning_rate} at the Tiny preset’s peak`),
  ],
  "cpus-gpus-and-memory": [
    step("layers", "Model", `A Tiny model on the ${count(vocab)}-piece vocabulary: ${count(tiny.parameters)} weights`),
    step("save", "Weights", `${count(tiny.weight_bytes)} bytes as 4-byte numbers: the least a saved copy holds`),
    step("lookup", "Training memory", `Each weight also needs a gradient and AdamW’s two running averages: ${count(3 * tiny.weight_bytes)} bytes more, before the calculation’s own values`),
    step("record", "Your run", "The run page shows your own run’s measured time per step"),
  ],
  "inference-and-generation": [
    step("text", "Prompt", `“${being.map(entry => entry.text).join("")}” becomes IDs ${being.map(entry => entry.id).join(", ")}`),
    step("layers", "Saved model", `Scores all ${count(vocab)} pieces for the next position`),
    step("scores", "Choose", "Greedy takes the highest score; sampling draws by chance"),
    step("append", "Continue", `The chosen ID joins the input: ${being.length + 1} IDs. A Tiny model reads at most the last ${tiny.block_size}`),
  ],
  "fine-tuning-a-saved-model": [
    step("save", "Saved model", `Copy its ${count(tiny.parameters)} weights (a Tiny model on the sample’s tokeniser)`),
    step("text", "New text", `Same ${count(vocab)}-piece tokeniser: “${ready.map(entry => entry.text).join("")}” is still IDs ${ready.map(entry => entry.id).join(", ")}`),
    step("adjust", "More training", "The same loss and AdamW update the copy; the original run’s files stay as they are"),
    step("compare", "Before and after", "Score the same held-back text at the copy’s step 0 and a later step"),
  ],
};
