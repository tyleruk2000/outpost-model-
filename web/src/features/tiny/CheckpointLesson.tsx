import { Link } from "react-router";
import { LearningStory } from "./TinyTeaching";
import type { Trace } from "./types";

// These are explanations of operations, never substitute activations for a save.
const readings = [
  ["Text stays in the dataset", "Training reads a short window of that text. The following piece supplies each expected answer. This checkpoint saves the model, not a recording of the window used in an earlier update."],
  ["Turn text into addresses", "A tokeniser splits text into pieces and gives each piece an ID. The ID locates a row in the model’s token table; the number itself does not express meaning."],
  ["Keep the dictionary fixed", "The vocabulary defines which text piece each ID names. Training changes the model’s weights, not that dictionary. Changing the dictionary requires a compatible new model."],
  ["Look up a list of numbers", "Each token ID selects one row of the saved token table. That row is an embedding: numbers the network can calculate with. The weights already exist before training, but no particular input row has been selected in this save."],
  ["Tell positions apart", "The position table supplies another row of numbers. Adding it to the token row lets the same piece enter the model differently at different positions."],
  ["Connect the operations", "Token and position numbers enter a transformer block. Attention mixes information across positions; a feed-forward network transforms each position. The output scores possible next pieces."],
  ["Mix information from earlier pieces", "Attention calculates how much of each allowed position’s value vector to mix. Its proportions depend on the input, so a table of saved weights alone cannot supply an attention heatmap."],
  ["Make queries, keys and values", "Learned projections turn each position’s current numbers into three lists. Queries and keys form matching scores; values supply the numbers to mix. These lists are temporary results, not extra stored weights."],
  ["Hide future answers", "The causal mask blocks later positions before the attention scores become proportions. That prevents the model using a future input piece to answer a next-piece training question."],
  ["Expand, transform and project back", "The first projection makes a wider list of numbers. GELU transforms each number nonlinearly; the second projection returns to the original width. Combining these operations lets the model learn more than one linear transformation. The graph shows the saved connections now; input-dependent values require a recorded calculation."],
  ["Keep an earlier path", "A residual connection adds the earlier representation to the output of an operation. It preserves a direct path through the block rather than replacing all the incoming information."],
  ["Control the scale of each row", "Layer normalisation centres and scales a position’s numbers, then applies learned scale and bias. The scale and bias are saved; the row being normalised depends on the input."],
  ["Score every possible next piece", "The final representation is compared with the output weights to produce one score per vocabulary entry. These scores are called logits; they are not probabilities yet."],
  ["Turn scores into chances", "Softmax turns the scores into non-negative probabilities that sum to one. They describe the model’s next-piece predictions, not whether an answer is factually correct."],
  ["Measure a prediction against its answer", "The next piece in the training text supplies the target. Cross-entropy gives a larger penalty when that target gets a smaller probability. There is no target-specific loss to show until a particular example has been processed."],
  ["Work backwards from the error", "Backpropagation calculates how the loss responds to each trainable number. It uses the operations from the forward calculation; saved weights alone do not retain that calculation."],
  ["Read a gradient", "A gradient describes the local effect of increasing one weight on the loss. It is different from the weight and from the eventual update. A checkpoint without a capture does not retain these gradients."],
  ["Adjust stored weights", "The AdamW optimiser combines gradients, running averages and a learning rate to update the weights. A checkpoint can retain the weights and optimiser state, but it does not prove the exact before-and-after calculation unless that update was recorded."],
  ["Repeat with more examples", "Each update uses a batch of text and changes the weights. Compare saved states to measure changes; a larger step number alone does not prove better predictions."],
  ["Use the model to generate", "Inference processes input with fixed weights. A chosen next piece is appended and the model predicts again. It needs an actual prompt; opening a checkpoint does not run inference or change its weights."],
] as const;

export function CheckpointLesson({trace, chapter}: {trace:Trace; chapter:number}) {
  const [title, explanation] = readings[chapter]!;
  return <>
    <h5>{title}</h5><p>{explanation}</p>
    <p><strong>The lesson is available; the missing part is the recorded example.</strong> This save contains weights at step {trace.step}.
      No sentence-specific activations, attention or gradients are being invented. You can inspect the saved weights now; open a captured step to follow its actual input and calculations.</p>
    {chapter===0 && trace.step===0 && <LearningStory trace={trace} position={0}/>}
    <p><Link to="/guides/tiny-laboratory">Read the Tiny laboratory guide</Link></p>
  </>;
}
