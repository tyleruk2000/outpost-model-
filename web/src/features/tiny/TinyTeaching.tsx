import { VisualReading } from "../../components/VisualReading";
import { normalisedCell, residualCell, projectionCalculation } from "./TinyOperations";
import { tokenText } from "./TinyVisualsNetwork";
import { pieceName } from "../learning/index.trainingExample";
import { rounded, roundedPair } from "./format";
import { formatPercent } from "../../components/format";
import type { Trace } from "./types";
import { partNumber } from "../../components/partNumbers";
import { GlossaryTerm } from "../../components/GlossaryTerm";

export const percentage = (value: number) => formatPercent(value, { digits: 2 });

/** A piece in words for the story's large text, where ␠ draws as two tiny letters: the same names as Training example. */
function pieceWords(vocabulary: string[], id: number) {
  const text = vocabulary[id];
  return text === undefined ? `ID ${id}` : pieceName({ id, text, kind: text === "\ufffd" ? "unknown" : "piece" });
}

export function LearningStory({ trace, position }: { trace: Trace; position: number }) {
  if (!trace.inputs || !trace.targets || !trace.forward) return <section className="tiny-example" aria-label="What happened in this learning step">
    <h4>{trace.step === 0 ? "A model exists before it has learned" : "A saved model, without a recorded lesson"}</h4>
    <p>{trace.step === 0 ? "No learning update has happened. The model already has its tables of numbers: most weights are random, biases are zero and normalisation scales are one. Your text has not yet changed them." : "These saved weights can make predictions. This checkpoint did not record the temporary calculations that changed them."}</p>
    <p>Open a captured update to see a real piece of training text and the numbers from its update.</p>
  </section>;
  const target = trace.targets[position]!;
  const positionLoss = trace.position_loss?.[position];
  const width = trace.forward.probabilities?.shape.at(-1) ?? 0;
  const before = trace.forward.probabilities?.values[position * width + target];
  const after = trace.after_probabilities?.values[position * (trace.after_probabilities.shape.at(-1) ?? 0) + target];
  const parameter = trace.parameters["tok_emb.weight"];
  const tokenRow = trace.inputs[position]!;
  const embeddingWidth = parameter?.shape.at(-1) ?? 0;
  const changed = parameter?.before?.findIndex((value, index) => Math.floor(index / embeddingWidth) === tokenRow && value !== parameter.after[index]) ?? -1;
  const choices = trace.forward.probabilities?.values.slice(position * width, (position + 1) * width) ?? [];
  const highest = choices.length ? choices.indexOf(Math.max(...choices)) : undefined;
  return <section className="tiny-example tiny-story" aria-label="What happened in this learning step">
    <h4>What did the model practise, and what changed?</h4>
    <p>We follow position {partNumber(position)}. The answer comes from the next token of the original text. Choose a different input position in Training example to follow that prediction.</p>
    <ol className="tiny-story-steps">
      <li><strong>1 · Read the text so far</strong><span>{trace.inputs.slice(0, position + 1).map((id, i) => <code key={i}>{pieceWords(trace.vocabulary ?? [], id)} </code>)}</span><small>Later tokens are hidden from this prediction.</small></li>
      <li><strong>2 · Expected next token</strong><span>{pieceWords(trace.vocabulary ?? [], target)}</span><small>Token ID {target}. This is the answer supplied by the dataset.</small></li>
      <li><strong>3 · Guess before learning</strong><span>{before === undefined ? "Not recorded" : percentage(before)}</span><small>Probability assigned to that correct next token. {highest !== undefined && <>Highest-scored token: {pieceWords(trace.vocabulary ?? [], highest)} ({percentage(choices[highest]!)}). This is a prediction ranking, not a sampled reply.</>}</small></li>
      <li><strong>4 · Measure the error</strong>
        <span>Position {partNumber(position)} loss {positionLoss === undefined ? "unavailable" : <>{rounded(positionLoss)} <GlossaryTerm term="Nat">nats</GlossaryTerm></>}</span>
        {trace.loss !== undefined && <span>Batch mean {rounded(trace.loss)} nats over all {trace.targets.length} input {trace.targets.length === 1 ? "position" : "positions"}</span>}
        {before !== undefined && before > 0 && <span>Check by hand: −ln({Number(before.toPrecision(4))}) ≈ {(-Math.log(before)).toFixed(3)}, minus the natural logarithm of the chance in step 3.</span>}
        <small>The loss grows when the model gives the expected token a smaller chance. The update uses the average over all input positions.</small>
      </li>
      <li><strong>5 · Adjust stored numbers</strong><span>{changed >= 0 ? <>{roundedPair(parameter!.before![changed]!, parameter!.after[changed]!).join(" → ")}</> : "Inspect Weights below"}</span><small>{changed >= 0 ? `Token-table row ${tokenRow}, column ${changed % embeddingWidth}: one weight for the selected input token. This cell is not the only reason predictions change.` : "No change was recorded in this input token’s embedding row. Other weights can still change."}</small></li>
      <li><strong>6 · Try the same text again</strong><span>{after === undefined ? "Not recorded" : percentage(after)}</span><small>Probability of the same correct answer after this update. A single answer can get worse even when the average improves.</small></li>
    </ol>
    <details className="tiny-detail"><summary>Which saved model does this evidence belong to?</summary><p>Before update: <code>{trace.source_revision ?? "Not recorded"}</code>. After update: <code>{trace.revision}</code>. Run: <code>{trace.run_id}</code>.</p></details>
    <p className="tiny-note">This is saved evidence from step {trace.step}. Selecting a token or replaying the evidence does not train the model again.</p>
  </section>;
}

const explanations: Record<string, [string, string, string]> = {
  token_embedding: ["Which stored numbers represent this text token?", "Use the token ID as a row number in the token table.", "Add position information so order is available."],
  position_embedding: ["Where is this token in the sequence?", "Look up the learned row for this position, independently of the token’s identity.", "Add it to the token embedding."],
  block_input: ["What enters the Transformer block?", "Add the token and position vectors, one number at a time.", "Normalise these numbers before calculating attention."],
  attention_input: ["What numbers will attention work with?", "Layer normalisation rescales each position’s vector using its mean, variance and learned scale and bias.", "Create queries, keys and values using three learned projections."],
  queries_keys_values: ["How can this token gather information from earlier tokens?", "Multiply this position’s normalised vector by learned weights to produce Query, Key and Value vectors.", "Compare a query with the allowed keys, then use the resulting proportions to mix their values."],
  weighted_values: ["What information did attention gather?", "Multiply each allowed position’s value vector by its attention proportion, then add the vectors.", "Project the mixture back into the block’s working vector."],
  attention_output: ["How does gathered information rejoin the model?", "A learned projection transforms the mixed values.", "Add this result to the vector that entered the block: a residual connection."],
  stream_after_attention: ["What has attention added?", "Add the attention output to the incoming vector, retaining a direct path for the earlier information.", "Normalise before the feed-forward network."],
  mlp_input: ["What enters the feed-forward network?", "Normalise the vector after attention.", "Expand it into more numerical features using learned weights."],
  mlp_pre_activation: ["How does the model create more features to work with?", "Multiply the input by an expansion matrix and add the bias. Each output is a weighted sum.", "Apply GELU, a nonlinear function, to each number."],
  mlp_activation: ["Why change each expanded number?", "GELU transforms each value nonlinearly. Without nonlinear operations, stacking linear projections would still be a single linear transformation.", "Use a second learned projection to return to the original width."],
  mlp_output: ["What does the feed-forward network return?", "Multiply the GELU outputs by learned weights and add the output bias.", "Add this result to the stream after attention."],
  block_output: ["What leaves this Transformer block?", "Add the feed-forward output to the vector saved after attention.", "The final normalisation prepares these numbers for prediction."],
  final_normalised_stream: ["What numbers are ready to make a prediction?", "Apply the final learned normalisation to the block’s output.", "Compare with the shared token table to score every possible next token."],
  logits: ["How does the model score possible next tokens?", "Take a weighted sum of the final vector for every vocabulary entry. These raw scores are logits, not probabilities.", "Softmax converts all scores into probabilities that sum to one."],
  probabilities: ["How likely is each next token according to this model?", "Softmax exponentiates scores after a numerical stabilisation, then divides each by their total.", "Training compares the correct token’s probability with its target. Generation chooses a token according to its sampling settings."],
  after_logits: ["Did the raw scores change after learning?", "Run the same input through the newly updated model and save its scores.", "Convert these scores into probabilities for the before-and-after comparison."],
  after_probabilities: ["Did the same answer become more likely?", "Run the same input after the update and convert its scores to probabilities.", "Compare with the pre-update probabilities; this check does not update weights."],
  attention: ["Which earlier tokens contribute to each position?", "Compare queries and keys, block future positions, then apply softmax across each row.", "Use these proportions to combine value vectors."],
  scaled_scores: ["How compatible are this query and each key?", "Take their dot product and divide by the square root of the head width.", "Mask future positions before converting scores into attention proportions."],
  excluded: ["Which positions must remain hidden?", "Mark future positions as blocked so the model cannot copy the answer from later text.", "The masked positions receive zero attention."],
};

export function ActivationLesson({ trace, name, position, column }: { trace: Trace; name: string; position: number; column: number }) {
  const explanation = explanations[name];
  const tensor = trace.forward?.[name] ?? (name === "after_logits" ? trace.after_logits : name === "after_probabilities" ? trace.after_probabilities : undefined);
  const calculation = projectionCalculation(trace, name, position, column);
  if (!explanation || !tensor) return null;
  const width = tensor.shape.at(-1)!;
  const residual = residualCell(trace,name,position,column), norm = normalisedCell(trace,name,position,column);
  const isChance = ["attention","after_probabilities","probabilities"].includes(name), isMask = name === "excluded";
  const isKey = isMask || name === "scaled_scores" || name === "attention";
  const isCandidate = ["logits","after_logits","probabilities","after_probabilities"].includes(name);
  const at = tensor.values[position*width+column];
  const mean = tensor.values.reduce((sum,x) => sum+Number(x),0)/tensor.values.length;
  const feature = name === "queries_keys_values" ? `${["query","key","value"][Math.floor(column/(width/3))]} feature ${column % (width/3)}`
    : isKey ? `key position ${partNumber(column)}` : isCandidate ? `candidate ${tokenText(trace.vocabulary ?? [],column)}, ID ${column}` : `feature ${column}`;
  return <section className="tiny-array-lesson" aria-label="What this array does">
    <h5>{explanation[0]}</h5>
    <VisualReading what={<>{explanation[1]} The highlighted row follows {tokenText(trace.vocabulary ?? [],trace.inputs?.[position] ?? -1)} at position {partNumber(position)}.</>}
      how={<>Each row is one input position. Each column is {isKey ? "a key position" : isCandidate ? "a vocabulary entry" : "one numerical feature"}.
        {isMask ? " A true cell marks an excluded key." : isChance ? " A stronger shade means a larger share on a scale from 0 to 1." : " The two colours distinguish negative and positive values. A stronger shade means a larger distance from zero on this array’s scale."}</>}
      why={explanation[2]} notice={<>The selected {feature} has value {String(at)}. Across all {tensor.values.length} cells,
        the minimum is {String(Math.min(...tensor.values))}, maximum {String(Math.max(...tensor.values))} and mean {String(mean)}.</>}
      source={<>Tiny run {trace.run_id}, update {trace.step}. {name.startsWith("after_") ? "Evaluation after the update" : "Recorded training forward pass before the update"}.
        Weights revision <code>{(name.startsWith("after_") ? trace.revision : trace.source_revision) ?? "unavailable"}</code>. Full shape {tensor.shape.join(" × ")}.</>}
      limits="One cell describes this operation on this text. Other features and later operations also affect the prediction." />
    <dl className="tiny-meaning-grid">
      <div><dt>Rows follow your text</dt><dd>One example · {trace.inputs?.length ?? "unknown"} token positions. Selected: position {partNumber(position)}, {tokenText(trace.vocabulary ?? [], trace.inputs?.[position] ?? -1)}.</dd></div>
      <div><dt>Columns are numbers</dt><dd>{width} numbers per row. {name === "queries_keys_values" ? `Query: columns 0–${width / 3 - 1}; Key: ${width / 3}–${2 * width / 3 - 1}; Value: ${2 * width / 3}–${width - 1}.` : "Coordinates start at zero."}</dd></div>
      <div><dt>What happens next?</dt><dd>{explanation[2]}</dd></div>
      <div><dt>Does this change the model?</dt><dd>No. These are temporary calculations for this input, called activations. Training later updates the stored weights. Inference uses weights without changing them.</dd></div>
    </dl>
    <p className="tiny-note">For signed heatmaps, blue means negative and red positive; neither means good or bad. Each square is one number, not a word or fact.</p>
    {residual && <p>At feature {column} the saved <code>{residual.sources[0]}</code> value {residual.left} plus
      the <code>{residual.sources[1]}</code> value {residual.right} gives {residual.sum}. Recorded sum {residual.recorded}. The browser sum can differ by float32 rounding.</p>}
    {norm && <details className="tiny-detail"><summary>Work through this normalisation</summary>
      <p>The input row is [{norm.row.join(", ")}]. Its {norm.row.length} features have mean {norm.mean} and variance {norm.variance}.
        Variance divides the sum of the squared deviations by all {norm.row.length} features in this row.</p>
      <p>Subtract the mean from {norm.row[column]} to get {norm.centred}. Divide by √({norm.variance} + {norm.epsilon}),
        multiply by the learned scale {norm.scale} and add the bias {norm.bias}. Reconstructed {norm.result}. Native float32 result {norm.recorded}.</p></details>}
    {calculation && <details className="tiny-detail"><summary>How this selected number was made</summary>
      <p>Position {partNumber(position)}, output column {column}: multiply each input number by the corresponding saved weight, add the products, then add the bias.</p>
      <div className="tiny-scroll" tabIndex={0} role="region" aria-label="Projection operands"><table aria-label="Selected projection calculation">
        <thead><tr><th>Input column</th><th>Input value</th><th>Weight before update</th><th>Product</th></tr></thead>
        <tbody>{calculation.values.map((value, index) => <tr key={index}><th>{index}</th><td>{value}</td><td>{calculation.weights[index]}</td><td>{calculation.products[index]}</td></tr>)}</tbody>
      </table></div>
      <p>Sum of products + bias {calculation.bias} = <strong>{calculation.sum}</strong>. Recorded output: <strong>{calculation.recorded}</strong>.</p>
      <p className="tiny-note">Reconstructed in your browser from captured pre-update operands. Tiny differences can come from float32 rounding. Weights: <code>{calculation.parameterName}.weight</code>; input: <code>{calculation.inputName}</code>.</p>
    </details>}
  </section>;
}
