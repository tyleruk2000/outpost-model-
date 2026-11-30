import { useId, type ReactNode } from "react";
import { LearningFlow } from "../../components/LearningFlow";
import type { FormValues } from "./form";
import "./TrainingDiagrams.css";

interface DiagramProps {
  layers?: number | null;
  heads?: number | null;
  width?: number | null;
  context?: number | null;
  steps?: number | null;
  values?: FormValues;
}

function Stage({ title, children }: { title: string; children: ReactNode }) {
  return <li><strong>{title}</strong>{children}</li>;
}

/** Numbers come from the form's validated fields. The character example is illustrative. */
export function TrainingDiagrams({ layers, heads, width, context, steps, values }: DiagramProps) {
  const heading = useId();
  const positions = values?.use_position !== "false";
  const residual = values?.use_residual !== "false";
  const mlp = values?.use_mlp !== "false";
  const norm = values?.use_layer_norm !== "false";
  const causal = values?.use_causal_mask !== "false";
  return <section className="training-diagrams" aria-labelledby={heading}>
    <h2 id={heading}>How a layer fits into a prediction</h2>
    <p>Suppose a character tokeniser reads <b>ca</b> in <b>cat</b>. Follow the two letters through the model to see how it makes a guess about the next one.</p>
    <ol className="training-diagrams__path" aria-label="From text to next-token scores" role="list">
      <Stage title="Text"><samp>c a</samp><span>Each letter is one token in this example.</span></Stage>
      <Stage title="Token IDs"><samp>7 3</samp><span>Example numbers for c and a. Each tokeniser has its own lookup table.</span></Stage>
      <Stage title="Vectors"><span>{positions ? "For each ID, add its list of numbers to the list for its place in the text." : "Look up a list of numbers for each ID. The position list is switched off."} {width ? `Here each list is ${width} numbers wide.` : "Width is the length of each list."}</span></Stage>
      <Stage title="Layers">
        <span className="training-diagrams__stack">
          {layers ? Array.from({ length: layers }, (_, i) => i + 1).filter(n => n <= 2 || n === layers).map(n =>
            <span key={n}>{n === layers && layers > 3 && <span aria-label="intermediate layers">… </span>}<span>Layer {n}</span></span>,
          ) : <span>Transformer blocks</span>}
        </span>
        <span>Each layer takes the previous lists and produces updated lists.</span>
      </Stage>
      <Stage title="Next-token scores"><span>At each place, the model gives every possible next token a score. After <b>ca</b>, a higher score for <b>t</b> gives it a larger share of the chance.</span></Stage>
    </ol>
    <p>A <b>layer</b> here is one whole stage, also called a transformer block. All the tokens pass through each layer. Each layer has its own weights, the numbers it learns during training.</p>
    <details>
      <summary>Look inside one layer</summary>
      <div className="training-diagrams__detail">
        <LearningFlow label="What happens to the list for a" steps={[
          { label: "Attention mixes information", detail: `${heads ? (heads === 1 ? "One head works" : `${heads} heads work side by side`) : "Heads work side by side"} inside each layer. Each head chooses how much to take from each visible place. ${causal ? "At a it can use c and a." : "The causal mask is off, so later places in the input are visible too."}` },
          { label: residual ? "Add the result" : "Replace the input", detail: residual ? "Keep the incoming list and add attention’s changes to it. This direct route is called a residual connection." : "Residual connections are off. The result from attention becomes the new list." },
          ...(mlp ? [
            { label: "Feed-forward (MLP)", detail: "Work on each list separately. Each neuron combines numbers within that list. The same calculation is used at every place." },
            { label: residual ? "Add and pass on" : "Pass on the result", detail: residual ? "Add the MLP’s changes to the list from attention. This is the layer’s output." : "The list produced by the MLP is the layer’s output." },
          ] : []),
        ]} />
        {!mlp && <p>The feed-forward part is switched off. Attention finishes this layer.</p>}
        <p>{norm ? `Layer norm adjusts the scale of each list before attention${mlp ? " and again before the MLP" : ""}. A final norm comes before the next-token scores.` : "Layer norm is switched off, including the final norm before the scores."}</p>
        <p>Layers run one after another. Adding a layer adds weights and work to every pass. Compare loss on held-back text to see whether the extra layer helped. Context length sets how many tokens fit in one input{context ? ` (up to ${context} here)` : ""}.</p>
      </div>
    </details>
    <details>
      <summary>Follow one training step</summary>
      <div className="training-diagrams__detail">
        <p>In <b>cat</b>, the next letter after <b>c</b> is <b>a</b>, and the next after <b>ca</b> is <b>t</b>. These actual next tokens are the answers, called targets.</p>
        <figure className="training-diagrams__loss">
          <figcaption>Two possible guesses for the same target, t</figcaption>
          <div><span>50% chance for t</span><meter min="0" max="100" value="50" aria-label="50 per cent chance for t" /><span>Smaller penalty (0.69)</span></div>
          <div><span>1% chance for t</span><meter min="0" max="100" value="1" aria-label="1 per cent chance for t" /><span>Larger penalty (4.61)</span></div>
        </figure>
        <LearningFlow label="How guesses change the weights" steps={[
          { label: "Measure loss", detail: "Score the chance given to the actual next token at every place. The average penalty across a group of examples (a batch) is its loss." },
          { label: "Find the gradients", detail: "Work backwards to calculate how sensitive this loss is to a tiny change in each weight." },
          { label: "Update the weights", detail: "The optimiser uses these gradients and its history to adjust the weights. This completes one training step." },
          { label: "Try the next batch", detail: `Make fresh guesses with the updated weights. ${steps ? `This run is set for ${steps} ${steps === 1 ? "step" : "steps"}.` : "The Steps setting counts these updates."}` },
        ]} />
      </div>
    </details>
  </section>;
}
