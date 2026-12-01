import { useId, type ReactNode } from "react";
import { Link } from "react-router";
import { formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import type { FormValues } from "./form";
import "./TrainingDiagrams.css";

interface DiagramProps {
  layers?: number | null;
  heads?: number | null;
  width?: number | null;
  context?: number | null;
  steps?: number | null;
  vocabSize?: number | null;
  values?: FormValues;
}

function Stage({ title, example, children }: { title: string; example?: ReactNode; children: ReactNode }) {
  return <li><strong>{title}</strong>{example}<span>{children}</span></li>;
}

/** Numbers come from the form's validated fields. The character example is illustrative. */
export function TrainingDiagrams({ layers, heads, width, context, steps, vocabSize, values }: DiagramProps) {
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
      <Stage title="Text" example={<samp>c a</samp>}>The letters so far give the model an example to continue. Here each letter is one token.</Stage>
      <Stage title="Token IDs" example={<samp>7 3</samp>}>An ID tells the model which row to look up. Here 7 stands for <b>c</b> and 3 for <b>a</b>. These IDs are examples.</Stage>
      <Stage title="Vectors">Each row is a list of learned numbers the layers can combine. {positions ? "Add the position’s list so the input also carries each letter’s place." : "The position list is switched off."} {width ? `Each list is ${width} numbers wide.` : "Width is the length of each list."}</Stage>
      <Stage title="Layers" example={
        <span className="training-diagrams__stack">
          {layers ? Array.from({ length: layers }, (_, i) => i + 1).filter(n => n <= 2 || n === layers).map(n =>
            <span key={n}>{n === layers && layers > 3 && <span aria-label="intermediate layers">… </span>}<span>Layer {n}</span></span>,
          ) : <span>Transformer blocks</span>}
        </span>
      }>Attention lets the list at <b>a</b> use information from <b>c</b>. Each layer can build on combinations made by the previous one.</Stage>
      <Stage title="Next-token scores">{vocabSize
        ? `The chosen vocabulary gives the model ${formatCount(vocabSize)} next-token scores at each position.`
        : "The model gives every token in its vocabulary a score. Choose a ready tokeniser to see the number of scores per position."}
        {" "}After <b>ca</b>, a higher score for <b>t</b> relative to the others gives it a larger chance.</Stage>
    </ol>
    <p>A <b>layer</b> here is one whole stage, also called a transformer block. All the tokens pass through each layer. Each layer has its own weights, the numbers it learns during training.</p>
    <details>
      <summary>Look inside one layer</summary>
      <div className="training-diagrams__detail">
        <LearningFlow label="What happens to the list for a" steps={[
          { label: "Attention mixes information", detail: `${heads ? (heads === 1 ? "One head works" : `${heads} heads work side by side`) : "Heads work side by side"} inside each layer. ${causal ? "At a each head can mix c and a." : "The causal mask is off, so later places in the input are visible too."}`, why: "The same letter can lead to different guesses depending on the letters around it." },
          { label: residual ? "Add the result" : "Replace the input", detail: residual ? "Add attention’s changes to the incoming list. This direct route is a residual connection." : "Residual connections are off. Attention’s output replaces the incoming list.", why: residual ? "The earlier numbers have a route forward alongside the new information." : "The next calculation now depends entirely on what attention passed on." },
          ...(mlp ? [
            { label: "Feed-forward (MLP)", detail: "Each neuron combines numbers within one list. The same calculation runs at every place.", why: "Different combinations in a letter’s updated list can now produce different changes." },
            { label: residual ? "Add and pass on" : "Pass on the result", detail: residual ? "Add the MLP’s changes to the list from attention." : "The MLP’s output replaces the list from attention.", why: residual ? "The next stage can use both the information from attention and the changes made here." : "Only the MLP’s revised list goes on to the next stage." },
          ] : []),
        ]} />
        {!mlp && <p>The feed-forward part is switched off. Attention finishes this layer.</p>}
        <p>{norm ? `Layer norm adjusts each list before attention${mlp ? " and again before the MLP" : ""}. This gives the calculation a consistent starting scale even when the incoming numbers vary widely. A final norm does the same before scoring.` : "Layer norm is switched off, so the next calculations use the lists at their existing scales."}</p>
        <p>Layers run one after another. Adding a layer adds weights and work to every pass. Compare loss on held-back text to see whether the extra layer helped. Context length sets how many tokens fit in one input{context ? ` (up to ${context} here)` : ""}.</p>
        <p>The width and the number of scores are fixed by the model settings and fitted vocabulary. The memory breakdown estimates how much space the model and training need.</p>
        <Link to="/guides/inspect-model-numbers#start-with-the-architecture-map">Read a saved model’s architecture map</Link>
      </div>
    </details>
    <details>
      <summary>Follow one training step</summary>
      <div className="training-diagrams__detail">
        <p>In <b>cat</b>, the next letter after <b>c</b> is <b>a</b>, and the next after <b>ca</b> is <b>t</b>. The text supplies the answers, called targets, so we can check each guess.</p>
        <figure className="training-diagrams__loss">
          <figcaption>Two possible guesses for the same target, t</figcaption>
          <div><span>50% chance for t</span><meter min="0" max="100" value="50" aria-label="50 per cent chance for t" /><span>Smaller penalty (0.69)</span></div>
          <div><span>1% chance for t</span><meter min="0" max="100" value="1" aria-label="1 per cent chance for t" /><span>Larger penalty (4.61)</span></div>
        </figure>
        <LearningFlow label="How guesses change the weights" steps={[
          { label: "Measure loss", detail: "Average the penalties across a group of examples, called a batch.", why: "Giving the actual next tokens a higher chance makes this number smaller. Training aims to bring it down." },
          { label: "Find the gradients", detail: "Work backwards to find how sensitive the loss is to each weight.", why: "This indicates which way a small change in each weight would move the loss." },
          { label: "Update the weights", detail: "The optimiser uses the gradients and its history to adjust the weights.", why: "Those changes affect future guesses. One update counts as one training step." },
          { label: "Try the next batch", detail: `Make fresh guesses with the updated weights. ${steps ? `This run is set for ${steps} ${steps === 1 ? "step" : "steps"}.` : "The Steps setting counts these updates."}`, why: "Sampling more examples gives other parts of the text a chance to shape the weights." },
        ]} />
      </div>
    </details>
  </section>;
}
