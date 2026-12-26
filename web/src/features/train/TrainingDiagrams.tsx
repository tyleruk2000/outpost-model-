import { useQuery } from "@tanstack/react-query";
import { useId, type ReactNode } from "react";
import { Link } from "react-router";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow } from "../../components/LearningFlow";
import { TableScroll } from "../../components/TableScroll";
import type { TokeniserInfo } from "../../api/types";
import { encodeQuery } from "../../api/tokeniserQueries";
import type { FormValues } from "./form";
import "./TrainingDiagrams.css";
import { partNumber } from "../../components/partNumbers";

interface DiagramProps {
  layers?: number | null;
  heads?: number | null;
  width?: number | null;
  context?: number | null;
  steps?: number | null;
  vocabSize?: number | null;
  values?: FormValues;
  /** The chosen tokeniser: a character one is asked for the real IDs of c and a. */
  tokeniser?: Pick<TokeniserInfo, "id" | "type"> | undefined;
}

/**
 * The chosen character tokeniser's own IDs for "c" and "a", read from the lab's
 * `/encode`; null for another kind of tokeniser, while it loads, on an error, or when
 * either letter is not in its vocabulary, so the diagram keeps its illustrative IDs.
 */
function useRealIds(tokeniser: DiagramProps["tokeniser"]): [number, number] | null {
  const character = tokeniser?.type === "char";
  const encoded = useQuery({ ...encodeQuery(tokeniser?.id ?? "", "ca"), enabled: character && !!tokeniser?.id });
  if (!character || !encoded.data || encoded.data.unknown.length > 0) return null;
  const [c, a] = encoded.data.tokens;
  return encoded.data.tokens.length === 2 && c?.text === "c" && a?.text === "a" ? [c.id, a.id] : null;
}

export function TrainingShapeFlow({ batch, context, width, vocabulary }: {
  batch: number | null; context: number | null; width: number | null; vocabulary: number | undefined;
}) {
  const input = batch === null || context === null ? null : `${formatCount(batch)} × ${formatCount(context)}`;
  return <LearningFlow label="What one practice batch will use" steps={[
    { label: "Token IDs", detail: batch === null || context === null ? "Input dimensions unavailable"
      : `${formatCount(batch)} windows × ${formatCount(context)} positions`, why: "Pick short stretches of the practice text, one token ID per position.", visual: "pieces" },
    { label: "Vectors", detail: input === null || width === null ? "Vector size unavailable"
      : `${input} vectors of ${formatCount(width)} numbers`, why: "Give each token a vector, a list of numbers, for the layers to combine.", visual: "layers" },
    { label: "Next-token scores", detail: input === null || vocabulary === undefined ? "Score dimensions unavailable"
      : `${input} × ${formatCount(vocabulary)} scores`, why: "At each position, check the guess against the actual next token.", visual: "scores" },
  ]} />;
}

function Stage({ title, example, children }: { title: string; example?: ReactNode; children: ReactNode }) {
  return <li><strong>{title}</strong>{example}<span>{children}</span></li>;
}

function ModelUses() {
  const label = "When the model’s weights change";
  return <TableScroll label={label}>
    <table className="data-table teaching-table">
      <caption>{label}</caption>
      <thead><tr><th scope="col">Use</th><th scope="col">Input</th><th scope="col">Result</th></tr></thead>
      <tbody>
        <tr><th scope="row">Training</th><td>Practice text and its actual next tokens</td>
          <td>Measures loss and adjusts the weights.</td></tr>
        <tr><th scope="row">Validation</th><td>Held-back text and its actual next tokens</td>
          <td>Measures loss. The weights stay fixed.</td></tr>
        <tr><th scope="row">Generation</th><td>Starting text and the tokens chosen so far</td>
          <td>Chooses another token. The weights stay fixed.</td></tr>
      </tbody>
    </table>
  </TableScroll>;
}

/** Numbers come from the form's validated fields. The character example is illustrative. */
export function TrainingDiagrams({ layers, heads, width, context, steps, vocabSize, values, tokeniser }: DiagramProps) {
  const heading = useId();
  const real = useRealIds(tokeniser);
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
      {real
        ? <Stage title="Token IDs" example={<samp>{real[0]} {real[1]}</samp>}>An ID tells the model which row to look up. Your chosen tokeniser numbers <b>c</b> as {real[0]} and <b>a</b> as {real[1]}, so a run with it looks up rows {real[0]} and {real[1]}.</Stage>
        : <Stage title="Token IDs" example={<samp>7 3</samp>}>An ID tells the model which row to look up. Here 7 stands for <b>c</b> and 3 for <b>a</b>. These IDs are examples.</Stage>}
      <Stage title="Vectors">Each ID’s row is a vector: a list of learned numbers the layers can combine. {positions ? "Add the position’s vector so the input also carries each letter’s place." : "The position vectors are switched off."} {width ? `Each vector is ${width} numbers long.` : "Width is the length of each vector."}</Stage>
      <Stage title="Layers" example={
        <span className="training-diagrams__stack">
          {layers ? Array.from({ length: layers }, (_, layer) => layer).filter(n => n <= 1 || n === layers - 1).map(n =>
            <span key={n}>{n === layers - 1 && layers > 3 && <span aria-label="intermediate layers">… </span>}<span>Layer {partNumber(n)}</span></span>,
          ) : <span>Transformer blocks</span>}
        </span>
      }>Attention lets the vector at <b>a</b> use information from <b>c</b>. Each layer can build on combinations made by the previous one.</Stage>
      <Stage title="Next-token scores">{vocabSize
        ? `The chosen vocabulary gives the model ${formatCount(vocabSize)} next-token scores at each position.`
        : "The model gives every token in its vocabulary a score. Choose a ready tokeniser to see the number of scores per position."}
        {" "}After <b>ca</b>, a higher score for <b>t</b> relative to the others gives it a larger chance.</Stage>
    </ol>
    <ModelUses />
    <details>
      <summary>Look inside one layer</summary>
      <div className="training-diagrams__detail">
        <p>A <b>layer</b> here is one whole stage, also called a transformer block. All the tokens pass through each layer. Each layer has its own weights, the numbers it learns during training.</p>
        <LearningFlow label="What happens to the vector for a" steps={[
          { visual: "split", label: "Attention mixes information", detail: `${heads ? (heads === 1 ? "One head works" : `${heads} heads work side by side`) : "Heads work side by side"} inside each layer. ${causal ? "At a each head can mix c and a." : "The causal mask is off, so later places in the input are visible too."}`, why: "The same letter can lead to different guesses depending on the letters around it." },
          { visual: "append", label: residual ? "Add the result" : "Replace the input", detail: residual ? "Add attention’s changes to the incoming vector. This direct route is a residual connection." : "Residual connections are off. Attention’s output replaces the incoming vector.", why: residual ? "The earlier numbers have a route forward alongside the new information." : "The next calculation now depends entirely on what attention passed on." },
          ...(mlp ? [
            { visual: "layers" as const, label: "Feed-forward (MLP)", detail: "Each neuron combines numbers within one vector. The same calculation runs at every place.", why: "Different combinations in a letter’s updated vector can now produce different changes." },
            { visual: "append" as const, label: residual ? "Add and pass on" : "Pass on the result", detail: residual ? "Add the MLP’s changes to the vector from attention." : "The MLP’s output replaces the vector from attention.", why: residual ? "The next stage can use both the information from attention and the changes made here." : "Only the MLP’s revised vector goes on to the next stage." },
          ] : []),
        ]} />
        {!mlp && <p>The feed-forward part is switched off. Attention finishes this layer.</p>}
        <p>{norm ? `Layer norm adjusts each vector before attention${mlp ? " and again before the MLP" : ""}. This gives the calculation a consistent starting scale even when the incoming numbers vary widely. A final norm does the same before scoring.` : "Layer norm is switched off, so the next calculations use the vectors at their existing scales."}</p>
        <p>Layers run one after another. Adding a layer adds weights and work to every pass. Compare loss on held-back text to see whether the extra layer helped. Context length sets how many tokens fit in one input{context ? ` (up to ${context} here)` : ""}.</p>
        <p>The width and the number of scores are fixed by the model settings and fitted vocabulary. The memory breakdown estimates how much space the model and training need.</p>
        <Link to="/guides/inspect-model-numbers#start-with-the-architecture-map">Read a saved model’s architecture map</Link>
      </div>
    </details>
    <details>
      <summary>Follow one training step</summary>
      <div className="training-diagrams__detail">
        <p>In <b>cat</b>, the next letter after <b>c</b> is <b>a</b>, and the next after <b>ca</b> is <b>t</b>. The text supplies the answers, called targets, so we can check each guess.</p>
        <p>A guess’s penalty is minus the natural logarithm of the chance it gave the target, written in <GlossaryTerm term="Nat">nats</GlossaryTerm>: a chance of 50% costs 0.69 nats and a chance of 1% costs 4.61.</p>
        <TableScroll label="Two possible guesses for the same target, t">
          <table className="data-table teaching-table training-diagrams__loss">
            <caption>Two possible guesses for the same target, t</caption>
            <thead><tr><th scope="col">Prediction</th><th scope="col">Chance</th><th scope="col">Penalty (nats)</th></tr></thead>
            <tbody>
              <tr><th scope="row">50% chance for t</th><td><meter min="0" max="100" value="50" aria-hidden="true" /></td><td className="data-table__num">0.69</td></tr>
              <tr><th scope="row">1% chance for t</th><td><meter min="0" max="100" value="1" aria-hidden="true" /></td><td className="data-table__num">4.61</td></tr>
            </tbody>
          </table>
        </TableScroll>
        <LearningFlow label="How guesses change the weights" steps={[
          { visual: "compare", label: "Measure loss", detail: "Average the penalties across a group of examples, called a batch.", why: "Giving the actual next tokens a higher chance makes this number smaller. Training aims to bring it down." },
          { visual: "inspect", label: "Find the gradients", detail: "Work backwards to find how sensitive the loss is to each weight.", why: "This indicates which way a small change in each weight would move the loss." },
          { visual: "adjust", label: "Update the weights", detail: "The optimiser uses the gradients and its history to adjust the weights.", why: "Those changes affect future guesses. One update counts as one training step." },
          { visual: "repeat", label: "Try the next batch", detail: `Make fresh guesses with the updated weights. ${steps ? `This run is set for ${steps} ${steps === 1 ? "step" : "steps"}.` : "The Steps setting counts these updates."}`, why: "Sampling more examples gives other parts of the text a chance to shape the weights." },
        ]} />
      </div>
    </details>
  </section>;
}
