/** One stage of the model on the Explore screen: its heading, what it shows, and its teaching text. */

import { type ReactNode, useId } from "react";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossedText } from "../../components/GlossedText";
import type { InspectResult } from "../../api/types";
import type { ExplainTopic } from "../../content/explain";
import type { PromptInputs } from "./queries";
import type { Section } from "./state";

/** What every panel is given: the prompt it is about, its tokens and the chosen one. */
export interface StageProps {
  inputs: PromptInputs;
  /** The chosen token's index. */
  position: number;
  /** The prompt's tokens and the model's shape. */
  result: InspectResult;
  onSelectPosition: (position: number) => void;
}

export function sectionId(section: Section): string {
  return `explore-${section}`;
}

export interface PanelProps {
  section: Section;
  title: string;
  /** What the panel shows, in a sentence. */
  lede: ReactNode;
  topics: ExplainTopic[];
  children: ReactNode;
}

/** Words in the first-look lines, linked to the glossary where each first appears. */
const FIRST_LOOK_TERMS = [
  ["Temperature", "Temperature"], ["Top-k", "Top-k"], ["token", "Token"], ["attention head", "Attention heads"],
  ["feed-forward", "Feed-forward layer"], ["embedding", "Embedding"], ["vector", "Vector"], ["logit", "Logit"], ["softmax", "Softmax"],
] as const;

const FIRST_LOOK: Record<Section, string> = {
  tokens: "A token is a piece of text; its ID is its vocabulary number, not a score. Try selecting a different piece in the prompt strip to follow that position through the panels.",
  embeddings: "An embedding is a learned list of numbers for a token; position embeddings, when enabled, add information about where it occurs. Select two tokens and compare their vectors. Nearby vectors need not mean the same thing.",
  attention: "An attention head mixes information from positions the selected token can read. Select an earlier prompt token and compare which positions receive weight. A high weight is not proof of understanding or the whole cause of a prediction.",
  layers: "A layer is a processing stage. Each stage updates the stream. With residual connections on it adds its output, and with them off it replaces the previous vector. Select a different prompt token and compare the guesses after each stage; intermediate guesses are a diagnostic, not separate generated answers.",
  neurons: "A neuron is one numbered calculation inside a layer’s feed-forward part. Select a neuron to inspect passages where its value is large. Repeated patterns suggest an experiment, not proof it represents one human concept.",
  odds: "These probabilities describe the model’s next-token choices, not whether a sentence is true. Change Temperature and watch the distribution spread or concentrate; Top-k keeps only the leading k candidates (0 keeps all).",
  attribution: "Attribution breaks a token’s score into contributions from model parts. Switch off a part and compare the changed odds with the whole model. This tests an effect for this prompt, not a universal explanation of the part.",
  surprise: "Surprise measures how little probability the model gave the next token that actually appears. Try your own text and inspect a high-surprise token. High surprise can mean unfamiliar spelling or phrasing; it does not mean the text is false.",
  walkthrough: "A forward pass is the sequence of calculations from input tokens to next-token scores. Follow the stages in order, then open one calculation to connect its input numbers with its output. No weights are trained here.",
  step: "Generation repeats one next-token prediction at a time. Press Next token, inspect its alternatives, then choose another candidate to branch the text. A generation step writes a token; a training step changes weights.",
  compare: "A checkpoint is a saved version of a model. Choose a second checkpoint and compare its predictions for the same prompt. Keep the tokeniser and prompt the same when testing the effect of more training.",
};

export function Panel({ section, title, lede, topics, children }: PanelProps) {
  const headingId = useId();
  return (
    <section id={sectionId(section)} className="explore-panel" aria-labelledby={headingId} data-section={section} tabIndex={-1}>
      <header className="explore-panel__header">
        <h2 className="explore-panel__title" id={headingId}>
          {title}
        </h2>
        <p className="explore-panel__lede"><GlossedText text={FIRST_LOOK[section]} terms={FIRST_LOOK_TERMS} /></p>
        <p className="explore-panel__lede">{lede}</p>
      </header>
      <div className="explore-panel__body">{children}</div>
      <div className="explain-pair">
        {topics.map((topic) => (
          <ExplainPanel key={topic} topic={topic} />
        ))}
      </div>
    </section>
  );
}
