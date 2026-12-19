import { useId } from "react";
import { GlossedText } from "./GlossedText";
import { FIRST_USE_TERMS } from "../content/firstUseTerms";
import { Link } from "react-router";
import { learningSteps, type LearningStep, type LearningTopic } from "../content/learning";
import "./LearningGuide.css";
import { LearningFlow, type FlowStep } from "./LearningFlow";
import { firstActions, introductions, learningFlows } from "../content/learningFlows";
import { guideForScreen } from "../features/guides/guideSlugs";

const guideLabels = {
  datasets: "Read how to prepare your first dataset",
  tokenisers: "Read how to make and try a tokeniser",
  train: "Read how to set up your first run",
  runs: "Read how to compare saved steps and runs",
  explore: "Read how to explore one checkpoint",
  chat: "Read how Chat generates a reply",
  map: "Read the application stack guide",
  patterns: "Read the engineering patterns guide",
  downloads: "Read the downloads and tasks guide",
  storage: "Read the storage and training time guide",
  resources: "Read about the tools by topic",
} satisfies Record<Exclude<LearningTopic, "settings">, string>;

const compactLabels: Partial<Record<LearningTopic, string>> = {
  downloads: "How downloads and preparation fit together",
  storage: "How saved steps use disk space",
  settings: "How other programs use the chat API",
  resources: "How to choose a tool for an experiment",
};

/** Core lessons stay visible; support-page background opens beside the useful controls. */

/** Every first-use word, linked where it first appears in a guide's lines. */
const GUIDE_TERMS = FIRST_USE_TERMS.flatMap(({ term, words }) => words.map(word => [word, term] as const));

export function LearningGuide({ topic }: { topic: LearningTopic }) {
  const guide: LearningStep = learningSteps[topic];
  const title = useId();
  const flow: readonly FlowStep[] | undefined = (learningFlows as Partial<Record<LearningTopic, readonly FlowStep[]>>)[topic];
  const overview = <div className="learning-guide__overview">
    <div className="learning-guide__intro">
      <h2 id={title}>{guide.title}</h2>
      <p><GlossedText text={introductions[topic] ?? guide.what} terms={GUIDE_TERMS} /></p>
    </div>
    {flow && <LearningFlow label="Follow the steps" steps={flow} />}
  </div>;
  const action = <p className="learning-guide__action"><strong>Try this first.</strong> <GlossedText text={firstActions[topic]} terms={GUIDE_TERMS} /></p>;
  const example = <div className="learning-guide__detail">
    {guide.why && <><p>{guide.what}</p><p><strong>Why this step matters.</strong> {guide.why}</p></>}
    <p><strong>For example.</strong> {guide.example}</p>
    <p><strong>Try the experiment.</strong> {guide.try}</p>
    <p><strong>What the result means.</strong> {guide.notice}</p>
    <p><strong>In a real project.</strong> {guide.real}</p>
  </div>;
  const links = <>
    <Link to="/learn">Start from zero: the learning path</Link>
    {topic !== "settings" && <Link to={guideForScreen[topic]}>{guideLabels[topic]}</Link>}
  </>;
  const compactLabel = compactLabels[topic];
  if (compactLabel) return <details className="learning-guide learning-guide--compact">
    <summary>{compactLabel}</summary>
    <div className="learning-guide__expanded">
      {overview}
      {action}
      {example}
      <div className="learning-guide__footer">{links}</div>
    </div>
  </details>;

  return <section className="learning-guide" aria-labelledby={title}>
    {overview}
    {action}
    <div className="learning-guide__footer">
      <details>
        <summary>Worked example and full explanation</summary>
        {example}
      </details>
      {links}
    </div>
  </section>;
}
