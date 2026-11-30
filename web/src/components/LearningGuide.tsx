import { useId } from "react";
import { Link } from "react-router";
import { learningSteps, type LearningStep, type LearningTopic } from "../content/learning";
import "./LearningGuide.css";
import { LearningFlow } from "./LearningFlow";
import { learningFlows } from "../content/learningFlows";
import { guideForScreen } from "../features/guides/guideSlugs";

const guideLabels = {
  datasets: "Read how to prepare your first dataset",
  tokenisers: "Read how to make and try a tokeniser",
  train: "Read how to set up your first run",
  runs: "Read how to compare saved steps and runs",
  explore: "Read how to explore one checkpoint",
  chat: "Read how Chat generates a reply",
  map: "Read the application stack guide",
  downloads: "Read the downloads and tasks guide",
  storage: "Read the storage and training time guide",
  resources: "Read about the tools by topic",
} satisfies Record<Exclude<LearningTopic, "settings">, string>;

/** Orientation stays visible; optional depth does not bury the playground controls. */
export function LearningGuide({ topic }: { topic: LearningTopic }) {
  const guide: LearningStep = learningSteps[topic];
  const title = useId();
  const explanation = <>
    <p><strong>For example.</strong> {guide.example}</p>
    {learningFlows[topic] && <LearningFlow label="Follow the steps" steps={learningFlows[topic]} />}
    <p><strong>Try this first.</strong> {guide.try}</p>
    <details>
      <summary>What to look for, and how this fits a real project</summary>
      <p><strong>What the result means.</strong> {guide.notice}</p>
      <p><strong>In a real project.</strong> {guide.real}</p>
    </details>
    <Link to="/learn">Start from zero: the learning path</Link>
  </>;
  return <section className="learning-guide" aria-labelledby={title}>
    <h2 id={title}>{guide.title}</h2>
    <p>{guide.what}</p>
    {guide.why && <p><strong>Why this step matters.</strong> {guide.why}</p>}
    {topic === "chat" ? <details>
      <summary>Understand the steps, try an experiment and connect it to a real app</summary>
      <div className="learning-guide__detail">{explanation}</div>
    </details> : explanation}
    {topic === "settings" ? null : <Link to={guideForScreen[topic]}>{guideLabels[topic]}</Link>}
  </section>;
}
