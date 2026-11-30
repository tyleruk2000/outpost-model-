import { useId } from "react";
import { Link } from "react-router";
import { learningSteps, type LearningStep, type LearningTopic } from "../content/learning";
import "./LearningGuide.css";
import { LearningFlow } from "./LearningFlow";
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
  downloads: "Read the downloads and tasks guide",
  storage: "Read the storage and training time guide",
  resources: "Read about the tools by topic",
} satisfies Record<Exclude<LearningTopic, "settings">, string>;

/** Orientation stays visible; optional depth does not bury the playground controls. */
export function LearningGuide({ topic }: { topic: LearningTopic }) {
  const guide: LearningStep = learningSteps[topic];
  const title = useId();
  return <section className="learning-guide" aria-labelledby={title}>
    <div className="learning-guide__overview">
      <div className="learning-guide__intro">
        <h2 id={title}>{guide.title}</h2>
        <p>{introductions[topic] ?? guide.what}</p>
      </div>
      <LearningFlow label="Follow the steps" steps={learningFlows[topic]} />
    </div>
    <p className="learning-guide__action"><strong>Try this first.</strong> {firstActions[topic]}</p>
    <div className="learning-guide__footer">
      <details>
        <summary>Worked example and full explanation</summary>
        <div className="learning-guide__detail">
          {guide.why && <><p>{guide.what}</p><p><strong>Why this step matters.</strong> {guide.why}</p></>}
          <p><strong>For example.</strong> {guide.example}</p>
          <p><strong>Try the experiment.</strong> {guide.try}</p>
          <p><strong>What the result means.</strong> {guide.notice}</p>
          <p><strong>In a real project.</strong> {guide.real}</p>
        </div>
      </details>
      <Link to="/learn">Start from zero: the learning path</Link>
      {topic !== "settings" && <Link to={guideForScreen[topic]}>{guideLabels[topic]}</Link>}
    </div>
  </section>;
}
