/** A picture of the idea, drawn by the lab's shared `LearningFlow`. */
import { LearningFlow, type FlowStep } from "../../../components/LearningFlow";

export function Flow({ label, steps }: { label: string; steps: readonly FlowStep[] }) {
  return <div className="course-widget course-flow"><LearningFlow label={label} steps={steps} /></div>;
}
