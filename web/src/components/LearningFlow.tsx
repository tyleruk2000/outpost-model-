import "./LearningFlow.css";

export interface FlowStep { label: string; detail: string }

/** A reading-order diagram which also works without colour or a wide screen. */
export function LearningFlow({ label, steps }: { label: string; steps: readonly FlowStep[] }) {
  return <figure className="learning-flow">
    <figcaption>{label}</figcaption>
    <ol>{steps.map((step, index) => <li key={step.label}>
      <span className="learning-flow__number" aria-hidden="true">{index + 1}</span>
      <strong>{step.label}</strong><span>{step.detail}</span>
      {index < steps.length - 1 && <span className="learning-flow__arrow" aria-hidden="true">→</span>}
    </li>)}</ol>
  </figure>;
}
