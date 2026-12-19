import { type ReactNode, useId } from "react";
import "./LearningFlow.css";

/** Small schematics. The adjacent text supplies each stage's accessible description. */
const diagrams = {
  text: <><path d="M12 3h15l6 6v20H12zM27 3v7h6M16 14h12M16 18h12M16 22h8" /></>,
  pieces: <><rect x="2" y="10" width="12" height="12" rx="2"/><rect x="17" y="10" width="7" height="12" rx="2"/><rect x="27" y="10" width="15" height="12" rx="2"/></>,
  split: <><path d="M3 16h10c6 0 6-8 12-8h4M13 16c6 0 6 8 12 8h4"/><rect x="29" y="3" width="11" height="10" rx="2"/><rect x="29" y="19" width="11" height="10" rx="2"/></>,
  lookup: <><rect x="6" y="4" width="32" height="24" rx="2"/><path d="M6 12h32M6 20h32M22 4v24M10 8h6M26 8h4M10 16h4M26 16h6M10 24h7M26 24h3"/></>,
  layers: <><path d="m3 11 19-8 19 8-19 8zM3 16l19 8 19-8M3 21l19 8 19-8"/></>,
  scores: <><path d="M7 5v22h31M12 9h23M12 15h9M12 21h15"/></>,
  compare: <><path d="M5 8h14M5 16h22M5 24h11M33 13l4 4 6-8"/></>,
  adjust: <><path d="M6 8h32M6 16h32M6 24h32"/><path d="M15 5v6M29 13v6M20 21v6" strokeWidth="4"/></>,
  record: <><rect x="7" y="3" width="30" height="26" rx="2"/><path d="M7 10h30M12 23l6-7 6 4 7-7"/></>,
  save: <><path d="m6 12 4-7h24l4 7zM8 12v15h28V12M17 17h10"/></>,
  chat: <><path d="M4 4h25v17H13l-6 5v-5H4zM12 10h10M12 15h7M32 12h8v14h-3v4l-6-4h-9"/></>,
  append: <><rect x="3" y="9" width="9" height="14" rx="2"/><rect x="15" y="9" width="9" height="14" rx="2"/><path d="M29 16h11M34.5 10.5v11"/></>,
  repeat: <><path d="M6 15a11 11 0 0 1 11-10h15l-4-4M32 5l-4 4M38 17a11 11 0 0 1-11 10H12l4-4M12 27l4 4"/></>,
  inspect: <><circle cx="19" cy="13" r="9"/><path d="m26 20 10 9M15 13h8"/></>,
} as const;

export interface FlowStep { label: string; detail: ReactNode; why: string; visual?: keyof typeof diagrams; /** Where the result goes, shown after "Next:". */ next?: string;
  /** What the arrow to the following step carries, shown after "Passes on:". */ passes?: string }

/** A reading-order diagram which also works without colour or a wide screen. */
export function LearningFlow({ label, steps }: { label: string; steps: readonly FlowStep[] }) {
  const title = useId();
  const illustrated = steps.some(step => step.visual);
  return <figure className={`learning-flow${illustrated ? " learning-flow--illustrated" : ""}`} aria-labelledby={title}>
    <figcaption id={title}>{label}</figcaption>
    <ol role="list">{steps.map((step, index) => <li key={step.label}>
      {step.visual ? <svg viewBox="0 0 44 32" className="learning-flow__image" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">{diagrams[step.visual]}</svg> :
        <span className="learning-flow__number" aria-hidden="true">{index + 1}</span>}
      <strong>{step.label}</strong><span>{step.detail}</span>
      {step.why && <span className="learning-flow__why"><b>Why?</b> {step.why}</span>}
      {step.next && <span className="learning-flow__why"><b>Next:</b> {step.next}</span>}
      {step.passes && index < steps.length - 1 && <span className="learning-flow__why"><b>Passes on:</b> {step.passes}</span>}
      {index < steps.length - 1 && <span className="learning-flow__arrow" aria-hidden="true">→</span>}
    </li>)}</ol>
  </figure>;
}
