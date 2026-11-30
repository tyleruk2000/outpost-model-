import { useState } from "react";
import type { TraceStep } from "../../api/types";
import { TraceValue } from "../explore/TraceValue";

export function CalculationSteps({ steps }: { steps: TraceStep[] }) {
  const [at, setAt] = useState(0);
  const current = steps[at];
  if (!current) return null;
  return <details className="reply-path__steps">
    <summary>Follow each calculation</summary>
    <label className="field"><span className="field__label">Calculation</span>
      <select className="field__input" value={at} onChange={e => setAt(Number(e.target.value))}>
        {steps.map((s, i) => <option value={i} key={i}>{i + 1}. {s.layer === null ? "" : `Layer ${s.layer + 1} · `}{s.title}</option>)}
      </select>
    </label>
    <div className="reply-path__navigation">
      <button type="button" className="button button--small" disabled={!at} onClick={() => setAt(at - 1)}>Previous calculation</button>
      <button type="button" className="button button--small" disabled={at + 1 === steps.length} onClick={() => setAt(at + 1)}>Next calculation</button>
    </div>
    <p aria-live="polite">{current.note}</p><code>{current.formula}</code>
    <TraceValue value={current.output} />
    <details><summary>Numbers going in</summary>{current.inputs.map((value, i) => <TraceValue key={i} value={value} />)}</details>
  </details>;
}
