import { Explained } from "../../components/ControlHelp";
import { useState } from "react";
import type { TraceStep, TraceStepId } from "../../api/types";
import { TraceValue } from "../explore/TraceValue";

const purpose: Record<TraceStepId, string> = {
  tok_emb: "A token ID points to a row of learned numbers. That gives the layers something they can calculate with.",
  pos_emb: "A position has its own row of numbers so the model can use where a token appears.",
  add_emb: "Combining the two rows lets the first layer use both which token this is and where it appears.",
  ln1: "Bringing the numbers at each position onto a similar starting scale makes their sizes more consistent before attention compares them.",
  qkv: "The query and key let a head compare two positions. The value holds the numbers that position can contribute.",
  scores: "Comparing this query with each key gives the head a way to assign different amounts of attention to different positions.",
  mask: "Hiding later positions stops a prediction from using the answer that comes next in the text.",
  softmax: "Turning the visible scores into shares makes it possible to give some positions more say in the mix. The shares add up to 100%.",
  mix: "Combining values in those shares brings information from the visible positions into this position.",
  proj: "This learned combination turns the attention results into one update the rest of the layer can use.",
  add_attn: "Adding the attention update gives earlier information a direct route forward alongside the new mixture.",
  replace_attn: "The direct route is switched off. Everything passed on from this point must come through attention’s output.",
  ln2: "Rescaling the numbers here gives the feed-forward part a more consistent input after attention has changed the list.",
  mlp_up: "A wider list gives the model room to calculate more combinations of the numbers at this position.",
  gelu: "This curve lets large positive inputs pass through and shrinks negative ones. Different inputs can now affect the result in different proportions.",
  mlp_down: "Combining the wider list back into the model’s usual width produces an update that fits the next stage.",
  add_mlp: "Adding this update lets the next stage use the new combinations alongside the information already at this position.",
  replace_mlp: "The direct route is switched off. The next stage receives only the combinations made by the feed-forward part.",
  ln_f: "The last rescaling gives the scoring calculation a more consistent input across positions.",
  unembed: "To compare possible next pieces, the model turns this position’s list into one score for every token it could write.",
  softmax_out: "These chances show how the model ranks the possible next tokens before Chat applies its choice settings.",
};

export function CalculationSteps({ steps }: { steps: TraceStep[] }) {
  const [at, setAt] = useState(0);
  const current = steps[at];
  if (!current) return null;
  return <details className="reply-path__steps">
    <summary>Follow each calculation</summary>
    <Explained id="chat.walkthrough.calculation">
      {control => <label className="field"><span className="field__label">Calculation</span>
        <select {...control} className="field__input" value={at} onChange={e => setAt(Number(e.target.value))}>
          {steps.map((s, i) => <option value={i} key={i}>{i + 1}. {s.layer === null ? "" : `Layer ${s.layer + 1} · `}{s.title}</option>)}
        </select>
      </label>}
    </Explained>
    <div className="reply-path__navigation">
      <button type="button" className="button button--small" data-no-explain="paging" disabled={!at} onClick={() => setAt(at - 1)}>Previous calculation</button>
      <button type="button" className="button button--small" data-no-explain="paging" disabled={at + 1 === steps.length} onClick={() => setAt(at + 1)}>Next calculation</button>
    </div>
    <p aria-live="polite"><strong>Why this calculation matters</strong><br />{purpose[current.id]}</p>
    <p>{current.note}</p><code>{current.formula}</code>
    <TraceValue value={current.output} />
    <details><summary>Numbers going in</summary>{current.inputs.map((value, i) => <TraceValue key={i} value={value} />)}</details>
  </details>;
}
