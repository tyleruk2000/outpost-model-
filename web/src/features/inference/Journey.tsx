/**
 * Section 1, one token's journey: the two lanes of `journeyFlow.ts` on the shared process
 * flow, with a step control of its own (a number field with Back and Next; the flow's own
 * arrow keys move between its boxes). Drawn from section 3's record, or as the plan before one.
 */
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import type { FlowNode } from "../../components/processFlow/types";
import type { InferenceRecord, ReplyResult, SetupRun } from "./inferenceApi";
import { plannedJourney, recordedJourney } from "./journeyFlow";

export function Journey({ record, run, tokenText, source }: {
  record: InferenceRecord<ReplyResult> | null; run: SetupRun | null; tokenText: (id: number) => string; source: string;
}) {
  const [asked, setAsked] = useState(1);
  const steps = record ? keptSteps(record) : 0;
  const index = Math.min(Math.max(asked, 0), Math.max(steps - 1, 0));
  const journey = record ? recordedJourney(record.result, record.run.architecture, index, tokenText, source) : run ? plannedJourney(run) : null;
  if (!journey) return <p>Choose a saved GPT whose shape is recorded to see the steps of one forward pass.</p>;
  const detail = (node: FlowNode, lane: number) => {
    const words = journey.details[lane]?.[node.id];
    return words ? <p>{words}</p> : null;
  };
  return <div className="inside-part">
    <p>The same step of one reply, drawn twice. Without the <GlossaryTerm term="Key-value cache">key-value cache</GlossaryTerm>, every position of the text so far goes through every block again. With it, only the new position does: each block computes its one query, key and value, adds the key and value to that layer’s stored ones, and scores the new query against all of them.</p>
    {record && <div className="inside-stepper">
      <button type="button" className="button button--small" data-no-explain="view" disabled={index <= 0} onClick={() => setAsked(index - 1)}>Back</button>
      <Explained id="inference.journey.step">{control => <label>Step of the reply<input {...control} type="number" min={0} max={steps - 1} value={index} onChange={event => setAsked(Number(event.target.value))} /></label>}</Explained>
      <button type="button" className="button button--small" data-no-explain="view" disabled={index >= steps - 1} onClick={() => setAsked(index + 1)}>Next</button>
      <span className="inside-caption">of 0 to {steps - 1}</span>
    </div>}
    <p className="inside-summary" aria-live="polite">{journey.summary}</p>
    <div className="inside-frame">
      <ProcessFlow label="One step of a reply, without the key-value cache and with it" lanes={journey.lanes} detail={detail} />
    </div>
  </div>;
}

const keptSteps = (record: InferenceRecord<ReplyResult>) => record.result.repetitions.find(rep => !rep.warmup && rep.cache)?.steps.length ?? 0;
