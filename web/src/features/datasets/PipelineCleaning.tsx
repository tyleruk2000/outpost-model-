import { useState } from "react";
import { BarList } from "../../components/BarList";
import { formatCount } from "../../components/format";
import { VisualReading } from "../../components/VisualReading";
import type { CleaningStage } from "./pipelineTypes";

export function PipelineCleaning({ stage }: { stage: CleaningStage }) {
  const [selectedIndex, select] = useState(0);
  const index = stage.steps[selectedIndex] ? selectedIndex : 0;
  const selected = stage.steps[index];
  return (
    <>
      {stage.passages_in !== null && stage.passages_out !== null ? (
        <p>Passages entering cleaning <span className="num">{formatCount(stage.passages_in)}</span> · Kept for the split <span className="num">{formatCount(stage.passages_out)}</span></p>
      ) : <p>Passage counts were not recorded.</p>}
      {selected ? (
        <>
          <VisualReading
            what="Recorded passage counts before and after each cleaning rule."
            how="A row is one rule in execution order. The thick bar counts passages entering it, and the thin bar counts those retained. Both use one scale. Choose a row to read what happened there."
            why="Cleaning decides which text the lab passes to the next rule and eventually saves for training and validation."
            notice={<span role="status">{`${selected.label} changed ${formatCount(selected.changed)} ${selected.changed === 1 ? "passage" : "passages"} and removed ${formatCount(selected.dropped)}. Of ${formatCount(selected.passages_in)} passages entering this rule, ${formatCount(selected.passages_out)} remained. The character count went from ${formatCount(selected.chars_in)} to ${formatCount(selected.chars_out)}.`}</span>}
            source="The preparation record counts passages and characters taken in and returned by each rule. The examples below belong to the selected rule."
            limits="A rule can edit a passage without changing the bar lengths. A passage edited to empty can count as both changed and removed. The saved examples cover only some passages." />
          <BarList label="Passages before and after each cleaning step" format={formatCount}
            valueName="Passages in" compareName="Passages out" selected={index} onSelect={select} noExplain="selection"
            items={stage.steps.map((step, i) => ({ key: i, label: step.label, value: step.passages_in, compare: step.passages_out }))} />
          <section className="pipeline__sample" aria-label={`Recorded examples for ${selected.label}`}>
            <h4>Recorded examples for {selected.label}</h4>
            {selected.examples.length ? selected.examples.map((example, exampleIndex) => (
              <dl className="pipeline__examples" key={`${index}/${exampleIndex}`}>
                {"removed" in example ? <><dt>Removed</dt><dd><pre className="preview" tabIndex={0}>{example.removed}</pre></dd></> : (
                  <><dt>Before</dt><dd><pre className="preview" tabIndex={0}>{example.before}</pre></dd>
                    <dt>After</dt><dd>{example.after ? <pre className="preview" tabIndex={0}>{example.after}</pre> : "Empty text"}</dd></>
                )}
              </dl>
            )) : <p>No examples were recorded for this step.</p>}
            <details>
              <summary>Rule settings</summary>
              <p><code>{selected.name}</code>{Object.entries(selected.options).map(([name, value]) =>
                <span key={name}> · <code>{name} = {value}</code></span>)}</p>
            </details>
          </section>
        </>
      ) : <p>No cleaning steps were recorded.</p>}
    </>
  );
}
