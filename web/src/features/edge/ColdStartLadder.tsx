/**
 * Section 4: the cold-start ladder of one variant, drawn to scale (a bar per rung, its
 * value printed) with a table twin, from the raw repetitions in `bench.json`. The bars do
 * not animate.
 */
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { TableScroll } from "../../components/TableScroll";
import { benchFlow } from "./benchFlow";
import type { Bench } from "./edgeApi";
import { dominantRung, ladder, ms, msSpread, RUNGS } from "./edgeMath";

export function ColdStartLadder({ bench }: { bench: Bench }) {
  const timed = bench.variants.filter(variant => variant.timing?.repetitions?.length && !variant.timing.unavailable);
  const [chosen, setChosen] = useState("");
  const variant = timed.find(row => row.id === chosen) ?? timed[0];
  const untimed = bench.variants.filter(row => !timed.includes(row));
  return <section className="edge-section" aria-labelledby="edge-ladder-heading">
    <h2 id="edge-ladder-heading">The cold-start ladder</h2>
    <p>A model that is not in memory must be started before it answers. The bench measured three rungs of that <GlossaryTerm term="Cold start">cold start</GlossaryTerm> for each variant, in {bench.settings.repetitions} new processes on the {bench.settings.device === "cpu" ? "CPU" : "MPS device"}: a new process (Python, PyTorch and the lab’s code importing), a loaded process (a running process building the model and making a first token), and warm (the model already built and used). This is this lab’s Python and PyTorch on the computer that made the bench, not how any other platform starts.</p>
    {!variant ? <p role="status">No variant of this bench was timed.{untimed.map(row => ` ${row.label}: ${row.timing?.unavailable ?? row.reason ?? "not timed"}`).join("")}</p> : <>
      <Explained id="edge.ladder.variant">{control => <label className="edge-picker">Variant to draw<select {...control} value={variant.id} onChange={event => setChosen(event.target.value)}>
        {timed.map(row => <option key={row.id} value={row.id}>{row.label}</option>)}
      </select></label>}</Explained>
      <LadderOf bench={bench} variantId={variant.id} />
      {untimed.length > 0 && <ul aria-label="Variants not timed">{untimed.map(row => <li key={row.id}>{row.label}: {row.timing?.unavailable ?? row.reason ?? "not timed"}</li>)}</ul>}
    </>}
  </section>;
}

function LadderOf({ bench, variantId }: { bench: Bench; variantId: string }) {
  const variant = bench.variants.find(row => row.id === variantId)!;
  const rungs = ladder(variant.timing!.repetitions!);
  const largest = Math.max(...rungs.map(rung => rung.spread.median));
  const top = dominantRung(rungs);
  return <div className="edge-part">
    <ul className="edge-bars" aria-label={`The ladder of ${variant.label}, medians to scale`}>
      {rungs.map(rung => <li key={rung.id}>
        <span className="edge-label">{rung.label}</span>
        <span className="edge-bars__track">
          <span aria-hidden="true" className={`edge-bars__bar${rung.id === "loaded_process" ? " edge-bars__bar--sum" : ""}`} style={{ inlineSize: `${Math.max(0.3, (rung.spread.median / largest) * 100) * 0.8}%` }} />
          <span className="edge-bars__value">{ms(rung.spread.median)}</span>
        </span>
      </li>)}
    </ul>
    <p className="edge-caption">Bars are medians, to one scale. The dashed bar is a sum of two measurements, not one clock.</p>
    {top && <p>For {variant.label}, the largest part of a start from nothing was <strong>{top.label.toLowerCase()}</strong>, with a median of {ms(top.spread.median)}.</p>}
    <TableScroll label={`The ladder of ${variant.label}, as a table`}>
      <table className="data-table teaching-table">
        <caption>The ladder of {variant.label}: medians and ranges, measured on the computer that made the bench</caption>
        <thead><tr><th scope="col">Rung</th><th scope="col">Median (range, values)</th><th scope="col">Whose clock</th><th scope="col">What it covers</th></tr></thead>
        <tbody>{rungs.map(rung => <tr key={rung.id}>
          <th scope="row">{rung.label}</th>
          <td className="edge-figure">{msSpread(rung.spread)}</td>
          <td>{rung.clock}</td>
          <td className="edge-prose-cell">{RUNGS.find(entry => entry.id === rung.id)!.what}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p>Each box is one thing the bench did with this variant, in the order it did them: it wrote the file, measured quality in a process of its own, then in each timing process read the file, started, received the bytes, built the model, made a first token and made the warm replies. Each box shows one figure from the saved bench.</p>
    <ProcessFlow label={`The path ${variant.label} took through the bench`} record={benchFlow(bench, variant)} />
  </div>;
}
