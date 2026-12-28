/**
 * The worked example followed on the person's own bench: the design's stages (choose,
 * variants, ladder, speed, quality, near or far, decision) with their figures beside the
 * recorded example's, and every way the two were not measured alike (`benchBeside.ts`).
 */
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import type { Bench } from "./edgeApi";
import { ms } from "./edgeMath";
import { longDate, recorded, type EdgeEvidence } from "./recordedEvidence";
import { figure } from "./VariantQuality";
import {
  benchLoad, type Figure, recordedFor, sameShape, sameWay, shareOfF32, stageRows, timesComparable, warmRangesOverlap,
} from "./benchBeside";

function shown(value: Figure): string {
  if ("none" in value) return value.none;
  switch (value.unit) {
    case "ms": return ms(value.value);
    case "bytes": return `${formatCount(value.value)} bytes`;
    case "count": return formatCount(value.value);
    case "tokens a second": return `${Math.round(value.value).toLocaleString("en-GB")} a second`;
    case "loss": return figure(value.value);
    case "share": return figure(value.value);
  }
}

const percent = (share: number) => `${(share * 100).toFixed(1)}%`;

export function WorkedExample({ bench, evidence = recorded }: { bench: Bench; evidence?: EdgeEvidence }) {
  const entry = recordedFor(bench, evidence);
  if (!entry) return <section className="edge-section" aria-labelledby="edge-worked-heading">
    <h2 id="edge-worked-heading">The worked example, on your bench</h2>
    <p>No recorded bench is built into this copy of the lab, so there is nothing to set beside yours. Your own figures are all below.</p>
  </section>;
  const checks = sameWay(bench, entry);
  const differ = checks.filter(check => !check.same);
  const rows = stageRows(bench, entry);
  const times = timesComparable(bench, entry);
  const shape = sameShape(bench, entry);
  const yours = benchLoad(bench);
  const theirs = benchLoad(entry.bench);
  const where = `${evidence.machine.label}, ${longDate(evidence.recorded_on)}`;
  const eight = shareOfF32(bench, "int8-storage");
  const four = shareOfF32(bench, "int4-storage");
  const overlap = warmRangesOverlap(bench, "f32", "int8-storage");
  return <section className="edge-section" aria-labelledby="edge-worked-heading">
    <h2 id="edge-worked-heading">The worked example, on your bench</h2>
    <p>The lesson’s worked example: a small team adding “suggest the rest of the sentence” to a notes app that works offline asks whether its model
      can run on the device, how long the first suggestion takes, what the first one after the app wakes costs, and whether 8 or 4 bits would do.
      Here are the same stages, measured the same way, on your bench (made {bench.made_at.slice(0, 10)}) beside the recorded example (made on {where}).
      Every figure is read from one of the two saved benches; nothing here is run again.</p>
    <h3>Measured the same way?</h3>
    <p>A bench records the model’s shape (its layers, <GlossaryTerm term="Attention heads">heads</GlossaryTerm>, <GlossaryTerm term="Width">width</GlossaryTerm>,{" "}
      <GlossaryTerm term="Context length">context</GlossaryTerm> and vocabulary), where and how it was timed, the reply’s length and{" "}
      <GlossaryTerm term="Temperature">temperature</GlossaryTerm>, and how many <GlossaryTerm term="Batch">batches</GlossaryTerm> of
      held-back text it read. It does not record which text the run learned from, only its vocabulary, so a loss is the same kind of
      figure on both, not a loss on the same text.{" "}
      {differ.length === 0 ? "Every one of those settings is the same on the two benches; the load still differs (below)."
        : `${differ.length === 1 ? "One setting differs" : `${formatCount(differ.length)} settings differ`}; each says what that changes.`}</p>
    <ul aria-label="How your bench and the recorded one were measured">
      {checks.map(check => <li key={check.id}>
        <strong>{check.label}</strong>: {check.same ? <>the same ({check.yours})</> : <>yours {check.yours}; recorded {check.recorded}. {check.differs}</>}
      </li>)}
      <li><strong><GlossaryTerm term="Load average">Load average</GlossaryTerm> over one minute</strong>: yours {yours ? `${yours.low} to ${yours.high}` : "not read"}; recorded {theirs ? `${theirs.low} to ${theirs.high}` : "not read"}{bench.conditions.cpu_count ? `, on ${formatCount(bench.conditions.cpu_count)} cores here` : ""}. Every time below was taken under its own load, which the bench records but cannot remove.</li>
    </ul>
    {!times && <p role="note" className="edge-caption">Times below are not the same measurement (another device or thread count), so read them as two separate records; sizes and quality can still be set side by side{shape ? "" : " as figures of two different models"}.</p>}
    <TableScroll label="The worked example’s stages, your bench beside the recorded one">
      <table className="data-table teaching-table">
        <caption>The worked example’s stages: your bench beside the recorded one, each figure read or worked out from its saved bench</caption>
        <thead><tr><th scope="col">Stage</th><th scope="col">Figure</th><th scope="col">Your bench</th><th scope="col">Recorded ({where})</th><th scope="col">How</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.id}>
          <td className="edge-stage">{row.stage}</td><th scope="row">{row.label}</th>
          <td className="edge-figure">{shown(row.yours)}</td><td className="edge-figure">{shown(row.recorded)}</td>
          <td>{row.basis === "counted" ? "Counted from the save" : row.basis === "measured" ? "Measured" : "Worked out"}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <h3>What your bench says</h3>
    <ul aria-label="Read off your bench">
      <li>Size: {eight === null ? "the 8-bit storage file was not made" : `the 8-bit storage file is ${percent(eight)} of the 32-bit file (${formatBytes(bench.variants.find(v => v.id === "int8-storage")!.file_bytes!)})`}{four === null ? "; the 4-bit storage file was not made" : `, the 4-bit one ${percent(four)}`} (worked out from the two measured sizes).</li>
      <li>Speed: {overlap === null ? "the warm first tokens of 32-bit and 8-bit storage were not both timed"
        : overlap ? "the warm first tokens of 32-bit and 8-bit storage overlap in range, so this bench cannot tell them apart. 8-bit storage is turned back into 32-bit numbers before it runs"
          : "the warm first tokens of 32-bit and 8-bit storage do not overlap in range on this bench; with this few values that is one bench’s reading, not a rule"}.</li>
      <li>Quality: the agreement rows above say how often each smaller variant chose the 32-bit model’s next token on the run’s own held-back windows; the greedy replies below show what a difference does to a reply.</li>
      <li>Near or far: type a round trip in “Near or far”, below, to add it to your bench’s first token. The field is kept on this page only.</li>
      <li>Decision: the team writes its own sentence in its notes; the lab stores none.</li>
    </ul>
  </section>;
}
