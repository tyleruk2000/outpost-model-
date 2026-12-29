/**
 * Section 8: what it costs and what it would take. Each arm's size and time per answer (batch
 * of 1, with threads and load), from the recorded read and from a run scored here; beside them,
 * facts about Outpost as this repository records them, labelled as such; and what Outpost would
 * need to use any of it. Ends with the boundary sentence.
 */
import { formatBytes, formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import type { RunRecord, Seed, Timing } from "./narrowApi";
import { loadWords, seconds } from "./parts";
import { RECORDED } from "./Recorded";

const ms = (value: number) => `${value.toLocaleString("en-GB", { maximumFractionDigits: value < 10 ? 2 : 0 })} ms`;
const TIMING_NAMES: Record<string, string> = { rule: "The rule", counted: "Counted corrector", held: "GPT held to the list (one seed)", free: "GPT free (one seed)" };

export const BOUNDARY = "This lesson measures a model in the lab. Nothing here is in Outpost, and nothing here sends a model to it.";

export function TimingTable({ timing, label }: { timing: Timing; label: string }) {
  return <>
    <TableScroll label={label}>
      <table className="data-table teaching-table">
        <caption>{label}</caption>
        <thead><tr><th scope="col">Arm</th><th scope="col">Median</th><th scope="col">Fastest</th><th scope="col">Slowest</th><th scope="col">Words timed</th></tr></thead>
        <tbody>{Object.entries(timing.arms).map(([arm, entry]) => <tr key={arm}><th scope="row">{TIMING_NAMES[arm] ?? arm}</th>
          <td className="nm-num">{ms(entry.median_ms)}</td><td className="nm-num">{ms(entry.min_ms)}</td><td className="nm-num">{ms(entry.max_ms)}</td><td className="nm-num">{entry.n}</td></tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="nm-caption">One word at a time, after {timing.warm_up} words to warm up; {timing.threads} threads; {loadWords(timing.load_before)} before and {loadWords(timing.load_after)} after. Another computer, or this one when quiet, will give other times.</p>
  </>;
}

function SizeWords({ seed }: { seed: Pick<Seed, "parameters" | "weight_bytes" | "weights_bytes" | "peak_memory_bytes"> }) {
  return <>{formatCount(seed.parameters)} parameters, {formatBytes(seed.weight_bytes)} as 32-bit numbers{seed.weights_bytes ? `, ${formatBytes(seed.weights_bytes)} saved on disk` : ""}{seed.peak_memory_bytes ? `; the lab’s whole process peaked at ${formatBytes(seed.peak_memory_bytes)} of memory while training` : ""}</>;
}

export function CostsSection({ run }: { run: RunRecord | null }) {
  const recordedSeed = RECORDED.trained["new-0"];
  const times = Object.values(RECORDED.trained).map(seed => seed.seconds);
  const runSeed = run ? Object.values(run.trained)[0] : undefined;
  return <div className="nm-stack">
    <div className="nm-part">
      <h3>The recorded read</h3>
      {recordedSeed && <p>Each GPT: <SizeWords seed={recordedSeed} />. Training took {seconds(Math.min(...times))} to {seconds(Math.max(...times))} a model, {recordedSeed.threads} threads.</p>}
      <TimingTable timing={RECORDED.timing} label="Time to answer one word, recorded read" />
      {RECORDED.timing.cases === RECORDED.amendment.development_cases.before && <p className="nm-caption">Timed on all {formatCount(RECORDED.amendment.development_cases.before)} development slips of the read, before {RECORDED.amendment.development_cases.removed.length} were taken out on 29 December 2026 ({formatCount(RECORDED.amendment.development_cases.after)} remain); kept as measured.</p>}
    </div>
    {run && runSeed && <div className="nm-part">
      <h3>Run {run.id}</h3>
      <p>Each GPT: <SizeWords seed={runSeed} />.</p>
      {run.test ? <TimingTable timing={run.test.timing} label={`Time to answer one word, run ${run.id}`} /> : <p className="nm-caption">Times per answer are measured when the run reads the authored test.</p>}
    </div>}
    <div className="nm-part">
      <h3>Beside Outpost, as this repository records it</h3>
      <ul>
        <li>Outpost’s box waits 140 ms after typing stops before it asks.</li>
        <li>Its one model is an encoder, all-MiniLM-L6-v2 at 22,972,370 bytes, run by <code>onnxruntime-web</code> in a server worker. Its manifest has no field for a model that writes text.</li>
        <li>It must run offline on a Raspberry Pi as well as a laptop, and must never offer a word only another household’s private passages hold.</li>
      </ul>
      <p>To use any arm here, Outpost would need: a second model slot and a manifest field for a model that writes text (the GPT arms); a word list kept in step with the library, with the household rule applied to it (every arm). None of these is in Outpost, as recorded on 25 December 2026.</p>
    </div>
    <p className="nm-lead">{BOUNDARY}</p>
  </div>;
}
