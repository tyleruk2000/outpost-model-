import { useLayoutEffect, useRef, useState, type FormEvent } from "react";
import { Explained } from "../../components/ControlHelp";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { Heatmap } from "../../components/Heatmap";
import { Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { prepareEvidencePath } from "./evidenceLinks";
import { RequestFeedback } from "./EncoderMeasurements";
import { numberReading, scratchApi, verifyStep, type ReplayReceipt, type Update } from "./scratchApi";
import { useSavedEvidence } from "./scratchState";

export function EncoderReplay({ run, bundle, step, confirmed, permission, inspectedRevision }: {
  run: RunInfo; bundle: string; step: number; confirmed: boolean; permission: string; inspectedRevision?: string | undefined;
}) {
  const [alternate, setAlternate] = useState(false);
  const [temperature, setTemperature] = useState("0.4");
  const evidence = useSavedEvidence<ReplayReceipt>(run, [step], permission);
  const result = evidence.state.status === "ready" ? evidence.state.value : null;
  const validTemperature = !alternate || (temperature.trim() !== "" && Number.isFinite(Number(temperature)) &&
    Number(temperature) >= 0.05 && Number(temperature) <= 1);
  const finished = step >= run.total_steps;
  const canCompare = !finished && !evidence.busy && validTemperature && evidence.state.status !== "pending";
  function replay() {
    if (!canCompare) return;
    void evidence.submit(async signal => {
      const value = await scratchApi.replay(run.id, { step,
        ...(alternate ? { alternate_temperature: Number(temperature) } : {}),
        ...(confirmed ? { confirm_private: true as const } : {}) }, signal);
      verifyStep(value, run, bundle, step);
      if (value.standard.step !== step + 1 || (alternate ? value.alternate?.step !== step + 1 ||
        value.alternate.trace.temperature !== Number(temperature) : value.alternate !== null)) {
        throw new Error("The replay did not match the selected update and temperature. Try again.");
      }
      return value;
    });
  }
  function submit(event: FormEvent) { event.preventDefault(); replay(); }
  const matching = !result || !inspectedRevision || result.revision === inspectedRevision;
  return <details className="scratch-inset">
    <summary>Replay the next update</summary>
    <form className="corpus-stack" onSubmit={submit}>
      <p><strong>Why replay?</strong> See which passages the model could learn from and follow one number that changed. The replay uses a copy of the saved weights.</p>
      <p>Make a prediction. If this batch has two known answers, do you expect both to compete for the allowed probability? Which scores should the loss reward?</p>
      <Explained id="embeddings.replay.alternate">{control => <label className="corpus-check"><input {...control} type="checkbox" checked={alternate} onChange={event => {
        setAlternate(event.target.checked); evidence.clear();
      }} /> Replay a second copy at another temperature</label>}</Explained>
      {alternate && <Explained id="embeddings.replay.temperature">{control => <label>Alternate temperature<input {...control} inputMode="decimal" value={temperature}
        onChange={event => { setTemperature(event.target.value); evidence.clear(); }} /></label>}</Explained>}
      {!validTemperature && <p role="status">Choose a temperature from 0.05 to 1.</p>}
      {finished && <p>There is no scheduled update after this checkpoint. Choose an earlier saved update to replay.</p>}
      {evidence.busy && <p role="status">Wait for the storage or run action to finish.</p>}
      <Explained action="embeddings.replay.run">{control => <button {...control} type="submit" className="button button--primary" disabled={!canCompare}>Replay saved update</button>}</Explained>
    </form>
    {evidence.state.status === "pending" && <Loading label="Replaying the actual batch from saved weights" />}
    <RequestFeedback status={!matching ? "stale" : evidence.state.status}
      error={evidence.state.status === "error" ? evidence.state.error : undefined} retry={replay} />
    {result && matching && <ReplayResult key={`${result.revision}:${result.alternate?.trace.temperature ?? ""}`} result={result} />}
    <p><Link to="/guides/embedding-training#6-turn-scores-into-a-penalty-then-change-the-weights">Follow the loss and AdamW calculation in the guide</Link></p>
  </details>;
}

function ReplayResult({ result }: { result: ReplayReceipt }) {
  const trace = result.standard.trace;
  const defaultRow = trace.batch.positive_mask.findIndex(row => row.filter(Boolean).length > 1);
  const [row, setRow] = useState(Math.max(0, defaultRow));
  const [offset, setOffset] = useState(0);
  const [arm, setArm] = useState<"standard" | "alternate">("standard");
  const update = arm === "alternate" && result.alternate ? result.alternate : result.standard;
  const batch = update.trace.batch;
  const count = batch.passage_ids.length;
  const end = Math.min(offset + 8, count);
  const ids = batch.passage_ids.slice(offset, end);
  const line = update.trace.objective.probabilities[row]?.slice(offset, end) ?? [];
  const largestProbability = Math.max(...update.trace.objective.probabilities[row] ?? [], 0);
  const queryId = batch.query_ids[row];
  const heading = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => { heading.current?.focus(); }, [result]);
  return <section className="corpus-stack scratch-result" aria-label="Measured next update">
    <h3 tabIndex={-1} ref={heading}>Measured replay of update {update.step}</h3>
    <p role="status">Replay complete. The saved run did not advance.</p>
    <div className="scratch-facts">
      <ReplayFacts title="Saved settings" update={result.standard} row={row} />
      {result.alternate && <ReplayFacts title="Alternate temperature" update={result.alternate} row={row} />}
    </div>
    {result.alternate && <Explained id="embeddings.replay.arm">{control => <label>Replay score row
      <select {...control} value={arm} onChange={event => setArm(event.target.value === "alternate" ? "alternate" : "standard")}>
        <option value="standard">Saved settings</option><option value="alternate">Alternate temperature</option>
      </select>
    </label>}</Explained>}
    <Explained id="embeddings.replay.row">{control => <label>Training question in this batch
      <select {...control} value={row} onChange={event => { setRow(Number(event.target.value)); setOffset(0); }}>
        {batch.query_ids.map((id, index) => <option key={id} value={index}>{id}</option>)}
      </select>
    </label>}</Explained>
    {queryId && <Link to={prepareEvidencePath(result.bundle_id, { question: queryId })}>Open this question’s saved grades</Link>}
    <p>{batch.positive_mask[row]?.filter(Boolean).length ?? 0} known useful passages share the positive probability in this row. The values below were measured before the weights changed.</p>
    {!!line.length && <Heatmap label="Allowed probability across this passage slice" values={[line]} domain={[0, largestProbability || 1]}
      rowHeight={24} maxCell={44} drawLabels={false} colLabels={ids.map((_, index) => `Passage ${offset + index + 1}`)}
      isNone={(_row, col) => batch.allowed_mask[row]?.[offset + col] !== true} noneLabel="Excluded by labels" strongest={0}
      formatValue={numberReading} legendCaption="relative to the largest allowed probability for this question" />}
    <TableScroll label="Measured replay scores">
      <table className="data-table scratch-replay-scores">
        <caption>Passages {offset + 1}–{end} of {count}</caption>
        <thead><tr><th scope="col">Passage</th><th scope="col">Training role</th><th scope="col">Cosine</th><th scope="col">Allowed probability</th></tr></thead>
        <tbody>{ids.map((id, index) => {
          const column = offset + index;
          const allowed = batch.allowed_mask[row]?.[column] === true;
          const positive = batch.positive_mask[row]?.[column] === true;
          const cosine = update.trace.cosine[row]?.[column];
          const probability = update.trace.objective.probabilities[row]?.[column];
          return <tr key={id} data-role={positive ? "positive" : allowed ? "negative" : "excluded"}>
            <th scope="row"><Link to={prepareEvidencePath(result.bundle_id, { question: queryId, passage: id })}>Passage {column + 1}<span className="visually-hidden"> · {id}</span></Link></th>
            <td>{positive ? "Known answer" : allowed ? "Usable unrelated" : "Excluded"}</td>
            <td>{cosine === undefined ? "Unavailable" : numberReading(cosine)}</td>
            <td>{!allowed ? "Excluded" : probability === undefined ? "Unavailable" : numberReading(probability)}</td>
          </tr>;
        })}</tbody>
      </table>
    </TableScroll>
    {count > 8 && <div className="corpus-actions">
      <button type="button" className="button" data-no-explain="paging" disabled={offset === 0} onClick={() => setOffset(value => Math.max(0, value - 8))}>Previous passages</button>
      <button type="button" className="button" data-no-explain="paging" disabled={end >= count} onClick={() => setOffset(value => value + 8)}>Next passages</button>
      <Explained id="embeddings.replay.slice">{control => <label>Passage slice <select {...control} value={offset} onChange={event => setOffset(Number(event.target.value))}>
        {Array.from({ length: Math.ceil(count / 8) }, (_, page) => <option key={page} value={page * 8}>
          {page * 8 + 1}–{Math.min((page + 1) * 8, count)}
        </option>)}
      </select></label>}</Explained>
    </div>}
    <GradientTrail update={update} />
    <details><summary>Exact batch and weight identity</summary>
      <p>Saved revision <code>{result.revision}</code></p>
      <p>{update.input_tokens} input pieces across this batch · {update.grad_norm.toPrecision(6)} gradient norm before clipping · learning rate {numberReading(update.learning_rate)}</p>
      <p>The optimiser applies clipping before it changes this weight. A clipped gradient has a smaller magnitude.</p>
    </details>
  </section>;
}

function ReplayFacts({ title, update, row }: { title: string; update: Update; row: number }) {
  const mass = update.trace.objective.positive_mass[row];
  return <div>
    <strong>{title} · {numberReading(update.trace.temperature)}</strong>
    <span>Known-answer mass {mass === undefined ? "unavailable" : `${numberReading(mass * 100)}%`}</span>
    <span>Batch loss {numberReading(update.loss)}</span>
  </div>;
}

function GradientTrail({ update }: { update: Update }) {
  const point = update.trace.coordinate;
  return <section className="corpus-stack scratch-inset" aria-label="Measured gradient and AdamW weight update">
    <h3>Follow one changing weight</h3>
    <p>The gradient tells AdamW how this weight affects the loss. The row is token ID {point.token_id}, coordinate {point.column}.</p>
    <ol className="corpus-strip scratch-coordinate" aria-label="Measured weight change">
      <li><span>Before</span><strong>{numberReading(point.before)}</strong></li>
      <li><span>Gradient</span><strong>{numberReading(point.gradient)}</strong></li>
      <li><span>After clipping</span><strong>{numberReading(point.gradient_after_clip)}</strong></li>
      <li><span>After AdamW</span><strong>{numberReading(point.after)}</strong></li>
    </ol>
    <p>Measured change {numberReading(point.change)}.</p>
  </section>;
}
