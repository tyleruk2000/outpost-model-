import { useQuery } from "@tanstack/react-query";
import { useId, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { evidenceQuery, knowledgePath } from "./api";
import { PromptEvidence } from "./PromptEvidence";
import { armTitle, Developer, modelTitle, number, samplingTopKDefault, short, splitTitle, stateTitle, Table, Text, wallDuration } from "./Teaching";
import type { AnswerArm, Comparison, Level, SearchReceipt, Snapshot } from "./types";

function Baseline({ search, snapshot, onInspect }: {
  search: SearchReceipt; snapshot?: Snapshot | undefined; onInspect?: ((id: string) => void) | undefined;
}) {
  const [active, setActive] = useState(search.selected_chunk_ids[0] ?? "");
  const selected = search.candidates.filter(item => search.selected_chunk_ids.includes(item.chunk_id));
  const chunks = new Map(snapshot?.chunks.map(item => [item.id, item]));
  const chunk = chunks.get(active);
  const record = chunk && snapshot?.records.find(item => item.id === chunk.record_id);
  return <div className="kb-answer">
    <h3>Search only</h3>
    <p className="section__note">The original top passages from the same saved search. Read them directly to check a specific fact.</p>
    {selected.length ? <>
      <div className="kb-actions" role="group" aria-label="Search-only passages">
        {selected.map(item => <button key={item.chunk_id} type="button" className="button button--small" aria-pressed={active === item.chunk_id}
          onClick={() => setActive(item.chunk_id)}>Rank {item.rank} · {item.score?.toLocaleString("en-GB", { maximumFractionDigits: 4 })}</button>)}
      </div>
      {chunk && <>
        <p className="section__note">{record?.document} · {splitTitle[chunk.split]} · Characters {chunk.start}–{chunk.end}</p>
        <Text>{chunk.text}</Text>
      </>}
      {onInspect ? <button type="button" className="button button--small" onClick={() => onInspect(active)}>Inspect search score</button> :
        <Link to={knowledgePath("searches", search.id)}>Inspect saved search scores</Link>}
    </> : <Empty title="No top passages" hint="This search provided no ranked passages to read." />}
  </div>;
}

function Reading({ comparison, arm, level, onInspect }: {
  comparison: Comparison; arm: AnswerArm; level: Level; onInspect?: ((id: string) => void) | undefined;
}) {
  const [sourceId, setSource] = useState("");
  const source = comparison.preview.source_map.find(item => item.id === sourceId);
  const chosenMarker = arm.markers?.valid.find(item => item.chunk_id === sourceId) ??
    arm.markers?.omitted?.find(item => item.chunk_id === sourceId);
  const native = comparison.preview.model.kind === "native";
  return <article className="kb-answer">
    <div className="kb-head"><h3>{armTitle[arm.name]}</h3><span>{stateTitle[arm.state]}</span></div>
    <p className="section__note">{arm.name === "without_passages" ? "Same question, no supplied passages." : "Same question, plus the passages shown in the reviewed input."}</p>
    {arm.state !== "complete" && <p className="note">This attempt ended early. Any text shown below is partial.</p>}
    {arm.output !== "" ? <Text label={`Original output for ${armTitle[arm.name]}`}>{arm.output}</Text> :
      <p className="section__note">No answer text was returned.</p>}
    <p className="section__note">Stop reason {arm.done_reason === "length" ? "Output token limit" : arm.done_reason ?? "Unavailable"}.
      {arm.identity_verified_after ? " The saved model identity matched after generation." : " The model identity could not be verified after this attempt."}</p>
    {arm.thinking && <details className="kb-details"><summary>Separate Ollama thinking output</summary>
      <p className="section__note">Returned by the runtime separately from the answer. It gives no verified account of the model’s reasoning.</p>
      <Text>{arm.thinking}</Text>
    </details>}
    {arm.markers && <div className="kb-stack">
      {!!arm.markers.valid.length && <div className="kb-actions">{arm.markers.valid.map(item =>
        <button className="button button--small" type="button" key={item.marker}
          aria-pressed={item.chunk_id === sourceId} onClick={() => setSource(item.chunk_id)}>Read passage [{item.marker}]</button>)}</div>}
      {!!arm.markers.unknown.length && <p>Unresolved markers {arm.markers.unknown.map(marker => `[${marker}]`).join(" ")}.</p>}
      {!!arm.markers.omitted?.length && <div className="kb-stack"><p>These markers name text outside the model’s first input window.</p>
        <div className="kb-actions">{arm.markers.omitted.map(item => <button className="button button--small" key={item.marker} type="button"
          aria-pressed={item.chunk_id === sourceId} onClick={() => setSource(item.chunk_id)}>Read omitted passage [{item.marker}]</button>)}</div>
      </div>}
      {!arm.markers.valid.length && !arm.markers.unknown.length && !arm.markers.omitted?.length && <p className="section__note">No numbered source markers.</p>}
      <p className="section__note">{arm.markers.meaning} Read each linked passage and decide whether it supports the answer.</p>
      {source && <div className="kb-cited kb-stack"><strong>Passage [{chosenMarker?.marker}]</strong>
        {chosenMarker?.first_window === "partial" && <p>Only part of this passage was in the first model window.</p>}
        {chosenMarker?.first_window === "omitted" && <p>This passage fell outside the first model window.</p>}
        {!native && <p className="section__note">This text was submitted. The runtime’s exact token window is unverified.</p>}
        <Text label={`Source passage ${chosenMarker?.marker}`}>{source.text}</Text>
        {onInspect ? <div><button className="button button--small" type="button" onClick={() => onInspect(source.id)}>Inspect this passage in search</button></div> :
          <Link to={knowledgePath("searches", comparison.search_id)}>Open the saved search</Link>}
      </div>}
    </div>}
    <Measurements arm={arm} native={native} />
    {native && !!arm.events?.length && <Probability key={arm.name} events={arm.events} level={level} />}
    {arm.context && <p className="section__note">Ollama context fit is unverified · Configured {arm.context.configured_num_ctx} tokens ·
      {" "}Runtime-reported truncation {arm.context.reported_truncation == null ? "unavailable" : arm.context.reported_truncation ? "yes" : "no"}.</p>}
  </article>;
}

function Measurements({ arm, native }: { arm: AnswerArm; native: boolean }) {
  const metrics = arm.metrics;
  if (!metrics) return <p className="section__note">Timing and token counts were unavailable for this arm.</p>;
  const numeric = (key: string, unit = "") => typeof metrics[key] === "number" ? `${(metrics[key] as number).toLocaleString("en-GB", {maximumFractionDigits: 4})}${unit}` : "Unavailable";
  return <details className="kb-details"><summary>{native ? "Measured time and tokens" : "Lab time and Ollama-reported measurements"}</summary>
    {native ? <>
      <dl className="kb-stats"><div><dt>Wall time</dt><dd>{numeric("wall_ms", " ms")}</dd></div>
        <div><dt>Process CPU time</dt><dd>{numeric("process_cpu_ms", " ms")}</dd></div>
        <div><dt>Output tokens</dt><dd>{numeric("output_tokens")}</dd></div></dl>
      <p className="section__note">Device {metrics.device ?? "unavailable"}. CPU time covers the process and can include other work in it.</p>
    </> : <dl className="kb-stats">
      <div><dt>Lab wall time</dt><dd>{numeric("lab_wall_ms", " ms")}</dd></div>
      <div><dt>Reported total duration</dt><dd>{numeric("total_duration", " ns")}</dd></div>
      <div><dt>Reported load duration</dt><dd>{numeric("load_duration", " ns")}</dd></div>
      <div><dt>Reported input tokens</dt><dd>{numeric("prompt_eval_count")}</dd></div>
      <div><dt>Reported input evaluation</dt><dd>{numeric("prompt_eval_duration", " ns")}</dd></div>
      <div><dt>Reported output tokens</dt><dd>{numeric("eval_count")}</dd></div>
      <div><dt>Reported output evaluation</dt><dd>{numeric("eval_duration", " ns")}</dd></div>
    </dl>}
  </details>;
}

function Probability({ events, level }: { events: NonNullable<AnswerArm["events"]>; level: Level }) {
  const [position, setPosition] = useState(0);
  const id = useId();
  const event = events[position];
  if (!event) return null;
  return <details className="kb-details">
    <summary>Recorded next-token probabilities</summary>
    <div className="kb-stack">
      <label htmlFor={id}>Generated token</label><select id={id} value={position} onChange={e => setPosition(Number(e.target.value))}>
        {events.map((item, i) => <option key={item.index} value={i}>{i + 1} · {JSON.stringify(item.token.text)}</option>)}
      </select>
      <p>Chosen piece <code>{JSON.stringify(event.token.text)}</code> · ID {event.token.id} ·
        {" "}{event.omitted_prompt_tokens} original input tokens omitted at this step.</p>
      <ul className="kb-probabilities" aria-label="Saved candidate probabilities">
        {event.candidates.map(candidate => <li key={candidate.id}>
          <span><code>{JSON.stringify(candidate.text)}</code>{candidate.id === event.token.id && " · Chosen"}</span>
          <meter min={0} max={1} value={candidate.prob} aria-label={`Probability of token ${candidate.id}`} />
          <span>{(candidate.prob * 100).toLocaleString("en-GB", { maximumFractionDigits: 3 })}%</span>
        </li>)}
      </ul>
      <Table label="Recorded candidate numbers" headings={["Token ID", "Piece", "Logit", "Probability"]}>
        {event.candidates.map(candidate => <tr key={candidate.id} data-selected={candidate.id === event.token.id}>
          <th scope="row">{candidate.id}</th><td><code>{JSON.stringify(candidate.text)}</code></td><td>{candidate.logit}</td><td>{candidate.prob}</td>
        </tr>)}
      </Table>
      <p className="section__note">These are saved chances for token choices under the supplied settings. The full comparison keeps its original input and output. The Model microscope has a 128-token inspection and eight-step generation limit.</p>
      {level === "Developer" && <Developer label="Original generation event" value={event} source="server/modellab/knowledge/native.py" />}
    </div>
  </details>;
}

type Props = { comparison?: Comparison | undefined; level: Level; waiting: boolean; currentSearch?: string | undefined;
  onInspect: (id: string) => void; actions?: React.ReactNode };

export function Answers({ comparison, level, waiting, currentSearch, onInspect, actions }: Props) {
  const search = useQuery(evidenceQuery("searches", comparison?.search_id ?? ""));
  const snapshot = useQuery(evidenceQuery("snapshots", comparison?.snapshot_id ?? ""));
  const heading = useId();
  if (!comparison) return waiting ? <Loading label="Loading the saved comparison" /> :
    <Empty title="No answer attempt yet" hint="Preview the reviewed model input, then start a comparison. Saved answers can be opened without contacting a model." />;
  const { preview } = comparison;
  const inspect = currentSearch === comparison.search_id ? onInspect : undefined;
  return <section className="kb-stack" aria-labelledby={heading}>
    <header className="kb-panel">
      <div className="kb-head"><h2 id={heading}>Answer comparison</h2><span className="kb-state" data-state={comparison.state}>{stateTitle[comparison.state]}</span></div>
      <p className="kb-wrap"><strong>Question</strong> {preview.question}</p>
      <p className="kb-wrap">{modelTitle(preview.model)} · Saved snapshot <code>{short(comparison.snapshot_id)}</code> · {new Date(comparison.created_at).toLocaleString("en-GB")}</p>
      <p className="section__note">These are the original results from this attempt. The model’s weights stayed fixed.</p>
      <dl className="kb-stats">
        <div><dt>Input preview wall time</dt><dd>{wallDuration(comparison.measurements?.input_preview_wall_ms)}</dd></div>
      </dl>
      <p className="section__note">Elapsed time spent reading the saved search and documents, checking the model and assembling the input before generation.</p>
      {comparison.error && <ErrorState error={new ApiError({ status: 0, ...comparison.error })} />}
      {actions}
    </header>
    <div className="kb-answer-grid">
      {search.data ? <Baseline key={search.data.id} search={search.data} snapshot={snapshot.data} onInspect={inspect} /> :
        <section className="kb-answer"><h3>Search only</h3>
          {search.isError ? <ErrorState error={search.error} retry={() => void search.refetch()} /> : <Loading label="Loading saved search" />}
        </section>}
      {snapshot.isError && <ErrorState error={snapshot.error} retry={() => void snapshot.refetch()} />}
      {snapshot.isPending && <Loading label="Loading saved source text" />}
      {(["without_passages", "with_passages"] as const).map(name => {
        const arm = comparison.arms.find(item => item.name === name);
        return arm ? <Reading key={`${comparison.id}/${name}`} comparison={comparison} arm={arm} level={level} onInspect={inspect} /> :
          <div key={name} className="kb-answer"><h3>{armTitle[name]}</h3>
            <p>{name === "with_passages" && preview.mode === "model_only" ?
              "This experiment used the model-only mode." : "This attempt saved no answer for this arm."}</p></div>;
      })}
    </div>
    <details className="kb-panel kb-details"><summary>Reopen the exact saved model input</summary>
      <PromptEvidence key={preview.digest} preview={preview} level={level} />
    </details>
    {level === "Developer" && <Developer label="Comparison identity and measurements" source="server/modellab/knowledge/workflow.py"
      value={{ id: comparison.id, digest: comparison.digest, state: comparison.state, preview_digest: preview.digest, measurements: comparison.measurements,
        arms: comparison.arms.map(({ name, state, output_ids, metrics, context }) => ({ name, state, output_ids, metrics, context })) }} />}
  </section>;
}

export function variables(comparison: Comparison, search?: SearchReceipt) {
  const preview = comparison.preview;
  const model = preview.model;
  return {
    "Question": preview.question,
    "Source snapshot": preview.snapshot_digest,
    "Search method": search ? JSON.stringify(search.retrieval) : "Unavailable",
    "Top passages": number(search?.top_k),
    "Search receipt": preview.search_digest,
    "Selected passages": preview.selected_chunk_ids.join(", ") || "None",
    "Model revision": model.kind === "native" ? `${modelTitle(model)} · ${model.expected_revision}` : `${model.model} · ${model.digest}`,
    "Output limit": number(preview.generation.max_new_tokens),
    "Temperature": number(preview.generation.temperature),
    "Sampling top-k": preview.generation.top_k == null ? samplingTopKDefault(model.kind) : number(preview.generation.top_k),
    "Seed": number(preview.generation.seed),
    "Context policy": preview.arms[0]?.context.window_policy ?? `Configured ${preview.generation.num_ctx} tokens`,
    "Experiment": preview.mode === "model_only" ? "Model only" : "Model with and without passages",
  };
}
