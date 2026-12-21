import { useQuery } from "@tanstack/react-query";
import { useId, useRef, useState } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { evidenceQuery, knowledgePath } from "./api";
import { PromptEvidence } from "./PromptEvidence";
import { armTitle, Developer, inputReachedRuntime, passagesDidNotFit, modelTitle, number, recordName, samplingTopKDefault, searchForInput, short, splitTitle, stateTitle, Table, Text, wallDuration } from "./Teaching";
import type { AnswerArm, ArmName, Comparison, Level, PromptArm, SearchReceipt, Snapshot } from "./types";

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
    <p className="section__note">The top passages from this search, returned as text. Search took {wallDuration(search.elapsed_ms)}.</p>
    {selected.length ? <>
      <div className="kb-actions" role="group" aria-label="Search-only passages">
        {selected.map(item => <button key={item.chunk_id} type="button" className="button button--small" aria-pressed={active === item.chunk_id} data-no-explain="selection"
          onClick={() => setActive(item.chunk_id)}>Rank {item.rank} · {item.score?.toLocaleString("en-GB", { maximumFractionDigits: 4 })}</button>)}
      </div>
      {chunk && <>
        <p className="section__note">{record && recordName(record)} · {splitTitle[chunk.split]} · Characters {chunk.start}–{chunk.end}</p>
        <Text>{chunk.text}</Text>
      </>}
      {onInspect ? <button type="button" className="button button--small" data-no-explain="navigation" onClick={() => onInspect(active)}>Inspect search score</button> :
        <Link to={knowledgePath("searches", search.id)}>Inspect saved search scores</Link>}
    </> : <Empty title="No top passages" hint="This search provided no ranked passages to read." />}
  </div>;
}

function PassageRoute({ search, selected, arm, confirmed, snapshot }: {
  search: SearchReceipt; selected: string[]; arm: PromptArm; confirmed: boolean; snapshot?: Snapshot | undefined;
}) {
  const baseline = new Set(search.selected_chunk_ids);
  const chosen = new Set(selected);
  const ranks = new Map(search.candidates.map(item => [item.chunk_id, item.rank]));
  const inputs = new Map(arm.included_chunk_ids.map((id, i) => [id, i + 1]));
  const omissions = new Map(arm.omitted_chunks.map(item => [item.chunk_id, item.reason]));
  const windows = new Map(arm.passage_windows?.map(item => [item.chunk_id, item.first_window]));
  const chunks = new Map(snapshot?.chunks.map(chunk => [chunk.id, chunk]));
  const documents = new Map(snapshot?.records.map(record => [record.id, recordName(record)]));
  const windowTitle = confirmed ? "first input" : "prepared first input";
  const rankOrLast = (id: string) => ranks.get(id) ?? Number.MAX_SAFE_INTEGER;
  const rows = [...new Set([...baseline, ...chosen])].sort((a, b) => rankOrLast(a) - rankOrLast(b));
  return <section className="kb-panel">
    <Table label="Passages from search to model input" headings={["Search rank", "Search only", "Model with RAG"]}>
      {rows.map(id => {
        const rank = ranks.get(id);
        const reference = inputs.get(id);
        const omitted = omissions.get(id);
        const window = windows.get(id);
        const recordId = chunks.get(id)?.record_id;
        const document = recordId && documents.get(recordId);
        return <tr key={id}>
          <th scope="row">{rank == null ? "Rank unavailable" : `Rank ${rank}`}<small>{document && `${document} · `}<code>{short(id)}</code></small></th>
          <td>{baseline.has(id) ? "Top search result" : "Outside top search results"}</td>
          <td>{reference !== undefined ? <><strong>Reference [{reference}]</strong><small>{window === "full" ? `Fully visible in ${windowTitle}` :
            window === "partial" ? `Partly visible in ${windowTitle}` : window === "omitted" ? `Outside ${windowTitle}` :
              arm.context.input_tokens === null ? confirmed ? "Submitted · first input unverified" : "Prepared to send · submission unconfirmed" :
                "First input visibility unavailable"}</small></> :
            omitted === "context_budget" ? "Left out to fit the context limit" :
              chosen.has(id) ? "Selected · input placement unavailable" : "Not chosen"}</td>
        </tr>;
      })}
    </Table>
    <p className="section__note">Search rank is where a passage was found. The reference number labels it in the prepared RAG input.
      {confirmed ? " Later predictions may lose more of the beginning if the window fills." : " This attempt did not confirm that the RAG input reached the model."}</p>
    <WindowCut arm={arm} />
  </section>;
}

/** For the lab's own GPT, whose tokens are counted exactly: how much of a long input the first prediction could not see. */
function WindowCut({ arm }: { arm: PromptArm }) {
  const { capacity, input_tokens: total, omitted_input_tokens: cut, tokenisation } = arm.context;
  if (tokenisation !== "exact_saved_tokeniser" || total == null || !cut) return null;
  return <p className="note">This model reads at most {capacity}{" "}
    <GlossaryTerm term="token">tokens</GlossaryTerm> (numbered pieces of text) at once: that is its{" "}
    <GlossaryTerm term="context window" />. The RAG input had {total} tokens, so its first prediction saw only the
    last {capacity} and the first {cut} were cut off. A passage that ends before the cut was not seen at all; one that crosses the cut was only partly seen.</p>;
}

function Reading({ comparison, arm, input, level, onInspect, onInput }: {
  comparison: Comparison; arm: AnswerArm; input?: PromptArm | undefined; level: Level;
  onInspect?: ((id: string) => void) | undefined; onInput: (name: ArmName) => void;
}) {
  const [sourceId, setSource] = useState("");
  const source = comparison.preview.source_map.find(item => item.id === sourceId);
  const chosenMarker = arm.markers?.valid.find(item => item.chunk_id === sourceId) ??
    arm.markers?.omitted?.find(item => item.chunk_id === sourceId);
  const native = comparison.preview.model.kind === "native";
  const confirmed = inputReachedRuntime(arm);
  return <article className="kb-answer">
    <div className="kb-head"><h3>{armTitle[arm.name]}</h3><span>{stateTitle[arm.state]}</span></div>
    <p className="section__note">{arm.name === "without_passages" ? "Same question, no supplied passages." :
      input ? `${input.included_chunk_ids.length} ${input.included_chunk_ids.length === 1 ? "passage" : "passages"} assembled with the question.` : "Passage input unavailable."}
      {input?.context.effective_first_tokens != null && ` The ${confirmed ? "first model input" : "prepared first input"} had ${input.context.effective_first_tokens} tokens.`}</p>
    {arm.state !== "complete" && <p className="note">This attempt ended early. Any text shown below is partial.</p>}
    {arm.output !== "" ? <Text label={`Original output for ${armTitle[arm.name]}`}>{arm.output}</Text> :
      <p className="section__note">No answer text was saved.</p>}
    {input && <button type="button" className="button button--small" data-no-explain="view" onClick={() => onInput(arm.name)}>
      {confirmed ? "Read exact input for" : "Read input preview for"} {armTitle[arm.name]}
    </button>}
    <p className="section__note">Stop reason {arm.done_reason === "length" ? "Output token limit" : arm.done_reason ?? "Unavailable"}.
      {arm.identity_verified_after ? " The saved model identity matched after generation." : " The model identity could not be verified after this attempt."}</p>
    {arm.thinking && <details className="kb-details"><summary>Separate Ollama thinking output</summary>
      <p className="section__note">Returned by the runtime separately from the answer. It gives no verified account of the model’s reasoning.</p>
      <Text>{arm.thinking}</Text>
    </details>}
    {arm.markers && <div className="kb-stack">
      {!!arm.markers.valid.length && <div className="kb-actions">{arm.markers.valid.map(item =>
        <button className="button button--small" type="button" key={item.marker}
          aria-pressed={item.chunk_id === sourceId} data-no-explain="selection" onClick={() => setSource(item.chunk_id)}>Read passage [{item.marker}]</button>)}</div>}
      {!!arm.markers.unknown.length && <p>Unresolved markers {arm.markers.unknown.map(marker => `[${marker}]`).join(" ")}.</p>}
      {!!arm.markers.omitted?.length && <div className="kb-stack"><p>These markers name text outside the model’s first input window.</p>
        <div className="kb-actions">{arm.markers.omitted.map(item => <button className="button button--small" key={item.marker} type="button"
          aria-pressed={item.chunk_id === sourceId} data-no-explain="selection" onClick={() => setSource(item.chunk_id)}>Read omitted passage [{item.marker}]</button>)}</div>
      </div>}
      {!arm.markers.valid.length && !arm.markers.unknown.length && !arm.markers.omitted?.length && <p className="section__note">No numbered source markers.</p>}
      {(arm.markers.valid.length > 0 || (arm.markers.omitted?.length ?? 0) > 0) && <p className="section__note">{arm.markers.meaning} Read each linked passage and decide whether it supports the answer.</p>}
      {source && <div className="kb-cited kb-stack"><strong>Passage [{chosenMarker?.marker}]</strong>
        {chosenMarker?.first_window === "partial" && <p>Only part of this passage was in the first model window.</p>}
        {chosenMarker?.first_window === "omitted" && <p>This passage fell outside the first model window.</p>}
        {!native && <p className="section__note">This text was submitted. The runtime’s exact token window is unverified.</p>}
        <Text label={`Source passage ${chosenMarker?.marker}`}>{source.text}</Text>
        {onInspect ? <div><button className="button button--small" type="button" data-no-explain="navigation" onClick={() => onInspect(source.id)}>Inspect this passage in search</button></div> :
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
      <Explained id="knowledge.answer.token">
        {control => <><label htmlFor={id}>Generated token</label><select {...control} id={id} value={position} onChange={e => setPosition(Number(e.target.value))}>
          {events.map((item, i) => <option key={item.index} value={i}>{i + 1} · {JSON.stringify(item.token.text)}</option>)}
        </select></>}
      </Explained>
      <p>Chosen token <code>{JSON.stringify(event.token.text)}</code> · ID {event.token.id} ·
        {" "}{event.omitted_prompt_tokens} original input tokens omitted at this step.</p>
      <ul className="kb-probabilities" aria-label="Saved candidate probabilities">
        {event.candidates.map(candidate => <li key={candidate.id}>
          <span><code>{JSON.stringify(candidate.text)}</code>{candidate.id === event.token.id && " · Chosen"}</span>
          <meter min={0} max={1} value={candidate.prob} aria-label={`Probability of token ${candidate.id}`} />
          <span>{(candidate.prob * 100).toLocaleString("en-GB", { maximumFractionDigits: 3 })}%</span>
        </li>)}
      </ul>
      <Table label="Recorded candidate numbers" headings={["Token ID", "Token", "Logit", "Probability"]}>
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
  const inputPanel = useRef<HTMLDetailsElement>(null);
  const [inputSelection, setInputSelection] = useState<{ digest: string; arm: ArmName }>();
  if (!comparison) return waiting ? <Loading label="Loading the saved comparison" /> :
    <Empty title="No answer attempt yet" hint="Preview the reviewed model input, then start a comparison. Saved answers can be opened without contacting a model." />;
  const { preview } = comparison;
  const originalSearch = searchForInput(preview, search.data);
  const originalSnapshot = snapshot.data?.id === preview.snapshot_id && snapshot.data.digest === preview.snapshot_digest ? snapshot.data : undefined;
  const inspect = originalSearch && currentSearch === originalSearch.id ? onInspect : undefined;
  const [modelOnly, rag] = (["without_passages", "with_passages"] as const).map(name => comparison.arms.find(item => item.name === name));
  const sameOutput = modelOnly?.state === "complete" && rag?.state === "complete" && modelOnly.output !== "" && modelOnly.output === rag.output;
  const ragInput = preview.arms.find(item => item.name === "with_passages");
  const selectInput = (arm: ArmName) => setInputSelection({ digest: preview.digest, arm });
  const showInput = (arm: ArmName) => {
    selectInput(arm);
    if (!inputPanel.current) return;
    inputPanel.current.open = true;
    inputPanel.current.querySelector("summary")?.focus();
  };
  return <section className="kb-stack" aria-labelledby={heading}>
    <header className="kb-panel">
      <div className="kb-head"><h2 id={heading}>Answer comparison</h2><span className="kb-state" data-state={comparison.state}>{stateTitle[comparison.state]}</span></div>
      <p className="kb-wrap"><strong>Question</strong> {preview.question}</p>
      <p className="kb-wrap">{modelTitle(preview.model)} · Saved snapshot <code>{short(comparison.snapshot_id)}</code> · {new Date(comparison.created_at).toLocaleString("en-GB")}</p>
      <p className="section__note">{preview.mode === "with_without" ? "Both inputs use the same question, saved model and reply settings. " : "This model-only input was prepared without passages. "}The model’s weights stayed fixed.</p>
      <p>Read search results directly to check a fact. Use RAG to ask the model to summarise passages or combine details. Generating adds work and the answer can introduce errors.</p>
      <p><strong>What to notice:</strong> each reply is the model’s own prediction, made one token at a time. Supplying passages changes
        what the model reads, not what it has learned, so compare each reply with the passage text under Search only.</p>
      {sameOutput && <p className="note">Both requests returned exactly the same text in this attempt.</p>}
      {preview.window_policy_changed_from === "require_fit" && <p className="section__note">Context policy: Keep newest tokens when full
        {preview.mode === "with_without" ? ", for both inputs" : ""}. Keep input through output, the default, could not fit this
        model’s {preview.arms[0]?.context.capacity} tokens{passagesDidNotFit(preview) ? " with a chosen passage" : ""}, so the lab used it instead.</p>}
      <dl className="kb-stats">
        <div><dt>Input preview wall time</dt><dd>{wallDuration(comparison.measurements?.input_preview_wall_ms)}</dd></div>
      </dl>
      <p className="section__note">Elapsed time spent reading the saved search and documents, checking the model and assembling the input before generation.</p>
      {comparison.error && <ErrorState error={new ApiError({ status: 0, ...comparison.error })} />}
    </header>
    <div className="kb-answer-grid">
      {originalSearch ? <Baseline key={originalSearch.id} search={originalSearch} snapshot={originalSnapshot} onInspect={inspect} /> :
        <section className="kb-answer"><h3>Search only</h3>
          {search.isError ? <ErrorState error={search.error} retry={() => void search.refetch()} /> :
            search.isPending ? <Loading label="Loading saved search" /> : <p>Saved ranks could not be verified for this input.</p>}
        </section>}
      {snapshot.isError && <ErrorState error={snapshot.error} retry={() => void snapshot.refetch()} />}
      {snapshot.isPending && <Loading label="Loading saved source text" />}
      {snapshot.data && !originalSnapshot && <p className="note">Saved source text could not be verified for this input.</p>}
      {(["without_passages", "with_passages"] as const).map(name => {
        const arm = comparison.arms.find(item => item.name === name);
        const input = preview.arms.find(item => item.name === name);
        return arm ? <Reading key={`${comparison.id}/${name}`} comparison={comparison} arm={arm} input={input}
          level={level} onInspect={inspect} onInput={showInput} /> :
          <div key={name} className="kb-answer"><h3>{armTitle[name]}</h3>
            <p>{name === "with_passages" && preview.mode === "model_only" ?
              "This experiment used the model-only mode." : "This attempt saved no answer for this arm."}</p>
            {input && <button type="button" className="button button--small" data-no-explain="view" onClick={() => showInput(name)}>Read input preview for {armTitle[name]}</button>}
          </div>;
      })}
    </div>
    {originalSearch && ragInput && <PassageRoute search={originalSearch} selected={preview.selected_chunk_ids} arm={ragInput} confirmed={inputReachedRuntime(rag)} snapshot={originalSnapshot} />}
    <details ref={inputPanel} className="kb-panel kb-details"><summary>{preview.arms.every(input => inputReachedRuntime(comparison.arms.find(arm => arm.name === input.name))) ?
      "Reopen the exact saved model input" : "Read the prepared model inputs"}</summary>
      <PromptEvidence key={preview.digest} preview={preview} level={level} search={originalSearch} results={comparison.arms} onInspect={inspect}
        selectedArm={inputSelection?.digest === preview.digest ? inputSelection.arm : undefined} onArmChange={selectInput} />
    </details>
    {actions && <div className="kb-panel">{actions}</div>}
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
