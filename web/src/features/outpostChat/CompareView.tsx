/**
 * Freeze recorded Outpost turns into a case set, replay each saved request to several
 * installed Ollama models, and read the replies side by side with their measurements
 * and grades. Opening this view reads only the lab's own saved records; Ollama is asked
 * for its model list, and sent requests, only when the person presses a button.
 */

import { type QueryClient, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../../api/client";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { ConfirmDeletion, deletionDone, type DeletionPreview, serverDeletion } from "../../components/ConfirmDeletion";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatBytes, formatCount } from "../../components/format";
import { useDetail, type RecorderStatus } from "../recorder";
import { includedLoading } from "../thinking/api";
import { evidencePath, root, useCaseSet, useOverview, useRun } from "./queries";
import type { CaseSet, Grade, Installed, OutpostGit, OutpostQuestions, Overview, Result, Run } from "./types";
import "./outpostChat.css";
import { shortId } from "../../components/recordNames";

const ms = (value: number | null | undefined) => value == null ? "Unavailable" : `${formatCount(Math.round(value))} ms`;
const count = (value: number | null | undefined) => value == null ? "Unavailable" : formatCount(value);
const bytes = (value: number | null | undefined) => value == null ? "Unavailable" : formatBytes(value, { unit: "GB", digits: 2 });

const VERDICTS: Record<string, string> = {
  correct: "Right, citing the passage", "correct-uncited": "Right, passage not cited", missed: "Said it could not, though the passage was given",
  "not-retrieved": "Said it could not; the passage was not given", wrong: "Wrong", refused: "Declined rightly",
  "made-up": "Answered what the library does not hold", failed: "Failed", "not-graded": "Not graded by Outpost’s rule",
};
/** Every verdict says whose it is: the lab's copy of Outpost's judge.ts, not Outpost itself. */
const BY_JUDGE = "by the lab’s re-implementation of Outpost’s judge";
const GRADES: Record<Grade, string> = { right: "Right", wrong: "Wrong", declined: "Declined" };

/** One heading that takes focus (and comes into view) when it is the target of a keyboard action. */
function Target({ id, focus, children }: { id: string; focus: boolean; children: ReactNode }) {
  const ref = useRef<HTMLHeadingElement>(null);
  useEffect(() => { if (focus) { ref.current?.focus(); ref.current?.scrollIntoView?.({ block: "start" }); } }, [focus]);
  return <h3 id={id} ref={ref} tabIndex={-1}>{children}</h3>;
}

function Freeze({ status, onMade }: { status: RecorderStatus; onMade: (id: string) => void }) {
  const history = [...status.history].sort((a, b) => b.created_at.localeCompare(a.created_at));
  const [sid, setSid] = useState(history[0]?.id ?? "");
  const [chosen, setChosen] = useState<string[]>([]);
  const [name, setName] = useState("");
  const detail = useDetail(sid, false);
  const client = useQueryClient();
  const make = useMutation({ networkMode: "always", retry: false,
    mutationFn: () => api.post<CaseSet>(`${root}/sets`, { name: name.trim() || "Recorded Outpost questions",
      turns: chosen.map(turn_id => ({ session_id: sid, turn_id })) }),
    onSuccess: made => { setChosen([]); void client.invalidateQueries({ queryKey: ["outpostChat"] }); onMade(made.id); } });
  const pick = useExplained("outpostChat.freeze.turn");
  if (!history.length) return <section className="rec-section"><h3>Freeze recorded turns into a case set</h3>
    <Empty title="No recorded turns yet" hint={<>A case set is made from questions recorded in Outpost. <Link to="/recorder">Set up</Link> a session and ask
      a question, or read the <Link to="/guides/outpost-chat-comparison">comparison guide</Link> first.</>} /></section>;
  const turns = detail.data?.capture.turns ?? [];
  return <section className="rec-section" aria-labelledby="oc-freeze">
    <h3 id="oc-freeze">Freeze recorded turns into a case set</h3>
    <p>A <GlossaryTerm term="Evaluation set">case set</GlossaryTerm> is a fixed list of questions to try every model on. Freezing copies, for each turn, the exact
      request Outpost sent to Ollama: its system prompt, passages, earlier turns, tool definitions and settings. A replay sends that request again with the
      model field changed; the list under “Compare models on this case set” says exactly what else is and is not the same.</p>
    <Explained id="outpostChat.freeze.capture">
      {control => <label className="rec-field">Recorded session<select {...control} value={sid} onChange={e => { setSid(e.target.value); setChosen([]); }}>
        {history.map(s => <option key={s.id} value={s.id}>{s.created_at} · {s.metadata.model} · {s.turn_count} turns</option>)}
      </select></label>}
    </Explained>
    {detail.isPending && <Loading label="Loading the recorded turns" />}
    {detail.isError && <ErrorState error={detail.error} retry={() => void detail.refetch()} />}
    {detail.data && (turns.length ? <fieldset className="oc-block"><legend>Turns to freeze</legend>
      <ControlHelp {...pick.help} />
      <ul className="oc-turns">{turns.map((turn, i) => <li key={turn.id}><label>
        <span hidden id={`oc-turn-label-${turn.id}`}>Freeze turn</span>
        <input type="checkbox" data-explain="outpostChat.freeze.turn" aria-describedby={pick.help.describedId}
          aria-labelledby={`oc-turn-label-${turn.id} oc-turn-${turn.id}`} checked={chosen.includes(turn.id)}
          onChange={e => setChosen(ids => e.target.checked ? [...ids, turn.id] : ids.filter(one => one !== turn.id))} />
        <span id={`oc-turn-${turn.id}`}>Turn {i + 1} · {turn.question} · {turn.state}</span></label></li>)}</ul>
    </fieldset> : <Empty title="This session has no turns" hint="Ask Outpost a question in this session first." />)}
    <Explained id="outpostChat.freeze.name">
      {control => <label className="rec-field">Case set name<input {...control} value={name} maxLength={120} placeholder="Recorded Outpost questions"
        onChange={e => setName(e.target.value)} /></label>}
    </Explained>
    <Explained action="outpostChat.freeze.make">
      {control => <button className="button" {...control} disabled={!chosen.length || make.isPending} onClick={() => make.mutate()}>Freeze into a case set</button>}
    </Explained>
    {make.isError && <ErrorState error={make.error} />}
  </section>;
}

/** Outpost's commit and tree state when its questions were read, in words. */
export function gitLine(git: OutpostGit | undefined) {
  if (!git) return "Outpost’s commit was not recorded.";
  if (!git.commit) return `Outpost’s commit is unknown: ${git.error ?? "git gave none"}`;
  const tree = git.clean ? "its working tree was clean" : git.eval_files_changed
    ? "its working tree had changes, including to these two files" : "its working tree had changes, not to these two files";
  return `Outpost commit ${shortId(git.commit, "revision")}; ${tree}.`;
}

function OutpostList() {
  const [asked, setAsked] = useState(false);
  const query = useQuery({ networkMode: "always", retry: false, enabled: asked, queryKey: ["outpostChat", "outpost-questions"],
    queryFn: ({ signal }) => api.get<OutpostQuestions>(`${root}/outpost-questions`, { signal }) });
  return <section className="rec-section" aria-labelledby="oc-outpost-q">
    <h3 id="oc-outpost-q">Outpost’s own graded questions</h3>
    <p>Outpost keeps {asked && query.data ? query.data.questions.length : "its own"} evaluation questions, each naming the passage that answers it and patterns a right answer must
      match, or saying that its library does not answer it. When a recorded question is word for word one of these, its case is graded by the lab’s
      re-implementation of Outpost’s judge (<code>judge.ts</code>), which runs Outpost’s patterns with their JavaScript meaning and refuses, naming it,
      any construct it does not translate. The lab only reads these files and asks git, read only, for Outpost’s commit; it never changes the Outpost checkout. Outpost’s tool questions are left out: they are judged over several tool
      rounds, and a replay sends one request.</p>
    <Explained action="outpostChat.outpost.read">
      {control => <button className="button" {...control} disabled={query.isFetching} onClick={() => setAsked(true)}>Read Outpost’s question list</button>}
    </Explained>
    {asked && query.isPending && <Loading label="Reading Outpost’s question file" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && <details><summary>{query.data.questions.length} questions from {query.data.checkout}</summary>
      <p className="oc-small">Read from {Object.entries(query.data.files).map(([file, sha]) => `${file} (SHA-256 ${shortId(sha, "digest")}…)`).join(" and ")}.
        {" "}{gitLine(query.data.git)} To use one, import Outpost’s evaluation documents into a recorder session and ask the question there word for word.</p>
      <ol className="rec-list">{query.data.questions.map(q => <li key={q.id}><strong>{q.question}</strong>{" "}
        <span className="oc-small">{q.answered_by ? `answered by “${q.answered_by.heading}” in ${q.answered_by.document}` : `not answered by the library: ${q.why ?? ""}`}
          {q.not_graded ? ` Not graded by the lab: ${q.not_graded}` : ""}</span></li>)}</ol>
    </details>}
  </section>;
}

function SetDetail({ set }: { set: CaseSet }) {
  return <><TableScroll label={`Cases in ${set.name}`}>
    <table className="data-table teaching-table oc-table">
      <caption>Cases in “{set.name}”</caption>
      <thead><tr><th scope="col">Case</th><th scope="col">Question</th><th scope="col">Recorded with</th><th scope="col">Passages</th><th scope="col">Grading</th></tr></thead>
      <tbody>{set.cases.map(c => <tr key={c.id}><th scope="row">{c.id}</th><td>{c.question}</td>
        <td>{c.recorded_model}<br /><span className="oc-small">{formatCount(c.request_bytes)} bytes, SHA-256 {shortId(c.request_sha256, "digest")}…</span></td>
        <td>{c.passages} {c.passages === 1 ? "passage" : "passages"}{c.settings.tools ? ` · ${c.settings.tools} ${c.settings.tools === 1 ? "tool" : "tools"}` : ""}</td>
        <td>{c.outpost_rule ? `Outpost’s rule “${c.outpost_rule.id}”` : "You grade it"}</td></tr>)}</tbody>
    </table>
  </TableScroll>
  {set.outpost_questions && <p className="oc-small">Outpost’s rules were read from {set.outpost_questions.checkout} when this set was frozen. {gitLine(set.outpost_questions.git)}</p>}
  </>;
}

/** Recorded temperature and seed, quoted from the frozen requests. */
function sampling(set: CaseSet) {
  const values = (key: string) => [...new Set(set.cases.map(c => c.settings.options?.[key]).map(v => v == null ? "not set" : String(v)))];
  const temperature = values("temperature");
  const seed = values("seed");
  return { temperature, seed, random: temperature.some(t => t !== "0") };
}

/** What a replay keeps and what it changes, from replay.py replay_body and OutpostChat._client. */
function SameAndDifferent({ set }: { set: CaseSet }) {
  const { temperature, seed } = sampling(set);
  return <section className="oc-block" aria-labelledby="oc-same">
    <h4 id="oc-same">What is the same and what differs from the recorded request</h4>
    <dl className="oc-same">
      <dt>The same</dt>
      <dd>Every field of the saved request except <code>model</code>: the messages (system prompt, passages, earlier turns, question), the tools, the
        options (including <code>num_ctx</code> and <code>num_predict</code>), <code>think</code>, <code>stream</code> and, when set, <code>truncate</code>,{" "}
        <code>shift</code> and <code>keep_alive</code>.</dd>
      <dt>The model</dt>
      <dd>The request’s <code>model</code> field is replaced with each chosen model’s tag.</dd>
      <dt>The bytes</dt>
      <dd>The lab reads the saved JSON and writes it out again (compact, fields in the same order). For each reply the lab checks whether that gives the
        recorded bytes with only the model field changed, and says so beside it. The exact bytes sent are kept with each reply.</dd>
      <dt>The headers</dt>
      <dd>The HTTP headers are the lab’s and its HTTP library’s (such as <code>Content-Type: application/json</code>), not Outpost’s.</dd>
      <dt>Sampling</dt>
      <dd>The recorded {temperature.length === 1 ? "temperature is" : "temperatures are"} {temperature.join(", ")}; the recorded
        {seed.length === 1 ? " seed is" : " seeds are"} {seed.join(", ")}. The lab adds no seed of its own.</dd>
      <dt>Loading and order</dt>
      <dd>The lab sets no <code>keep_alive</code>: how long Ollama keeps a model loaded is what the recorded request said, or Ollama’s default. The requests
        go model by model, so a model’s first case may include loading it and later cases can reuse what Ollama kept from the one before.</dd>
    </dl>
  </section>;
}

/** Delete a case set (with its comparisons) or one comparison with the lab's shared
 * deletion question (components/ConfirmDeletion) and the shared server routes
 * (`/api/deletions/outpost-chat-set/<id>`, `/api/deletions/outpost-chat-comparison/<id>`,
 * server/modellab/deletion_evidence_kinds.py): a preview that changes nothing, then a
 * confirmation that sends back the preview's token. The page then says what went, in a
 * line that takes focus, because the record that held the question is gone. */
const comparisonsIn = (preview: DeletionPreview) => preview.items.filter(item => item.kind === "comparison").length;

/**
 * After a deletion has answered: take the record out of the list already on screen and out of
 * the cache, then ask the server again for what is left. The deleted record is never asked for
 * again: the server no longer has it and would answer 404. A case set takes its comparisons
 * with it, as the server does. Returns the ids that are gone, so the screen stops selecting them
 * at once (the address is cleared a moment later).
 */
function forget(client: QueryClient, gone: { set?: string; run?: string }): string[] {
  const overview = client.getQueryData<Overview>(["outpostChat", "overview"]);
  const runs = new Set((overview?.runs ?? []).filter(r => r.id === gone.run || r.set_id === gone.set).map(r => r.id));
  if (gone.run) runs.add(gone.run);
  if (overview) client.setQueryData<Overview>(["outpostChat", "overview"], { ...overview,
    sets: overview.sets.filter(s => s.id !== gone.set), runs: overview.runs.filter(r => !runs.has(r.id)) });
  client.removeQueries({ queryKey: ["outpostChat"], predicate: query => {
    const [, kind, id] = query.queryKey;
    return (kind === "set" && id === gone.set) || (kind === "run" && typeof id === "string" && runs.has(id));
  } });
  void client.invalidateQueries({ queryKey: ["outpostChat"] });
  return [...(gone.set ? [gone.set] : []), ...runs];
}

function DeleteSet({ set, onDeleted }: { set: CaseSet; onDeleted: (words: string) => void }) {
  const route = serverDeletion("outpost-chat-set", set.id);
  return <div className="oc-block">
    <ConfirmDeletion level={4} load={route.load} confirm={route.confirm}
      title={`Delete “${set.name}”?`}
      describe={preview => { const n = comparisonsIn(preview); return <p>This deletes the case set with its copies of the recorded
        requests{n ? <>, and {n === 1 ? "its comparison" : `its ${formatCount(n)} comparisons`} with every request, reply and grade
        kept for {n === 1 ? "it" : "them"}.</> : ". It has no comparisons."}</p>; }}
      keeps={<p>The recorded session in the recorder is not changed.</p>}
      onDeleted={(preview, result) => onDeleted(deletionDone(preview, result))}
      opener={(open, busy) => <Explained action="outpostChat.sets.preview_delete">
        {control => <button type="button" className="button" {...control} disabled={busy} onClick={open}>Preview deleting this case set</button>}
      </Explained>}
      deleteButton={(remove, disabled) => <Explained action="outpostChat.sets.delete">
        {control => <button type="button" className="button" {...control} disabled={disabled} onClick={remove}>Delete case set</button>}
      </Explained>}
    />
  </div>;
}

function DeleteRun({ run, onDeleted }: { run: Run; onDeleted: (words: string) => void }) {
  const route = serverDeletion("outpost-chat-comparison", run.id);
  return <div className="oc-block">
    <ConfirmDeletion level={4} load={route.load} confirm={route.confirm} title="Delete this comparison?"
      describe={() => <p>This deletes the comparison of {run.models.map(m => m.name).join(" and ")} on “{run.set_name}” from {run.created_at}:
        its replies, your grades and the exact requests and responses kept for it.</p>}
      keeps={<p>The case set stays.</p>}
      onDeleted={(preview, result) => onDeleted(deletionDone(preview, result))}
      opener={(open, busy) => <Explained action="outpostChat.results.preview_delete">
        {control => <button type="button" className="button" {...control} disabled={busy} onClick={open}>Preview deleting this comparison</button>}
      </Explained>}
      deleteButton={(remove, disabled) => <Explained action="outpostChat.results.delete">
        {control => <button type="button" className="button" {...control} disabled={disabled} onClick={remove}>Delete comparison</button>}
      </Explained>}
    />
  </div>;
}

/** The line saying what a deletion removed; it takes focus when it appears. */
function Deleted({ words }: { words: string }) {
  const line = useRef<HTMLParagraphElement>(null);
  useLayoutEffect(() => { line.current?.focus(); }, [words]);
  return <p className="note" role="status" tabIndex={-1} ref={line}>{words}</p>;
}

function Runner({ set, onStarted }: { set: CaseSet; onStarted: (id: string) => void }) {
  const [asked, setAsked] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [warmUp, setWarmUp] = useState(false);
  const client = useQueryClient();
  const installed = useQuery({ networkMode: "always", retry: false, enabled: asked, queryKey: ["outpostChat", "models"],
    queryFn: ({ signal }) => api.get<Installed>(`${root}/models`, { signal }) });
  const start = useMutation({ networkMode: "always", retry: false,
    mutationFn: () => api.post<{ id: string }>(`${root}/sets/${encodeURIComponent(set.id)}/runs`, warmUp ? { models, warm_up: true } : { models }),
    onSuccess: run => { void client.invalidateQueries({ queryKey: ["outpostChat"] }); onStarted(run.id); } });
  const pick = useExplained("outpostChat.run.model");
  return <section className="rec-section" aria-labelledby="oc-runner">
    <h3 id="oc-runner">Compare models on this case set</h3>
    <p>Each case’s saved request goes to each chosen model with its <code>model</code> field changed. Tool rounds are not run again: a replay is one
      request and one reply.</p>
    <SameAndDifferent set={set} />
    <Explained action="outpostChat.run.find">
      {control => <button className="button" {...control} disabled={installed.isFetching} onClick={() => { setAsked(true); if (asked) void installed.refetch(); }}>Find installed models</button>}
    </Explained>
    {asked && installed.isPending && <Loading label="Asking the local Ollama for its models" />}
    {installed.isError && <ErrorState error={installed.error} retry={() => void installed.refetch()} />}
    {installed.data && (installed.data.models.length ? <fieldset className="oc-block"><legend>Models to compare (up to four)</legend>
      <ControlHelp {...pick.help} />
      <div className="oc-models">{installed.data.models.map(m => <label key={m.name}>
        <span hidden id={`oc-model-label-${m.name}`}>Compare model</span>
        <input type="checkbox" data-explain="outpostChat.run.model" aria-describedby={pick.help.describedId}
          aria-labelledby={`oc-model-label-${m.name} oc-model-${m.name}`} checked={models.includes(m.name)}
          disabled={!models.includes(m.name) && models.length >= 4}
          onChange={e => setModels(ids => e.target.checked ? [...ids, m.name] : ids.filter(one => one !== m.name))} />
        <span id={`oc-model-${m.name}`}>{m.name}</span> <span className="oc-small">{m.parameter_size} · {m.quantization} · {bytes(m.size)}</span></label>)}</div>
      <p className="oc-small">Ollama {installed.data.version ?? "version unknown"} at {installed.data.address}. The lab does not download models; install one yourself with{" "}
        <code>ollama pull &lt;name&gt;</code>.</p>
    </fieldset> : <Empty title="Ollama has no local models" hint={<>Install one with <code>ollama pull qwen3:0.6b</code>, then look again.</>} />)}
    <Explained id="outpostChat.run.warm_up">
      {control => <label className="oc-tick"><input type="checkbox" {...control} checked={warmUp} onChange={e => setWarmUp(e.target.checked)} />
        Load each model first</label>}
    </Explained>
    <Explained action="outpostChat.run.start">
      {control => <button className="button" {...control} disabled={!models.length || start.isPending} onClick={() => start.mutate()}>Run comparison</button>}
    </Explained>
    {start.isError && <ErrorState error={start.error} />}
  </section>;
}

function GradeCell({ run, result, helpId }: { run: Run; result: Result; helpId: string }) {
  const client = useQueryClient();
  const key = `${result.case_id}|${result.model}`;
  const saved = run.person_grades[key];
  const save = useMutation({ networkMode: "always", retry: false,
    mutationFn: (grade: Grade | null) => api.put(`${root}/runs/${encodeURIComponent(run.id)}/grades`, { case_id: result.case_id, model: result.model, grade, note: "" }),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["outpostChat", "run", run.id] }) });
  const id = `oc-grade-${result.index}`;
  return <label className="rec-field"><span hidden id={`${id}-label`}>Your grade</span>
    <select data-explain="outpostChat.results.grade" aria-labelledby={`${id}-label ${id}-cell`} aria-describedby={helpId}
      value={saved?.grade ?? ""} disabled={save.isPending} onChange={e => save.mutate((e.target.value || null) as Grade | null)}>
      <option value="">Not graded</option>{Object.entries(GRADES).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
    </select>
    <span hidden id={`${id}-cell`}>{result.case_id} {result.model}</span>
    {save.isError && <span role="alert">The grade was not saved. Try again.</span>}
  </label>;
}

/** A reply graded by a rule the lab could apply (not refused for an untranslatable pattern). */
const ruled = (result: Result) => result.outpost_grade != null && result.outpost_grade.verdict !== "not-graded";

function Verdict({ result, run }: { result: Result; run: Run }) {
  const person = run.person_grades[`${result.case_id}|${result.model}`];
  if (result.outpost_grade && ruled(result)) {
    const grade = result.outpost_grade.grade;
    return <span className={`oc-verdict oc-verdict--${grade ?? "none"}`}>{VERDICTS[result.outpost_grade.verdict]}
      <span className="oc-verdict__by">{BY_JUDGE}</span></span>;
  }
  if (result.outpost_grade?.verdict === "not-graded" && !person) return <span className="oc-verdict oc-verdict--none">{VERDICTS["not-graded"]}:
    {" "}{result.outpost_grade.reason}</span>;
  return person ? <span className={`oc-verdict oc-verdict--${person.grade}`}>{GRADES[person.grade]} (your grade)</span>
    : <span className="oc-verdict oc-verdict--none">Not graded yet: no Outpost rule for this question</span>;
}

function Cell({ run, result, helpIds }: { run: Run; result: Result; helpIds: string }) {
  const reply = result.reply;
  const loadNs = reply?.timings_ns.load_duration;
  const loading = includedLoading(loadNs, result.total_ms);
  return <div className="oc-cell">
    <Verdict result={result} run={run} />
    {result.state !== "complete" && <p role="alert">{result.state === "partial" ? "The reply ended without Ollama’s final message."
      : result.error ? [result.error.message, result.error.hint].filter(Boolean).join(" ") : result.state}</p>}
    {reply && <pre className="oc-reply" tabIndex={0} aria-label={`Reply of ${result.model} to ${result.case_id}`}>{reply.content || "(no reply text)"}</pre>}
    {reply?.thinking && <details><summary>Thinking text ({formatCount(reply.thinking.length)} characters)</summary>
      <pre className="oc-reply">{reply.thinking}</pre></details>}
    <dl className="oc-figures">
      <div><dt>Prompt</dt><dd>{count(reply?.usage.prompt_eval_count)}</dd></div>
      <div><dt>Of which reused from Ollama’s cache</dt><dd>{reply?.usage.prompt_eval_cached_count != null ? count(reply.usage.prompt_eval_cached_count) : "Not reported"}</dd></div>
      <div><dt>Generated (thinking and reply)</dt><dd>{count(reply?.usage.eval_count)}</dd></div>
      <div><dt>First token</dt><dd>{ms(reply?.first_token_ms)}</dd></div>
      <div><dt>First answer text</dt><dd>{ms(reply?.first_answer_ms)}</dd></div>
      <div><dt>Total</dt><dd>{ms(result.total_ms)}</dd></div>
      <div><dt>Loading</dt><dd>{ms(loadNs != null ? loadNs / 1e6 : null)}</dd></div>
    </dl>
    {loading && <p className="oc-small"><strong>Includes loading the model:</strong> Ollama spent a quarter or more of this reply’s time loading it, so
      this time is not comparable with a reply from a model already loaded.</p>}
    {!ruled(result) && result.reply && <GradeCell run={run} result={result} helpId={`oc-grade-help-${run.id}`} />}
    <span className="oc-small">Evidence:{" "}
      <a data-action="outpostChat.results.request" aria-describedby={`${helpIds}-request`} href={evidencePath(run.id, result.index, "request")}
        target="_blank" rel="noreferrer" aria-label={`exact request ${result.case_id} ${result.model}`}>exact request</a>{" · "}
      <a data-action="outpostChat.results.response" aria-describedby={`${helpIds}-response`} href={evidencePath(run.id, result.index, "response")}
        target="_blank" rel="noreferrer" aria-label={`exact response ${result.case_id} ${result.model}`}>exact response</a></span>
    {result.request_matches_recorded != null && <p className="oc-small">{result.request_matches_recorded
      ? "Bytes sent: the recorded bytes with only the model field changed."
      : "Bytes sent: not the recorded bytes apart from the model field. Written out again, the recorded request does not give its recorded bytes."}</p>}
  </div>;
}

/** Total time per case and model, as horizontal bars: plain SVG, with the same numbers in the table. */
function TimeChart({ run, set }: { run: Run; set: CaseSet }) {
  const rows = run.results.filter(r => r.total_ms != null);
  if (!rows.length) return null;
  const max = Math.max(...rows.map(r => r.total_ms!));
  const colours = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];
  const colour = (model: string) => colours[run.models.findIndex(m => m.name === model)] ?? "var(--ink-3)";
  const height = rows.length * 22 + 8;
  return <figure className="oc-window" aria-labelledby="oc-times-title">
    <figcaption id="oc-times-title">Time for each reply, from sending the request to the last byte</figcaption>
    <svg className="oc-times" viewBox={`0 0 600 ${height}`} role="img"
      aria-label={rows.map(r => `${r.case_id} with ${r.model}: ${Math.round(r.total_ms!)} milliseconds, first token at ${r.reply?.first_token_ms != null ? Math.round(r.reply.first_token_ms) : "unknown"} milliseconds`).join("; ")}>
      {rows.map((r, i) => <g key={r.index} transform={`translate(0 ${i * 22 + 4})`}>
        <text x="0" y="13">{r.case_id} · {r.model}</text>
        <rect x="200" y="2" height="14" width={r.total_ms! / max * 380} style={{ fill: colour(r.model) }} opacity="0.35" />
        {r.reply?.first_token_ms != null && <rect x="200" y="2" height="14" width={r.reply.first_token_ms / max * 380} style={{ fill: colour(r.model) }} />}
      </g>)}
    </svg>
    <ul className="oc-legend">{run.models.map((m, i) => <li key={m.name}><span className="oc-swatch" style={{ background: colours[i] }} aria-hidden="true" />{m.name}</li>)}</ul>
    <p className="oc-small">The solid part of each bar is the wait for the first token (reply or thinking text); the pale part is the rest of the reply.
      Times are the lab’s clock on this Mac for {set.cases.length} cases. Each case ran once: another run can be faster or slower. Each total includes any time Ollama spent
      loading the model for that request, which it reports as the Loading figure; a reply where that is a quarter or more of its time is marked
      “Includes loading the model”.</p>
  </figure>;
}

/** The replies worth taking further, in three groups that say only what is known about each. */
export function gaps(run: Run) {
  const person = (r: Result) => run.person_grades[`${r.case_id}|${r.model}`]?.grade;
  return {
    // Outpost's rule found the passage that answers in the request, and the reply gave the wrong fact ("wrong") or
    // said the library does not answer ("missed", which Outpost's judge gives only when the passage was there).
    carried: run.results.filter(r => (r.outpost_grade?.verdict === "wrong" || r.outpost_grade?.verdict === "missed") && r.outpost_grade.retrieved === true),
    // Outpost's rule: an answer to a question the library does not answer.
    madeUp: run.results.filter(r => r.outpost_grade?.verdict === "made-up"),
    // The person's own grade: the lab has not checked what the request carried.
    personWrong: run.results.filter(r => !ruled(r) && person(r) === "wrong"),
  };
}

function GapList({ rows, set, run }: { rows: Result[]; set: CaseSet; run: Run }) {
  return <ul>{rows.map(r => <li key={r.index}>{r.model} on “{set.cases.find(c => c.id === r.case_id)?.question}”
    {r.outpost_grade && ruled(r) ? ` (${VERDICTS[r.outpost_grade.verdict]}, ${BY_JUDGE})` : run.person_grades[`${r.case_id}|${r.model}`] ? " (your grade: wrong)" : ""}</li>)}</ul>;
}

function GapPanel({ run, set }: { run: Run; set: CaseSet }) {
  const found = gaps(run);
  const retrieval = run.results.filter(r => r.outpost_grade?.verdict === "not-retrieved" || (r.outpost_grade?.verdict === "wrong" && r.outpost_grade.retrieved === false));
  const any = found.carried.length + found.madeUp.length + found.personWrong.length > 0;
  return <section className="rec-section" aria-labelledby="oc-gap">
    <h3 id="oc-gap">A gap worth taking further</h3>
    <p>Before changing the model, check what it was given. If the passage that answers was never in the request, the gap is in search, not in the model:
      tuning cannot teach a model a fact it was not shown. Fix retrieval or the prompt first, record again and compare again.</p>
    {retrieval.length > 0 && <p>{retrieval.length} {retrieval.length === 1 ? "reply" : "replies"} to answerable questions came without the passage that
      answers in the request. That is a retrieval gap.</p>}
    {any ? <div className="oc-gap">
      {found.carried.length > 0 && <><h4>Wrong although the request carried what was needed</h4>
        <p>Outpost’s rule found the passage that answers in the request, and the reply gave the wrong fact or said it could not answer:</p>
        <GapList rows={found.carried} set={set} run={run} /></>}
      {found.madeUp.length > 0 && <><h4>Answered what the library does not hold</h4>
        <p>The library does not answer these questions, and the reply answered anyway:</p>
        <GapList rows={found.madeUp} set={set} run={run} /></>}
      {found.personWrong.length > 0 && <><h4>You graded wrong; the lab has not checked what the request carried</h4>
        <p>No rule says whether the answer was in these requests. Open the case’s context view to see what was sent:</p>
        <GapList rows={found.personWrong} set={set} run={run} /></>}
      <p>The lab’s chat tuning lesson trains an adapter on the full-precision Qwen3-0.6B, the same model family as <code>qwen3:0.6b</code> but not the same
        file: Ollama’s copy is quantised to about 4 bits. The lesson uses its own fixed held-back questions; it cannot yet take these cases as its checks.
        Keep this case set: after tuning and exporting, the same cases are the test the tuned model has to pass.</p>
      <Link to="/train/chat-tuning">Take this gap to tuning</Link>
    </div> : <p>No reply here is graded wrong with the needed text in its request, made up, or graded wrong by you{run.results.some(r => !ruled(r) && !run.person_grades[`${r.case_id}|${r.model}`])
      ? ". Some replies are not graded yet: read them and grade them first" : ""}.</p>}
  </section>;
}

function Results({ run, set, focus, onDeleted }: { run: Run; set: CaseSet; focus: boolean; onDeleted: (words: string) => void }) {
  const client = useQueryClient();
  const stop = useMutation({ networkMode: "always", retry: false, mutationFn: () => api.post(`${root}/runs/${encodeURIComponent(run.id)}/stop`),
    onSuccess: () => void client.invalidateQueries({ queryKey: ["outpostChat"] }) });
  const help = useExplained("outpostChat.results.grade");
  const gradeHelp = `oc-grade-help-${run.id}`;
  const byCase = (caseId: string, model: string) => run.results.find(r => r.case_id === caseId && r.model === model);
  return <>
    <section className="rec-section" aria-labelledby="oc-results">
      <Target id="oc-results" focus={focus}>Replies side by side</Target>
      <p>Comparison of {run.models.map(m => m.name).join(" and ")} on “{run.set_name}”, {run.created_at}. State: {run.state}.</p>
      <p>{run.order === "model_by_model"
        ? `Run order: model by model. Every case went to ${run.models.map(m => m.name).join(", then every case to ")}.`
        : <>This comparison was saved before the lab recorded its run order; the lab has always sent the requests model by model.</>}
        {" "}{run.warm_up ? "Before its first case, each model was sent a loading request: the first case’s request without its messages and tools (you chose this); its figures are in the models table."
          : "No loading request was sent first, so a model’s first case may include loading it."} Later cases to the same model can reuse prompt work
        Ollama kept from the case before (the shared system prompt, for example); Ollama reports this as the cached part of the prompt.</p>
      {run.state === "running" && <>
        <p aria-live="polite">{run.progress ? `${run.progress.done} of ${run.progress.total} replies done.` : "Running."}</p>
        <Explained action="outpostChat.run.stop">
          {control => <button className="button" {...control} disabled={stop.isPending || run.progress?.state === "stopping"} onClick={() => stop.mutate()}>Stop comparison</button>}
        </Explained></>}
      {run.error && <p role="alert">{run.error.message} {run.error.hint}</p>}
      <VisualReading
        what={<>Each row is one frozen case; each column is one model given exactly the same request.</>}
        how={<>Read the reply first, then its grade. A grade from the lab’s re-implementation of Outpost’s judge is shown in words; a case without one waits
          for your grade. The figures are Ollama’s token counts and the lab’s timings.</>}
        why={<>With the request fixed, a difference between columns comes from the model or from sampling: the recorded
          {sampling(set).temperature.length === 1 ? " temperature is " : " temperatures are "}{sampling(set).temperature.join(", ")} and the recorded
          {sampling(set).seed.length === 1 ? " seed is " : " seeds are "}{sampling(set).seed.join(", ")}.</>}
        notice={<>Compare “First token” with “First answer text”: the first token can be thinking text, so the gap between them is time the model spent
          thinking before any answer text.</>}
        source={<>Saved replay records for this comparison, with the exact bytes sent and received (the evidence links). Prompt and generated counts are
          Ollama’s <code>prompt_eval_count</code> and <code>eval_count</code>; times are the lab’s clock from sending the request.</>}
        limits={<>One run per case and model: not enough to say one model is better in general. Outpost’s rules match patterns in the reply text; they cannot
          tell whether a cited passage really supports a sentence. Grading reads the model’s raw reply, before Outpost’s own citation clean-up, and lists the
          passages from the request’s own header lines, where Outpost’s evaluation reads its answer’s sources event.</>} />
      {run.results.some(r => !r.outpost_grade && r.reply) && <ControlHelp {...help.help} describedId={gradeHelp} />}
      {run.results.length > 0 && <><ControlHelp id="outpostChat.results.request" describedId={`oc-evidence-${run.id}-request`} />
        <ControlHelp id="outpostChat.results.response" describedId={`oc-evidence-${run.id}-response`} /></>}
      <TableScroll label="Replies by case and model">
        <table className="data-table teaching-table oc-table">
          <caption>Replies by case and model</caption>
          <thead><tr><th scope="col">Case</th>{run.models.map(m => <th key={m.name} scope="col">{m.name}</th>)}</tr></thead>
          <tbody>{set.cases.map(c => <tr key={c.id}><th scope="row">{c.id}. {c.question}
            {c.outpost_rule && <p className="oc-small">Outpost rule “{c.outpost_rule.id}”{c.outpost_rule.question.answered_by ? "" : ": the library does not answer this"}.</p>}</th>
            {run.models.map(m => { const r = byCase(c.id, m.name); return <td key={m.name}>{r ? <Cell run={run} result={r} helpIds={`oc-evidence-${run.id}`} /> : "Not run"}</td>; })}</tr>)}</tbody>
        </table>
      </TableScroll>
      <TableScroll label="Models in this comparison">
        <table className="data-table teaching-table oc-table">
          <caption>Models in this comparison</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">Size on disk</th><th scope="col">Memory Ollama reported holding</th><th scope="col">Digest</th>
            {run.warm_up && <th scope="col">Loading request</th>}</tr></thead>
          <tbody>{run.models.map((m, i) => <tr key={m.name}><th scope="row">{m.name} <span className="oc-small">{m.parameter_size} · {m.quantization}</span></th>
            <td>{bytes(m.size)}</td><td>{m.memory ? `${bytes(m.memory.size)} (context ${count(m.memory.context_length)})` : "Not reported"}</td>
            <td><code>{shortId(m.digest, "digest")}</code></td>
            {run.warm_up && <td>{m.warm_up_result ? <>{m.warm_up_result.error ? [m.warm_up_result.error.message, m.warm_up_result.error.hint].filter(Boolean).join(" ") : `HTTP ${m.warm_up_result.http_status ?? "unknown"}`},
              {" "}{ms(m.warm_up_result.total_ms)}{m.warm_up_result.load_duration_ms != null ? `, of which loading ${ms(m.warm_up_result.load_duration_ms)}` : " (Ollama reported no loading time for it)"}<br />
              <a data-action="outpostChat.results.warm_up_request" aria-describedby={`oc-evidence-${run.id}-warm`} href={`${root}/runs/${encodeURIComponent(run.id)}/warm-up/${i + 1}/request`}
                target="_blank" rel="noreferrer" aria-label={`exact loading request ${m.name}`}>exact loading request</a></> : "Not sent"}</td>}</tr>)}</tbody>
        </table>
      </TableScroll>
      <p className="oc-small">Memory is what Ollama’s <code>/api/ps</code> said it held for the model just after its cases, including the space for the context
        window; it is not a peak.</p>
      {run.warm_up && <ControlHelp id="outpostChat.results.warm_up_request" describedId={`oc-evidence-${run.id}-warm`} />}
      <TimeChart run={run} set={set} />
      <details className="oc-block"><summary>The code that replays and grades</summary>
        <CodeExcerpt name="outpost_replay" /><CodeExcerpt name="outpost_judge" disclosureTitle="Outpost’s rules, re-implemented" /></details>
      {run.state !== "running" && <DeleteRun run={run} onDeleted={onDeleted} />}
    </section>
    {run.state !== "running" && <GapPanel run={run} set={set} />}
  </>;
}

export function CompareView({ status }: { status: RecorderStatus }) {
  const [params, setParams] = useSearchParams();
  const overview = useOverview();
  const [focusTarget, setFocusTarget] = useState<string | null>(null);
  // What the last deletion removed, shown in the section it was made from.
  const [deleted, setDeleted] = useState<{ from: "set" | "run"; words: string } | null>(null);
  const client = useQueryClient();
  // Ids deleted on this visit. They are never selected again, even for the moment before the address is cleared.
  const [gone, setGone] = useState<readonly string[]>([]);
  const here = (id: string | null | undefined) => id && !gone.includes(id) ? id : null;
  const setId = here(params.get("set")) ?? overview.data?.sets.find(s => here(s.id))?.id ?? "";
  const runId = here(params.get("run")) ?? "";
  const set = useCaseSet(setId);
  const run = useRun(runId);
  const runSet = useCaseSet(run.data?.set_id ?? "");
  const choose = (values: Record<string, string | null>, focus: string) => {
    const next = new URLSearchParams(params);
    next.set("view", "compare");
    for (const [key, value] of Object.entries(values)) { if (value == null) next.delete(key); else next.set(key, value); }
    setParams(next);
    setFocusTarget(focus);
    setDeleted(null);
  };
  const afterDeletion = (from: "set" | "run", id: string, values: Record<string, string | null>) => (words: string) => {
    const ids = forget(client, from === "set" ? { set: id } : { run: id });
    setGone(before => [...before, ...ids]);
    choose(values, "");
    setDeleted({ from, words });
  };
  const runs = (overview.data?.runs ?? []).filter(r => !setId || r.set_id === setId);
  return <div className="oc-compare">
    <section className="rec-section"><h2>Compare models on Outpost’s questions</h2>
      <p>Outpost answers a question by sending a local model one request: instructions, passages from your documents and the question. Here you keep
        some of those recorded requests as a fixed test, send each one unchanged to other installed models, and read what each model does with exactly the same
        input. This is one way to check whether a different model, a better prompt or better search would help, before thinking about training.</p>
    </section>
    {overview.isPending && <Loading label="Loading saved case sets and comparisons" />}
    {overview.isError && <ErrorState error={overview.error} retry={() => void overview.refetch()} />}
    <Freeze status={status} onMade={id => choose({ set: id, run: null }, "oc-set")} />
    <OutpostList />
    {overview.data && <section className="rec-section" aria-labelledby="oc-set">
      <Target id="oc-set" focus={focusTarget === "oc-set"}>Case sets</Target>
      {deleted?.from === "set" ? <Deleted words={deleted.words} /> : null}
      <p className="oc-small">Case sets and comparisons hold copies of your recorded requests, which can include your private documents’ passages. They are
        kept in {overview.data.kept_in ? <code>{overview.data.kept_in}</code> : "the lab’s data folder"}, listed on the <Link to="/storage">Storage</Link> page,
        and removed by deleting them here or by a full data reset.</p>
      {overview.data.sets.length ? <>
        <Explained id="outpostChat.sets.set">
          {control => <label className="rec-field">Case set<select {...control} value={setId} onChange={e => choose({ set: e.target.value, run: null }, "")}>
            {overview.data.sets.map(s => <option key={s.id} value={s.id}>{s.name} · {s.case_count} cases · {s.created_at}</option>)}
          </select></label>}
        </Explained>
        {set.isPending && <Loading label="Loading the case set" />}
        {set.isError && <ErrorState error={set.error} retry={() => void set.refetch()} />}
        {set.data && <SetDetail set={set.data} />}
        {set.data && <DeleteSet set={set.data} onDeleted={afterDeletion("set", set.data.id, { set: null, run: null })} />}
        {set.data?.skipped.length ? <p className="oc-small">{set.data.skipped.length} chosen turns were left out: {set.data.skipped[0]?.reason}</p> : null}
      </> : <Empty title="No case sets yet" hint="Freeze recorded turns above to make the first one." />}
    </section>}
    {set.data && <Runner set={set.data} onStarted={id => choose({ run: id }, "oc-results-target")} />}
    {overview.data && <section className="rec-section" aria-labelledby="oc-results-target">
      <Target id="oc-results-target" focus={focusTarget === "oc-results-target"}>Comparisons of this case set</Target>
      {deleted?.from === "run" ? <Deleted words={deleted.words} /> : null}
      {runs.length ? <ul className="rec-list">{runs.map(r => <li key={r.id}>
        <button className="button button--small" data-no-explain="selection" aria-pressed={r.id === runId}
          onClick={() => choose({ run: r.id }, "oc-results")}>{r.created_at} · {r.models.map(m => m.name).join(", ")} · {r.state}</button></li>)}</ul>
        : <Empty title="No comparisons of this case set yet" hint="Choose models above and run the first comparison." />}
    </section>}
    {runId && run.isPending && <Loading label="Loading the comparison" />}
    {run.isError && <ErrorState error={run.error} retry={() => void run.refetch()} />}
    {run.data && runSet.data && <Results run={run.data} set={runSet.data} focus={focusTarget === "oc-results"}
      onDeleted={afterDeletion("run", run.data.id, { run: null })} />}
  </div>;
}
