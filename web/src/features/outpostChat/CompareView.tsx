/**
 * Freeze recorded Outpost turns into a case set, replay each saved request to several
 * installed Ollama models, and read the replies side by side with their measurements
 * and grades. Opening this view reads only the lab's own saved records; Ollama is asked
 * for its model list, and sent requests, only when the person presses a button.
 */

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { type ReactNode, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { api } from "../../api/client";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import { useDetail } from "../recorder/queries";
import type { RecorderStatus } from "../recorder/types";
import { evidencePath, root, useCaseSet, useOverview, useRun } from "./queries";
import type { CaseSet, Grade, Installed, OutpostQuestions, Result, Run } from "./types";
import "./outpostChat.css";

const ms = (value: number | null | undefined) => value == null ? "Unavailable" : `${formatCount(Math.round(value))} ms`;
const count = (value: number | null | undefined) => value == null ? "Unavailable" : formatCount(value);
const bytes = (value: number | null | undefined) => value == null ? "Unavailable" : `${(value / 1e9).toFixed(2)} GB`;

const VERDICTS: Record<string, string> = {
  correct: "Right, citing the passage", "correct-uncited": "Right, passage not cited", missed: "Said it could not, though the passage was given",
  "not-retrieved": "Said it could not; the passage was not given", wrong: "Wrong", refused: "Declined rightly",
  "made-up": "Answered what the passages do not hold", failed: "Failed",
};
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
      request Outpost sent to Ollama: its system prompt, passages, earlier turns, tool definitions and settings. Later replays send those same bytes,
      so only the model changes.</p>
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

function OutpostList() {
  const [asked, setAsked] = useState(false);
  const query = useQuery({ networkMode: "always", retry: false, enabled: asked, queryKey: ["outpostChat", "outpost-questions"],
    queryFn: ({ signal }) => api.get<OutpostQuestions>(`${root}/outpost-questions`, { signal }) });
  return <section className="rec-section" aria-labelledby="oc-outpost-q">
    <h3 id="oc-outpost-q">Outpost’s own graded questions</h3>
    <p>Outpost keeps {asked && query.data ? query.data.questions.length : "its own"} evaluation questions, each naming the passage that answers it and patterns a right answer must
      match, or saying that its library does not answer it. When a recorded question is word for word one of these, its case is graded by Outpost’s own
      rules. The lab only reads these files; it never changes the Outpost checkout. Outpost’s tool questions are left out: they are judged over several tool
      rounds, and a replay sends one request.</p>
    <Explained action="outpostChat.outpost.read">
      {control => <button className="button" {...control} disabled={query.isFetching} onClick={() => setAsked(true)}>Read Outpost’s question list</button>}
    </Explained>
    {asked && query.isPending && <Loading label="Reading Outpost’s question file" />}
    {query.isError && <ErrorState error={query.error} retry={() => void query.refetch()} />}
    {query.data && <details><summary>{query.data.questions.length} questions from {query.data.checkout}</summary>
      <p className="oc-small">Read from {Object.entries(query.data.files).map(([file, sha]) => `${file} (SHA-256 ${sha.slice(0, 12)}…)`).join(" and ")}.
        To use one, import Outpost’s evaluation documents into a recorder session and ask the question there word for word.</p>
      <ol className="rec-list">{query.data.questions.map(q => <li key={q.id}><strong>{q.question}</strong>{" "}
        <span className="oc-small">{q.answered_by ? `answered by “${q.answered_by.heading}” in ${q.answered_by.document}` : `not answered by the library: ${q.why ?? ""}`}</span></li>)}</ol>
    </details>}
  </section>;
}

function SetDetail({ set }: { set: CaseSet }) {
  return <TableScroll label={`Cases in ${set.name}`}>
    <table className="oc-table">
      <caption>Cases in “{set.name}”</caption>
      <thead><tr><th scope="col">Case</th><th scope="col">Question</th><th scope="col">Recorded with</th><th scope="col">Passages</th><th scope="col">Grading</th></tr></thead>
      <tbody>{set.cases.map(c => <tr key={c.id}><th scope="row">{c.id}</th><td>{c.question}</td>
        <td>{c.recorded_model}<br /><span className="oc-small">{formatCount(c.request_bytes)} bytes, SHA-256 {c.request_sha256.slice(0, 12)}…</span></td>
        <td>{c.passages} {c.passages === 1 ? "passage" : "passages"}{c.settings.tools ? ` · ${c.settings.tools} ${c.settings.tools === 1 ? "tool" : "tools"}` : ""}</td>
        <td>{c.outpost_rule ? `Outpost’s rule “${c.outpost_rule.id}”` : "You grade it"}</td></tr>)}</tbody>
    </table>
  </TableScroll>;
}

function Runner({ set, onStarted }: { set: CaseSet; onStarted: (id: string) => void }) {
  const [asked, setAsked] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const client = useQueryClient();
  const installed = useQuery({ networkMode: "always", retry: false, enabled: asked, queryKey: ["outpostChat", "models"],
    queryFn: ({ signal }) => api.get<Installed>(`${root}/models`, { signal }) });
  const start = useMutation({ networkMode: "always", retry: false,
    mutationFn: () => api.post<{ id: string }>(`${root}/sets/${encodeURIComponent(set.id)}/runs`, { models }),
    onSuccess: run => { void client.invalidateQueries({ queryKey: ["outpostChat"] }); onStarted(run.id); } });
  const pick = useExplained("outpostChat.run.model");
  return <section className="rec-section" aria-labelledby="oc-runner">
    <h3 id="oc-runner">Compare models on this case set</h3>
    <p>Each case’s saved request goes to each chosen model with one field changed: <code>model</code>. Everything else, including Outpost’s temperature, stays as
      recorded, so the same model can still answer differently on another try. Tool rounds are not run again: a replay is one request and one reply.</p>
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

function Verdict({ result, run }: { result: Result; run: Run }) {
  const person = run.person_grades[`${result.case_id}|${result.model}`];
  if (result.outpost_grade) {
    const grade = result.outpost_grade.grade;
    return <span className={`oc-verdict oc-verdict--${grade ?? "none"}`}>{VERDICTS[result.outpost_grade.verdict]}</span>;
  }
  return person ? <span className={`oc-verdict oc-verdict--${person.grade}`}>{GRADES[person.grade]} (your grade)</span>
    : <span className="oc-verdict oc-verdict--none">Not graded yet: no Outpost rule for this question</span>;
}

function Cell({ run, result, helpIds }: { run: Run; result: Result; helpIds: string }) {
  const reply = result.reply;
  return <div className="oc-cell">
    <Verdict result={result} run={run} />
    {result.state !== "complete" && <p role="alert">{result.state === "partial" ? "The reply ended without Ollama’s final message." : result.error?.message ?? result.state}</p>}
    {reply && <pre className="oc-reply" tabIndex={0} aria-label={`Reply of ${result.model} to ${result.case_id}`}>{reply.content || "(no reply text)"}</pre>}
    {reply?.thinking && <details><summary>Thinking text ({formatCount(reply.thinking.length)} characters)</summary>
      <pre className="oc-reply">{reply.thinking}</pre></details>}
    <dl className="oc-figures">
      <div><dt>Prompt</dt><dd>{count(reply?.usage.prompt_eval_count)}</dd></div>
      <div><dt>Generated</dt><dd>{count(reply?.usage.eval_count)}</dd></div>
      <div><dt>First token</dt><dd>{ms(reply?.first_token_ms)}</dd></div>
      <div><dt>Total</dt><dd>{ms(result.total_ms)}</dd></div>
      <div><dt>Loading</dt><dd>{ms(reply?.timings_ns.load_duration != null ? reply.timings_ns.load_duration / 1e6 : null)}</dd></div>
    </dl>
    {!result.outpost_grade && result.reply && <GradeCell run={run} result={result} helpId={`oc-grade-help-${run.id}`} />}
    <span className="oc-small">Evidence:{" "}
      <a data-action="outpostChat.results.request" aria-describedby={`${helpIds}-request`} href={evidencePath(run.id, result.index, "request")}
        target="_blank" rel="noreferrer" aria-label={`exact request ${result.case_id} ${result.model}`}>exact request</a>{" · "}
      <a data-action="outpostChat.results.response" aria-describedby={`${helpIds}-response`} href={evidencePath(run.id, result.index, "response")}
        target="_blank" rel="noreferrer" aria-label={`exact response ${result.case_id} ${result.model}`}>exact response</a></span>
  </div>;
}

/** Total time per case and model, as horizontal bars: plain SVG, with the same numbers in the table. */
function TimeChart({ run, set }: { run: Run; set: CaseSet }) {
  const rows = run.results.filter(r => r.total_ms != null);
  if (!rows.length) return null;
  const max = Math.max(...rows.map(r => r.total_ms!));
  const colours = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-7)"];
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
    <p className="oc-small">The solid part of each bar is the wait for the first token (reply or thinking text); the pale part is the rest of the reply.
      Times are the lab’s clock on this Mac for {set.cases.length} cases. Each case ran once: another run can be faster or slower. Each total includes any time Ollama spent
      loading the model for that request, which it reports as the Loading figure.</p>
  </figure>;
}

function gaps(run: Run) {
  return run.results.filter(r => {
    const g = r.outpost_grade;
    if (g) return g.grade === "wrong" && (g.verdict !== "not-retrieved");
    return run.person_grades[`${r.case_id}|${r.model}`]?.grade === "wrong";
  });
}

function GapPanel({ run, set }: { run: Run; set: CaseSet }) {
  const found = gaps(run);
  const retrieval = run.results.filter(r => r.outpost_grade?.verdict === "not-retrieved");
  return <section className="rec-section" aria-labelledby="oc-gap">
    <h3 id="oc-gap">A gap worth taking further</h3>
    <p>Before changing the model, check what it was given. If the passage that answers was never in the request, the gap is in search, not in the model:
      tuning cannot teach a model a fact it was not shown. Fix retrieval or the prompt first, record again and compare again.</p>
    {retrieval.length > 0 && <p>{retrieval.length} {retrieval.length === 1 ? "reply" : "replies"} failed because the passage was not given. That is a retrieval gap.</p>}
    {found.length ? <div className="oc-gap">
      <p>{found.length} {found.length === 1 ? "reply was" : "replies were"} wrong although the request carried what was needed:</p>
      <ul>{found.map(r => <li key={r.index}>{r.model} on “{set.cases.find(c => c.id === r.case_id)?.question}”
        ({r.outpost_grade ? VERDICTS[r.outpost_grade.verdict] : "your grade: wrong"})</li>)}</ul>
      <p>The lab’s chat tuning lesson trains an adapter on the full-precision Qwen3-0.6B, the same model family as <code>qwen3:0.6b</code> but not the same
        file: Ollama’s copy is quantised to about 4 bits. The lesson uses its own fixed held-back questions; it cannot yet take these cases as its checks.
        Keep this case set: after tuning and exporting, the same cases are the test the tuned model has to pass.</p>
      <Link to="/train/chat-tuning">Take this gap to tuning</Link>
    </div> : <p>No reply here is graded wrong with the needed text in its request{run.results.some(r => !r.outpost_grade && !run.person_grades[`${r.case_id}|${r.model}`])
      ? ". Some replies are not graded yet: read them and grade them first" : ""}.</p>}
  </section>;
}

function Results({ run, set, focus }: { run: Run; set: CaseSet; focus: boolean }) {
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
      {run.state === "running" && <>
        <p aria-live="polite">{run.progress ? `${run.progress.done} of ${run.progress.total} replies done.` : "Running."}</p>
        <Explained action="outpostChat.run.stop">
          {control => <button className="button" {...control} disabled={stop.isPending || run.progress?.state === "stopping"} onClick={() => stop.mutate()}>Stop comparison</button>}
        </Explained></>}
      {run.error && <p role="alert">{run.error.message} {run.error.hint}</p>}
      <VisualReading
        what={<>Each row is one frozen case; each column is one model given exactly the same request.</>}
        how={<>Read the reply first, then its grade. A grade from Outpost’s rules is shown in words; a case without one waits for your grade. The figures
          are Ollama’s token counts and the lab’s timings.</>}
        why={<>With the request fixed, a difference between columns comes from the model, or from sampling, since Outpost asks for some randomness.</>}
        notice={<>Compare “First token” with “Total”: a reply that thinks first spends most of its time before any answer text.</>}
        source={<>Saved replay records for this comparison, with the exact bytes sent and received (the evidence links). Prompt and generated counts are
          Ollama’s <code>prompt_eval_count</code> and <code>eval_count</code>; times are the lab’s clock from sending the request.</>}
        limits={<>One run per case and model: not enough to say one model is better in general. Outpost’s rules match patterns in the reply text; they cannot
          tell whether a cited passage really supports a sentence. Grading reads the model’s raw reply, before Outpost’s own citation clean-up.</>} />
      {run.results.some(r => !r.outpost_grade && r.reply) && <ControlHelp {...help.help} describedId={gradeHelp} />}
      {run.results.length > 0 && <><ControlHelp id="outpostChat.results.request" describedId={`oc-evidence-${run.id}-request`} />
        <ControlHelp id="outpostChat.results.response" describedId={`oc-evidence-${run.id}-response`} /></>}
      <TableScroll label="Replies by case and model">
        <table className="oc-table">
          <caption>Replies by case and model</caption>
          <thead><tr><th scope="col">Case</th>{run.models.map(m => <th key={m.name} scope="col">{m.name}</th>)}</tr></thead>
          <tbody>{set.cases.map(c => <tr key={c.id}><th scope="row">{c.id}. {c.question}
            {c.outpost_rule && <p className="oc-small">Outpost rule “{c.outpost_rule.id}”{c.outpost_rule.question.answered_by ? "" : ": the library does not answer this"}.</p>}</th>
            {run.models.map(m => { const r = byCase(c.id, m.name); return <td key={m.name}>{r ? <Cell run={run} result={r} helpIds={`oc-evidence-${run.id}`} /> : "Not run"}</td>; })}</tr>)}</tbody>
        </table>
      </TableScroll>
      <TableScroll label="Models in this comparison">
        <table className="oc-table">
          <caption>Models in this comparison</caption>
          <thead><tr><th scope="col">Model</th><th scope="col">Size on disk</th><th scope="col">Memory Ollama reported holding</th><th scope="col">Digest</th></tr></thead>
          <tbody>{run.models.map(m => <tr key={m.name}><th scope="row">{m.name} <span className="oc-small">{m.parameter_size} · {m.quantization}</span></th>
            <td>{bytes(m.size)}</td><td>{m.memory ? `${bytes(m.memory.size)} (context ${count(m.memory.context_length)})` : "Not reported"}</td>
            <td><code>{m.digest.slice(0, 12)}</code></td></tr>)}</tbody>
        </table>
      </TableScroll>
      <p className="oc-small">Memory is what Ollama’s <code>/api/ps</code> said it held for the model just after its cases, including the space for the context
        window; it is not a peak.</p>
      <TimeChart run={run} set={set} />
      <details className="oc-block"><summary>The code that replays and grades</summary>
        <CodeExcerpt name="outpost_replay" /><CodeExcerpt name="outpost_judge" disclosureTitle="Outpost’s rules, re-implemented" /></details>
    </section>
    {run.state !== "running" && <GapPanel run={run} set={set} />}
  </>;
}

export function CompareView({ status }: { status: RecorderStatus }) {
  const [params, setParams] = useSearchParams();
  const overview = useOverview();
  const [focusTarget, setFocusTarget] = useState<string | null>(null);
  const setId = params.get("set") ?? overview.data?.sets[0]?.id ?? "";
  const runId = params.get("run") ?? "";
  const set = useCaseSet(setId);
  const run = useRun(runId);
  const runSet = useCaseSet(run.data?.set_id ?? "");
  const choose = (values: Record<string, string | null>, focus: string) => {
    const next = new URLSearchParams(params);
    next.set("view", "compare");
    for (const [key, value] of Object.entries(values)) { if (value == null) next.delete(key); else next.set(key, value); }
    setParams(next);
    setFocusTarget(focus);
  };
  const runs = (overview.data?.runs ?? []).filter(r => !setId || r.set_id === setId);
  return <div className="oc-compare">
    <section className="rec-section"><h2>Compare models on Outpost’s questions</h2>
      <p>Outpost answers a question by sending a local model one request: instructions, passages from your documents and the question. Here you keep
        some of those recorded requests as a fixed test, send each one unchanged to other installed models, and read what each model does with exactly the same
        input. That is how a team decides whether a different model, a better prompt or better search would help, before thinking about training.</p>
    </section>
    {overview.isPending && <Loading label="Loading saved case sets and comparisons" />}
    {overview.isError && <ErrorState error={overview.error} retry={() => void overview.refetch()} />}
    <Freeze status={status} onMade={id => choose({ set: id, run: null }, "oc-set")} />
    <OutpostList />
    {overview.data && <section className="rec-section" aria-labelledby="oc-set">
      <Target id="oc-set" focus={focusTarget === "oc-set"}>Case sets</Target>
      {overview.data.sets.length ? <>
        <Explained id="outpostChat.sets.set">
          {control => <label className="rec-field">Case set<select {...control} value={setId} onChange={e => choose({ set: e.target.value, run: null }, "")}>
            {overview.data.sets.map(s => <option key={s.id} value={s.id}>{s.name} · {s.case_count} cases · {s.created_at}</option>)}
          </select></label>}
        </Explained>
        {set.isPending && <Loading label="Loading the case set" />}
        {set.isError && <ErrorState error={set.error} retry={() => void set.refetch()} />}
        {set.data && <SetDetail set={set.data} />}
        {set.data?.skipped.length ? <p className="oc-small">{set.data.skipped.length} chosen turns were left out: {set.data.skipped[0]?.reason}</p> : null}
      </> : <Empty title="No case sets yet" hint="Freeze recorded turns above to make the first one." />}
    </section>}
    {set.data && <Runner set={set.data} onStarted={id => choose({ run: id }, "oc-results-target")} />}
    {overview.data && <section className="rec-section" aria-labelledby="oc-results-target">
      <Target id="oc-results-target" focus={focusTarget === "oc-results-target"}>Comparisons of this case set</Target>
      {runs.length ? <ul className="rec-list">{runs.map(r => <li key={r.id}>
        <button className="button button--small" data-no-explain="selection" aria-pressed={r.id === runId}
          onClick={() => choose({ run: r.id }, "oc-results")}>{r.created_at} · {r.models.map(m => m.name).join(", ")} · {r.state}</button></li>)}</ul>
        : <Empty title="No comparisons of this case set yet" hint="Choose models above and run the first comparison." />}
    </section>}
    {runId && run.isPending && <Loading label="Loading the comparison" />}
    {run.isError && <ErrorState error={run.error} retry={() => void run.refetch()} />}
    {run.data && runSet.data && <Results run={run.data} set={runSet.data} focus={focusTarget === "oc-results"} />}
  </div>;
}
