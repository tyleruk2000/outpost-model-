/**
 * Section 7 of the evaluation lesson (`/evaluation/judge`): a model used as a scorer, measured
 * against the code scorer on replies whose answer can be checked. The person chooses a
 * scoring run, a judge model and the judge prompts (each one's text shown whole), sees the
 * plan's cost, starts it, follows the run as a flow and reads, per prompt, the agreement table
 * with its counts and kappa, every reply on which the judge and the code disagree (with what
 * the judge wrote), the leniency, the self-agreement at the judge's temperature, the wording
 * test and the order test.
 *
 * The judge samples tuning replies only (`judge._eligible`), half right and half not by the
 * tolerant scorer, so its rates are on that balanced sample and never on held-out cases; the
 * page says it is never trusted where nothing checks it. Every sentence is chosen by the
 * server's `statements` (`report.judge_report`), each only when the run's own counts show it;
 * nothing here claims more for a judge than the counted agreement on this set.
 */
import { useMutation, useQuery, useQueryClient, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  callQuery, connect, isGoing, judgeReportQuery, overviewQuery, plan as makePlan, resume, start, stop, useRunPoll,
  type CaseSet, type JudgeListed, type JudgePromptReport, type JudgePromptText, type JudgeReport, type JudgeSpec,
  type Overview, type RunState, type SetSummary,
} from "./evaluationApi";
import { judgePlanFlow, judgeRunFlow } from "./judgeFlow";
import { sentInterval } from "./ScorerTable";
import { RunStatus } from "./Score";
import { judgeStatement, OUTCOME_WORDS, runLabel, STATE_WORDS, VERDICT_WORDS } from "./evaluationWords";

/** The shipped judge prompts, used when a set keeps none of its own (`judge.prompts_of`). */
function judgePromptsOf(set: CaseSet, overview: Overview): JudgePromptText[] {
  return ((set.judge_prompts as JudgePromptText[] | undefined) ?? (overview as Overview & { judge_prompts?: JudgePromptText[] }).judge_prompts ?? []);
}

function JudgedReply({ setId, entry }: { setId: string; entry: JudgeListed }) {
  const [open, setOpen] = useState(false);
  const reply = useQuery({ ...callQuery(setId, entry.judged), enabled: open });
  return <li>
    <span>{entry.case ?? "a case"}: the code scorer said {entry.code ? OUTCOME_WORDS[entry.code] : "not right"}; the judge said {entry.verdict ? VERDICT_WORDS[entry.verdict] : "nothing it could read"}{entry.judge_reply != null ? <>, writing <code className="ev-quote">{entry.judge_reply}</code></> : ""}.</span>
    {" "}<Explained action="evaluation.judge.show_reply">{control => <button {...control} type="button" className="button button--quiet" aria-expanded={open} onClick={() => setOpen(o => !o)}>{open ? "Hide the reply judged" : "Show the reply judged"}</button>}</Explained>
    {open && (reply.isPending ? <Loading label="Reading the saved reply" />
      : reply.isError ? <ErrorState error={reply.error} retry={() => void reply.refetch()} />
        : <pre className="ev-reply">{reply.data.reply ?? "The saved reply is no longer kept."}</pre>)}
  </li>;
}

function PromptPanel({ setId, report, prompt, text }: { setId: string; report: JudgeReport; prompt: JudgePromptReport; text: JudgePromptText | undefined }) {
  const first = String(report.seeds[0] ?? "");
  const table = prompt.tables[first];
  const ag = prompt.agreement;
  const own = report.statements.filter(s => "prompt" in s && s.prompt === prompt.id);
  return <section className="ev-detail" aria-labelledby={`ev-judge-${prompt.id}`}>
    <h3 id={`ev-judge-${prompt.id}`}>Prompt {prompt.id}{prompt.inverted ? " (asks whether the reply is wrong, so its YES is read as not correct)" : ""}</h3>
    {text && <details className="ev-details"><summary>The judge prompt, word for word</summary><pre className="ev-reply">{text.text}</pre></details>}
    {table && <TableScroll label={`The judge against the code scorer, prompt ${prompt.id}`}>
      <table className="data-table teaching-table">
        <caption>Judge verdicts at seed {first} against the tolerant code scorer, on a sample chosen half right, half not</caption>
        <thead><tr><th scope="col">Code scorer</th><th scope="col">Judge: correct</th><th scope="col">Judge: not correct</th><th scope="col">No verdict</th></tr></thead>
        <tbody>
          <tr><th scope="row">Right</th><td className="ev-num">{formatCount(table.code_right.right)}</td><td className="ev-num">{formatCount(table.code_right["wrong-answer"])}</td><td className="ev-num">{formatCount(table.code_right["no-verdict"])}</td></tr>
          <tr><th scope="row">Not right</th><td className="ev-num">{formatCount(table.code_not_right.right)}</td><td className="ev-num">{formatCount(table.code_not_right["wrong-answer"])}</td><td className="ev-num">{formatCount(table.code_not_right["no-verdict"])}</td></tr>
        </tbody>
      </table>
    </TableScroll>}
    <ul className="ev-readings">
      <li>Agreed with the code scorer: <PassRate right={ag.observed_rate.k} total={ag.observed_rate.n} unit="cases" of="reply" interval={sentInterval(ag.observed_rate)} />{ag.no_verdict ? `; ${formatCount(ag.no_verdict)} with no verdict are counted apart` : ""}.</li>
      <li><GlossaryTerm term="Cohen's kappa (agreement)">Cohen’s kappa</GlossaryTerm>: {ag.kappa == null ? "not defined (one of the two said the same for every reply)" : ag.kappa.toFixed(2)}, on a sample chosen half right, half not; both figures depend on that mix and do not apply to a run’s own.</li>
      <li>Called correct when the code scorer marks them not right: {prompt.lenient.m ? <PassRate right={prompt.lenient.rate.k} total={prompt.lenient.rate.n} unit="cases" of="reply" interval={sentInterval(prompt.lenient.rate)} explain={false} /> : "none of the replies judged is one the code scorer marks not right"}.</li>
      <li>Asked twice: {prompt.self_agreement.shown && prompt.self_agreement.same != null
        ? `the same verdict at seeds ${prompt.self_agreement.seeds.join(" and ")} on ${formatCount(prompt.self_agreement.same)} of ${formatCount(prompt.self_agreement.same + (prompt.self_agreement.different ?? 0))} replies, at temperature ${prompt.self_agreement.temperature ?? "(not recorded)"}${prompt.self_agreement.temperature ? ", where some difference is the sampling asked for" : ""}`
        : "one judge seed only, so self-agreement was not measured"}.</li>
    </ul>
    {own.length > 0 && <ul className="ev-statements">{own.map((s, i) => <li key={i}>{judgeStatement(s)}</li>)}</ul>}
    {prompt.disagreements.length > 0 && <details className="ev-details">
      <summary>The {formatCount(prompt.disagreements.length)} {prompt.disagreements.length === 1 ? "reply" : "replies"} where the judge and the code scorer disagree</summary>
      <ul className="ev-disagree">{prompt.disagreements.map(d => <JudgedReply key={`${d.judged}-${d.seed}`} setId={setId} entry={d} />)}</ul>
    </details>}
    {prompt.no_verdicts.length > 0 && <details className="ev-details">
      <summary>The {formatCount(prompt.no_verdicts.length)} {prompt.no_verdicts.length === 1 ? "reply" : "replies"} the judge gave no verdict on</summary>
      <ul className="ev-disagree">{prompt.no_verdicts.map(d => <JudgedReply key={`${d.judged}-${d.seed}`} setId={setId} entry={d} />)}</ul>
    </details>}
  </section>;
}

function JudgeResults({ setId, runId, texts }: { setId: string; runId: string; texts: JudgePromptText[] }) {
  const report = useQuery(judgeReportQuery(runId));
  if (report.isPending) return <Loading label="Reading the judge run’s figures" />;
  if (report.isError) return <ErrorState error={report.error} retry={() => void report.refetch()} />;
  const r = report.data;
  if (!r.prompts.length && !r.order.length) return <Empty title="No verdict read yet" hint="The judge run has no call that ended ok; resume it or start another." />;
  const others = r.statements.filter(s => !("prompt" in s));
  return <div className="ev-part">
    <p>{r.model ?? "The judge"} judged {r.chosen ? `${formatCount(r.chosen.right + r.chosen.not_right)} replies (${formatCount(r.chosen.right)} right and ${formatCount(r.chosen.not_right)} not right by the tolerant scorer) and ${formatCount(r.chosen.pairs)} pairs` : "the replies chosen"}, at seeds {r.seeds.join(" and ")} and temperature {r.temperature ?? "(not recorded)"}. These figures are about this judge on these replies of this set only.</p>
    {r.prompts.map(p => <PromptPanel key={p.id} setId={setId} report={r} prompt={p} text={texts.find(t => t.id === p.id)} />)}
    {r.wording.map(w => <section key={`${w.plain}-${w.inverted}`} className="ev-detail" aria-label={`The wording test, ${w.plain} against ${w.inverted}`}>
      <h3>Turning the question round: {w.plain} against {w.inverted}</h3>
      <p>On the {formatCount(w.m)} replies both prompts gave a verdict on at seed {w.seed}, the verdict turned round with the question on {formatCount(w.consistent)} and did not on {formatCount(w.not_turned)}.</p>
    </section>)}
    {r.order.map(o => {
      const counts = o.seeds[String(o.seed)];
      return <section key={o.prompt} className="ev-detail" aria-label={`The order test, prompt ${o.prompt}`}>
        <h3>The order of two replies: prompt {o.prompt}</h3>
        {counts ? <p>Of {formatCount(counts.m)} pairs with a choice in both orders at seed {o.seed}: the right reply both times {formatCount(counts.consistent)}, the first reply both times {formatCount(counts.first_both)}, the second both times {formatCount(counts.second_both)}, the wrong reply both times {formatCount(counts.wrong_both)}; no choice in one order or both {formatCount(counts.no_choice)}.</p>
          : <p>No pair was asked at the first judge seed.</p>}
      </section>;
    })}
    {others.length > 0 && <ul className="ev-statements">{others.map((s, i) => <li key={i}>{judgeStatement(s)}</li>)}</ul>}
  </div>;
}

export function JudgeTab({ overview, chosen, set, cases, next }: {
  overview: Overview; chosen: SetSummary | undefined; set: UseQueryResult<CaseSet>; cases: string; next: string;
}) {
  const client = useQueryClient();
  const value = set.data;
  const link = useMutation({ mutationFn: connect, onSuccess: () => void client.invalidateQueries({ queryKey: overviewQuery.queryKey }) });
  const listed = (link.data?.models ?? overview.listed ?? []).map(m => m.name);
  const sources = overview.runs.filter(r => r.set_id === value?.id && r.kind === "score" && r.spec.cases !== "held-out" && !isGoing(r.state));
  const judgeRuns = overview.runs.filter(r => r.set_id === value?.id && r.kind === "judge");
  const texts = value ? judgePromptsOf(value, overview) : [];
  const [source, setSource] = useState("");
  const [model, setModel] = useState("");
  const [prompts, setPrompts] = useState<string[] | null>(null);
  const [replies, setReplies] = useState(20);
  const [pairs, setPairs] = useState(5);
  const [shownRun, setShownRun] = useState<string | null>(null);
  const sourceId = sources.some(r => r.id === source) ? source : (sources.find(r => r.state === "complete") ?? sources[0])?.id ?? "";
  const modelName = listed.includes(model) ? model : listed[0] ?? "";
  const promptIds = prompts ?? texts.map(t => t.id);
  const spec: JudgeSpec = { kind: "judge", source_run: sourceId, model: modelName, prompts: promptIds, replies, pairs };
  const ready = !!value && !!sourceId && !!modelName && promptIds.length > 0;
  const key = JSON.stringify(spec);
  const planned = useQuery({ queryKey: ["evaluation", "plan", value?.id, "judge", key], queryFn: ({ signal }) => makePlan(value!.id, spec, signal), enabled: ready });
  const runId = (shownRun && judgeRuns.some(r => r.id === shownRun) ? shownRun : null)
    ?? (overview.running?.kind === "judge" && overview.running.set_id === value?.id ? overview.running.id : null) ?? judgeRuns[0]?.id ?? null;
  const poll = useRunPoll(runId);
  const view = poll.view;
  const line = useRef<HTMLDivElement>(null);
  // After Start, Stop or Resume the run's status line takes the focus once it is drawn. Before
  // the first judge run there is no line until the overview read again lists the run, so the
  // wish is kept and tried after every render until the line is there, not in the next frame.
  const wantsFocus = useRef(false);
  useEffect(() => { if (wantsFocus.current && line.current) { line.current.focus(); wantsFocus.current = false; } });
  const [, redraw] = useState(0);
  const focusLine = () => { wantsFocus.current = true; redraw(n => n + 1); };
  const begin = useMutation({ mutationFn: () => start(value!.id, spec), onSuccess: record => {
    setShownRun(record.id);
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    focusLine();
  } });
  const halt = useMutation({ mutationFn: (id: string) => stop(id), onSuccess: () => { poll.retry(); focusLine(); } });
  const carryOn = useMutation({ mutationFn: (id: string) => resume(id), onSuccess: record => {
    setShownRun(record.id);
    void client.invalidateQueries({ queryKey: overviewQuery.queryKey });
    focusLine();
  } });
  const lastState = useRef<RunState | undefined>(undefined);
  useEffect(() => {
    const was = lastState.current;
    lastState.current = view?.state;
    if (was && isGoing(was) && view && !isGoing(view.state)) void client.invalidateQueries({ queryKey: ["evaluation"] });
  }, [view, client]);
  const startHelp = useExplained("evaluation.judge.start", "action");
  const promptHelp = useExplained("evaluation.judge.prompt");
  const flow = useMemo(() => view ? judgeRunFlow(view) : planned.data ? judgePlanFlow(planned.data) : undefined, [view, planned.data]);
  const going = overview.running && isGoing(overview.running.state) ? overview.running : null;

  if (!chosen) return <Empty title="No set yet" hint="Open the shipped garden set or make one on the Cases step first." action={<Link className="button" to={cases}>Open the cases</Link>} />;
  if (set.isPending) return <Loading label="Reading the set" />;
  if (set.isError || !value) return <ErrorState error={set.error} retry={() => void set.refetch()} />;
  const blocked = !planned.data || planned.data.refusals.length > 0 || planned.data.calls === 0 || begin.isPending || !!going;

  return <div className="ev-stack">
    <section className="ev-section" aria-labelledby="ev-judge">
      <h2 id="ev-judge">A model as the scorer</h2>
      <p>A <GlossaryTerm term="LLM-as-a-judge (judge model)">judge</GlossaryTerm> is a model asked whether a reply is right. It is a scorer with its own errors, so here it is measured against the tolerant code scorer on replies whose answer can be checked: how often the two agree, where they disagree, whether the judge agrees with itself when asked twice, and whether its verdict follows the wording of the question or the <GlossaryTerm term="Position effect (order effect)">order of two replies</GlossaryTerm>.</p>
      <p>The judge is never run on the held-out cases here: its sample is drawn from tuning replies only, so every verdict it gives is checked against the code scorer on the same replies. On cases with no checkable answer nothing on this page can tell you a judge’s error rate, and nothing here claims more for this judge than the agreement counted on this set.</p>
      {!sources.length ? <p>No ended scoring run of this set yet: score some tuning cases on the Score step first; the judge reads those saved replies.</p> : <>
        {!listed.length && <div className="ev-actions">
          <Explained action="evaluation.judge.connect">{control => <button {...control} type="button" className="button" disabled={link.isPending} onClick={() => link.mutate()}>Connect to local Ollama</button>}</Explained>
          <span className="ev-caption">Lists the models on this computer; it sends no question.</span>
        </div>}
        {link.isError && <ErrorState error={link.error} retry={() => link.mutate()} />}
        <div className="ev-fields">
          <Explained id="evaluation.judge.source">{control => <label>Scoring run to judge<select {...control} value={sourceId} onChange={e => setSource(e.target.value)}>
            {sources.map(r => <option key={r.id} value={r.id}>{runLabel(r)}</option>)}</select></label>}</Explained>
          <Explained id="evaluation.judge.model">{control => <label>Judge model<select {...control} value={modelName} disabled={!listed.length} onChange={e => setModel(e.target.value)}>
            {listed.map(name => <option key={name} value={name}>{name}</option>)}</select></label>}</Explained>
          <Explained id="evaluation.judge.replies">{control => <label>Replies to judge<input {...control} type="number" min={2} max={overview.limits.max_judge_replies} value={replies} onChange={e => setReplies(Number(e.target.value))} /></label>}</Explained>
          <Explained id="evaluation.judge.pairs">{control => <label>Pairs, asked in both orders<input {...control} type="number" min={0} max={overview.limits.max_judge_pairs} value={pairs} onChange={e => setPairs(Number(e.target.value))} /></label>}</Explained>
        </div>
        <fieldset className="ev-group">
          <legend>Judge prompts, each shown word for word</legend>
          <span id="ev-judge-prompt-name" hidden>Judge prompt</span>
          <ul className="ev-prompts">{texts.map(t => <li key={t.id}>
            <label className="ev-check"><input type="checkbox" data-explain="evaluation.judge.prompt" aria-labelledby={`ev-judge-prompt-name ev-judge-prompt-${t.id}`} aria-describedby={promptHelp.help.describedId}
              checked={promptIds.includes(t.id)} onChange={e => setPrompts(e.target.checked ? [...promptIds, t.id] : promptIds.filter(p => p !== t.id))} />
              <span id={`ev-judge-prompt-${t.id}`}>{t.id}</span></label>
            <pre className="ev-reply">{t.text}</pre>
          </li>)}</ul>
          <ControlHelp {...promptHelp.help} />
        </fieldset>
        {!ready ? <p className="ev-caption">Choose a run, a model and at least one judge prompt to see the plan.</p>
          : planned.isPending ? <Loading label="Making the judge plan" />
            : planned.isError ? <ErrorState error={planned.error} retry={() => void planned.refetch()} />
              : <div className="ev-part" aria-live="polite">
                <p className="ev-summary">{formatCount(planned.data.calls)} judge {planned.data.calls === 1 ? "call" : "calls"} planned{planned.data.refusals.length ? "; refused, so nothing is looked up or sent." : `: ${formatCount(planned.data.saved)} already in the saved replies, ${formatCount(planned.data.to_send)} to send.`}</p>
                {planned.data.refusals.length > 0 && <div className="ev-refusals" role="alert"><p>This plan cannot start:</p>
                  <ul>{planned.data.refusals.map(r => <li key={`${r.field}-${r.message}`}><code>{r.field}</code>: {r.message}.</li>)}</ul></div>}
              </div>}
        {going && <p role="status">A run is going; a judge run starts when it has ended.</p>}
        <div className="ev-actions">
          <button type="button" className="button button--primary" data-action="evaluation.judge.start" aria-describedby={startHelp.help.describedId} disabled={blocked} onClick={() => begin.mutate()}>Start the judge</button>
          <ControlHelp {...startHelp.help} />
        </div>
        {begin.isError && <ErrorState error={begin.error} />}
      </>}
    </section>

    <section className="ev-section" aria-labelledby="ev-judge-run">
      <h2 id="ev-judge-run">The judge run</h2>
      {judgeRuns.length > 0 && <div className="ev-fields">
        <Explained id="evaluation.judge.run">{control => <label>Judge run shown<select {...control} value={runId ?? ""} onChange={e => setShownRun(e.target.value)}>
          {judgeRuns.map(r => <option key={r.id} value={r.id}>{runLabel(r)}: {STATE_WORDS[r.state].toLowerCase()}</option>)}</select></label>}</Explained>
      </div>}
      {!judgeRuns.length && !runId && <p>No judge run of this set yet.</p>}
      {runId && <RunStatus view={view} error={poll.error} retry={poll.retry} stopping={halt.isPending} onStop={() => halt.mutate(runId)}
        onResume={() => carryOn.mutate(runId)} resuming={carryOn.isPending} actionError={halt.error ?? carryOn.error} line={line} />}
      <div className="ev-frame">
        {flow || (!!runId && !view)
          ? <ProcessFlow label={view ? "This judge run’s path: the replies chosen, the saved replies, the calls sent, the verdicts read and the comparison with the code scorer" : "The judge plan’s path, before anything is sent"}
            record={flow} loading={runId ? "Reading the judge run" : "Making the judge plan"} />
          : <Empty title="No judge plan yet" hint="Choose a scoring run, a model and a judge prompt above to see the plan’s path." />}
      </div>
      {view && !isGoing(view.state) && runId && <JudgeResults setId={value.id} runId={runId} texts={texts} />}
      {view && isGoing(view.state) && <p>The figures are read once the judge run has ended.</p>}
    </section>
    <p><Link className="button" to={next}>Next: prompts, scored</Link></p>
  </div>;
}
