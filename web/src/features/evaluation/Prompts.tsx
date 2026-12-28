/**
 * Section 8 of the evaluation lesson (`/evaluation/prompts`): a prompt is something scored.
 * The prompts scored on the tuning cases side by side with their intervals; every other
 * setting paired with the one with the highest pass rate, with the server's verdict; the leak
 * table (which prompts hold a case's question or answer, by the plan's rules); the simulated
 * optimism of choosing the best of k equally good prompts beside the count of prompt texts
 * tried; and then the one counted look at the held-out cases (`HeldOutCheck`).
 *
 * Comparing prompts is tuning, so it is on the tuning cases only: the report reads no held-out
 * line, and a plan of several prompts on the held-out cases is refused by the server
 * (`plan.held_out_rule`); the step can ask for that plan, which sends nothing, to show the
 * refusal in the server's words. Nothing here says "significant" or "better".
 */
import { useMutation, useQuery, useQueryClient, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { IntervalChart, pairedRow, rateRow, type IntervalRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import { formatDifference, formatRate, pairedCounts, pairedWords, type PairedNames } from "../../components/passRateWords";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  fullReportQuery, isGoing, plan as makePlan, useRunPoll,
  type CaseSet, type FullSetting, type LeakRow, type Overview, type Report, type RunState, type SetSummary,
} from "./evaluationApi";
import { HeldOutCheck } from "./HeldOutCheck";
import { findPair } from "./Noise";
import { sentInterval } from "./ScorerTable";
import { progressLine, settingLabel, STATE_WORDS } from "./evaluationWords";

const PART = { tuning: "tuning", "held-out": "held-out" } as const;
const listCases = (found: readonly { case: string; part: string | null; example?: number }[]) => found.length
  ? found.map(x => `${x.case} (${x.part ? PART[x.part as keyof typeof PART] ?? x.part : "part unknown"}${x.example ? `, worked example ${x.example}` : ""})`).join(", ") : "none";

function LeakTable({ rows, settings }: { rows: readonly LeakRow[]; settings: readonly FullSetting[] }) {
  return <div className="ev-part">
    <h3>The leak table</h3>
    <p>A <GlossaryTerm term="Leak (test-set contamination)">leak</GlossaryTerm> is a case that also shaped the prompt. The table names each prompt that holds a case’s question (in its system text or as a worked example, compared without regard to capitals or spacing) or gives a case’s answer after “Answer:”. A plan refuses every one of these except a worked example of a tuning case, which the report counts apart below. It cannot see a question reworded or with other numbers, a copy inside a worked example’s reply, or an answer written in prose.</p>
    <TableScroll label="Which prompts hold a case">
      <table className="data-table teaching-table">
        <caption>Each prompt of this set and the cases it holds (ids and parts only, no outcome)</caption>
        <thead><tr><th scope="col">Prompt</th><th scope="col">Question in its system text</th><th scope="col">Question as a worked example</th><th scope="col">Answer in its system text</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.prompt}>
          <th scope="row">{row.prompt}</th><td>{listCases(row.system)}</td><td>{listCases(row.examples)}</td><td>{listCases(row.answers)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    {settings.filter(s => s.leak).map(s => {
      const leak = s.leak!;
      return <p key={s.id}>{settingLabel(s)} copies tuning {leak.copied.length === 1 ? "case" : "cases"} {leak.copied.join(", ")} as worked {leak.copied.length === 1 ? "example" : "examples"}, with {leak.copied.length === 1 ? "its answer" : "their answers"}; it was right on {formatCount(leak.copied_right)} of the {formatCount(leak.copied_scored)} scored. With them: <PassRate right={leak.with.k} total={leak.with.n} unit="cases" of="case" interval={sentInterval(leak.with)} />. Without them: <PassRate right={leak.without.k} total={leak.without.n} unit="cases" of="case" interval={sentInterval(leak.without)} />.</p>;
    })}
  </div>;
}

function Comparison({ report }: { report: Report }) {
  const scored = report.settings.filter(s => s.rate.n > 0 && s.rate.rate != null);
  const rows = scored.map(s => rateRow({ id: s.id, label: settingLabel(s), right: s.rate.k, total: s.rate.n, unit: "cases", of: "case", interval: sentInterval(s.rate) }))
    .filter((r): r is IntervalRow => r !== null);
  const top = [...scored].sort((x, y) => y.rate.rate! - x.rate.rate! || x.id.localeCompare(y.id))[0];
  const others = top ? scored.filter(s => s.id !== top.id) : [];
  const paired = others.map(s => {
    const found = findPair(report.pairs, top!.id, s.id);
    if (!found) return null;
    const first = report.settings.find(x => x.id === found.pair.a)!;
    const second = report.settings.find(x => x.id === found.pair.b)!;
    const names: PairedNames = { a: settingLabel(first), b: settingLabel(second), unit: "cases", of: "case" };
    return { id: s.id, setting: s, pair: found.pair, names };
  }).filter((x): x is NonNullable<typeof x> => x !== null);
  const diffRows = paired.map(x => pairedRow({ id: x.id, label: `${x.names.a} minus ${x.names.b}`, paired: x.pair.paired, names: x.names })).filter((r): r is IntervalRow => r !== null);
  return <div className="ev-part">
    {rows.length > 0 && <IntervalChart rows={rows} domain="rate" valueLabel="Pass rate"
      caption="Each setting’s pass rate on the tuning cases, by the tolerant scorer, with its 95% interval"
      source="The server’s report of this set’s scoring runs, one outcome per case at each setting’s smallest seed" />}
    {top && others.length > 0 && <>
      <p>Each other setting paired with the one with the highest pass rate on these cases, {settingLabel(top)}, on the {formatCount(report.finished.cases)} tuning cases every setting has finished. The highest of several on the same cases is expected to be a little high (below), so the pairs say only what these cases show.</p>
      <p className="ev-summary">Prompt texts tried on this set’s tuning cases so far: {formatCount(report.prompts_tried)}. Choosing one of them on these same cases is itself tuning: these cases have shaped the choice, so only the held-out cases can check it.</p>
      <TableScroll label="Each setting paired with the highest">
        <table className="data-table teaching-table">
          <caption>Paired on the same tuning cases, one outcome per case at each setting’s smallest seed</caption>
          <thead><tr><th scope="col">Paired with</th><th scope="col">Disagreements</th><th scope="col">Difference (95% paired interval)</th><th scope="col">What these cases show</th></tr></thead>
          <tbody>{paired.map(x => {
            const p = x.pair.paired;
            return <tr key={x.id}>
              <th scope="row">{settingLabel(x.setting)}</th>
              <td>{pairedCounts(p, x.names)}</td>
              <td className="ev-num">{p.difference == null ? "none" : `${formatDifference(p.difference)}${p.shown && p.low != null && p.high != null ? ` (${formatDifference(p.low)} to ${formatDifference(p.high)})` : " (no interval)"}`}</td>
              <td>{pairedWords(p.verdict, x.names)}</td>
            </tr>;
          })}</tbody>
        </table>
      </TableScroll>
      {diffRows.length > 0 && <IntervalChart rows={diffRows} domain="difference" valueLabel="Difference in pass rate"
        caption="The difference in pass rate of each pair, with its 95% paired interval"
        source="The server’s report: Bonett and Price’s interval on the paired counts" />}
    </>}
    {top && !others.length && <p>Only one setting is scored on the tuning cases. Score more prompts on the Score step to compare them.</p>}
  </div>;
}

function Optimism({ report }: { report: Report }) {
  return <div className="ev-part">
    <h3>What choosing the highest of several does to its score</h3>
    <p>Each prompt tried on the tuning cases is one more chance for one of them to do well by luck. A simulation shows how much: if k prompts were all equally good, at your average pass rate, the highest one’s score on these cases would on average be this far above their true rate. One run cannot show it, because one held-out pass rate moves by more than this, so these figures are simulated, not measured on your prompts.</p>
    <p>Prompt texts tried on this set’s tuning cases so far, an edited prompt counted again: {formatCount(report.prompts_tried)}.</p>
    {report.optimism.length === 0 ? <p>Nothing scored on the tuning cases yet.</p>
      : <ul className="ev-readings">{report.optimism.map(o => <li key={`${o.model}-${o.temperature}-${o.num_predict}`}>
        {o.model}, temperature {o.temperature}: {!o.shown ? "one prompt scored, so there is no choice to simulate."
          : o.optimism == null ? `${formatCount(o.prompts)} prompts on ${formatCount(o.cases)} cases; not simulated in this reading.`
            : `${formatCount(o.prompts)} prompts on ${formatCount(o.cases)} cases at an average pass rate of ${formatRate(o.mean_rate!)}: the highest one’s score is on average ${formatDifference(o.optimism)} above the true rate, over ${formatCount(o.draws ?? 2000)} simulated draws (seeded).`}
      </li>)}</ul>}
  </div>;
}

function HeldOutRefusal({ set, overview }: { set: CaseSet; overview: Overview }) {
  const models = (overview.listed ?? []).map(m => m.name);
  const tried = useMutation({ mutationFn: () => makePlan(set.id, { kind: "score", models: models.slice(0, 1), prompts: set.prompts.map(p => p.id).slice(0, overview.limits.max_prompts),
    seeds: [1], temperature: 0.7, cases: "held-out" }) });
  const refusal = tried.data?.refusals.find(r => r.field === "cases");
  return <div className="ev-part">
    <p>Comparing prompts is tuning, so it is done on the tuning cases only. Asking the server for a plan of every prompt on the held-out cases shows its refusal; planning sends nothing to Ollama.</p>
    <div className="ev-actions">
      <Explained action="evaluation.prompts.held_out_plan">{control => <button {...control} type="button" className="button" disabled={tried.isPending || !models.length}
        onClick={() => tried.mutate()}>Plan every prompt on the held-out cases</button>}</Explained>
      {!models.length && <span className="ev-caption">Connect on the Score step first: a plan names a model.</span>}
    </div>
    {tried.isPending && <Loading label="Asking the server for the plan" />}
    {tried.isError && <ErrorState error={tried.error} />}
    {tried.data && <div className="ev-refusals" role="alert">{refusal ? <p>The server refused it: <code>cases</code>: {refusal.message}.</p>
      : tried.data.refusals.length ? <ul>{tried.data.refusals.map(r => <li key={`${r.field}-${r.message}`}><code>{r.field}</code>: {r.message}.</li>)}</ul>
        : <p>The server would plan it: this set has one prompt, so there is no choice between prompts on the held-out cases.</p>}</div>}
  </div>;
}

/** The held-out run started or resumed from the check: its calls counted, never an outcome (the run's view has none). */
function HeldOutProgress({ runId }: { runId: string | null }) {
  const client = useQueryClient();
  const poll = useRunPoll(runId);
  const view = poll.view;
  const last = useRef<RunState | undefined>(undefined);
  useEffect(() => {
    const was = last.current;
    last.current = view?.state;
    if (was && isGoing(was) && view && !isGoing(view.state)) void client.invalidateQueries({ queryKey: ["evaluation"] });
  }, [view, client]);
  if (!runId) return null;
  return <div className="ev-part">
    <p className="ev-status" role="status" aria-live="polite">{view ? <>The held-out run: {STATE_WORDS[view.state].toLowerCase()}. {progressLine(view.summary)} Its outcomes are shown only by the check, as a counted look.</> : "Reading the held-out run…"}</p>
    {poll.error != null && <ErrorState error={poll.error} retry={poll.retry} />}
  </div>;
}

export function PromptsTab({ overview, chosen, set, cases }: {
  overview: Overview; chosen: SetSummary | undefined; set: UseQueryResult<CaseSet>; cases: string;
}) {
  const value = set.data;
  const report = useQuery({ ...fullReportQuery(value?.id ?? ""), enabled: !!value });
  const [heldRun, setHeldRun] = useState<string | null>(null);
  if (!chosen) return <Empty title="No set yet" hint="Open the shipped garden set or make one on the Cases step first." action={<Link className="button" to={cases}>Open the cases</Link>} />;
  if (set.isPending) return <Loading label="Reading the set" />;
  if (set.isError || !value) return <ErrorState error={set.error} retry={() => void set.refetch()} />;
  const runs = overview.runs.filter(r => r.set_id === value.id && r.kind === "score");
  const going = !!overview.running && (overview.running.state === "running" || overview.running.state === "stopping");
  return <div className="ev-stack">
    <section className="ev-section" aria-labelledby="ev-prompts">
      <h2 id="ev-prompts">Prompts, scored on the tuning cases</h2>
      <p>A prompt here is a thing being scored, like a model. Choose one on the tuning cases, then check that one once on the held-out cases below.</p>
      {report.isPending ? <Loading label="Reading the report of this set’s runs" />
        : report.isError ? <ErrorState error={report.error} retry={() => void report.refetch()} />
          : !report.data.settings.some(s => s.rate.n > 0) ? <>
            <Empty title="Nothing scored on the tuning cases yet" hint="Score some prompts on the Score step; this step reads their saved results." />
            <LeakTable rows={report.data.leaks} settings={[]} />
          </> : <>
            <Comparison report={report.data} />
            <LeakTable rows={report.data.leaks} settings={report.data.settings} />
            <Optimism report={report.data} />
          </>}
      <HeldOutRefusal set={value} overview={overview} />
    </section>
    <HeldOutCheck set={value} onRun={setHeldRun} going={going} runs={runs} />
    <HeldOutProgress runId={heldRun} />
  </div>;
}
