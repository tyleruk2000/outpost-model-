/**
 * Sections 3 to 6 of the evaluation lesson (`/evaluation/noise`): is a difference noise? One
 * setting's pass rate with its Wilson and bootstrap intervals, one resample stepped through
 * and the 2,000 drawn at once; two settings on the same cases, paired, with the exact test,
 * Bonett and Price's interval, the unpaired interval beside it and the coin runs; how many
 * cases a difference needs; and run-to-run against case-to-case variation from repeated runs
 * of the same setting at several seeds.
 *
 * Every figure is the server's (`report.score_report` with the two settings in `focus`,
 * `report.resample_step`, `stats.cases_needed`), on the tuning cases only: the report reads
 * no held-out line, so nothing here can show a held-out outcome. The page bins the server's
 * 2,000 resampled pass rates for the histogram and computes the worked 5 of 5 and 3 of 5 with
 * the shared `wilson`; it chooses no sentence from a bootstrap interval. Every verdict is the
 * server's, worded by `pairedWords`; nothing here says "significant" or "better".
 */
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatCount, formatPercent } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Histogram } from "../../components/Histogram";
import { IntervalChart, pairedRow, rateRow, type IntervalRow } from "../../components/IntervalChart";
import { LineChart } from "../../components/LineChart";
import { PassRate } from "../../components/PassRate";
import { formatDifference, formatRate, pairedCounts, pairedWords, type PairedNames } from "../../components/passRateWords";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  casesNeededQuery, fullReportQuery, reportQuery, resampleQuery,
  type CaseSet, type FullSetting, type Pair, type Report, type SetSummary,
} from "./evaluationApi";
import { sentInterval } from "./ScorerTable";
import { settingLabel, three } from "./evaluationWords";

const BUCKETS = 20;

/** The server's 2,000 resampled pass rates counted into 20 equal bins from 0 to 1 (counting, not a statistic). */
export function binRates(rates: readonly number[]): { min: number; max: number; counts: number[] } {
  const counts = new Array<number>(BUCKETS).fill(0);
  for (const rate of rates) counts[Math.min(BUCKETS - 1, Math.max(0, Math.floor(rate * BUCKETS)))]! += 1;
  return { min: 0, max: 1, counts };
}

/** The pair of two settings as the server made it, and whether A and B are the other way round in it. */
export function findPair(pairs: readonly Pair[], a: string, b: string): { pair: Pair; swapped: boolean } | null {
  const found = pairs.find(p => (p.a === a && p.b === b) || (p.a === b && p.b === a));
  return found ? { pair: found, swapped: found.a !== a } : null;
}

const options = (settings: readonly FullSetting[], exclude?: string) =>
  settings.filter(s => s.id !== exclude).map(s => <option key={s.id} value={s.id}>{settingLabel(s)}</option>);

/** Section 3, step through one resample: one of the bootstrap's own 2,000 draws, from the server. */
function OneResample({ set, setting }: { set: CaseSet; setting: FullSetting }) {
  const [draw, setDraw] = useState(0);
  const step = useQuery({ ...resampleQuery(set.id, setting.id, Math.max(1, draw)), enabled: draw > 0 });
  const status = useRef<HTMLParagraphElement>(null);
  useEffect(() => { setDraw(0); }, [setting.id]);
  useEffect(() => { if (step.data && draw > 0) status.current?.focus(); }, [step.data, draw]);
  const data = step.data;
  const drawn = new Map<string, number>();
  for (const id of data?.drawn ?? []) drawn.set(id, (drawn.get(id) ?? 0) + 1);
  return <div className="ev-part">
    <h3>One resample</h3>
    <p>Draw as many cases as were scored, from those cases, with repeats allowed: some come up twice, some not at all. Each case drawn brings its outcomes at every seed. The draw’s pass rate is one of the 2,000 below.</p>
    <div className="ev-actions">
      <Explained action="evaluation.noise.resample">{control => <button {...control} type="button" className="button" disabled={step.isFetching || draw >= 2000}
        onClick={() => setDraw(d => d + 1)}>{draw ? "Draw the next resample" : "Draw one resample"}</button>}</Explained>
    </div>
    {draw > 0 && step.isPending && <Loading label="Reading the draw" />}
    {step.isError && <ErrorState error={step.error} retry={() => void step.refetch()} />}
    {data && !data.shown && <p role="status" tabIndex={-1} ref={status}>Too few cases to resample: {formatCount(data.cases.length)} finished, and the bootstrap needs 10. The formula’s interval above is shown instead.</p>}
    {data?.shown && data.right != null && data.total != null && <>
      <p className="ev-summary" role="status" tabIndex={-1} ref={status}>Draw {formatCount(data.draw)} of {formatCount(data.draws)} (seed {data.seed}): {formatCount(data.drawn?.length ?? 0)} cases drawn from {formatCount(data.cases.length)}, {formatCount(data.repeats ?? 0)} of them repeats; {formatCount(data.right)} of {formatCount(data.total)} outcomes right, a pass rate of {formatRate(data.rate!)}.</p>
      <TableScroll label="The cases this resample drew">
        <table className="data-table teaching-table">
          <caption>The cases draw {formatCount(data.draw)} took, with their outcomes at each seed</caption>
          <thead><tr><th scope="col">Case</th><th scope="col">Times drawn</th><th scope="col">Right at its seeds</th></tr></thead>
          <tbody>{data.cases.map(id => <tr key={id}>
            <th scope="row">{id}</th><td className="ev-num">{formatCount(drawn.get(id) ?? 0)}</td>
            <td className="ev-num">{formatCount((data.outcomes[id] ?? []).filter(Boolean).length)} of {formatCount((data.outcomes[id] ?? []).length)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>
    </>}
  </div>;
}

/** Section 3, the worked panel: 5 of 5 against 3 of 5, from the formula on the counts alone. */
function FiveOfFive() {
  const rows = [rateRow({ id: "five", label: "5 of 5", right: 5, total: 5, unit: "cases", of: "case" }),
    rateRow({ id: "three", label: "3 of 5", right: 3, total: 5, unit: "cases", of: "case" })].filter((r): r is IntervalRow => r !== null);
  return <div className="ev-part">
    <h3>5 of 5 against 3 of 5</h3>
    <p>Two settings on five cases each: one right every time, one right three times. Their <GlossaryTerm term="Wilson interval">Wilson intervals</GlossaryTerm>, from the counts alone, overlap over most of their range. The <GlossaryTerm term="Bootstrap (resampling)">bootstrap</GlossaryTerm> of 5 of 5 is 1.00 to 1.00: none of the five failed, so no redraw of them can fail. It cannot see a failure your cases never had.</p>
    <IntervalChart rows={rows} domain="rate" valueLabel="Pass rate" caption="5 of 5 and 3 of 5, each with its 95% Wilson interval"
      source="Worked on this page by the lab’s shared Wilson formula from the counts; no model was asked" />
  </div>;
}

function OneRate({ set, report, setting }: { set: CaseSet; report: Report; setting: FullSetting }) {
  const focused = report.settings.filter(s => s.bootstrap);
  const rows = focused.map(s => {
    const row = rateRow({ id: s.id, label: settingLabel(s), right: s.rate.k, total: s.rate.n, unit: "cases", of: "case", interval: sentInterval(s.rate) });
    const b = s.bootstrap;
    return row && b?.shown && b.low != null && b.high != null ? { ...row, second: { low: b.low, high: b.high, label: "bootstrap, every seed" } } : row;
  }).filter((r): r is IntervalRow => r !== null);
  const boot = setting.bootstrap;
  return <section className="ev-section" aria-labelledby="ev-one-rate">
    <h2 id="ev-one-rate">One pass rate and the range it could move in</h2>
    <p>{settingLabel(setting)}: <PassRate right={setting.rate.k} total={setting.rate.n} unit="cases" of="case" interval={sentInterval(setting.rate)} explain={false} />, at its smallest seed ({setting.first_seed}), one outcome per case.</p>
    <p>The <GlossaryTerm term="Wilson interval">Wilson interval</GlossaryTerm> is a formula on the counts: if you repeated this with new cases drawn the same way, about 95 in 100 intervals made by it would contain the pass rate you would get on a very large set of such cases. That 95 is an average over pass rates: with 5 to 40 cases and a pass rate near 0 or 1 the share can be as low as 83 in 100. Both intervals here are about cases drawn again from the same kind of problem; neither says how the model does on another kind.</p>
    {rows.length > 0 && <IntervalChart rows={rows} domain="rate" valueLabel="Pass rate"
      caption="Each focused setting’s pass rate with its Wilson interval (one seed) and its bootstrap interval (every seed), on the tuning cases"
      source="The server’s report of this set’s scoring runs: Wilson on the counts at the smallest seed; bootstrap of 2,000 draws of cases with their seeds (seed 0)" />}
    {boot && !boot.shown && <p>No bootstrap: {formatCount(boot.cases)} finished cases, and it needs 10. The formula’s interval is shown.</p>}
    {boot?.shown && boot.rates && boot.low != null && boot.high != null && <div className="ev-part">
      <h3>All 2,000 resamples at once</h3>
      <p>The bootstrap drew {formatCount(boot.cases)} cases from the {formatCount(boot.cases)} finished, with repeats, {formatCount(boot.draws ?? boot.rates.length)} times and scored each draw from the replies already saved. The middle 95% of those pass rates lie from {formatRate(boot.low)} to {formatRate(boot.high)} (the 50th and the 1,950th of the sorted values). It is a picture of how much the number moves when the cases change; with few cases it is narrower than it should be, so no sentence on this page is chosen from it.</p>
      <Histogram histogram={binRates(boot.rates)} label={`The ${formatCount(boot.rates.length)} resampled pass rates of ${settingLabel(setting)}, in 20 bins from 0 to 1`} />
      <details className="ev-details">
        <summary>The histogram as a table</summary>
        <TableScroll label="The resampled pass rates by bin">
          <table className="data-table teaching-table">
            <caption>How many of the {formatCount(boot.rates.length)} resampled pass rates fall in each bin</caption>
            <thead><tr><th scope="col">Pass rate from</th><th scope="col">to below</th><th scope="col">Resamples</th></tr></thead>
            <tbody>{binRates(boot.rates).counts.map((n, i) => n ? <tr key={i}><th scope="row">{formatRate(i / BUCKETS)}</th><td>{i === BUCKETS - 1 ? "1.00 (and 1.00)" : formatRate((i + 1) / BUCKETS)}</td><td className="ev-num">{formatCount(n)}</td></tr> : null)}</tbody>
          </table>
        </TableScroll>
      </details>
    </div>}
    <OneResample set={set} setting={setting} />
    <FiveOfFive />
  </section>;
}

/** What tells one setting from the other in a few words: its prompt, else its model, else the whole label. */
function short(one: FullSetting, other: FullSetting): string {
  if (one.prompt !== other.prompt) return one.prompt;
  if (one.model !== other.model) return one.model;
  return settingLabel(one);
}

function TwoSettings({ report, a, b }: { report: Report; a: FullSetting; b: FullSetting }) {
  const found = findPair(report.pairs, a.id, b.id);
  if (!found) return <p>These two settings have no paired comparison: one of them has no tuning case finished with the other.</p>;
  const { pair } = found;
  const first = report.settings.find(s => s.id === pair.a)!;
  const second = report.settings.find(s => s.id === pair.b)!;
  const names: PairedNames = { a: settingLabel(first), b: settingLabel(second), unit: "cases", of: "case" };
  const p = pair.paired;
  const rows = [pairedRow({ id: "paired", label: "Paired, on the same cases (Bonett and Price)", paired: p, names })];
  const u = pair.unpaired;
  if (u && u.difference != null) {
    rows.push({ id: "unpaired", label: "Unpaired, as if on different cases (Newcombe)", value: u.difference,
      low: u.shown ? u.low : null, high: u.shown ? u.high : null, note: u.shown ? "For contrast only: these two were scored on the same cases, so the paired interval is the one that applies." : "No interval: too few cases." });
  }
  const dropped = [first, second].map(s => Math.max(0, (s.parts?.tuning?.n ?? s.rate.n) - pair.cases));
  const disagreements = p.only_a + p.only_b;
  return <div className="ev-part">
    <TableScroll label="The paired table">
      <table className="data-table teaching-table">
        <caption>{formatCount(pair.cases)} tuning cases, each scored by both settings at their smallest seeds</caption>
        <thead><tr><th scope="col"></th><th scope="col">{names.b}: right</th><th scope="col">{names.b}: not right</th></tr></thead>
        <tbody>
          <tr><th scope="row">{names.a}: right</th><td className="ev-num">{formatCount(p.both_right)} both right</td><td className="ev-num">{formatCount(p.only_a)} only {short(first, second)}</td></tr>
          <tr><th scope="row">{names.a}: not right</th><td className="ev-num">{formatCount(p.only_b)} only {short(second, first)}</td><td className="ev-num">{formatCount(p.both_wrong)} both not right</td></tr>
        </tbody>
      </table>
    </TableScroll>
    <p>The unit is one tuning case, at each setting’s smallest seed. {pairedCounts(p, names)} Only those {formatCount(disagreements)} {disagreements === 1 ? "case, where the two disagree, carries" : "cases, where the two disagree, carry"} information about which was right more often.</p>
    <p className="ev-summary">{pairedWords(p.verdict, names)}{p.p_exact != null ? ` The exact paired test’s p is ${p.p_exact < 0.0001 ? "below 0.0001" : p.p_exact.toFixed(4)}.` : ""}</p>
    <p>Pairs dropped: {dropped[0] || dropped[1] ? `${formatCount(dropped[0]!)} of ${names.a}’s scored tuning cases and ${formatCount(dropped[1]!)} of ${names.b}’s are left out, because a case counts only once every setting compared has finished it.` : "none: every tuning case either setting scored at its smallest seed is in the table."}</p>
    {rows.some(r => r) && <IntervalChart rows={rows.filter((r): r is IntervalRow => r !== null)} domain="difference" valueLabel="Difference in pass rate"
      caption={`The difference in pass rate, ${names.a} minus ${names.b}, with the paired and the unpaired 95% interval`}
      source="The server’s report: Bonett and Price’s interval on the paired counts, Newcombe’s from the two Wilson intervals" />}
    {disagreements > 0 && p.p_exact != null && <div className="ev-part">
      <h3>The disagreements as coins</h3>
      <p>If the two settings were equally likely to be right, each of the {formatCount(disagreements)} disagreements would be a fair coin: heads {names.a}, tails {names.b}. Here it came up {formatCount(p.only_a)} to {formatCount(p.only_b)}. The exact chance of a split at least this lopsided, either way, is {p.p_exact.toFixed(4)}{pair.coin != null ? `; in 1,000 simulated runs of ${formatCount(disagreements)} fair coins (seed 0), ${formatPercent(pair.coin, { significant: 3 })} were at least as lopsided: a measurement to set beside the formula’s exact value` : ""}.</p>
    </div>}
    {pair.shares && "low" in pair.shares && <p>With every seed: {names.a}’s share of right outcomes per case minus {names.b}’s, averaged over {formatCount(pair.shares.cases)} cases, is {formatDifference(pair.shares.difference)}; 2,000 paired resamples of cases put it from {formatDifference(pair.shares.low)} to {formatDifference(pair.shares.high)}. A picture, not a test: no sentence is chosen from it.</p>}
  </div>;
}

function HowManyCases({ report, setting, pair }: { report: Report; setting: FullSetting; pair: Pair | null }) {
  const [p1, setP1] = useState(0.5);
  const [p2, setP2] = useState(0.6);
  const ok = (v: number) => Number.isFinite(v) && v >= 0 && v <= 1;
  const needed = useQuery({ ...casesNeededQuery(p1, p2), enabled: ok(p1) && ok(p2) });
  const enough = report.finished.cases >= 10;
  return <section className="ev-section" aria-labelledby="ev-how-many">
    <h2 id="ev-how-many">How many cases?</h2>
    {!enough && <p role="note">These figures need a setting with 10 finished cases; {formatCount(report.finished.cases)} are finished, so they are not drawn yet.</p>}
    {enough && setting.width.length > 0 && <div className="ev-part">
      <p>How wide the 95% Wilson interval is (its high end minus its low end) at {settingLabel(setting)}’s pass rate ({setting.rate.rate != null ? formatRate(setting.rate.rate) : "none yet"}), for other numbers of cases: it is half as wide only when the cases are four times as many.</p>
      <LineChart series={[{ name: "High end minus low end of the 95% interval", points: setting.width.map(w => ({ x: w.cases, y: w.width })), dots: true }]}
        xLabel="Cases" yLabel="High minus low" logX markers={[{ x: report.finished.cases, label: "your finished cases" }]} labelMarkers />
      <TableScroll label="How wide the interval is, by number of cases">
        <table className="data-table teaching-table">
          <caption>How wide the 95% Wilson interval is at this pass rate</caption>
          <thead><tr><th scope="col">Cases</th><th scope="col">High minus low</th></tr></thead>
          <tbody>{setting.width.map(w => <tr key={w.cases}><th scope="row">{formatCount(w.cases)}</th><td className="ev-num">{formatRate(w.width)}</td></tr>)}</tbody>
        </table>
      </TableScroll>
    </div>}
    <div className="ev-part">
      <h3>Two pass rates to tell apart, on two separate sets</h3>
      <div className="ev-fields">
        <Explained id="evaluation.noise.p1">{control => <label>First pass rate<input {...control} type="number" min={0} max={1} step={0.05} value={p1} onChange={e => setP1(Number(e.target.value))} /></label>}</Explained>
        <Explained id="evaluation.noise.p2">{control => <label>Second pass rate<input {...control} type="number" min={0} max={1} step={0.05} value={p2} onChange={e => setP2(Number(e.target.value))} /></label>}</Explained>
      </div>
      {!ok(p1) || !ok(p2) ? <p role="alert">Each pass rate is a number from 0 to 1.</p>
        : needed.isPending ? <Loading label="Working out the cases needed" />
          : needed.isError ? <ErrorState error={needed.error} retry={() => void needed.refetch()} />
            : <p className="ev-summary" aria-live="polite">{needed.data.cases == null ? "No number of cases tells two equal pass rates apart."
              : `To tell ${formatRate(needed.data.p1)} from ${formatRate(needed.data.p2)} with two separate sets of cases, at 95% and with a power of 80%: ${formatCount(needed.data.cases)} cases per setting. A normal approximation that assumes independent cases.`}</p>}
    </div>
    <div className="ev-part">
      <h3>How often the exact test would find this difference, by number of cases</h3>
      {!pair ? <p>Choose two settings above to see how often the paired test finds their difference.</p>
        : !pair.power ? <p>Not drawn: fewer than 10 scored pairs.</p>
          : <>
            <p>A simulation, not a measurement: it takes the shares of both right, only one right and both not right in your {formatCount(pair.cases)} paired cases as if they were the true ones; for each number of cases below, it draws that many independent cases 1,000 times (seeded) and counts the share of draws in which the exact paired test gives p below 0.05. Your shares are themselves uncertain, so the curve is a rough guide. A “cannot tell” on 40 cases is the expected result for a modest difference, not a failure of the lesson.{pair.paired.only_a + pair.paired.only_b === 0 ? " Here the two settings never disagreed, so no draw can find a difference and every share is 0%." : ""}</p>
            <LineChart series={[{ name: "Share of draws with p below 0.05", points: pair.power.map(w => ({ x: w.cases, y: w.share })), dots: true }]}
              xLabel="Cases" yLabel="Share found" logX formatY={v => formatPercent(v)} references={[{ y: 1, label: "every draw" }]} />
            <TableScroll label="Statistical power by number of cases">
              <table className="data-table teaching-table">
                <caption>The paired test’s <GlossaryTerm term="Statistical power">power</GlossaryTerm> from your pair counts, by simulation</caption>
                <thead><tr><th scope="col">Cases</th><th scope="col">Share of draws with p below 0.05</th></tr></thead>
                <tbody>{pair.power.map(w => <tr key={w.cases}><th scope="row">{formatCount(w.cases)}</th><td className="ev-num">{formatPercent(w.share)}</td></tr>)}</tbody>
              </table>
            </TableScroll>
          </>}
    </div>
  </section>;
}

function RunToRun({ set, setting }: { set: CaseSet; setting: FullSetting }) {
  const v = setting.variance;
  const strip = useQuery({ ...resampleQuery(set.id, setting.id, 1), enabled: setting.seeds.length >= 2 });
  const shares = Object.entries(strip.data?.outcomes ?? {}).map(([id, o]) => ({ id, right: o.filter(Boolean).length, of: o.length }))
    .sort((x, y) => x.right / x.of - y.right / y.of || x.id.localeCompare(y.id));
  const tone = (s: { right: number; of: number }) => s.right === s.of ? "always" : s.right === 0 ? "never" : "sometimes";
  return <section className="ev-section" aria-labelledby="ev-run-to-run">
    <h2 id="ev-run-to-run">Run to run, or case to case?</h2>
    <p><GlossaryTerm term="Run-to-run variation">Run-to-run variation</GlossaryTerm> here is the spread between repeated runs of the same setting at different seeds: the same model, prompt and temperature asked the same case again. <GlossaryTerm term="Case-to-case variation">Case-to-case variation</GlossaryTerm> is how much the cases differ from each other. More seeds narrow only the first; only more cases narrow the second.</p>
    <p>What a seed fixes was measured once, by the lesson’s design on 28 December 2026 on a busy machine: one call asked three times at the same seed gave the same bytes all three times on qwen3:0.6b, and the same bytes twice and different bytes once on qwen3:1.7b. So on that machine a seed usually but not always repeated a reply. This lab has not measured it again here.{setting.repeats.cases > 0 ? ` In this setting, ${formatCount(setting.repeats.identical)} of the ${formatCount(setting.repeats.cases)} cases scored at two or more seeds had the same reply bytes at every seed.` : ""}</p>
    {setting.temperature === 0 && <p role="note">At temperature 0 the model takes its most likely token at each step, so different seeds are not expected to give different replies: any spread below is what is left, not sampling, and run-to-run variation from sampling was not measured.</p>}
    {!v.shown ? <p>{setting.seeds.length < 2 ? "One seed per case: run-to-run variation was not measured. Score this setting at two or more seeds to see it." : `Counts only: ${formatCount(v.cases)} cases have every seed scored, and the split needs 10.`}</p> : <>
      <p className="ev-summary">Of {formatCount(v.cases)} cases with all {formatCount(v.seeds)} seeds scored: right at every seed {formatCount(v.always)}, at some {formatCount(v.sometimes)}, at none {formatCount(v.never)}.</p>
      {shares.length > 0 && <ol className="ev-strip" aria-label="Each case’s share of right outcomes over its seeds, lowest first">
        {shares.map(s => <li key={s.id} data-tone={tone(s)}><span>{s.id}</span> <span className="ev-caption">{s.right} of {s.of}, {tone(s)}</span></li>)}
      </ol>}
      {v.run_to_run != null && v.case_to_case != null && v.se_now != null && v.se_unlimited_seeds != null && v.se_twice_cases != null && <>
        <TableScroll label="The two variances and three standard errors">
          <table className="data-table teaching-table">
            <caption>Run-to-run and case-to-case variance, and the pass rate’s <GlossaryTerm term="Standard error">standard error</GlossaryTerm> three ways</caption>
            <tbody>
              <tr><th scope="row">Run-to-run variance</th><td className="ev-num">{three(v.run_to_run)}</td></tr>
              <tr><th scope="row">Case-to-case variance</th><td className="ev-num">{three(v.case_to_case)}</td></tr>
              <tr><th scope="row">Standard error now ({formatCount(v.cases)} cases, {formatCount(v.seeds)} seeds)</th><td className="ev-num">{three(v.se_now)}</td></tr>
              <tr><th scope="row">With unlimited seeds of these cases</th><td className="ev-num">{three(v.se_unlimited_seeds)}</td></tr>
              <tr><th scope="row">With twice the cases, the same seeds</th><td className="ev-num">{three(v.se_twice_cases)}</td></tr>
            </tbody>
          </table>
        </TableScroll>
        <p>More seeds of these cases could narrow the standard error from {three(v.se_now)} at best to {three(v.se_unlimited_seeds)}; twice the cases would narrow it to {three(v.se_twice_cases)}. Computed from the two variances, which correct the plain split for the noise the seeds add. A picture of these cases: no sentence elsewhere on the page is chosen from it.</p>
      </>}
    </>}
  </section>;
}

export function NoiseTab({ chosen, set, cases, next }: {
  chosen: SetSummary | undefined; set: UseQueryResult<CaseSet>; cases: string; next: string;
}) {
  const value = set.data;
  const base = useQuery({ ...reportQuery(value?.id ?? "", "tolerant"), enabled: !!value });
  const listed = base.data?.settings.filter(s => s.rate.n > 0) ?? [];
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const first = listed.find(s => s.id === a) ?? listed[0];
  const second = listed.find(s => s.id === b && s.id !== first?.id) ?? listed.find(s => s.id !== first?.id);
  const focus = [first?.id, second?.id].filter((id): id is string => !!id);
  const full = useQuery({ ...fullReportQuery(value?.id ?? "", focus), enabled: !!value && focus.length > 0 });

  if (!chosen) return <Empty title="No set yet" hint="Open the shipped garden set or make one on the Cases step first." action={<Link className="button" to={cases}>Open the cases</Link>} />;
  if (set.isPending) return <Loading label="Reading the set" />;
  if (set.isError || !value) return <ErrorState error={set.error} retry={() => void set.refetch()} />;
  const intro = <p>Is a difference real, or did one setting just get luckier cases? Every figure here is on the <GlossaryTerm term="Tuning cases (development set)">tuning cases</GlossaryTerm> the settings have all finished; the held-out cases are never read on this step. A setting is one model, prompt and <GlossaryTerm term="Temperature">temperature</GlossaryTerm>.</p>;
  if (base.isPending) return <div className="ev-stack">{intro}<Loading label="Reading the report of this set’s runs" /></div>;
  if (base.isError) return <div className="ev-stack">{intro}<ErrorState error={base.error} retry={() => void base.refetch()} /></div>;
  if (!first) return <div className="ev-stack">{intro}<Empty title="Nothing scored on the tuning cases yet" hint="Score a setting on the Score step; this step reads its saved results." /></div>;
  const report = full.data;
  const pick = (setting: FullSetting | undefined) => setting && report ? report.settings.find(s => s.id === setting.id) ?? setting : setting;
  const shownA = pick(first)!;
  const shownB = pick(second);
  const pair = report && shownB ? findPair(report.pairs, shownA.id, shownB.id)?.pair ?? null : null;
  return <div className="ev-stack">
    {intro}
    <div className="ev-fields">
      <Explained id="evaluation.noise.setting_a">{control => <label>First setting<select {...control} value={first.id} onChange={event => setA(event.target.value)}>
        {options(listed)}</select></label>}</Explained>
      {listed.length > 1 && second && <Explained id="evaluation.noise.setting_b">{control => <label>Second setting<select {...control} value={second.id} onChange={event => setB(event.target.value)}>
        {options(listed, first.id)}</select></label>}</Explained>}
    </div>
    {full.isPending ? <Loading label="Resampling the two settings’ results" />
      : full.isError ? <ErrorState error={full.error} retry={() => void full.refetch()} />
        : report && <>
          <OneRate set={value} report={report} setting={shownA} />
          <section className="ev-section" aria-labelledby="ev-two">
            <h2 id="ev-two">Two settings on the same cases</h2>
            <p>A <GlossaryTerm term="Paired comparison (discordant case)">paired comparison</GlossaryTerm> scores both settings on the same cases and compares them case by case, so the case-to-case variation they share cancels out. The verdict needs both the <GlossaryTerm term="Paired interval (interval for a paired difference)">paired interval</GlossaryTerm> to leave out zero and the <GlossaryTerm term="McNemar's test (exact paired test, exact test)">exact paired test</GlossaryTerm> to give p below 0.05.</p>
            {shownB ? <TwoSettings report={report} a={shownA} b={shownB} /> : <p>Only one setting is scored on these tuning cases. Score a second prompt or model on the Score step to compare two.</p>}
          </section>
          <HowManyCases report={report} setting={shownA} pair={pair} />
          <RunToRun set={value} setting={shownA} />
        </>}
    <p><Link className="button" to={next}>Next: the judge</Link></p>
  </div>;
}
