/**
 * The scorer table (section 2): for each setting scored on the tuning cases, the counts of
 * its calls by each code scorer, the replies on which the strict and tolerant scorers
 * disagree, and its pass rate with the interval the shared rule allows, then the same pass
 * rates drawn by the shared `IntervalChart`. Every figure is the server's report
 * (`report.score_report`), read once a run has ended; nothing here is worked out on the page.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { IntervalChart, rateRow, type IntervalRow } from "../../components/IntervalChart";
import { PassRate } from "../../components/PassRate";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { reportQuery, SCORERS, type CaseSet, type Rate, type ScorerId, type SettingReport } from "./evaluationApi";
import { loadSentence, notOkSentence, otherWorkSentence, OUTCOME_WORDS, SCORER_NAMES, seedSentence, settingLabel } from "./evaluationWords";

/** The server's interval, passed only when the rule let it send one. */
export const sentInterval = (rate: Rate) => rate.shown && rate.low != null && rate.high != null ? { low: rate.low, high: rate.high, method: rate.method } : undefined;

function Counts({ counts }: { counts: SettingReport["scorers"][ScorerId] }) {
  return <span className="ev-counts">{(["right", "wrong-answer", "no-answer"] as const).map(o => <span key={o}>{formatCount(counts[o])} {OUTCOME_WORDS[o]}</span>)}</span>;
}

export function ScorerTable({ set, hasRuns, going, heldOutRuns = [] }: { set: CaseSet; hasRuns: boolean; going: boolean; heldOutRuns?: readonly string[] }) {
  const [scorer, setScorer] = useState<ScorerId>("tolerant");
  const report = useQuery({ ...reportQuery(set.id, scorer), enabled: hasRuns });
  if (!hasRuns) return <p>Nothing scored yet: the table fills in when a run of this set has scored some calls.</p>;
  if (report.isPending) return <Loading label="Reading the report of this set’s runs" />;
  if (report.isError) return <ErrorState error={report.error} retry={() => void report.refetch()} />;
  const r = report.data;
  const textCases = set.cases.some(c => c.kind === "text" && c.part === "tuning");
  const usesText = SCORERS.filter(id => id !== "exact-text" || textCases);
  if (!r.settings.length) return <Empty title="Nothing scored on the tuning cases yet" hint="A run that has scored some tuning calls fills this table; a held-out run never does." />;
  const rows = r.settings.map(s => rateRow({ id: s.id, label: settingLabel(s), right: s.rate.k, total: s.rate.n, unit: "cases", of: "case", interval: sentInterval(s.rate) }))
    .filter((row): row is IntervalRow => row !== null);
  // The report lists every scoring run of the set; its held-out runs are not this table's.
  const tuningRuns = r.runs.filter(run => !heldOutRuns.includes(run.id));
  const notOk = tuningRuns.reduce((sum, run) => sum + run.not_ok.length, 0);
  const shared = r.settings.reduce((sum, s) => sum + s.other_ollama_work, 0);
  const cutOff = r.settings.reduce((sum, s) => sum + s.cut_off, 0);
  const stale = tuningRuns.reduce((sum, run) => sum + (run.stale ?? 0), 0);
  const seeds = [...new Set(r.settings.map(s => s.first_seed).filter((n): n is number => n != null))];
  const loads = tuningRuns.map(run => ({ id: run.id, words: loadSentence(run.load_start, run.load_end) })).filter(entry => entry.words?.includes("above the core count"));
  return <div className="ev-part">
    {going && <p role="status">A run is going: this table is the report as it was when it was last read, and it is read again when the run ends.</p>}
    <div className="ev-fields">
      <Explained id="evaluation.score.report_scorer">{control => <label>Scorer for the pass rates<select {...control} value={scorer} onChange={event => setScorer(event.target.value as ScorerId)}>
        {SCORERS.filter(id => id !== "exact-text").map(id => <option key={id} value={id}>{SCORER_NAMES[id]}</option>)}
      </select></label>}</Explained>
    </div>
    <TableScroll label="Each setting's calls by each scorer">
      <table className="data-table teaching-table">
        <caption>Each setting’s calls on the tuning cases by each scorer (every seed), and its <GlossaryTerm term="Pass rate">pass rate</GlossaryTerm> by the {SCORER_NAMES[scorer].toLowerCase()} scorer</caption>
        <thead><tr><th scope="col">Setting</th>{usesText.map(id => <th key={id} scope="col">{SCORER_NAMES[id]}</th>)}<th scope="col">Strict and tolerant disagree</th><th scope="col">Pass rate, one call per case</th></tr></thead>
        <tbody>{r.settings.map(s => <tr key={s.id}>
          <th scope="row">{settingLabel(s)}<span className="ev-caption"> · {formatCount(s.scored)} of {formatCount(s.calls)} calls scored, seeds {s.seeds.join(", ")}</span></th>
          {usesText.map(id => <td key={id}><Counts counts={s.scorers[id]} /></td>)}
          <td>{s.disagreements.length ? <details className="ev-details"><summary>{formatCount(s.disagreements.length)} {s.disagreements.length === 1 ? "reply" : "replies"}</summary>
            <ul className="ev-disagree">{s.disagreements.map(d => <li key={d.key}>{d.case}, seed {d.seed}: strict {d.strict ? OUTCOME_WORDS[d.strict] : "does not apply"}, tolerant {d.tolerant ? OUTCOME_WORDS[d.tolerant] : "does not apply"}</li>)}</ul>
          </details> : "none"}</td>
          <td><PassRate right={s.rate.k} total={s.rate.n} unit="cases" of="case" interval={sentInterval(s.rate)} /></td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p>{seedSentence(seeds.sort((a, b) => a - b), r.finished)}</p>
    <p>{notOkSentence(notOk)}{cutOff ? ` ${formatCount(cutOff)} ${cutOff === 1 ? "reply was" : "replies were"} cut off by the reply limit and scored as written.` : ""}{stale ? ` ${formatCount(stale)} ${stale === 1 ? "call is" : "calls are"} left out because its case or prompt has changed since.` : ""}</p>
    {otherWorkSentence(shared) && <p>{otherWorkSentence(shared)}</p>}
    {loads.map(entry => <p key={entry.id}>Run …{entry.id.slice(-6)}: {entry.words}</p>)}
    {rows.length > 0 && <IntervalChart rows={rows} domain="rate" valueLabel="Pass rate"
      caption={`Pass rate of each setting on the tuning cases, by the ${SCORER_NAMES[scorer].toLowerCase()} scorer, with its 95% interval`}
      source="The server’s report of this set’s scoring runs, one outcome per case at each setting’s smallest seed" />}
  </div>;
}
