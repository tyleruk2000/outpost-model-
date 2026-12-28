/**
 * The held-out check (the design's section 8, its one button, at the foot of the Prompts
 * step since phase 5): one setting chosen on the tuning cases, checked on the held-out
 * cases. The page shows a held-out figure only from the server's answer to this press, and
 * that answer counts one look against every held-out case it covers, in the lab-wide count
 * that follows each case's question across sets (`views.held_out`,
 * `looks.LookLedger`); that count is shown wherever the held-out cases are, and a look at
 * cases looked at before is said to be no longer at unseen cases.
 *
 * When held-out calls of the setting are still to be made, the press starts that run (one
 * setting, its first tuning seed; only unsaved calls are sent) and counts no look; pressing
 * again once it has ended looks. A held-out run of the setting that stopped, failed or was
 * interrupted is resumed rather than started again (the same plan, its calls held so far read
 * from the saved replies), and nothing of it is shown until a counted look. After a held-out run
 * whose calls did not all end ok, a counted look at the scored cases only is offered, and it
 * says how many of the held-out cases it covers. The figures are not kept on the page: seeing
 * them again is another look. The comparison of prompts and the leak table that come before
 * the choice are above it on the same step (`Prompts.tsx`).
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { useLocation } from "react-router";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { formatDifference, formatRate } from "../../components/passRateWords";
import { ErrorState, Loading } from "../../components/StateViews";
import { heldOut, reportQuery, resume, type CaseSet, type HeldOutAnswer, type RunRecord, type SettingReport } from "./evaluationApi";
import { sentInterval } from "./ScorerTable";
import { labLooksSentence, LOOKS_FOLLOW_CASES, runLabel, settingLabel } from "./evaluationWords";

/** The check's heading id, which an address's fragment names to land on it (the Score step's link). */
export const HELD_OUT_ANCHOR = "ev-held-out";

function Looked({ answer, label }: { answer: HeldOutAnswer; label: string }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [answer]);
  const found = answer.held_out!;
  const d = found.difference;
  // The lab-wide count of the cases this look covered, after it; the set's own count when the server sent no other.
  const most = answer.covered?.most ?? answer.looks;
  const first = answer.covered ? answer.covered.least === 1 && answer.covered.most === 1 : answer.looks === 1;
  return <section className="ev-detail ev-looked" aria-labelledby="ev-looked">
    <h3 id="ev-looked" tabIndex={-1} ref={heading}>Look {formatCount(most)} at these held-out cases: {label}</h3>
    <p className="ev-summary">{first
      ? "This was the first look at these held-out cases anywhere in this lab, and it is counted against each of them."
      : `This look is counted against each of these cases. Some or all of them had been looked at before in this lab (the most looked at, now ${most === 2 ? "twice" : `${formatCount(most)} times`}, counting every set that holds them), so they are no longer unseen: anything chosen after an earlier look was chosen with them in view, which makes them tuning cases for that choice.`}</p>
    <p>{labLooksSentence(answer.lab_looks)}</p>
    <ul className="ev-readings">
      <li>Tuning cases: <PassRate right={found.tuning.k} total={found.tuning.n} unit="cases" of="case" interval={sentInterval(found.tuning)} /></li>
      <li>Held-out cases: <PassRate right={found.held_out.k} total={found.held_out.n} unit="cases" of="case" interval={sentInterval(found.held_out)} /></li>
    </ul>
    {answer.scored < answer.cases && <p role="note">This look covers only the {formatCount(answer.scored)} of the {formatCount(answer.cases)} held-out cases scored: the calls of the other {formatCount(answer.cases - answer.scored)} did not end ok or were not made, so the held-out pass rate is over the scored cases alone, which may not be a random part of them.</p>}
    <p>Both at seed {answer.seed}, by the tolerant scorer; {formatCount(answer.scored)} of the {formatCount(answer.cases)} held-out cases are scored.{d.shown && d.difference != null && d.low != null && d.high != null
      ? ` Tuning minus held-out: ${formatDifference(d.difference)} (95% interval ${formatDifference(d.low)} to ${formatDifference(d.high)}). The two parts are different cases, so this interval is unpaired.`
      : found.held_out.rate != null ? ` Held-out pass rate ${formatRate(found.held_out.rate)}; no interval for the difference: too few cases.` : ""}</p>
    <p className="ev-caption">This result is not kept on the page: leaving or reloading it loses it, and seeing it again counts another look.</p>
  </section>;
}

/** The newest held-out run of this setting, from the runs the overview lists newest first. */
function heldOutRunOf(runs: readonly RunRecord[], setting: SettingReport | undefined): RunRecord | undefined {
  if (!setting) return undefined;
  return runs.find(r => r.spec.cases === "held-out" && r.spec.models[0] === setting.model && r.spec.prompts[0] === setting.prompt
    && r.spec.temperature === setting.temperature && (r.spec.num_predict ?? setting.num_predict) === setting.num_predict
    && (!setting.digest || !r.spec.digests?.[setting.model] || r.spec.digests[setting.model] === setting.digest));
}

const ENDED_EARLY = new Set(["stopped", "failed", "interrupted"]);

export function HeldOutCheck({ set, onRun, going, runs = [] }: { set: CaseSet; onRun: (id: string) => void; going: boolean; runs?: readonly RunRecord[] }) {
  const client = useQueryClient();
  const { hash } = useLocation();
  const landing = useRef<HTMLHeadingElement>(null);
  // Arriving from the Score step's link (or any address naming the check), the focus lands on it.
  useEffect(() => {
    if (hash !== `#${HELD_OUT_ANCHOR}`) return;
    landing.current?.scrollIntoView?.({ block: "start" });
    landing.current?.focus();
  }, [hash]);
  const report = useQuery(reportQuery(set.id, "tolerant"));
  const settings = (report.data?.settings ?? []).filter(s => s.rate.n > 0);
  const [setting, setSetting] = useState("");
  const chosen = settings.find(s => s.id === setting) ?? settings[0];
  const [started, setStarted] = useState<HeldOutAnswer | null>(null);
  const [look, setLook] = useState<HeldOutAnswer | null>(null);
  const [resumed, setResumed] = useState<RunRecord | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  // The line that says a run started or resumed takes the focus once it is drawn. The press's
  // button is disabled while the request is out, so the browser has dropped its focus by then;
  // focusing in an effect after the line's render, not in the next frame, keeps the place of a
  // person using the keyboard even when a frame comes before that render (a slow machine).
  const [focusLine, setFocusLine] = useState(0);
  useEffect(() => { if (focusLine) line.current?.focus(); }, [focusLine]);
  const check = useMutation({
    mutationFn: () => heldOut(set.id, chosen!.id, true),
    onSuccess: answer => {
      void client.invalidateQueries({ queryKey: ["evaluation"] });
      setResumed(null);
      if (answer.held_out) { setStarted(null); setLook(answer); return; }
      setLook(null);
      setStarted(answer);
      if (answer.run) onRun(answer.run.id);
      setFocusLine(n => n + 1);
    },
  });
  const partial = useMutation({
    mutationFn: () => heldOut(set.id, chosen!.id, false),
    onSuccess: answer => { void client.invalidateQueries({ queryKey: ["evaluation"] }); setStarted(null); setResumed(null); setLook(answer.held_out ? answer : null); },
  });
  const carryOn = useMutation({
    mutationFn: (id: string) => resume(id),
    onSuccess: record => {
      void client.invalidateQueries({ queryKey: ["evaluation"] });
      setResumed(record);
      setStarted(null);
      setLook(null);
      onRun(record.id);
      setFocusLine(n => n + 1);
    },
  });
  const heldCount = set.cases.filter(c => c.part === "held-out").length;
  const latest = heldOutRunOf(runs, chosen);
  const toResume = latest && ENDED_EARLY.has(latest.state) ? latest : undefined;
  const notOk = latest?.state === "complete" ? latest.progress?.not_ok ?? 0 : 0;
  const answer = look;
  const looks = look?.lab_looks ?? started?.lab_looks ?? report.data?.lab_looks;
  return <section className="ev-section" aria-labelledby={HELD_OUT_ANCHOR}>
    <h2 id={HELD_OUT_ANCHOR} tabIndex={-1} ref={landing}>Check once on the held-out cases</h2>
    <p>The <GlossaryTerm term="Held-out cases">held-out cases</GlossaryTerm> are kept for one look at the end, with one setting only: the one you chose on the tuning cases. Their outcomes are never in the grid, the scorer table, a reply, the Noise step or the judge’s sample. Each time the page shows them, every held-out case the figure covers gets one more look in the lab’s count.</p>
    <p className="ev-summary">{looks ? labLooksSentence(looks) : report.isPending ? "Reading how often these held-out cases have been looked at…" : labLooksSentence(undefined)}{set.held_out_looks > 0 ? ` Looks through this set itself: ${formatCount(set.held_out_looks)}.` : ""}</p>
    <p className="ev-caption">{LOOKS_FOLLOW_CASES}</p>
    {!heldCount ? <p>This set has no held-out cases. Move some cases there, or generate some, on the Cases step.</p>
      : report.isPending ? <Loading label="Reading the settings scored on the tuning cases" />
        : report.isError ? <ErrorState error={report.error} retry={() => void report.refetch()} />
          : !chosen ? <p>Score a setting on the tuning cases first: the check takes a setting chosen there.</p>
            : <>
              <div className="ev-fields">
                <Explained id="evaluation.score.held_out_setting">{control => <label>Setting to check<select {...control} value={chosen.id} onChange={event => setSetting(event.target.value)}>
                  {settings.map(s => <option key={s.id} value={s.id}>{settingLabel(s)}</option>)}
                </select></label>}</Explained>
              </div>
              {toResume ? <>
                <p>The held-out run of this setting {toResume.state === "failed" ? "failed" : toResume.state === "interrupted" ? "was interrupted" : "stopped"} after {formatCount(toResume.progress?.held ?? 0)} of its {formatCount(toResume.calls)} calls ({runLabel(toResume)}). Nothing of it is shown until the look: resume it to finish the held-out cases, its calls so far read from the saved replies. Resuming counts no look.</p>
                <div className="ev-actions">
                  <Explained action="evaluation.score.held_out_resume">{control => <button {...control} type="button" className="button" disabled={carryOn.isPending || going} onClick={() => carryOn.mutate(toResume.id)}>Resume the held-out run</button>}</Explained>
                  {going && <span className="ev-caption">A run is going; resume when it has ended.</span>}
                </div>
              </> : <>
                <p>Pressing Check either starts a run of this one setting on those of the {formatCount(heldCount)} held-out cases not scored yet (no look is counted, and nothing held-out is shown), or, once every one is scored, shows the held-out pass rate and counts one look.</p>
                <div className="ev-actions">
                  <Explained action="evaluation.score.held_out">{control => <button {...control} type="button" className="button" disabled={check.isPending || going} onClick={() => check.mutate()}>Check on the held-out cases</button>}</Explained>
                  {going && <span className="ev-caption">A run is going; check when it has ended.</span>}
                </div>
                {notOk > 0 && !going && <>
                  <p>The last held-out run of this setting ended with {formatCount(notOk)} {notOk === 1 ? "call" : "calls"} not ok. Check sends {notOk === 1 ? "it" : "them"} again; or look now at the cases scored, which counts one look and covers only those cases.</p>
                  <div className="ev-actions">
                    <Explained action="evaluation.score.held_out_partial">{control => <button {...control} type="button" className="button" disabled={partial.isPending} onClick={() => partial.mutate()}>Look at the scored held-out cases only</button>}</Explained>
                  </div>
                </>}
              </>}
            </>}
    {(check.isPending || partial.isPending || carryOn.isPending) && <Loading label="Asking the lab for the held-out check" />}
    {check.isError && <ErrorState error={check.error} />}
    {partial.isError && <ErrorState error={partial.error} />}
    {carryOn.isError && <ErrorState error={carryOn.error} />}
    {resumed && !started && !answer && <p role="status" tabIndex={-1} ref={line}>Resumed the held-out run of {chosen ? settingLabel(chosen) : "the setting"}: {formatCount(resumed.calls)} calls, {formatCount(resumed.saved_at_start)} of them already in the saved replies. No look is counted, and nothing held-out is shown. Its progress is shown below; press Check once it has ended to look.</p>}
    {started && !answer && <p role="status" tabIndex={-1} ref={line}>Started a run of {chosen ? settingLabel(chosen) : "the setting"} on the held-out cases: {formatCount(started.run?.calls ?? 0)} calls, {formatCount(started.scored)} of {formatCount(started.cases)} cases scored already. No look is counted. Its progress is shown below; press Check again once it has ended to look.</p>}
    {answer && <Looked answer={answer} label={chosen ? settingLabel(chosen) : answer.setting} />}
  </section>;
}
