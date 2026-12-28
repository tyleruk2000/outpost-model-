/**
 * The held-out check (the design's section 8, its one button, built here so the held-out
 * cases are honest from the first screen): one setting chosen on the tuning cases, checked
 * on the held-out cases. The page shows a held-out figure only from the server's answer to
 * this press, and that answer counts one look (`views.held_out`, `SetStore.look`); the count
 * is shown with every held-out figure, and a second look is said to be no longer unseen.
 *
 * When held-out calls of the setting are still to be made, the press starts that run (one
 * setting, its first tuning seed; only unsaved calls are sent) and counts no look; pressing
 * again once it has ended looks. The figures are not kept on the page: seeing them again is
 * another look. The comparison of prompts and the leak table that come before the choice are
 * the Prompts step's (the design's phase 5).
 */
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { PassRate } from "../../components/PassRate";
import { formatDifference, formatRate } from "../../components/passRateWords";
import { ErrorState, Loading } from "../../components/StateViews";
import { heldOut, reportQuery, type CaseSet, type HeldOutAnswer } from "./evaluationApi";
import { sentInterval } from "./ScorerTable";
import { settingLabel } from "./evaluationWords";

function Looked({ answer, label }: { answer: HeldOutAnswer; label: string }) {
  const heading = useRef<HTMLHeadingElement>(null);
  useEffect(() => { heading.current?.focus(); }, [answer]);
  const found = answer.held_out!;
  const d = found.difference;
  return <section className="ev-detail ev-looked" aria-labelledby="ev-looked">
    <h3 id="ev-looked" tabIndex={-1} ref={heading}>Look {formatCount(answer.looks)} at the held-out cases: {label}</h3>
    <p className="ev-summary">{answer.looks === 1
      ? "This was the first look at this set’s held-out cases, and it is counted: the count is now 1."
      : `This was look ${formatCount(answer.looks)} at this set’s held-out cases, and it is counted. They have been looked at before, so they are no longer unseen: anything chosen after an earlier look was chosen with them in view, which makes them tuning cases for that choice.`}</p>
    <ul className="ev-readings">
      <li>Tuning cases: <PassRate right={found.tuning.k} total={found.tuning.n} unit="cases" of="case" interval={sentInterval(found.tuning)} /></li>
      <li>Held-out cases: <PassRate right={found.held_out.k} total={found.held_out.n} unit="cases" of="case" interval={sentInterval(found.held_out)} /></li>
    </ul>
    <p>Both at seed {answer.seed}, by the tolerant scorer; {formatCount(answer.scored)} of the {formatCount(answer.cases)} held-out cases are scored.{d.shown && d.difference != null && d.low != null && d.high != null
      ? ` Tuning minus held-out: ${formatDifference(d.difference)} (95% interval, ${d.method}, ${formatDifference(d.low)} to ${formatDifference(d.high)}). The two parts are different cases, so this interval is unpaired.`
      : found.held_out.rate != null ? ` Held-out pass rate ${formatRate(found.held_out.rate)}; no interval for the difference: too few cases.` : ""}</p>
    <p className="ev-caption">This result is not kept on the page: leaving or reloading it loses it, and seeing it again counts another look.</p>
  </section>;
}

export function HeldOutCheck({ set, onRun, going }: { set: CaseSet; onRun: (id: string) => void; going: boolean }) {
  const client = useQueryClient();
  const report = useQuery(reportQuery(set.id, "tolerant"));
  const settings = (report.data?.settings ?? []).filter(s => s.rate.n > 0);
  const [setting, setSetting] = useState("");
  const chosen = settings.find(s => s.id === setting) ?? settings[0];
  const [started, setStarted] = useState<HeldOutAnswer | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  const check = useMutation({
    mutationFn: () => heldOut(set.id, chosen!.id, true),
    onSuccess: answer => {
      void client.invalidateQueries({ queryKey: ["evaluation"] });
      if (answer.held_out) { setStarted(null); return; }
      setStarted(answer);
      if (answer.run) onRun(answer.run.id);
      requestAnimationFrame(() => line.current?.focus());
    },
  });
  const heldCount = set.cases.filter(c => c.part === "held-out").length;
  const answer = check.data?.held_out ? check.data : null;
  return <section className="ev-section" aria-labelledby="ev-held-out">
    <h2 id="ev-held-out">Check once on the held-out cases</h2>
    <p>The <GlossaryTerm term="Held-out cases">held-out cases</GlossaryTerm> are kept for one look at the end, with one setting only: the one you chose on the tuning cases. Their outcomes are never in the grid, the scorer table or a reply. Each time the page shows them, the set’s count of looks goes up by one; only deleting the set removes it.</p>
    <p className="ev-summary">Looks at the held-out cases of {set.name} so far: {formatCount(set.held_out_looks)}.{set.held_out_looks > 0 ? " They have been seen, so they are no longer unseen cases." : ""}</p>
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
              <p>Pressing Check either starts a run of this one setting on the {formatCount(heldCount)} held-out cases not scored yet (no look is counted, and nothing held-out is shown), or, once every one is scored, shows the held-out pass rate and counts one look.</p>
              <div className="ev-actions">
                <Explained action="evaluation.score.held_out">{control => <button {...control} type="button" className="button" disabled={check.isPending || going} onClick={() => check.mutate()}>Check on the held-out cases</button>}</Explained>
                {going && <span className="ev-caption">A run is going; check when it has ended.</span>}
              </div>
            </>}
    {check.isPending && <Loading label="Asking the lab for the held-out check" />}
    {check.isError && <ErrorState error={check.error} />}
    {started && !answer && <p role="status" tabIndex={-1} ref={line}>Started a run of {chosen ? settingLabel(chosen) : "the setting"} on the held-out cases: {formatCount(started.run?.calls ?? 0)} calls, {formatCount(started.scored)} of {formatCount(started.cases)} cases scored already. No look is counted. It is the run shown above; press Check again once it has ended to look.</p>}
    {answer && <Looked answer={answer} label={chosen ? settingLabel(chosen) : answer.setting} />}
  </section>;
}
