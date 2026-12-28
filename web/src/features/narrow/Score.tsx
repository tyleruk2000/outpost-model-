/**
 * Section 7: score it once. A run is scored on the development cases as often as a person likes;
 * the authored test is read once, after reading what a read means, and only once settings are
 * frozen (the server refuses otherwise, in its own words). A second read needs a written reason,
 * kept beside the first. The look count is shown before and after.
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty } from "../../components/StateViews";
import { BaselineResult } from "./Baselines";
import { type LookSummary, narrowKey, type Overview, type RunRecord, scoreRun } from "./narrowApi";
import { Refusal, useFocusOn, when } from "./parts";
import { Conclusions, ResultView } from "./Result";

const times = (n: number) => n === 1 ? "once" : n === 2 ? "twice" : `${formatCount(n)} times`;

/** The lab's count of looks at the authored items, in words: no "0 times". */
function lookWords(summary: LookSummary): string {
  if (summary.looked === 0) return `Looks so far: none of the ${formatCount(summary.cases)} authored items has been read in this lab.`;
  return `Looks so far: ${formatCount(summary.looked)} of ${formatCount(summary.cases)} authored items have been read in this lab, the most read ${times(summary.most)}.`;
}

export function ScoreSection({ overview, run }: { overview: Overview; run: RunRecord | null }) {
  const client = useQueryClient();
  const [reason, setReason] = useState("");
  const dev = useMutation({ mutationFn: (id: string) => scoreRun(id, { part: "dev" }), onSuccess: () => void client.invalidateQueries({ queryKey: narrowKey }) });
  const test = useMutation({
    mutationFn: (id: string) => scoreRun(id, { part: "test", ...(reason.trim() ? { reason: reason.trim() } : {}) }),
    onSuccess: () => void client.invalidateQueries({ queryKey: narrowKey }),
  });
  const devFocus = useFocusOn(dev.data ?? dev.error);
  const testFocus = useFocusOn(test.data ?? test.error);
  const authored = overview.authored;
  const looks = overview.looks;
  const complete = run?.state === "complete";
  const reads = run?.test_reads.length ?? 0;
  return <div className="nm-stack">
    {authored.present ? <p>
      The authored test is {formatCount(authored.parts.slip ?? 0)} slips, with clean queries, real-word errors and {formatCount(authored.parts.nonsense ?? 0)} nonsense strings, each written one by one, not by the code that makes the training slips.
      Written by {authored.written_by}; checked by {authored.checked_by}.
      It is a <GlossaryTerm term="Test set">test set</GlossaryTerm>: nothing was chosen on it, and one read of it is the only figure that says how an arm would do on typing like this.
    </p> : <p>The authored test is not in this copy of the lab, so it cannot be read.</p>}
    {authored.present && authored.ceiling && <p>Of the {authored.ceiling.slips} slips, {authored.ceiling.beyond_limit} lie beyond the rule’s limit, so neither the rule nor the counted corrector (which ranks the rule’s candidates) can be right on them; on {authored.ceiling.another_as_near}, another offerable word is as near as the meant one or nearer, so the order decides and may choose wrong. Both counts were worked out and committed before any arm read the test.</p>}
    <p className="nm-caption">{looks.readable ? lookWords(looks.authored) : `The look count cannot be read: ${looks.error.message}`}</p>
    {!run ? <Empty title="No run to score" hint="Train a run in Train the GPT first; the recorded read is in What was measured." />
      : <>
        <h3>Run {run.id}</h3>
        {!complete && <p className="nm-caption">This run is {run.state}; scoring needs a complete run.</p>}
        <div className="nm-actions">
          <Explained action="narrow.score.dev">
            {control => <button type="button" className="button" {...control} disabled={!complete || dev.isPending} onClick={() => dev.mutate(run.id)}>{dev.isPending ? "Scoring…" : "Score on development"}</button>}
          </Explained>
        </div>
        {dev.error ? <Refusal ref={devFocus} error={dev.error} /> : null}
        {run.dev && <div className="nm-stack" ref={dev.data ? devFocus : undefined} tabIndex={-1} aria-label="Development scores">
          <BaselineResult baselines={{ arms: run.dev.arms, by_kind: run.dev.by_kind, cases: run.dev.cases }} />
        </div>}
        <div className="nm-part">
          <h4>The authored test</h4>
          {!overview.frozen && <p className="nm-warn">No setting has been frozen in this copy of the lab, so the server refuses to read the test.</p>}
          {reads > 0 && <p>This run read the test {reads === 1 ? "once" : `${reads} times`}: {run.test_reads.map(entry => `${when(entry.at)}${entry.reason ? ` (“${entry.reason}”)` : ""}`).join("; ")}.</p>}
          {reads > 0 && <Explained id="narrow.score.reason">
            {control => <label className="nm-wide"><span>Why read the test again</span>
              <textarea {...control} rows={2} maxLength={1000} value={reason} onChange={event => setReason(event.target.value)} /></label>}
          </Explained>}
          <div className="nm-actions">
            <Explained action="narrow.score.test">
              {control => <button type="button" className="button button--primary" {...control} disabled={!complete || test.isPending || (reads > 0 && !reason.trim())}
                onClick={() => test.mutate(run.id)}>{test.isPending ? "Reading…" : "Read the authored test"}</button>}
            </Explained>
          </div>
          {test.error ? <Refusal ref={testFocus} error={test.error} /> : null}
          {run.test && <div className="nm-stack" ref={test.data ? testFocus : undefined} tabIndex={-1} aria-label="The authored test's result">
            <Conclusions result={run.test} />
            <ResultView result={run.test} slipsN={authored.present ? authored.parts.slip ?? 0 : 0} />
          </div>}
        </div>
      </>}
  </div>;
}
