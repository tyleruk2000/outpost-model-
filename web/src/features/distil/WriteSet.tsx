/**
 * Section 4: write the data. The plan is worked out by the server before anything is sent
 * (`POST /api/distil/plan`: its calls, call 1's exact text, the time and disk worked out from
 * the recorded set, and every reason it cannot run). Start sends the plan's calls to the
 * teacher in this computer's Ollama (`POST /api/distil/sets`); the set is read again while it
 * is written and its stage, calls and lines shown. Stop finishes the call in flight; Resume
 * carries on from the journal if the teacher has not changed.
 */
import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { useDebounced } from "../../components/useDebounced";
import { Explained } from "../../components/ControlHelp";
import { formatBytes, formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { ProcessFlow } from "../../components/processFlow/ProcessFlow";
import { ErrorState, Loading } from "../../components/StateViews";
import { distilKey, type Overview, type PlanBody, planSet, resumeSet, type SetRecord, setGoing, startSet, stopSet } from "./distilApi";
import { funnelFlow, planFlow, writingFlow } from "./distilFlow";
import { aboutTime, SET_STATE_WORDS } from "./distilWords";
import { loadWords, RecordError, Refusal, Status, useFocusOn, when } from "./parts";

/** How long typing must pause before the plan is asked for again. */
export const PLAN_WAIT_MS = 400;

type Field = "repeats" | "count" | "seed" | "temperature" | "top_p" | "num_predict";
const FIELDS: Field[] = ["repeats", "count", "seed", "temperature", "top_p", "num_predict"];

/** The plan's body: only what the person changed; an empty or unreadable field keeps the server's default. */
export function planBody(typed: Partial<Record<Field, string>>, template: string | null): PlanBody {
  const body: PlanBody = {};
  for (const key of FIELDS) {
    const text = typed[key]?.trim();
    if (text === undefined || text === "") continue;
    const value = Number(text);
    if (Number.isFinite(value)) (body as Record<string, number>)[key] = value;
  }
  if (template !== null) body.template = template;
  return body;
}

export function WriteSetSection({ overview, set, onChoose }: { overview: Overview; set: SetRecord | null; onChoose: (id: string) => void }) {
  const client = useQueryClient();
  const [typed, setTyped] = useState<Partial<Record<Field, string>>>({});
  const [template, setTemplate] = useState<string | null>(null);
  const body = planBody(typed, template);
  // The plan is asked for once typing stops (PLAN_WAIT_MS), not on every key: typing "12" asks for 12, never for 1.
  const typedKey = JSON.stringify(body);
  const settledKey = useDebounced(typedKey, PLAN_WAIT_MS);
  const settled = JSON.parse(settledKey) as PlanBody;
  const plan = useQuery({ queryKey: [...distilKey, "plan", settled], queryFn: () => planSet(settled), placeholderData: keepPreviousData });
  const typing = settledKey !== typedKey;
  const refresh = () => void client.invalidateQueries({ queryKey: distilKey });
  const start = useMutation({ mutationFn: () => startSet(body), onSuccess: record => { onChoose(record.id); refresh(); } });
  const stop = useMutation({ mutationFn: (id: string) => stopSet(id), onSuccess: refresh });
  const resume = useMutation({ mutationFn: (id: string) => resumeSet(id), onSuccess: refresh });
  const startFocus = useFocusOn(start.data ?? start.error);
  const setFocus = useFocusOn(stop.data ?? stop.error ?? resume.data ?? resume.error ?? (start.data && set?.id === start.data.id ? set.id : null));
  const going = overview.busy.set;
  const defaults = overview.plan_defaults;
  const shown = plan.data;
  // Start waits for the plan of the choices on screen: not the previous choices' plan kept while this one is worked out.
  const accepted = !typing && !!shown && !plan.isPlaceholderData && !plan.isFetching && !plan.isError && shown.refusals.length === 0;

  return <div className="dl-stack">
    <p>
      The teacher writes <GlossaryTerm term="Synthetic data">synthetic</GlossaryTerm> queries: one call for each label, in each of {overview.task.styles.length} styles, repeated.
      The plan below is worked out by the lab before anything is sent; only Start sends it to the teacher in this computer’s Ollama.
    </p>
    <div className="dl-fields">
      <Explained id="distil.plan.repeats">
        {control => <label><span>Repeats</span>
          <input {...control} type="number" inputMode="decimal" step="1" value={typed.repeats ?? String(defaults.repeats)}
            onChange={event => setTyped(previous => ({ ...previous, repeats: event.target.value }))} /></label>}
      </Explained>
      <Explained id="distil.plan.count">
        {control => <label><span>Queries a call</span>
          <input {...control} type="number" inputMode="decimal" step="1" value={typed.count ?? String(defaults.count)}
            onChange={event => setTyped(previous => ({ ...previous, count: event.target.value }))} /></label>}
      </Explained>
      <Explained id="distil.plan.seed">
        {control => <label><span>Seed</span>
          <input {...control} type="number" inputMode="decimal" step="1" value={typed.seed ?? String(defaults.seed)}
            onChange={event => setTyped(previous => ({ ...previous, seed: event.target.value }))} /></label>}
      </Explained>
      <Explained id="distil.plan.temperature">
        {control => <label><span>Temperature</span>
          <input {...control} type="number" inputMode="decimal" step="0.05" value={typed.temperature ?? String(defaults.temperature)}
            onChange={event => setTyped(previous => ({ ...previous, temperature: event.target.value }))} /></label>}
      </Explained>
      <Explained id="distil.plan.top_p">
        {control => <label><span>Top-p</span>
          <input {...control} type="number" inputMode="decimal" step="0.05" value={typed.top_p ?? String(defaults.top_p)}
            onChange={event => setTyped(previous => ({ ...previous, top_p: event.target.value }))} /></label>}
      </Explained>
      <Explained id="distil.plan.num_predict">
        {control => <label><span>Token limit a call</span>
          <input {...control} type="number" inputMode="decimal" step="1" value={typed.num_predict ?? String(defaults.num_predict)}
            onChange={event => setTyped(previous => ({ ...previous, num_predict: event.target.value }))} /></label>}
      </Explained>
      <div className="dl-wide">
        <Explained id="distil.plan.template">
          {control => <label>
            <span>Generation prompt</span>
            <textarea {...control} rows={5} value={template ?? defaults.template} maxLength={overview.limits.template_bytes * 2}
              onChange={event => setTemplate(event.target.value)} />
          </label>}
        </Explained>
      </div>
    </div>

    <div className="dl-summary" aria-live="polite">
      {plan.isPending ? <Loading label="Working the plan out" />
        : plan.isError ? <ErrorState error={plan.error} retry={() => void plan.refetch()} />
          : shown && <>
            {shown.refusals.length > 0
              ? <div className="dl-refusal"><p>This plan cannot run:</p><ul>{shown.refusals.map(reason => <li key={reason}>{reason}</li>)}</ul></div>
              : <p><strong>{formatCount(shown.calls)} calls</strong> asking for {formatCount(shown.lines_asked ?? 0)} lines, then one labelling call for each line that survives cleaning up to that step.</p>}
            {shown.estimate && <p>
              Time, worked out: {aboutTime(shown.estimate.seconds)} ({aboutTime(shown.estimate.generation_seconds)} writing, {aboutTime(shown.estimate.labelling_seconds)} labelling about {formatCount(shown.estimate.labelling_calls)} lines); disk about {formatBytes(shown.estimate.bytes)}.
              {" "}{shown.estimate.note}
            </p>}
            <p className="dl-caption">Sets kept: {shown.kept.sets} of {shown.kept.max_sets}, {formatBytes(shown.kept.bytes)} of {formatBytes(shown.kept.max_bytes)}.</p>
            {shown.first_call && <details className="dl-details">
              <summary>Call 1’s exact text ({shown.first_call.label}, “{shown.first_call.style}”)</summary>
              <pre className="dl-quote">{shown.first_call.prompt}</pre>
            </details>}
          </>}
    </div>

    {shown && <ProcessFlow label="The steps a set with these settings will go through" record={planFlow(shown)} />}

    <div className="dl-actions">
      <Explained action="distil.set.start">
        {control => <button type="button" className="button button--primary" {...control}
          disabled={start.isPending || !accepted || !!going}
          onClick={() => start.mutate()}>{start.isPending ? "Starting…" : "Start"}</button>}
      </Explained>
      {going && <span className="dl-caption">A set is being written now; one at a time.</span>}
      {!going && shown && !accepted && !plan.isError && (typing || shown.refusals.length === 0) && <span className="dl-caption" role="status">Working out the plan for these settings…</span>}
    </div>
    {start.error ? <Refusal ref={startFocus} error={start.error} what="Writing a set" /> : null}
    {set ? <SetProgressView set={set} steps={shown?.steps ?? []} focusRef={setFocus} error={stop.error ?? resume.error}
      onStop={() => stop.mutate(set.id)} onResume={() => resume.mutate(set.id)} pending={stop.isPending || resume.isPending} />
      : <p className="dl-caption">No set chosen yet. Start one, or choose one under Kept here.</p>}
  </div>;
}

function SetProgressView({ set, steps, focusRef, error, onStop, onResume, pending }: { set: SetRecord; steps: { id: string; label: string }[]; focusRef: React.RefObject<HTMLDivElement | null>; error: unknown; onStop: () => void; onResume: () => void; pending: boolean }) {
  const progress = set.progress;
  const going = setGoing(set.state);
  const resumable = set.state === "stopped" || set.state === "failed" || set.state === "left_running";
  const last = set.runs.at(-1);
  const flow = set.funnel ? (going ? funnelFlow(set) : undefined) : writingFlow(set, steps);
  return <div className="dl-part">
    <h3>Set {set.id}</h3>
    <Status ref={error ? undefined : focusRef}>
      <span>It is {SET_STATE_WORDS[set.state] ?? set.state}{set.state === "running" ? `, ${progress?.phase === "labelling" ? "the teacher labelling the lines" : "the teacher writing"}` : ""}.</span>
      {progress && <span>
        {formatCount(progress.generated)} of {formatCount(progress.planned)} calls written{progress.generation_not_ok ? ` (${progress.generation_not_ok} not ok)` : ""};
        {" "}{formatCount(progress.labelled)}{progress.to_label ? ` of ${formatCount(progress.to_label)}` : ""} lines labelled{progress.labelling_not_ok ? ` (${progress.labelling_not_ok} not ok)` : ""}.
        {progress.tokens_per_second ? ` ${progress.tokens_per_second.toFixed(1)} tokens a second, reported by Ollama.` : ""}
        {progress.load_1m != null ? ` Load average ${progress.load_1m.toFixed(1)}.` : ""}
      </span>}
      {going && <progress max={progress?.phase === "labelling" ? progress.to_label ?? 1 : progress?.planned ?? 1}
        value={progress?.phase === "labelling" ? progress.labelled : progress?.generated ?? 0} aria-label="Calls done" />}
    </Status>
    <p className="dl-caption">Teacher {set.teacher.model}{set.teacher.version ? `, Ollama ${set.teacher.version}` : ""}; made {when(set.created)}{last ? `; ${loadWords(last.load_start)} at the start` : ""}.</p>
    {set.state === "stopping" && <p className="dl-caption">Stopping after the call in flight, which finishes or reaches its limit and is kept.</p>}
    {set.state === "left_running" && <p className="dl-caption">The lab stopped while this set was being written. Every call that finished is in its journal; Resume carries on from there.</p>}
    {set.error && <RecordError error={set.error} />}
    {flow && <ProcessFlow label={`Set ${set.id}, as it is written`} record={flow} />}
    <div className="dl-actions">
      {going && <Explained action="distil.set.stop">
        {control => <button type="button" className="button" {...control} disabled={pending || set.state === "stopping"} onClick={onStop}>Stop</button>}
      </Explained>}
      {resumable && <Explained action="distil.set.resume">
        {control => <button type="button" className="button" {...control} disabled={pending} onClick={onResume}>Resume</button>}
      </Explained>}
    </div>
    {error ? <Refusal ref={focusRef} error={error} what="Writing a set" /> : null}
  </div>;
}
