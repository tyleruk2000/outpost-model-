/**
 * One section's plan, Measure and Stop, its progress by stage, and the record shown: the
 * saved measurements of this section for the chosen run and step, newest first, with the
 * conditions each was measured in. The plan (`POST /plan`) is read before Measure and starts
 * nothing; Measure starts the section's job; the status line takes the focus after Start,
 * Stop and a finished job.
 */
import { type ReactNode, useEffect, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount, formatDate, formatNumber } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { useDebounced } from "../../components/useDebounced";
import { jobError, planQuery, recordPath, type InferenceRecord, type JobSection, type JobStatus, type RecordSummary, type SectionBody, type Setup } from "./inferenceApi";
import { loadNowWords, loadWords, overlapWords, whereWords } from "./timings";

export type SectionJob = {
  status: JobStatus | undefined; error: unknown; starting: boolean; running: boolean; section: JobSection | null;
  start: (body: SectionBody) => void; follow: (id: string, section: JobSection) => void; stop: () => void;
};

/** What the server's stage names mean, as the status line says them. */
export const STAGES: Record<string, string> = {
  opening: "Opening the saved step",
  "reading held-back text": "Reading the run’s held-back text for the prompt",
  measuring: "Measuring in a process of its own",
  saving: "Saving the record",
};

const seconds = (value: number) => `${formatNumber(value, { digits: value < 10 ? 1 : 0 })} s`;

/**
 * The plan for exactly these choices: read again (after a pause while the person types) each
 * time a choice changes. `ready` only once the plan read is for the choices on the screen now
 * and the server accepted it, so Measure never starts what a stale or refused plan described.
 */
function usePlan(body: SectionBody | null) {
  // Compared as text, so a new object with the same settings is not a change.
  const now = JSON.stringify(body);
  const debounced = useDebounced(now, 300);
  const asked = JSON.parse(debounced) as SectionBody | null;
  const plan = useQuery({ ...planQuery(asked ?? ({} as SectionBody)), enabled: asked !== null });
  return { plan, ready: body !== null && debounced === now && plan.isSuccess };
}

/** The plan in words: the limit, what it rests on, and whether a record can be kept. */
function PlanWords({ plan, setup, what }: { plan: ReturnType<typeof usePlan>["plan"]; setup: Setup; what: ReactNode }) {
  if (plan.isPending) return <Loading label="Working out the section’s time limit" />;
  if (plan.isError) return <ErrorState error={plan.error} />;
  const { data } = plan;
  return <div className="inside-part">
    <p>{what} The section is stopped, and nothing kept, if its measuring passes <strong>{seconds(data.limit_seconds)}</strong>: {seconds(setup.limits.base_seconds)} plus {formatNumber(setup.limits.margin)} times the work these settings count ({formatCount(data.work.forward_calls ?? 0)} forward calls, {formatCount(data.work.multiply_adds ?? 0)} <GlossaryTerm term="Multiply-accumulate">multiply-adds</GlossaryTerm>) at the rates this lab measured on {data.device === "mps" ? "MPS" : `the CPU at ${data.threads} thread${data.threads === 1 ? "" : "s"}`}. Its process has up to {seconds(data.startup_seconds)} to start before that.</p>
    {data.room && <p role="status">No new record can be kept: {data.room}</p>}
  </div>;
}

/** The conditions a record was measured in: where, the load, other work, and its JSON. */
export function RecordFacts({ record, confirmPrivate }: { record: InferenceRecord; confirmPrivate: boolean }) {
  const overlap = overlapWords(record.conditions.overlap);
  return <div className="inside-facts">
    <p>Measured {formatDate(record.made_at)} on run {record.run.run_id} step {formatCount(record.run.step)}, from {record.prompt.source === "typed" ? "a prompt you typed" : "the run’s held-back text"}. {whereWords(record)}</p>
    <p>{loadWords(record.conditions)}</p>
    {overlap && <p>{overlap}</p>}
    {record.run.step === 0 && <p>Step 0 is the model before any training: its weights are random, so these numbers are about the shape of the model, not what it learnt.</p>}
    <p><a href={recordPath(record.id, confirmPrivate)} target="_blank" rel="noreferrer">Open this record’s JSON</a>: every repetition, the warm-up included, with the load read before and after each.</p>
  </div>;
}

export interface SectionMeasureProps {
  section: JobSection;
  setup: Setup;
  /** Null until a run is chosen (and a private one confirmed). */
  body: SectionBody | null;
  /** Why Measure cannot be pressed now, other than another job: the run cannot use the cache, say. */
  blocked?: string | null;
  job: SectionJob;
  /** What Measure will do, before the plan's limit. */
  what: ReactNode;
  /** The run's saved records; `isLoading` only while they are being read (a query with no run chosen is not). */
  records: { isLoading: boolean; isError: boolean; error: unknown; refetch: () => void; data: RecordSummary[] | undefined };
  chosen: string | null;
  onChoose: (id: string | null) => void;
  /** The newest of this section's records is shown unless another is chosen. */
  shownId: string | null;
}

export function SectionMeasure({ section, setup, body, blocked, job, what, records, chosen, onChoose, shownId }: SectionMeasureProps) {
  const stop = useExplained("inference.section.stop", "action");
  const line = useRef<HTMLDivElement>(null);
  const mine = job.section === section;
  const s = mine ? job.status : undefined;
  const ended = !!s && s.state !== "running";
  // The line that says what happened takes the focus once the job ends (Start and Stop move it there too).
  useEffect(() => { if (ended) line.current?.focus(); }, [ended, s?.state]);
  const other = job.running && !mine ? `Section ${job.section} is being measured; one section runs at a time.`
    : !job.running && setup.busy.section ? "A section is being measured in this lab now, so another cannot start until it ends."
    : setup.busy.excluded ? `${setup.busy.excluded}, so a section cannot be measured now.` : null;
  const reason = !body ? "Choose a saved GPT first." : blocked ?? other;
  const list = (records.data ?? []).filter(entry => entry.section === section);
  const error = s ? jobError(s) : null;
  const { plan, ready } = usePlan(body && !blocked ? body : null);
  return <div className="inside-part">
    {body && !blocked ? <PlanWords plan={plan} setup={setup} what={what} /> : <p>{what}</p>}
    <p className="inside-caption">{loadNowWords(setup.load_average, setup.cpu_count)}</p>
    <div className="inside-actions">
      <MeasureButton section={section} disabled={!!reason || job.running || !ready} onPress={() => { if (body) { job.start(body); line.current?.focus(); } }} />
      {mine && job.running && s && <><button type="button" className="button" data-action="inference.section.stop" aria-describedby={stop.help.describedId} onClick={() => {
        // The Stop button goes once the job ends: the line that says what happened keeps the focus.
        job.stop();
        line.current?.focus();
      }}>Stop</button><ControlHelp {...stop.help} /></>}
      {reason && <span className="inside-caption">{reason}</span>}
    </div>
    <div role="status" aria-live="polite" className="inside-status" tabIndex={-1} ref={line}>
      {mine && job.starting && !s && "Starting the section…"}
      {s?.state === "running" && <>{STAGES[s.stage] ?? s.stage} · {seconds(s.elapsed_seconds)} so far{s.limit_seconds ? `, stopped at ${seconds(s.limit_seconds)} of measuring` : ""}.</>}
      {s?.state === "completed" && `Section ${section} was measured and saved in ${seconds(s.elapsed_seconds)}. Its record is shown below.`}
      {s?.state === "cancelled" && "Stopped. Nothing was kept."}
      {s?.state === "failed" && `Section ${section} did not finish; nothing was kept. The lab’s words are below.`}
    </div>
    {error && <ErrorState error={error} />}
    {mine && job.error != null && <ErrorState error={job.error} />}
    {records.isLoading ? <Loading label="Reading this run’s saved measurements" />
      : records.isError ? <ErrorState error={records.error} retry={records.refetch} />
      : !records.data ? null
      : !list.length ? <Empty title={`No measurement of section ${section} yet`} hint="Measure keeps one record for this run and step; it is listed here and on Storage." />
      : <RecordPicker section={section} value={chosen ?? shownId ?? ""} onChange={onChoose} options={list.map((entry, index) => <option key={entry.id} value={entry.id}>{formatDate(entry.made_at)} · {entry.device === "mps" ? "MPS" : `CPU, ${entry.threads} thread${entry.threads === 1 ? "" : "s"}`}{index === 0 ? " (the newest)" : ""}</option>)} />}
  </div>;
}

/** Each section's Measure, linked to its own entry by a literal id and label (the controls registry reads them from the code). */
function MeasureButton({ section, disabled, onPress }: { section: JobSection; disabled: boolean; onPress: () => void }) {
  if (section === 2) return <Explained action="inference.measure.section_2">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 2</button>}</Explained>;
  if (section === 3) return <Explained action="inference.measure.section_3">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 3</button>}</Explained>;
  if (section === 5) return <Explained action="inference.measure.section_5">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 5</button>}</Explained>;
  if (section === 6) return <Explained action="inference.measure.section_6">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 6</button>}</Explained>;
  if (section === 8) return <Explained action="inference.measure.section_8">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 8</button>}</Explained>;
  if (section === 9) return <Explained action="inference.measure.section_9">{control => <button {...control} type="button" className="button button--primary" disabled={disabled} onClick={onPress}>Measure section 9</button>}</Explained>;
  return null;
}

/** Which saved measurement a section shows, one entry per section. */
function RecordPicker({ section, value, onChange, options }: { section: JobSection; value: string; onChange: (id: string | null) => void; options: ReactNode }) {
  const pick = (event: { target: { value: string } }) => onChange(event.target.value || null);
  if (section === 2) return <Explained id="inference.record.section_2">{control => <label className="inside-wide">Measurement of section 2 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  if (section === 3) return <Explained id="inference.record.section_3">{control => <label className="inside-wide">Measurement of section 3 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  if (section === 5) return <Explained id="inference.record.section_5">{control => <label className="inside-wide">Measurement of section 5 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  if (section === 6) return <Explained id="inference.record.section_6">{control => <label className="inside-wide">Measurement of section 6 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  if (section === 8) return <Explained id="inference.record.section_8">{control => <label className="inside-wide">Measurement of section 8 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  if (section === 9) return <Explained id="inference.record.section_9">{control => <label className="inside-wide">Measurement of section 9 shown<select {...control} value={value} onChange={pick}>{options}</select></label>}</Explained>;
  return null;
}
/** Whether a record was made with other choices than those on the screen now, in words, or null. */
export function staleWords(record: InferenceRecord, body: SectionBody | null, planned: Record<string, unknown> | undefined): string | null {
  if (!body) return null;
  const differences: string[] = [];
  if (record.device !== body.device || record.threads !== body.threads) differences.push("the device or threads");
  if ((record.prompt.source === "typed") !== (body.text !== null)) differences.push("the prompt");
  if (planned && Object.entries(planned).some(([key, value]) => JSON.stringify(record.settings[key]) !== JSON.stringify(value))) differences.push("the settings");
  return differences.length ? `This record was measured with other choices than those above (${differences.join(", ")}). Measure again to see these.` : null;
}
