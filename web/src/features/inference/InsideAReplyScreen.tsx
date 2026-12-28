/**
 * Inside a reply (`/inference`, lab-asr.3 phase 5): what a saved GPT does for each token of a
 * reply, measured on this computer. Sections 0 to 5 of the design
 * (`docs/superpowers/specs/2026-12-28-inference-internals-lesson-design.md`): choose a model,
 * one token's journey with and without the key-value cache, the first token and the second,
 * every step of one reply both ways, what the cache holds, and one prompt token changed.
 * Sections 6 to 9 (phase 6): several prompts at once, one distribution three ways, many
 * seeds, and forcing output to a grammar.
 *
 * Opening the screen reads the setup, the run's vocabulary and its saved records only. A
 * section's Measure starts one child process for that section; Read the prompt's tokens and
 * Read the next-token scores each run one forward pass in the server. Nothing here contacts
 * anything outside the lab.
 */
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useSearchParams } from "react-router";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { formatCount, formatDate } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Page } from "../../components/Page";
import { runOptionLabel, shortId, useRecordNames } from "../../components/recordNames";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { shownToken } from "./ChangedPrompt";
import type { RunInfo } from "../../api/types";
import { ChangedPrompt, ChangePicker, type Picked } from "./ChangedPrompt";
import { Batching } from "./Batching";
import { FirstSecond } from "./FirstSecond";
import { OllamaRow } from "./OllamaRow";
import { ForcedFieldsForm, forcedSettings, ForcedOutput, NO_FORCED_FIELDS, type ForcedFields } from "./ForcedOutput";
import { recordQuery, recordsQuery, setupQuery, useSectionJob, vocabQuery, type BatchingResult, type ChangedResult, type Device, type FirstSecondResult,
  type ForcedResult, type InferenceRecord, type JobSection, type JobStatus, type ReplyResult, type SectionBody, type SeedsResult, type Setup, type SetupRun } from "./inferenceApi";
import { ManySeeds, NO_SEED_FIELDS, SeedFieldsForm, seedSettings, type SeedFields } from "./ManySeeds";
import { OneDistribution } from "./OneDistribution";
import { Journey } from "./Journey";
import { CacheHolds, ReplyBothWays } from "./ReplyBothWays";
import { RecordFacts, SectionMeasure, staleWords } from "./SectionMeasure";
import "./inference.css";

const TITLE = "Inside a reply";
const NO_MASK = "This run was trained without the causal mask, and a model without it cannot use the key-value cache, so this section cannot run on it.";

function Section({ id, number, title, children }: { id: string; number: number; title: string; children: React.ReactNode }) {
  return <section className="inside-section" aria-labelledby={id}>
    <h2 id={id}><span className="inside-number">{number}.</span> {title}</h2>
    {children}
  </section>;
}

const runLabel = (row: SetupRun, names: ReturnType<typeof useRecordNames>) => {
  const run = { id: row.run_id, config: { dataset_id: row.dataset_id, tokeniser_id: row.tokeniser_id } } as unknown as Pick<RunInfo, "id" | "config">;
  const shape = row.n_layer && row.n_embd ? `${row.n_layer} layers × ${row.n_embd} wide, context ${row.block_size ?? "?"}` : "shape not recorded";
  return runOptionLabel(run, names, [shape]);
};

/** Section 3's settings as typed: an empty field is left out, so the server's default runs. */
interface ReplySettings { prompt_length: string; max_new_tokens: string; temperature: string; top_k: string; seed: string }
const NO_REPLY_SETTINGS: ReplySettings = { prompt_length: "", max_new_tokens: "", temperature: "", top_k: "", seed: "" };

function numbers(settings: Record<string, string>): Record<string, number> {
  return Object.fromEntries(Object.entries(settings).filter(([, value]) => value.trim() !== "" && Number.isFinite(Number(value))).map(([key, value]) => [key, Number(value)]));
}

/** One section's saved record: the one chosen, or the newest; a private run's only after the person agrees. */
function useShown<R>(records: { data?: { id: string; section: JobSection }[] }, section: JobSection, chosen: string | null, readable: boolean, confirmPrivate: boolean) {
  const newest = records.data?.find(entry => entry.section === section)?.id ?? null;
  const id = chosen && records.data?.some(entry => entry.id === chosen) ? chosen : newest;
  const record = useQuery({ ...recordQuery<R>(id ?? "", confirmPrivate), enabled: !!id && readable });
  return { id, record };
}

function ShapeLine({ run, parameters }: { run: SetupRun; parameters: number | null }) {
  if (run.n_layer === null) return <p className="inside-caption">This run’s shape is not recorded.</p>;
  return <p className="inside-caption">{run.n_layer} layers, {run.n_head} <GlossaryTerm term="Attention heads">heads</GlossaryTerm>, {run.n_embd} wide, <GlossaryTerm term="Context length">context</GlossaryTerm> {run.block_size}, a vocabulary of {run.vocab_size === null ? "an unknown number of (its tokeniser is no longer in the lab)" : formatCount(run.vocab_size)} tokens{parameters === null ? "" : <>, {formatCount(parameters)} <GlossaryTerm term="Parameter">parameters</GlossaryTerm></>}.</p>;
}

export function InsideAReplyScreen() {
  const [search, setSearch] = useSearchParams();
  const client = useQueryClient();
  const names = useRecordNames();
  const setup = useQuery(setupQuery);
  const runs = setup.data?.runs ?? [];
  const asked = search.get("run");
  const run = runs.find(row => row.run_id === asked) ?? runs[0] ?? null;
  const askedStep = Number(search.get("step"));
  const step = run ? (run.steps.includes(askedStep) && search.get("step") !== null ? askedStep : run.last_step) : null;
  const [device, setDevice] = useState<Device>("cpu");
  const [threads, setThreads] = useState(1);
  const [text, setText] = useState("");
  const [confirmed, setConfirmed] = useState<string | null>(null);
  const isPrivate = !!run?.private;
  const consented = !isPrivate || confirmed === run?.run_id;
  const prompt = text.trim() ? text : null;

  const records = useQuery({ ...recordsQuery(run?.run_id ?? "", step ?? 0), enabled: !!run && step !== null });
  const vocab = useQuery({ ...vocabQuery(run?.run_id ?? "", step ?? 0), enabled: !!run && step !== null });
  const tokenText = useMemo(() => {
    const texts = new Map((vocab.data ?? []).map(entry => [entry.id, entry.text]));
    // Whitespace drawn as the tokeniser screens draw it (␣ a space, ↵ a new line, ⇥ a tab; ∅ an empty token).
    return (id: number) => { const text = texts.get(id); return text === undefined ? `#${id}` : shownToken(text); };
  }, [vocab.data]);
  const [chosen, setChosen] = useState<Partial<Record<JobSection, string | null>>>({});
  const readable = consented;
  const two = useShown<FirstSecondResult>(records, 2, chosen[2] ?? null, readable, isPrivate);
  const three = useShown<ReplyResult>(records, 3, chosen[3] ?? null, readable, isPrivate);
  const five = useShown<ChangedResult>(records, 5, chosen[5] ?? null, readable, isPrivate);
  const six = useShown<BatchingResult>(records, 6, chosen[6] ?? null, readable, isPrivate);
  const eight = useShown<SeedsResult>(records, 8, chosen[8] ?? null, readable, isPrivate);
  const nine = useShown<ForcedResult>(records, 9, chosen[9] ?? null, readable, isPrivate);
  const shownIds: Partial<Record<JobSection, string | null>> = { 2: two.id, 3: three.id, 5: five.id, 6: six.id, 8: eight.id, 9: nine.id };

  const job = useSectionJob((status: JobStatus) => {
    void client.invalidateQueries({ queryKey: ["inference", "records"] });
    void client.invalidateQueries({ queryKey: setupQuery.queryKey });
    void client.invalidateQueries({ queryKey: ["storage"] });
    if (status.state === "completed" && status.record_id) setChosen(previous => ({ ...previous, [status.section]: status.record_id }));
  });

  // A section already running when the page opened (or opened again after going elsewhere): follow it.
  const running = setup.data?.busy.job ?? null;
  const { follow } = job;
  // `follow` ignores a job it has already started or followed, so a repeated call does nothing.
  useEffect(() => { if (running) follow(running.id, running.section); }, [running, follow]);

  const [replySettings, setReplySettings] = useState<ReplySettings>(NO_REPLY_SETTINGS);
  const [picked, setPicked] = useState<Picked>({ position: null, replacement: null, length: null });
  const [batchSettings, setBatchSettings] = useState<BatchFields>(NO_BATCH_FIELDS);
  const [seedFields, setSeedFields] = useState<SeedFields>(NO_SEED_FIELDS);
  const [forcedFields, setForcedFields] = useState<ForcedFields>(NO_FORCED_FIELDS);

  const body = (section: JobSection, settings: Record<string, unknown> = {}): SectionBody | null => run && step !== null && consented
    ? { section, run_id: run.run_id, step, device, threads, text: prompt, confirm_private: isPrivate, settings } : null;
  const fiveSettings = {
    ...(picked.position !== null ? { position: picked.position, prompt_length: picked.length } : {}),
    ...(picked.replacement !== null ? { replacement: picked.replacement, prompt_length: picked.length } : {}),
  };
  const blocked = run && !run.use_causal_mask ? NO_MASK : null;
  const parameters = three.record.data?.run.parameters ?? two.record.data?.run.parameters ?? five.record.data?.run.parameters ?? null;

  function update(changes: Record<string, string | null>) {
    setSearch(previous => {
      const params = new URLSearchParams(previous);
      for (const [key, value] of Object.entries(changes)) {
        if (value === null) params.delete(key); else params.set(key, value);
      }
      return params;
    }, { replace: true });
    setChosen({});
    setPicked({ position: null, replacement: null, length: null });
  }

  const measure = (section: JobSection, what: ReactNode, settings: Record<string, unknown> = {}) => <SectionMeasure
    section={section} setup={setup.data!} body={body(section, settings)} blocked={blocked} job={job} what={what}
    records={records} chosen={chosen[section] ?? null} onChoose={id => setChosen(previous => ({ ...previous, [section]: id }))}
    shownId={shownIds[section] ?? null} />;

  function shown<R>(entry: { id: string | null; record: { isPending: boolean; isError: boolean; error: unknown; refetch: () => void; data?: InferenceRecord<R> } },
    section: JobSection, draw: (record: InferenceRecord<R>) => React.ReactNode, settings: Record<string, unknown> = {}) {
    if (!entry.id) return null;
    if (!readable) return <p>Confirm the private run above to open its saved measurements.</p>;
    if (entry.record.isPending) return <Loading label="Opening the saved measurement" />;
    if (entry.record.isError) return <ErrorState error={entry.record.error} retry={entry.record.refetch} />;
    const record = entry.record.data!;
    const stale = staleWords(record as InferenceRecord, body(section, settings), settings);
    return <>
      {stale && <p role="status">{stale}</p>}
      <RecordFacts record={record as InferenceRecord} confirmPrivate={isPrivate} />
      {draw(record)}
    </>;
  }

  const sixSettings = batchSettingsOf(batchSettings);
  const eightSettings = seedSettings(seedFields);
  const nineSettings = forcedSettings(forcedFields);
  return <Page title={TITLE} lede={<>What your model does for each <GlossaryTerm term="Token">token</GlossaryTerm> of a reply, measured on this computer: why the second token costs less than the first, what the key-value cache stores, what changing one prompt token does to it, what writing several replies at once buys and costs, what the sampling settings do, and how output is forced to a grammar.</>}>
    <div className="inside">
      <Section id="inside-choose" number={0} title="Choose a model">
        {setup.isPending ? <Loading label="Reading your saved GPT runs" />
          : setup.isError ? <ErrorState error={setup.error} retry={() => void setup.refetch()} />
          : !run ? <Empty title="No saved GPT yet" hint="Train one on Train: once it has saved a step, each section here can measure it." action={<Link className="button" to="/train/lesson">Train a GPT</Link>} />
          : <ChooseModel setup={setup.data} run={run} step={step!} names={names} device={device} threads={threads} text={text}
            asked={asked} disabled={job.running} confirmed={confirmed === run.run_id} parameters={parameters}
            onRun={id => update({ run: id, step: null })} onStep={value => update({ step: String(value) })}
            onDevice={setDevice} onThreads={setThreads}
            onText={value => { setText(value); setPicked({ position: null, replacement: null, length: null }); }} onConfirm={yes => setConfirmed(yes ? run.run_id : null)} />}
        {vocab.isError && <p className="inside-caption">This run’s vocabulary could not be read, so tokens are named by their ids.</p>}
      </Section>

      <Section id="inside-journey" number={1} title="One token’s journey">
        {blocked ? <p>{NO_MASK} <Link to={`/explore?run=${encodeURIComponent(run!.run_id)}&step=${step}`}>Explore runs it without the cache</Link>.</p>
          : <Journey record={readable && three.record.data ? three.record.data : null} run={run} tokenText={tokenText}
            source={three.record.data ? `Section 3’s record of ${formatDate(three.record.data.made_at)}: run ${shortId(three.record.data.run.run_id, "run")}, step ${formatCount(three.record.data.run.step)}, its first kept repetition each way` : ""} />}
      </Section>

      <Section id="inside-first-second" number={2} title="The first token and the second">
        {setup.data && measure(2, <>At prompt lengths 8, 16, 32 and so on up to the context less 2, the model writes two tokens greedily, with the cache and without it, five times each after a <GlossaryTerm term="Warm-up repetition">warm-up</GlossaryTerm>.</>)}
        {shown<FirstSecondResult>(two, 2, record => <FirstSecond record={record} />)}
      </Section>

      <Section id="inside-reply" number={3} title="Every step of one reply, both ways">
        {setup.data && <ReplyFields settings={replySettings} onChange={setReplySettings} setup={setup.data} disabled={job.running} />}
        {setup.data && measure(3, "One reply, written with the cache and without it, five times each after a warm-up; the uncached run is fed the cached run’s tokens.", numbers({ ...replySettings }))}
        {shown<ReplyResult>(three, 3, record => <ReplyBothWays record={record} tokenText={tokenText} />, numbers({ ...replySettings }))}
      </Section>

      <Section id="inside-cache" number={4} title="What the cache holds">
        <p>Read from section 3’s record: the cache its last cached repetition left.</p>
        {three.id && readable && three.record.data ? <CacheHolds record={three.record.data} />
          : <p>Measure section 3 to see what the cache held, layer by layer.</p>}
      </Section>

      <Section id="inside-changed" number={5} title="Change one token of the prompt">
        {setup.data && <ChangePicker key={`${run?.run_id}:${step}:${prompt ?? ""}`} request={run && step !== null && consented ? { run_id: run.run_id, step, text: prompt, confirm_private: isPrivate } : null}
          vocab={vocab.data} picked={picked} onPick={setPicked} disabled={job.running || !!blocked} />}
        {setup.data && measure(5, "The original prompt runs with the cache, then the changed prompt runs from nothing and again keeping the cache before the change, five times each after a warm-up.", fiveSettings)}
        {shown<ChangedResult>(five, 5, record => <ChangedPrompt record={record} tokenText={tokenText} />, fiveSettings)}
      </Section>

      <Section id="inside-batching" number={6} title="Several prompts at once">
        {setup.data && <BatchFieldsForm fields={batchSettings} onChange={setBatchSettings} setup={setup.data} disabled={job.running} />}
        {setup.data && measure(6, "For each batch size, the model writes greedy replies to that many prompts together, as one batch, and one after another, three times each after a warm-up; each reply alone is fed the batch’s tokens.", sixSettings)}
        {shown<BatchingResult>(six, 6, record => <Batching record={record} />, sixSettings)}
      </Section>

      <Section id="inside-distribution" number={7} title="One distribution, three ways">
        {blocked ? <p>{NO_MASK}</p>
          : <OneDistribution key={`${run?.run_id}:${step}:${prompt ?? ""}`} request={run && step !== null && consented ? { run_id: run.run_id, step, text: prompt, confirm_private: isPrivate } : null} disabled={false} />}
      </Section>

      <Section id="inside-seeds" number={8} title="A whole reply, many seeds">
        {setup.data && <SeedFieldsForm fields={seedFields} onChange={setSeedFields} caps={setup.data.sections["8"]?.caps ?? {}} disabled={job.running} />}
        {setup.data && measure(8, "For each setting, the model writes one reply for each seed after the same prompt, with the cache; the seeds are the repetitions.", eightSettings)}
        {shown<SeedsResult>(eight, 8, record => <ManySeeds record={record} tokenText={tokenText} />, eightSettings)}
      </Section>

      <Section id="inside-forced" number={9} title="Forcing output to a grammar">
        {setup.data && <ForcedFieldsForm fields={forcedFields} onChange={setForcedFields} caps={setup.data.sections["9"]?.caps ?? {}} disabled={job.running} />}
        {setup.data && measure(9, <>For each record card (or your prompt, once per seed) the model writes one reply freely and one forced to the shape by the lesson’s grammar, with the same seed and settings. The section first works out whether this vocabulary can write the shape at all.</>, nineSettings)}
        {shown<ForcedResult>(nine, 9, record => <ForcedOutput record={record} />, nineSettings)}
        {setup.data && <OllamaRow setup={setup.data} />}
      </Section>

      <p className="inside-caption">Every record is listed on <Link to="/storage">Storage</Link>, where it can be deleted.</p>
    </div>
  </Page>;
}

function ChooseModel({ setup, run, step, names, device, threads, text, asked, disabled, confirmed, parameters, onRun, onStep, onDevice, onThreads, onText, onConfirm }: {
  setup: Setup; run: SetupRun; step: number; names: ReturnType<typeof useRecordNames>; device: Device; threads: number; text: string;
  asked: string | null; disabled: boolean; confirmed: boolean; parameters: number | null;
  onRun: (id: string) => void; onStep: (step: number) => void; onDevice: (device: Device) => void; onThreads: (threads: number) => void;
  onText: (text: string) => void; onConfirm: (yes: boolean) => void;
}) {
  const mps = setup.devices.includes("mps");
  return <div className="inside-part">
    {asked && asked !== run.run_id && <p role="status">The address named run {asked}, which is not a saved GPT in this lab, so the first one is chosen instead.</p>}
    <fieldset className="inside-fields" disabled={disabled}>
      <legend>The model and where it runs</legend>
      <Explained id="inference.choose.run">{control => <label>Saved GPT<select {...control} value={run.run_id} onChange={event => onRun(event.target.value)}>
        {setup.runs.map(row => <option key={row.run_id} value={row.run_id}>{runLabel(row, names)}</option>)}
      </select></label>}</Explained>
      <Explained id="inference.choose.step">{control => <label>Saved step<select {...control} value={step} onChange={event => onStep(Number(event.target.value))}>
        {[...run.steps].reverse().map(saved => <option key={saved} value={saved}>Step {formatCount(saved)}{saved === run.last_step ? " (the last save)" : ""}</option>)}
      </select></label>}</Explained>
      {mps ? <Explained id="inference.choose.device">{control => <label>Device<select {...control} value={device} onChange={event => onDevice(event.target.value as Device)}>
        {setup.devices.map(name => <option key={name} value={name}>{name === "cpu" ? "CPU" : "MPS (the Mac’s graphics processor)"}</option>)}
      </select></label>}</Explained>
        : <p className="inside-caption">Each section runs on the CPU. <GlossaryTerm term="MPS">MPS</GlossaryTerm>, the Mac’s graphics processor, is not available on this computer, so it is not offered.</p>}
      <Explained id="inference.choose.threads">{control => <label>CPU threads<select {...control} value={threads} disabled={device === "mps"} onChange={event => onThreads(Number(event.target.value))}>
        {setup.threads.map(count => <option key={count} value={count}>{count}</option>)}
      </select></label>}</Explained>
      <Explained id="inference.choose.prompt">{control => <label className="inside-wide">Prompt (leave empty for this run’s held-back text)<textarea {...control} rows={2} maxLength={setup.limits.max_prompt_characters} value={text} onChange={event => onText(event.target.value)} /></label>}</Explained>
      {run.private && <Explained id="inference.choose.confirm_private">{control => <label className="inside-check inside-wide"><input {...control} type="checkbox" checked={confirmed} onChange={event => onConfirm(event.target.checked)} />Use this run’s private data here</label>}</Explained>}
    </fieldset>
    <ShapeLine run={run} parameters={parameters} />
    <p className="inside-caption">One thread shows the work without parallelism; four is what a small server might give one model. Every section runs in a process of its own with the threads chosen, so the lab’s other work does not share its clock.</p>
    {!run.use_causal_mask && <p role="status">{NO_MASK}</p>}
    {step === 0 && <p role="status">Step 0 is the model before any training: its weights are random.</p>}
  </div>;
}

function ReplyFields({ settings, onChange, setup, disabled }: { settings: ReplySettings; onChange: (settings: ReplySettings) => void; setup: Setup; disabled: boolean }) {
  const caps = setup.sections["3"]?.caps ?? {};
  const field = (name: keyof ReplySettings) => ({ value: settings[name], onChange: (event: { target: { value: string } }) => onChange({ ...settings, [name]: event.target.value }) });
  return <fieldset className="inside-fields" disabled={disabled}>
    <legend>The reply (empty fields take the lab’s defaults)</legend>
    <Explained id="inference.reply.prompt_length">{control => <label>Prompt length<input {...control} type="number" min={1} inputMode="numeric" placeholder="32, or half the context" {...field("prompt_length")} /></label>}</Explained>
    <Explained id="inference.reply.max_new_tokens">{control => <label>New tokens<input {...control} type="number" min={1} max={Number(caps.max_new_tokens ?? 128)} inputMode="numeric" placeholder="64, cut to fit" {...field("max_new_tokens")} /></label>}</Explained>
    <Explained id="inference.reply.temperature">{control => <label>Temperature<input {...control} type="number" min={0} max={Number(caps.temperature ?? 2)} step={0.1} inputMode="decimal" placeholder="0, greedy" {...field("temperature")} /></label>}</Explained>
    <Explained id="inference.reply.top_k">{control => <label>Top-k<input {...control} type="number" min={1} inputMode="numeric" placeholder="off" {...field("top_k")} /></label>}</Explained>
    <Explained id="inference.reply.seed">{control => <label>Seed<input {...control} type="number" min={0} inputMode="numeric" placeholder="0" {...field("seed")} /></label>}</Explained>
  </fieldset>;
}

/** Section 6's settings as typed: the batch sizes ticked, the lengths (empty: the lab's default) and whether lengths are uneven. */
interface BatchFields { sizes: number[]; prompt_length: string; reply_length: string; uneven_prompts: boolean; uneven_replies: boolean }
const BATCH_SIZES = [1, 2, 4, 8, 16];
const NO_BATCH_FIELDS: BatchFields = { sizes: BATCH_SIZES, prompt_length: "", reply_length: "", uneven_prompts: false, uneven_replies: false };

function batchSettingsOf(fields: BatchFields): Record<string, unknown> {
  return { batch_sizes: [...fields.sizes].sort((a, b) => a - b), ...numbers({ prompt_length: fields.prompt_length, reply_length: fields.reply_length }),
    uneven_prompts: fields.uneven_prompts, uneven_replies: fields.uneven_replies };
}

function BatchFieldsForm({ fields, onChange, setup, disabled }: { fields: BatchFields; onChange: (fields: BatchFields) => void; setup: Setup; disabled: boolean }) {
  const caps = setup.sections["6"]?.caps ?? {};
  const sizes = (setup.sections["6"]?.defaults.batch_sizes as number[] | undefined) ?? BATCH_SIZES;
  const text = (name: "prompt_length" | "reply_length") => ({ value: fields[name], onChange: (event: { target: { value: string } }) => onChange({ ...fields, [name]: event.target.value }) });
  // One explanation for the five boxes, each of which points to it.
  const sizeHelp = useExplained("inference.batch.size");
  return <fieldset className="inside-fields" disabled={disabled}>
    <legend>The batches (empty fields take the lab’s defaults)</legend>
    <fieldset className="inside-tabs inside-wide">
      <legend>Batch sizes</legend>
      {sizes.map(size => <label key={size} className="inside-check"><input data-explain="inference.batch.size" aria-describedby={sizeHelp.help.describedId} type="checkbox" checked={fields.sizes.includes(size)}
        onChange={event => onChange({ ...fields, sizes: event.target.checked ? [...fields.sizes, size] : fields.sizes.filter(entry => entry !== size) })} />{size}</label>)}
      <ControlHelp {...sizeHelp.help} />
    </fieldset>
    <Explained id="inference.batch.prompt_length">{control => <label>Prompt length<input {...control} type="number" min={1} max={Number(caps.prompt_length ?? 64)} inputMode="numeric" placeholder="64, or half the context" {...text("prompt_length")} /></label>}</Explained>
    <Explained id="inference.batch.reply_length">{control => <label>Reply length<input {...control} type="number" min={1} max={Number(caps.reply_length ?? 64)} inputMode="numeric" placeholder="64, or half the context" {...text("reply_length")} /></label>}</Explained>
    <Explained id="inference.batch.uneven_prompts">{control => <label className="inside-check"><input {...control} type="checkbox" checked={fields.uneven_prompts} onChange={event => onChange({ ...fields, uneven_prompts: event.target.checked })} />Uneven prompt lengths</label>}</Explained>
    <Explained id="inference.batch.uneven_replies">{control => <label className="inside-check"><input {...control} type="checkbox" checked={fields.uneven_replies} onChange={event => onChange({ ...fields, uneven_replies: event.target.checked })} />Uneven reply lengths</label>}</Explained>
  </fieldset>;
}
