/**
 * The latest saved measurement behind a pattern, read from the same read-only routes
 * the pattern's own screen reads. Nothing here starts training or generation, and
 * nothing connects out: each reader asks the lab's own server for records already saved
 * in its data folder. A reader returns null when nothing has been saved yet.
 *
 * Reading the screens' own routes, rather than a route gathering values for the Map,
 * keeps one code path for each number: the figure here is the figure the screen shows.
 */

import { api } from "../../api/client";
import type { RunInfo, TrainedOn } from "../../api/types";
import { formatCount, formatDate } from "../../components/format";
import type { BarItem } from "../../components/BarList";
import { includedLoading } from "../thinking/api";
import { shortId } from "../../components/recordNames";

export type EvidenceSource =
  | "run_losses" | "run_speed" | "run_checkpoints" | "run_data" | "experiment"
  | "thinking_speed" | "thinking_cache" | "thinking_run" | "outpost_comparison";

export interface Latest {
  /** What the record is, in a few words. */
  title: string;
  /** Label and value pairs, values already written out with their units. */
  rows: [string, string][];
  /** When it was saved, already formatted; absent when the record has no time. */
  when?: string;
  /** The saved record on its own screen. */
  link: { label: string; href: string };
  /** The route it was read from and the server code that saved it. */
  source: string;
  /** What to notice in these particular numbers. */
  note?: string;
  /** Values to draw as bars, when a comparison is the point. */
  bars?: { label: string; items: BarItem[] };
}

/** What to do when nothing is saved: the action on another screen that would save one. */
export const NOTHING_SAVED: Record<EvidenceSource, { hint: string; action: { label: string; href: string } }> = {
  run_losses: { hint: "No GPT run has reached its first evaluation yet.", action: { label: "Train a GPT", href: "/train" } },
  run_speed: { hint: "No GPT run has finished a training step yet.", action: { label: "Train a GPT", href: "/train" } },
  run_checkpoints: { hint: "No training run is saved yet.", action: { label: "Train a GPT", href: "/train" } },
  run_data: { hint: "No run records its training data yet. Runs made before the lab recorded it have none.", action: { label: "Train a GPT", href: "/train" } },
  experiment: { hint: "No guided experiment has been started.", action: { label: "Start a guided experiment in Train", href: "/train" } },
  thinking_speed: { hint: "No Thinking on and off run is saved. It needs Ollama with a model installed.", action: { label: "Open Thinking on and off", href: "/knowledge/thinking" } },
  thinking_cache: { hint: "No Thinking on and off run is saved. It needs Ollama with a model installed.", action: { label: "Open Thinking on and off", href: "/knowledge/thinking" } },
  thinking_run: { hint: "No Thinking on and off run is saved. It needs Ollama with a model installed.", action: { label: "Open Thinking on and off", href: "/knowledge/thinking" } },
  outpost_comparison: { hint: "No model comparison is saved. It needs recorded Outpost turns and Ollama.", action: { label: "Open Compare models", href: "/recorder?view=compare" } },
};

const RUNS = "/api/runs?read_only=true";
const decimal = (value: number, places = 3) => value.toFixed(places);
const ms = (value: number | null) => value === null ? "not recorded" : `${formatCount(Math.round(value))} ms`;
const count = (value: number | null) => value === null ? "not reported" : formatCount(value);

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

const runLink = (run: RunInfo) => ({ label: `Open run ${shortId(run.id, "run")}`, href: `/runs/${run.id}` });
const runTitle = (run: RunInfo) => `Run ${shortId(run.id, "run")} (${run.kind}), ${run.status}`;

async function gptRuns(): Promise<RunInfo[]> {
  return (await api.get<RunInfo[]>(RUNS)).filter(run => run.kind === "gpt");
}

interface StepRow { step: number; input_tokens: number; step_duration_s: number; tokens_per_s: number }
interface ThinkingRun {
  id: string; created_at: string; model: string; think: boolean; verdict: string | null; state: string;
  eval_count: number | null; prompt_eval_count: number | null; prompt_eval_cached_count: number | null;
  load_duration: number | null; wall_ms: number | null; first_answer_ms: number | null;
}
interface OutpostRun { id: string; set_id: string; set_name: string; created_at: string; state: string; models: { name: string }[] }
interface Experiment { id: string; title: string; created_at: string; run_ids: string[] }

async function latestThinking(): Promise<ThinkingRun | null> {
  const overview = await api.get<{ runs: ThinkingRun[] }>("/api/thinking?runs=1");
  return overview.runs[0] ?? null;
}

const THINKING_SOURCE = "GET /api/thinking, saved by server/modellab/thinking/runs.py";
const thinkingLink = { label: "Open Thinking on and off", href: "/knowledge/thinking" };
const thinkingTitle = (run: ThinkingRun) => `${run.model}, thinking ${run.think ? "on" : "off"}`;
/** Ollama's loading time (nanoseconds) as a row, and a note when it was a large part of the lab's time. */
const loading = (run: ThinkingRun): { row: [string, string]; note?: string } => ({
  row: ["Of that, Ollama loading the model", run.load_duration == null ? "not reported" : ms(run.load_duration / 1e6)],
  note: includedLoading(run.load_duration, run.wall_ms)
    ? "This run included loading the model into memory, so its times are longer than a run with the model already loaded."
    : undefined,
});

const readers: Record<EvidenceSource, () => Promise<Latest | null>> = {
  async run_losses() {
    const run = (await gptRuns()).find(item => item.last_val_loss !== null && item.last_train_loss !== null);
    if (!run) return null;
    const train = run.last_train_loss!, val = run.last_val_loss!;
    return {
      title: runTitle(run), when: formatDate(run.created_at), link: runLink(run),
      rows: [["Step", formatCount(run.step)], ["Training loss", decimal(train)], ["Validation loss (held back)", decimal(val)],
        ["Validation minus training", decimal(val - train)]],
      source: "GET /api/runs, from the run’s status.json, written by server/modellab/training/loop.py evaluate",
      note: val < train
        ? "Here the validation loss is the lower of the two. Both are averages over the same number of random windows, so a small gap either way can come from which windows were drawn."
        : "The validation loss is the higher. If that gap keeps widening while the training loss falls, the model is learning its training text by heart (overfitting).",
      bars: { label: "Latest evaluation’s losses", items: [{ key: "train", label: "Training loss", value: train }, { key: "val", label: "Validation loss", value: val }] },
    };
  },
  async run_speed() {
    const run = (await gptRuns()).find(item => item.step > 0);
    if (!run) return null;
    const steps = (await api.get<{ steps: StepRow[] }>(`/api/runs/${run.id}/metrics`)).steps.filter(row => Number.isFinite(row.tokens_per_s));
    const last = steps.at(-1);
    if (!last) return null;
    return {
      title: runTitle(run), when: formatDate(run.created_at), link: runLink(run),
      rows: [["Latest step", formatCount(last.step)], ["Tokens in that batch", formatCount(last.input_tokens)],
        ["That step’s time", `${decimal(last.step_duration_s * 1000, 1)} ms`], ["Tokens per second, that step", formatCount(Math.round(last.tokens_per_s))],
        [`Median over ${formatCount(steps.length)} steps`, `${formatCount(Math.round(median(steps.map(row => row.tokens_per_s))))} tokens per second`]],
      source: `GET /api/runs/${shortId(run.id, "run")}…/metrics, the run.step rows from server/modellab/training/loop.py`,
    };
  },
  async run_checkpoints() {
    const run = (await gptRuns())[0];
    if (!run) return null;
    const list = (steps: number[] | undefined) => steps?.length ? steps.map(formatCount).join(", ") : "none";
    return {
      title: runTitle(run), when: formatDate(run.created_at), link: runLink(run),
      rows: [["Steps trained", `${formatCount(run.step)} of ${formatCount(run.total_steps)}`], ["Full checkpoints at steps", list(run.checkpoints)],
        ["Snapshots (weights alone) at steps", list(run.snapshots)]],
      source: "GET /api/runs, the step files listed by server/modellab/training/runs.py",
    };
  },
  async run_data() {
    const run = (await gptRuns()).find(item => (item.config as { trained_on?: TrainedOn }).trained_on);
    if (!run) return null;
    const trained = (run.config as { trained_on?: TrainedOn & { tokeniser_sha256?: string } }).trained_on!;
    return {
      title: runTitle(run), when: formatDate(run.created_at), link: runLink(run),
      rows: [["Dataset", trained.dataset_name], ["Dataset fingerprint (first 12 characters)", shortId(trained.dataset_fingerprint, "digest")],
        ["Tokeniser file SHA-256 (first 12 characters)", trained.tokeniser_sha256 ? shortId(trained.tokeniser_sha256, "digest") : "not recorded"]],
      source: "GET /api/runs, the run’s config.json trained_on, written by server/modellab/datasets/provenance.py",
    };
  },
  async experiment() {
    const latest = (await api.get<Experiment[]>("/api/experiments"))[0];
    if (!latest) return null;
    return {
      title: latest.title, when: formatDate(latest.created_at), link: { label: "Open the experiment", href: `/experiments/${latest.id}` },
      rows: [["Runs started together", formatCount(latest.run_ids.length)]],
      source: "GET /api/experiments, saved by server/modellab/training/experiments.py",
    };
  },
  async thinking_speed() {
    const run = await latestThinking();
    if (!run) return null;
    return {
      title: thinkingTitle(run), when: formatDate(run.created_at), link: thinkingLink,
      rows: [["First answer piece after sending", run.first_answer_ms === null ? "no answer arrived" : ms(run.first_answer_ms)],
        ["Whole reply after sending", ms(run.wall_ms)], loading(run).row],
      note: loading(run).note,
      source: `${THINKING_SOURCE} (the lab’s own clock; the loading time is Ollama’s report)`,
    };
  },
  async thinking_cache() {
    const run = await latestThinking();
    if (!run) return null;
    return {
      title: thinkingTitle(run), when: formatDate(run.created_at), link: thinkingLink,
      rows: [["Prompt tokens Ollama read", count(run.prompt_eval_count)], ["Of those, read from Ollama’s cache", count(run.prompt_eval_cached_count)]],
      source: `${THINKING_SOURCE} (figures reported by Ollama)`,
    };
  },
  async thinking_run() {
    const run = await latestThinking();
    if (!run) return null;
    return {
      title: thinkingTitle(run), when: formatDate(run.created_at), link: thinkingLink,
      rows: [["Verdict on the answer", run.verdict ?? "none"], ["Tokens Ollama reports writing", count(run.eval_count)], ["Whole reply after sending", ms(run.wall_ms)], loading(run).row],
      note: loading(run).note,
      source: THINKING_SOURCE,
    };
  },
  async outpost_comparison() {
    const run = (await api.get<{ runs: OutpostRun[] }>("/api/outpost-chat")).runs[0];
    if (!run) return null;
    return {
      title: `Case set “${run.set_name}”, ${run.state}`, when: formatDate(run.created_at),
      link: { label: "Open this comparison", href: `/recorder?view=compare&set=${encodeURIComponent(run.set_id)}&run=${encodeURIComponent(run.id)}` },
      rows: [["Models compared", run.models.map(model => model.name).join(", ") || "none"]],
      source: "GET /api/outpost-chat, saved by server/modellab/outpost_chat/replay.py",
    };
  },
};

export function readLatest(source: EvidenceSource): Promise<Latest | null> {
  return readers[source]();
}

export function latestQuery(source: EvidenceSource) {
  return { queryKey: ["map", "latest", source] as const, queryFn: () => readLatest(source) };
}
