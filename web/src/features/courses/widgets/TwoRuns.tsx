/**
 * Two of the person's finished runs trained from scratch, side by side: the newest (A) and
 * the one before it (B), from the lab's list of runs (`CourseLab.scratchRuns`). `settings`
 * sets their settings beside each other, the ones that differ first, before the person
 * predicts which ends with the lower validation loss (`runsLowerView`); `curves` draws both
 * runs' training and validation losses (`GET /api/runs/{id}/losses`).
 */
import { useQueries, useQuery } from "@tanstack/react-query";
import type { RunInfo, RunLosses, TokeniserInfo } from "../../../api/types";
import { formatLearningRate } from "../../../components/format";
import { LineChart } from "../../../components/LineChart";
import { ErrorState, Loading } from "../../../components/StateViews";
import { datasetsQuery } from "../../../api/datasetQueries";
import { tokenisersQuery } from "../../../api/tokeniserQueries";
import { TOKENISER_TYPES } from "../labData";
import { runLosses } from "../runLosses";

/** The settings set side by side, in the order a run's form gives them: every one that changes what training does or how its losses are measured (how often a run evaluates or saves does not). */
const SETTINGS: readonly (readonly [key: string, label: string])[] = [
  ["steps", "Updates"], ["n_embd", "Width"], ["n_layer", "Layers"], ["n_head", "Heads"], ["block_size", "Context"], ["batch_size", "Batch"],
  ["learning_rate", "Learning rate"], ["warmup_steps", "Warm-up"], ["dropout", "Dropout"], ["weight_decay", "Weight decay"],
  ["grad_clip", "Gradient clipping"], ["sampling", "Batches drawn"], ["seed", "Seed"], ["eval_iters", "Evaluation batches"],
  ["dataset_id", "Dataset"], ["tokeniser_id", "Tokeniser"],
];

export const pairOf = (runs: readonly RunInfo[] | undefined) => runs && runs.length >= 2 ? [runs[0]!, runs[1]!] as const : undefined;
const made = (run: RunInfo) => new Date(run.created_at).toLocaleString("en-GB", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" });
export const runName = (which: "A" | "B", run: RunInfo) => `Run ${which}, ${which === "A" ? "newer" : "older"}: ${run.step.toLocaleString("en-GB")} updates, started ${made(run)}`;

export function lossesOfQuery(run: RunInfo) {
  return { queryKey: ["courses", "losses-of", run.id, run.step] as const, queryFn: ({ signal }: { signal: AbortSignal }) => runLosses(run, signal), staleTime: Infinity, retry: false };
}

/** The settings that differ between the two runs. */
export function differing(a: RunInfo, b: RunInfo): string[] {
  return SETTINGS.filter(([key]) => String(a.config[key]) !== String(b.config[key])).map(([key]) => key);
}

export function TwoRuns({ runs, show }: { runs: readonly RunInfo[] | undefined; show: "settings" | "curves" }) {
  const pair = pairOf(runs);
  const datasets = useQuery(datasetsQuery);
  const tokenisers = useQuery(tokenisersQuery);
  const losses = useQueries({ queries: (show === "curves" && pair ? pair : []).map(run => lossesOfQuery(run)) });
  if (!pair) return <p className="course-missing">This step sets two of your finished runs trained from scratch side by side, and the lab holds {runs?.length === 1 ? "one. The step before this one says how to make another." : "none. Train one in the course's first lesson, then a second as the step before this one says."}</p>;
  if (datasets.isPending || tokenisers.isPending) return <Loading label="Reading your runs" />;
  const failed = datasets.error ?? tokenisers.error;
  if (failed) return <ErrorState error={failed} retry={() => { void datasets.refetch(); void tokenisers.refetch(); }} />;
  const [a, b] = pair;
  const differ = differing(a, b);
  const shown = (key: string, run: RunInfo) => {
    const value = run.config[key];
    if (key === "dataset_id") return datasets.data!.find(item => item.id === value)?.name ?? String(value);
    if (key === "tokeniser_id") { const tok = tokenisers.data!.find(item => item.id === value) as TokeniserInfo | undefined; return tok ? `${TOKENISER_TYPES[tok.type] ?? tok.type}, V ${tok.vocab_size.toLocaleString("en-GB")}` : String(value); }
    if (key === "learning_rate" && typeof value === "number") return formatLearningRate(value);
    // Every recorded digit: the default three decimal places would write 0.0001 and 0.0002 both as 0.
    return typeof value === "number" ? value.toLocaleString("en-GB", { maximumFractionDigits: 20 }) : String(value ?? "—");
  };
  const rows = [...SETTINGS.filter(([key]) => differ.includes(key)), ...SETTINGS.filter(([key]) => !differ.includes(key))];
  return <figure className="course-widget course-runs">
    <p className="course-runs__names"><strong>A</strong> {runName("A", a)}<br /><strong>B</strong> {runName("B", b)}</p>
    {show === "settings" && <table className="data-table course-runs__table">
      <caption className="visually-hidden">The two runs' settings, the ones that differ first</caption>
      <thead><tr><th scope="col">Setting</th><th scope="col">A</th><th scope="col">B</th></tr></thead>
      <tbody>{rows.map(([key, label]) => <tr key={key} data-differs={differ.includes(key) ? "" : undefined}>
        <th scope="row">{label}{differ.includes(key) ? <span className="course-runs__differs"> · differs</span> : null}</th>
        <td className="num">{shown(key, a)}</td><td className="num">{shown(key, b)}</td>
      </tr>)}</tbody>
    </table>}
    {show === "curves" && <Curves losses={losses.map(query => query.data)} error={losses.find(query => query.isError)?.error} retry={() => losses.forEach(query => void query.refetch())} />}
    <figcaption>{differ.length === 0 ? "The two runs have the same settings." : `They differ in ${differ.length === 1 ? "one setting" : `${differ.length} settings`}: ${SETTINGS.filter(([key]) => differ.includes(key)).map(([, label]) => label.toLowerCase()).join(", ")}.`}
      {differ.includes("tokeniser_id") ? " With different tokenisers each run predicts different tokens, and ln V differs, so their losses are not like for like." : differ.includes("dataset_id") ? " They trained and were measured on different text, so their losses are not like for like." : ""}</figcaption>
  </figure>;
}

function Curves({ losses, error, retry }: { losses: (RunLosses | undefined)[]; error: unknown; retry: () => void }) {
  if (error) return <ErrorState error={error} retry={retry} />;
  const [a, b] = losses;
  if (!a || !b) return <Loading label="Reading both runs' losses" />;
  const series = [
    { name: "A: validation", points: a.evals.map(row => ({ x: row.step, y: row.val_loss })), dots: true },
    { name: "A: training", points: a.evals.map(row => ({ x: row.step, y: row.train_loss })), dots: true, dash: "4 3" },
    { name: "B: validation", points: b.evals.map(row => ({ x: row.step, y: row.val_loss })), dots: true },
    { name: "B: training", points: b.evals.map(row => ({ x: row.step, y: row.train_loss })), dots: true, dash: "4 3" },
  ];
  const last = (losses: RunLosses) => losses.evals.at(-1);
  const line = (which: string, losses: RunLosses) => { const row = last(losses); return row ? `${which} at update ${row.step.toLocaleString("en-GB")}: training ${row.train_loss.toFixed(3)}, validation ${row.val_loss.toFixed(3)}, gap ${(row.val_loss - row.train_loss).toFixed(3)}.` : `${which} has no evaluation yet.`; };
  return <>
    <LineChart series={series} xLabel="Update" yLabel="Loss" height={220} />
    <p className="course-runs__last">{line("A", a)} {line("B", b)}</p>
  </>;
}
