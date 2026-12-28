/**
 * The person's own saved runs, grouped by task, model and pattern: how many passed the code's
 * check, and the spread of model calls, tokens and time. Nothing here is recorded in advance.
 */
import { PassRate } from "../../components/PassRate";
import { intervalNote, unitOf } from "../../components/passRateWords";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { formatCount } from "../../components/format";
import type { Overview, RunSummary } from "./api";
import { ms } from "./shared";

export interface Group { task: string; model: string; pattern: string; setting: string; runs: RunSummary[]; passed: number;
  /** The seed each run sent (repeat k sends seed k), so a pass rate's unit can be told: seeds, or the same request again. */
  seeds: number[]; calls: number[]; tokens: number[]; times: number[] }

/** What one unit of a group's pass rate is: one run of the task at one seed. */
const RUN = "run of this task";

/** Finished runs grouped by task, model and pattern, in the order the table shows them. */
export function groupRuns(runs: RunSummary[]): Group[] {
  const groups = new Map<string, Group>();
  for (const run of runs) {
    if (run.kind !== "pattern" || !run.totals || run.state === "running") continue;
    // Runs with different settings are kept apart: a smaller window or budget is a different experiment.
    const s = run.settings;
    const setting = `${s.num_ctx.toLocaleString("en-GB")}-token window, ${s.budget} calls per role${s.overflow === "cut" ? ", Ollama may cut" : ""}`;
    const key = `${run.task_id}|${run.model}|${run.pattern}|${setting}`;
    const group = groups.get(key) ?? { task: run.task_id, model: run.model, pattern: run.pattern, setting, runs: [], passed: 0, seeds: [], calls: [], tokens: [], times: [] };
    group.runs.push(run);
    group.seeds.push(s.seed);
    if (run.passed) group.passed += 1;
    group.calls.push(run.totals.model_calls);
    group.tokens.push(run.totals.prompt_tokens + run.totals.output_tokens);
    group.times.push(run.totals.wall_ms);
    groups.set(key, group);
  }
  return [...groups.values()].sort((a, b) => a.task.localeCompare(b.task) || a.model.localeCompare(b.model) || a.pattern.localeCompare(b.pattern) || a.setting.localeCompare(b.setting));
}

const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const spread = (values: number[], format: (n: number) => string) => values.length === 1 ? format(values[0]!)
  : `${format(mean(values))} (${format(Math.min(...values))} to ${format(Math.max(...values))})`;

function PassDots({ group }: { group: Group }) {
  const size = 14;
  return <svg className="ag-dots" width={group.runs.length * (size + 4)} height={size} role="img"
    aria-label={`${group.passed} of ${group.runs.length} runs passed`}>
    {group.runs.map((run, i) => <circle key={run.id} cx={i * (size + 4) + size / 2} cy={size / 2} r={size / 2 - 1}
      className={run.passed ? "ag-dot ag-dot--pass" : "ag-dot ag-dot--fail"} />)}
  </svg>;
}

export function Evaluation({ overview, taskId, onShow }: { overview: Overview; taskId?: string; onShow: (id: string) => void }) {
  const groups = groupRuns(overview.runs).filter(g => !taskId || g.task === taskId);
  const title = (id: string) => overview.patterns[id as keyof Overview["patterns"]]?.title ?? id;
  if (!groups.length) return <Empty title="No finished runs for this task yet"
    hint="Run a pattern above, ideally with several repeats. Each finished run is added here, grouped by model and pattern." />;
  return <>
    <VisualReading
      what={<>Your saved runs of this task, one row per model, pattern and settings. Each dot is one run: filled if it passed the code’s check, hollow if not.</>}
      how={<>Read across a row for one pattern; down the rows to compare patterns and models on the same task. Calls, tokens and time are the mean
        with the lowest and highest in brackets.</>}
      why={<>One run is one sample: the model samples its words at random, so the same pattern can pass once and fail the next time. Several repeats
        show how often it works, and what it costs, rather than one lucky or unlucky try.</>}
      source={<>Each run’s saved record: the check is the code’s rule shown with the task; tokens are Ollama’s prompt and output counts added up over
        every call; time is the lab’s clock from the run’s start to its end, including any time Ollama spent loading the model.</>}
      limits={<>A handful of runs on one computer is not a benchmark: a different seed, model or machine can give a different picture. Each
        interval is over the seeds of this one task, and is shown only from 5 runs at different seeds; two runs at the same seed are the
        same request again, so a row that holds them has none. The check tests the final answer’s text, not whether the reasoning was sound.</>} />
    <TableScroll label="Runs grouped by model and pattern">
      <table className="data-table teaching-table ag-table">
        <caption>How each pattern did on this task</caption>
        <thead><tr><th scope="col">Model</th><th scope="col">Pattern</th><th scope="col">Settings</th><th scope="col">Passed</th><th scope="col">Model calls</th>
          <th scope="col">Tokens (read + written)</th><th scope="col">Time</th><th scope="col">Newest run</th></tr></thead>
        <tbody>{groups.map(g => <tr key={`${g.model}${g.pattern}${g.setting}`}>
          <td>{g.model}</td><th scope="row">{title(g.pattern)}</th><td>{g.setting}</td>
          <td><PassDots group={g} /> <PassRate right={g.passed} total={g.runs.length} unit={unitOf(g.seeds)} of={RUN} brief /></td>
          <td className="data-table__num">{spread(g.calls, n => (Math.round(n * 10) / 10).toLocaleString("en-GB"))}</td>
          <td className="data-table__num">{spread(g.tokens, n => formatCount(Math.round(n)))}</td>
          <td className="data-table__num">{spread(g.times, ms)}</td>
          <td><button type="button" className="button button--small" data-no-explain="view"
            aria-label={`Show the newest run of ${title(g.pattern)} with ${g.model}`} onClick={() => onShow(g.runs[0]!.id)}>Show</button></td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
    <p className="ag-note">{intervalNote("seeds", RUN)}</p>
  </>;
}
