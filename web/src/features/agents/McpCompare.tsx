/**
 * The two methods compared over this lab's saved MCP runs (`GET /api/agents/mcp/compare`,
 * `mcp_runs.compare`). Every figure is the route's; each column is labelled with whose
 * count it is from the route's `labels`. Rows whose settings, model digest or source
 * differ cannot be compared and sit in separate groups, each headed by what it holds.
 */
import { PassRate } from "../../components/PassRate";
import { intervalNote, unitOf } from "../../components/passRateWords";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatCount } from "../../components/format";
import { shortId } from "../../components/recordNames";
import type { Compare, CompareRow, Figure, McpOverview } from "./mcpApi";
import { useMcpCompare } from "./mcpApi";
import { LEFT_RUNNING } from "./shared";

const round1 = (value: number) => (Math.round(value * 10) / 10).toLocaleString("en-GB");

/** A figure as its median, with its range when the runs differ; one run (or equal runs) has no range to draw. */
export function figureText(figure: Figure, unit = ""): string {
  if (figure.median == null) return "None";
  const median = `${round1(figure.median)}${unit}`;
  if (figure.min == null || figure.max == null || figure.min === figure.max) return median;
  return `${median} (${round1(figure.min)} to ${round1(figure.max)})`;
}

/** The settings that make a group, in words (every setting but the seed, the source and the model digest). */
export function settingsWords(row: CompareRow): string {
  const s = row.settings as { num_ctx?: number; budget?: number; overflow?: string; num_predict?: number; think?: boolean };
  return [`window ${formatCount(s.num_ctx ?? 0)} tokens`, `${s.budget} model calls allowed`, s.overflow === "cut" ? "Ollama may cut a long request" : "a long request is refused",
    `replies up to ${formatCount(s.num_predict ?? 0)} tokens`, s.think ? "thinking on" : "thinking off"].join(" · ");
}

const groupKey = (row: CompareRow) => JSON.stringify([row.task_id, row.model, row.digest, row.source, row.settings]);

/** The rows in groups that can be compared: same task, model, digest, source and settings; only the method differs. */
export function comparable(rows: CompareRow[]): CompareRow[][] {
  const groups = new Map<string, CompareRow[]>();
  for (const row of rows) groups.set(groupKey(row), [...groups.get(groupKey(row)) ?? [], row]);
  return [...groups.values()];
}

function leftOut(row: CompareRow): string {
  // A run a stopped lab left running is named as the run lists name it, not counted as running.
  const parts = [["running", row.left_out.running], [LEFT_RUNNING.end.toLowerCase(), row.left_out.left_running ?? 0],
    ["stopped", row.left_out.stopped], ["failed", row.left_out.failed]]
    .filter(([, n]) => (n as number) > 0).map(([what, n]) => `${n} ${what}`);
  return parts.length ? parts.join(", ") : "none";
}

/** What one unit of a row is, for its pass rate: one run of the task at one seed. */
const RUN = "run of this task";

/**
 * The Passed cell: the count with its interval under the shared rule (`PassRate`), seeds as the
 * unit only when every run sent a different seed (two batches repeat seeds 1, 2, …: the same
 * request again), then the runs not checked and whether every repeat passed.
 */
function Passed({ row }: { row: CompareRow }) {
  const checked = row.runs - row.not_checked;
  const every = row.all_passed === true ? "every repeat passed"
    : row.all_passed === false ? (row.left_out_total && row.passed === checked ? "not every repeat ran to its end" : "not every repeat passed") : "no check to apply";
  return <><PassRate right={row.passed} total={checked} unit={unitOf(row.seeds)} of={RUN} brief />
    {row.not_checked ? ` (${row.not_checked} not checked)` : ""}; {every}</>;
}

function Header({ id, text, labels }: { id: string; text: string; labels: Compare["labels"] }) {
  return <th scope="col">{text}<br /><span className="ag-note">{labels[id]?.label ?? ""}</span></th>;
}

function Table({ group, data, overview, onShow }: { group: CompareRow[]; data: Compare; overview: McpOverview; onShow: (id: string) => void }) {
  const first = group[0]!;
  const task = overview.tasks.find(t => t.id === first.task_id);
  const fewest = data.fewest_calls[first.task_id];
  const code = group.some(r => r.code_mode);
  const L = data.labels;
  const caption = `${task?.title ?? first.task_id} · ${first.model} (digest ${first.digest ? shortId(first.digest, "digest") : "not recorded"}) · ${first.source === "lab" ? "this lab’s records" : "practice records"}`;
  return <><TableScroll label={caption}>
    <table className="data-table teaching-table ag-table mcp-compare">
      <caption>{caption}<br /><span className="ag-note">{settingsWords(first)}</span></caption>
      <thead><tr><th scope="col">Method</th><Header id="runs" text="Runs (seeds)" labels={L} /><th scope="col">Left out</th>
        <Header id="passed" text="Passed" labels={L} /><Header id="model_calls" text="Model calls" labels={L} />
        <Header id="fewest_calls" text="Fewest model calls the task allows" labels={L} /><Header id="mcp_calls" text="MCP calls" labels={L} />
        <Header id="prompt_tokens" text="Prompt tokens" labels={L} /><Header id="output_tokens" text="Output tokens" labels={L} />
        <Header id="wall_ms" text="Wall time" labels={L} />
        {code && <><Header id="programs" text="Programs tried" labels={L} /><Header id="program_steps" text="Interpreter steps" labels={L} />
          <Header id="refusals" text="How programs ended" labels={L} /></>}
        <th scope="col">Runs</th></tr></thead>
      <tbody>{group.map(row => <tr key={row.method}>
        <th scope="row">{overview.methods[row.method]?.title ?? row.method}</th>
        <td className="data-table__num">{row.runs} ({row.seeds.join(", ")}){row.batches > 1 ? `, from ${row.batches} batches` : ""}</td>
        <td>{leftOut(row)}</td>
        <td><Passed row={row} /></td>
        <td className="data-table__num">{figureText(row.model_calls)}</td>
        <td className="data-table__num">{fewest ? fewest[row.method] : "—"}</td>
        <td className="data-table__num">{figureText(row.mcp_calls)}</td>
        <td className="data-table__num">{figureText(row.prompt_tokens)}</td>
        <td className="data-table__num">{figureText(row.output_tokens)}{row.unreported_calls ? ` (${row.unreported_calls} counts not reported)` : ""}</td>
        <td className="data-table__num">{figureText(row.wall_ms, " ms")}</td>
        {code && (row.code_mode ? <>
          <td className="data-table__num">{figureText(row.code_mode.programs)}</td>
          <td className="data-table__num">{figureText(row.code_mode.program_steps)}</td>
          <td>{row.code_mode.refusals} refused, {row.code_mode.not_called} with functions never called, {row.code_mode.limits} at a limit, {row.code_mode.program_errors} failed, {row.code_mode.crashes} crashed,
            {" "}{row.code_mode.no_program} with no program</td></> : <><td>—</td><td>—</td><td>—</td></>)}
        <td>{row.run_ids.length ? <button type="button" className="button button--small" data-no-explain="view"
          aria-label={`Show a run of ${overview.methods[row.method]?.title ?? row.method} on ${task?.title ?? row.task_id}`}
          onClick={() => onShow(row.run_ids[0]!)}>Show</button> : "—"}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>
  <p className="ag-note">{intervalNote("seeds", RUN)}</p></>;
}

export function McpCompare({ overview, onShow }: { overview: McpOverview; onShow: (id: string) => void }) {
  const compare = useMcpCompare();
  if (compare.isPending) return <Loading label="Reading the saved runs" />;
  if (compare.isError) return <ErrorState error={compare.error} retry={() => void compare.refetch()} />;
  const data = compare.data;
  if (!data.rows.length) return <Empty title="No MCP runs yet"
    hint="Run a task above, ideally by both methods and with a few repeats. Each saved run that ran to its end is counted here; nothing here is sent to a model." />;
  const groups = comparable(data.rows);
  return <div className="ag-stack">
    <p className="note" role="note">{data.caveat}</p>
    <p className="ag-note">Each figure is the median over the row’s runs, with the least and the most in brackets when they differ. A row of one run, or of
      runs that agree, shows one number: there is no spread to draw. Runs that did not run to their end (still running, left running when the lab stopped, stopped, or failed in the lab’s
      code) are left out of the figures and counted under Left out. Each table holds only runs that can be compared: the same task, model and digest,
      server and settings; only the method and the seed differ.</p>
    {groups.map(group => <Table key={groupKey(group[0]!)} group={group} data={data} overview={overview} onShow={onShow} />)}
    <details className="ag-block"><summary>How each figure is got</summary>
      <dl className="ag-defs">{Object.entries(data.labels).map(([id, l]) => <div key={id}><dt>{COLUMN[id] ?? id} ({l.label})</dt><dd>{l.how}</dd></div>)}</dl>
    </details>
  </div>;
}

const COLUMN: Record<string, string> = {
  runs: "Runs", passed: "Passed", model_calls: "Model calls", mcp_calls: "MCP calls", prompt_tokens: "Prompt tokens", output_tokens: "Output tokens",
  wall_ms: "Wall time", programs: "Programs tried", program_steps: "Interpreter steps", refusals: "Refused programs", not_called: "Programs whose functions were never called", limits: "Programs at a limit",
  fewest_calls: "Fewest model calls the task allows",
};
