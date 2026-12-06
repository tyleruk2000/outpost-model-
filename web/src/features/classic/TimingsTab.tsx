import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { ExplainPanel } from "../../components/ExplainPanel";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { figure, timingsQuery } from "./api";
import { Scatter } from "./Scatter";
import { formatCount } from "../../components/format";

/** Least squares on the person's own saved runs: milliseconds per step from model size and batch. */
export function TimingsTab() {
  const timings = useQuery(timingsQuery);
  const data = timings.data;
  const usable = data?.runs.filter(r => r.device === data.device) ?? [];
  return <section className="classic-section" aria-labelledby="classic-timings-heading">
    <h2 id="classic-timings-heading">Linear regression on your own training runs</h2>
    <p><GlossaryTerm term="Linear regression">Linear regression</GlossaryTerm> predicts a number rather than a yes or no. Here the number is how many milliseconds one training step took, read from the step times every GPT run on this computer recorded. The model is a flat surface: time ≈ b + w₁ × millions of parameters + w₂ × thousands of tokens per batch. <GlossaryTerm term="Least squares">Least squares</GlossaryTerm> picks b, w₁ and w₂ that make the sum of squared misses smallest; every fourth run, in the order they were made, is held back to test it.</p>
    <div className="classic-actions"><button type="button" className="button" data-no-explain="view" onClick={() => void timings.refetch()}>Read the runs again</button></div>
    {timings.isError ? <ErrorState error={timings.error} retry={() => void timings.refetch()} /> : timings.isPending ? <Loading label="Reading saved runs" /> : <>
      {!data!.fit && <Empty title={data!.fit_refused ? "No straight-line fit exists for these runs" : `${usable.length} of ${data!.min_runs} runs needed`}
        hint={data!.fit_refused ?? `A fit has three unknowns and needs runs left over to test it, so this tab waits for ${data!.min_runs} saved GPT runs on one device${data!.device ? ` (${data!.device} here)` : ""}, each with at least five timed steps. Vary the model size and batch size between runs, or there is nothing for the line to learn.`}
        action={<Link className="button" to="/train">Open Train</Link>} />}
      {data!.fit && <>
        <Scatter diagonal xLabel="Measured ms per step" yLabel="Predicted ms per step"
          summary={`${usable.length} runs: measured against predicted milliseconds per step. Filled dots were used to fit, hollow dots were held back. Points on the diagonal were predicted exactly.`}
          dots={usable.map(r => ({ x: r.ms_per_step, y: r.predicted_ms!, series: r.held_back ? 2 : 1, hollow: r.held_back, label: `${r.run_id}: measured ${figure(r.ms_per_step)} ms, predicted ${figure(r.predicted_ms!)} ms` }))} />
        <p className="classic-caption">Filled dots: the {data!.fit.fit_runs} runs used to fit. Hollow dots: the {data!.fit.held_runs} held back. A dot on the diagonal was predicted exactly; above it, the fit predicted too slow a step.</p>
        <p>Fitted: time ≈ {figure(data!.fit.bias)} ms + {figure(data!.fit.weights[0]!)} ms per million parameters + {figure(data!.fit.weights[1]!)} ms per thousand tokens per batch. On the held-back runs it missed by {figure(data!.fit.held_mean_absolute_ms)} ms on average; always guessing the fitted runs’ mean would have missed by {figure(data!.fit.held_mean_only_ms)} ms. {data!.fit.held_mean_absolute_ms < 0.9 * data!.fit.held_mean_only_ms
          ? "The two columns explain part of the step time."
          : "That is hardly better than the plain average: on these runs the two columns explain little of the step time, and the weights should not be trusted."}</p>
      </>}
      {data!.runs.length > 0 && <TableScroll label="Saved GPT runs and their step times"><table className="data-table">
        <caption>Every saved GPT run with timed steps (median of all its recorded steps)</caption>
        <thead><tr><th scope="col">Run</th><th scope="col">Device</th><th scope="col" className="data-table__num">Parameters</th><th scope="col" className="data-table__num">Tokens per batch</th><th scope="col" className="data-table__num">Steps timed</th><th scope="col" className="data-table__num">Measured ms per step</th><th scope="col" className="data-table__num">Predicted</th><th scope="col">Used for</th></tr></thead>
        <tbody>{data!.runs.map(r => <tr key={r.run_id}><th scope="row"><Link to={`/runs/${r.run_id}`}>{r.run_id}</Link></th><td>{r.device}</td>
          <td className="data-table__num">{formatCount(r.parameters)}</td><td className="data-table__num">{formatCount(r.tokens_per_batch)}</td>
          <td className="data-table__num">{r.steps_timed}</td><td className="data-table__num">{figure(r.ms_per_step)}</td>
          <td className="data-table__num">{r.predicted_ms === undefined ? "—" : figure(r.predicted_ms)}</td>
          <td>{r.device !== data!.device ? "left out: another device" : r.held_back === undefined ? "waiting for more runs" : r.held_back ? "held back" : "fitting"}</td></tr>)}</tbody>
      </table></TableScroll>}
      {data!.skipped.length > 0 && <details><summary>Runs left out ({data!.skipped.length})</summary><ul>{data!.skipped.map(s => <li key={s.run_id}><Link to={`/runs/${s.run_id}`}>{s.run_id}</Link>: {s.reason}.</li>)}</ul></details>}
    </>}
    <p>A step’s time also depends on things this table leaves out: the context length and layer count separately, and other programs running at the same time. Only runs on the most common device are used, because a GPU and a CPU differ by more than any column here can explain.</p>
    <ExplainPanel topic="classic_linear" />
  </section>;
}
