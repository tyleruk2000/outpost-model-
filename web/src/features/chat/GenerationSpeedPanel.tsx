import { Link } from "react-router";
import type { ChatMeasurement } from "../../api/types";
import { formatCount } from "../../components/format";
import { TableScroll } from "../../components/TableScroll";
import type { RecordedReplyStep } from "./conversation";
import { generationSpeed } from "./generationSpeed";

const ms = (value: number) => `${value.toLocaleString("en-GB", { maximumFractionDigits: 1 })} ms`;
const rate = (value: number | null, why: string) => value === null ? why
  : `${value.toLocaleString("en-GB", { maximumFractionDigits: 1 })} tokens per second`;

/**
 * How fast this reply was written: tokens per second (throughput) and the time to the
 * first token (latency), from the step times the server sent with every token and, when
 * inference measurements were on, from the server's wall clock.
 */
export function GenerationSpeedPanel({ steps, measurement, running = false, benchRun }: {
  steps: RecordedReplyStep[]; measurement?: ChatMeasurement | undefined; running?: boolean;
  /** The run open: links to Speed, size and quality with it chosen. */
  benchRun?: string | undefined;
}) {
  const speed = generationSpeed(steps, measurement);
  if (!speed) return null;
  const oneToken = speed.tokens === 1 ? "Only one token was written, so there are no later tokens to time." : "";
  return <details className="chat-speed">
    <summary>Generation speed</summary>
    {running && <p>Readings so far; they change as tokens arrive.</p>}
    <TableScroll label="Generation speed for this reply">
      <table className="data-table">
        <caption>Times the server recorded while writing this reply</caption>
        <thead><tr><th scope="col">Reading</th><th scope="col">Value</th></tr></thead>
        <tbody>
          <tr><th scope="row">Tokens written</th><td>{formatCount(speed.tokens)}</td></tr>
          <tr><th scope="row">First step (reads the prompt, picks the first token)</th>
            <td>{ms(speed.firstStepMs)}, {formatCount(speed.firstStepPositions)} {speed.firstStepPositions === 1 ? "position" : "positions"} computed</td></tr>
          <tr><th scope="row">Later steps together</th><td>{speed.laterStepsMs === null ? "None" : ms(speed.laterStepsMs)}</td></tr>
          <tr><th scope="row">Later tokens per second (model steps only)</th><td>{rate(speed.laterTokensPerSecond, oneToken || "Not recorded")}</td></tr>
          <tr><th scope="row">All tokens per second, the prompt's processing included</th><td>{rate(speed.overallTokensPerSecond, "Not recorded")}</td></tr>
          <tr><th scope="row">Every step together</th><td>{ms(speed.computeMs)}</td></tr>
          {speed.measured && <>
            <tr><th scope="row">Time to first token (wall clock)</th><td>{speed.measured.timeToFirstTokenMs === null ? "Not recorded" : ms(speed.measured.timeToFirstTokenMs)}</td></tr>
            <tr><th scope="row">Later tokens per second (wall clock)</th><td>{rate(speed.measured.laterTokensPerSecond, oneToken || "Not recorded")}</td></tr>
            <tr><th scope="row">Elapsed reply work (wall clock)</th><td>{ms(speed.measured.replyWorkMs)}</td></tr>
          </>}
        </tbody>
      </table>
    </TableScroll>
    <p><strong>What these are.</strong> Tokens per second is throughput: how much text the model produces per second.
      Time to the first token is latency: how long the person waits before anything appears. A model can be good at one and poor at the other.</p>
    <p><strong>How they were timed.</strong> With every token the server sends the time of one pass of the sampling loop
      (<code>generate</code> in <code>server/modellab/model/sampling.py</code>, Python's <code>time.perf_counter</code>): the model's forward pass,
      temperature and top-k, the random draw and appending the token. Tokenising the message, listing the candidates and sending the token to
      the browser are outside it. Later tokens per second divides the tokens after the first by the sum of their step times; nothing is estimated.
      {speed.measured
        ? " The wall-clock rows come from the inference measurements you turned on: they start before the saved model is opened, so the time to the first token also includes opening the model and preparing the input tokens, and the wall-clock time for later tokens runs from the first token to the end of the reply's work, not to the last token: it includes any waits while each token was sent and decoding the reply's text after the last token."
        : " Time to the first token on the server's wall clock, which also counts opening the model and preparing the input tokens, is recorded only when inference measurements are on before the reply is sent."}</p>
    <p><strong>What to notice.</strong> The first step computes every prompt position it reads
      ({formatCount(speed.firstStepPositions)} here); a later step that uses the cache computes only the newest token, unless the cache is off
      or the text no longer fits the model's context. Compare the first step's time with the later steps' rate. The lab's chat runs on the CPU,
      so these are this computer's CPU with this saved model; another machine, model or prompt length gives different numbers.</p>
    {benchRun && <p>To time this model from a cold start and in fewer bits, in new processes, open <Link to={`/edge?run=${encodeURIComponent(benchRun)}`}>Speed, size and quality</Link> with this run chosen.</p>}
  </details>;
}
