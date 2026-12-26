/** One saved run drawn as evidence: verdict, thinking, answer, counts, times and charts. */
import { useId } from "react";
import { Empty } from "../../components/StateViews";
import { formatDuration } from "../../components/format";
import { includedLoading, verdictOf, type MarkName, type RunRecord, type Settings, type TemplateLine, type Verdict } from "./api";
import { shortId } from "../../components/recordNames";

const number = (value: number | null | undefined) => value == null ? "Not reported" : value.toLocaleString("en-GB");
const ms = (value: number | null | undefined) => value == null ? "None arrived" : `${value.toLocaleString("en-GB", { maximumFractionDigits: 0 })} ms`;
const ns = (value: number | null | undefined) => value == null ? "Not reported" : formatDuration(value, "ns", { as: "ms", digits: 0 });
export const armTitle = (think: boolean) => think ? "With thinking" : "Without thinking";
export const verdictTitle: Record<Verdict, string> = {
  right: "Right", wrong: "Wrong", unchecked: "Could not check", cut_off: "Cut off at the output limit",
};

/** Pieces that carried no text but were counted by Ollama, or null when the split cannot be drawn. */
export function uncounted(record: RunRecord): number | null {
  const output = record.reply.metrics?.eval_count;
  if (output == null) return null;
  const rest = output - record.timing.thinking_pieces - record.timing.answer_pieces;
  return rest >= 0 ? rest : null;
}

function StateNote({ record, settings }: { record: RunRecord; settings: Settings }) {
  if (record.state === "stopped") return <p className="note">You stopped this run. The text below is what had arrived; Ollama sends its counts only at the end, so there are none.</p>;
  if (record.state === "failed") return <p className="note">This run failed part-way: {record.error?.message} The text below is what had arrived.</p>;
  if (record.reply.done_reason === "length") return <p className="note">Ollama stopped this reply at the {settings.max_new_tokens.toLocaleString("en-GB")}-token output limit (<code>done_reason: "length"</code>). The model had not finished: the thinking or the answer is cut off.</p>;
  return null;
}

function Verdict({ record }: { record: RunRecord }) {
  const verdict = verdictOf(record);
  if (!verdict || !record.check) return <p className="thinking-verdict">Not checked: the run did not finish.</p>;
  const { found, how, reason, rule } = record.check;
  const tone = verdict === "right" ? "right" : verdict === "wrong" ? "wrong" : "open";
  return <div className={`thinking-verdict thinking-verdict--${tone}`}>
    <p><strong>{verdictTitle[verdict]}</strong> · expected {record.question.expected}{" · "}
      {verdict === "cut_off" ? "Ollama stopped the reply at the output limit, so the answer may be unfinished and was not checked."
        : verdict === "unchecked" ? `the check could not pick one answer: ${reason ?? "no reason was saved"}.`
          : `the check read ${found ?? "nothing it recognised"}${how ? ` (${how})` : ""}.`}</p>
    <p className="section__note">{rule} The answer text the check read is shown below.</p>
  </div>;
}

/** A note when Ollama's reported loading time is a large share of the lab's time for this run. */
function LoadingNote({ record }: { record: RunRecord }) {
  const load = record.reply.metrics?.load_duration;
  if (!includedLoading(load, record.timing.wall_ms)) return null;
  return <p className="note">This run included loading the model: Ollama reported {ns(load)} of loading (<code>load_duration</code>)
    within the lab’s {ms(record.timing.wall_ms)} total. Its times are not comparable with a run where the model was already loaded.</p>;
}

/** Prompt, thinking and answer tokens inside the window the lab asked Ollama for. */
export function WindowBar({ record }: { record: RunRecord }) {
  const caption = useId();
  const window = record.settings.num_ctx;
  const prompt = record.reply.metrics?.prompt_eval_count;
  const rest = uncounted(record);
  if (prompt == null || rest == null) return <p className="section__note">The window bar needs Ollama’s counts from a finished run, with no more streamed pieces than output tokens.</p>;
  const parts = [
    { label: "Prompt tokens (Ollama)", value: prompt, className: "thinking-bar__prompt" },
    { label: "Thinking pieces (lab count)", value: record.timing.thinking_pieces, className: "thinking-bar__thinking" },
    { label: "Answer pieces (lab count)", value: record.timing.answer_pieces, className: "thinking-bar__answer" },
    { label: "Output tokens with no text piece", value: rest, className: "thinking-bar__rest" },
  ];
  let x = 0;
  const used = parts.reduce((sum, part) => sum + part.value, 0);
  const summary = `${used.toLocaleString("en-GB")} of the ${window.toLocaleString("en-GB")}-token window: ` +
    parts.map(part => `${part.label} ${part.value.toLocaleString("en-GB")}`).join(", ") + ".";
  return <figure className="thinking-figure" aria-labelledby={caption}>
    <svg viewBox="0 0 400 24" className="thinking-bar" role="img" aria-label={summary} preserveAspectRatio="none">
      <rect x="0" y="0" width="400" height="24" className="thinking-bar__window" />
      {parts.map(part => {
        const width = Math.min(400 - x, (part.value / window) * 400);
        const rect = <rect key={part.label} x={x} y="0" width={width} height="24" className={part.className} />;
        x += width;
        return rect;
      })}
    </svg>
    <figcaption id={caption}>
      <strong>Share of the window.</strong> The full bar is the {window.toLocaleString("en-GB")}-token window the lab asked Ollama
      to use (<code>num_ctx</code>); the model’s metadata allows up to {number(record.model.context_length)} tokens (from Ollama’s <code>/api/show</code>). {summary}
      <ul className="thinking-legend">{parts.map(part => <li key={part.label}><span className={`thinking-swatch ${part.className}`} aria-hidden="true" />{part.label}</li>)}</ul>
      Ollama reports one output count for thinking and answer together. The lab splits it by counting streamed pieces, which is not a
      token count Ollama promises; the last part is output tokens that arrived in no piece of text, which the lab cannot name.
    </figcaption>
  </figure>;
}

/** When each streamed piece reached the lab, thinking above, answer below. */
export function ArrivalChart({ record }: { record: RunRecord }) {
  const caption = useId();
  const end = Math.max(record.timing.wall_ms ?? 0, record.timing.last_piece_ms ?? 0, 1);
  const x = (at: number) => 4 + (at / end) * 392;
  const summary = record.pieces.length
    ? `${record.timing.thinking_pieces} thinking pieces from ${ms(record.timing.first_thinking_ms)}, ${record.timing.answer_pieces} answer pieces from ${ms(record.timing.first_answer_ms)}, over ${ms(end)}.`
    : "No pieces arrived.";
  return <figure className="thinking-figure" aria-labelledby={caption}>
    <svg viewBox="0 0 400 64" className="thinking-arrivals" role="img" aria-label={summary}>
      <text x="4" y="10" className="thinking-arrivals__label">Thinking</text>
      <text x="4" y="38" className="thinking-arrivals__label">Answer</text>
      <line x1="4" x2="396" y1="58" y2="58" className="thinking-arrivals__axis" />
      {record.pieces.map(([at, kind], index) => <rect key={index} x={x(at)} y={kind === "thinking" ? 13 : 41} width="1" height="12"
        className={kind === "thinking" ? "thinking-bar__thinking" : "thinking-bar__answer"} />)}
    </svg>
    <figcaption id={caption}><strong>When the text arrived.</strong> Each mark is one streamed piece, placed by the lab’s clock
      from 0 (the chat request sent) to {ms(end)}. {summary} With thinking on, the answer row stays empty until the thinking ends.</figcaption>
  </figure>;
}

function Measurements({ record }: { record: RunRecord }) {
  const metrics = record.reply.metrics;
  const rows: [string, string, string][] = [
    ["Prompt tokens", number(metrics?.prompt_eval_count), "Reported by Ollama (prompt_eval_count)"],
    ["Prompt tokens read from Ollama’s cache", number(metrics?.prompt_eval_cached_count), "Reported by Ollama (prompt_eval_cached_count), part of the prompt tokens"],
    ["Output tokens, thinking and answer together", number(metrics?.eval_count), "Reported by Ollama (eval_count)"],
    ["Thinking pieces", number(record.timing.thinking_pieces), "Counted by the lab: streamed pieces carrying thinking text"],
    ["Answer pieces", number(record.timing.answer_pieces), "Counted by the lab: streamed pieces carrying answer text"],
    ["Time to first piece", ms(record.timing.first_piece_ms), "Lab clock, from sending the chat request"],
    ["Time to first answer piece", ms(record.timing.first_answer_ms), "Lab clock, from sending the chat request"],
    ["Total time", ms(record.timing.wall_ms), "Lab clock, until the reply ended and the model was checked again"],
    ["Generating the output", ns(metrics?.eval_duration), "Reported by Ollama (eval_duration)"],
    ["Reading the prompt", ns(metrics?.prompt_eval_duration), "Reported by Ollama (prompt_eval_duration)"],
    ["Loading the model", ns(metrics?.load_duration), "Reported by Ollama (load_duration)"],
    ["Ollama’s total", ns(metrics?.total_duration), "Reported by Ollama (total_duration)"],
    ["Why it ended", record.reply.done_reason ?? "Not reported", "Reported by Ollama (done_reason)"],
  ];
  return <div className="thinking-table">
    <table className="data-table teaching-table">
      <caption>Counts and times for this run</caption>
      <thead><tr><th scope="col">Measure</th><th scope="col">Value</th><th scope="col">Where it comes from</th></tr></thead>
      <tbody>{rows.map(([label, value, source]) => <tr key={label}><th scope="row">{label}</th><td>{value}</td><td>{source}</td></tr>)}</tbody>
    </table>
    <p className="section__note">The lab’s times run from sending the chat request, so they include any time Ollama spent loading the
      model and reading the prompt. A repeated prompt may be read from Ollama’s cache instead of being computed again, so
      “Reading the prompt” times are not comparable between a first and a later run.</p>
  </div>;
}

export function ArmColumn({ think, record, settings }: { think: boolean; record: RunRecord | undefined; settings: Settings }) {
  const title = armTitle(think);
  if (!record) return <section className="thinking-arm" aria-label={title}>
    <h3>{title}</h3>
    <Empty title="Not run yet" hint={`Press “Run ${think ? "with" : "without"} thinking” to ask this question this way. Saved runs appear here; nothing is run when you open the page.`} />
  </section>;
  const thinkingNote = record.reply.thinking ? null : think
    ? "Ollama returned no thinking text for this run."
    : "None. With thinking off the template starts the reply with an empty thinking section, and Ollama returned no thinking text.";
  return <section className="thinking-arm" aria-label={title}>
    <h3>{title}</h3>
    <p className="section__note">{record.model.model} · saved {new Date(record.created_at).toLocaleString("en-GB")} · run <code>{shortId(record.id, "thinkingRun")}</code></p>
    <StateNote record={record} settings={settings} />
    <LoadingNote record={record} />
    <Verdict record={record} />
    <h4>Thinking: text the model wrote before its answer</h4>
    {thinkingNote ? <p className="section__note">{thinkingNote}</p> : <pre className="thinking-text thinking-text--thinking" tabIndex={0} aria-label={`${title}: thinking text`}>{record.reply.thinking}</pre>}
    <h4>Answer</h4>
    {record.reply.content ? <pre className="thinking-text" tabIndex={0} aria-label={`${title}: answer text`}>{record.reply.content}</pre> : <p className="section__note">No answer text arrived.</p>}
    <Measurements record={record} />
    <WindowBar record={record} />
    <ArrivalChart record={record} />
    <details className="thinking-raw">
      <summary>Exact request and saved reply</summary>
      <p>The JSON the lab sent to Ollama’s <code>/api/chat</code>:</p>
      <pre className="thinking-text" tabIndex={0}>{JSON.stringify(record.request, null, 2)}</pre>
      <p>The saved record, without its {record.pieces.length.toLocaleString("en-GB")} timed pieces:</p>
      <pre className="thinking-text" tabIndex={0}>{JSON.stringify({ ...record, pieces: undefined }, null, 2)}</pre>
    </details>
  </section>;
}

/** The model's chat template, with the lines that decide thinking marked. */
export function TemplateLines({ lines, marks }: { lines: TemplateLine[]; marks: Record<MarkName, string> }) {
  const used = [...new Set(lines.flatMap(line => line.marks))];
  return <>
    <ol className="thinking-template" aria-label="Chat template lines">
      {lines.map(line => <li key={line.number} className={line.marks.length ? "thinking-template__marked" : undefined}>
        <code>{line.text || " "}</code>
        {!!line.marks.length && <span className="thinking-template__mark">{line.marks.map(mark => markTitle[mark]).join(", ")}</span>}
      </li>)}
    </ol>
    <dl className="thinking-marks">{used.map(mark => <div key={mark}><dt>{markTitle[mark]}</dt><dd>{marks[mark]}</dd></div>)}</dl>
  </>;
}

export const markTitle: Record<MarkName, string> = {
  is_think_set: "think was set", think_value: "think value", think_switch: "/think switch", no_think: "/no_think switch",
  think_tag: "opening tag", think_end: "closing tag", earlier_thinking: "earlier thinking",
};
