/**
 * Section 9's Ollama row (`server/modellab/inference/ollama_json.py`): the same record cards
 * asked of a Qwen3 model in the local Ollama, each once without and once with the record's
 * JSON schema in Ollama's `format` field, counted by section 9's own checks. Measured from the
 * outside: the page says nothing about how Ollama makes a reply fit, because the lab does not
 * read Ollama's code. Nothing is sent before **Look for Ollama**, and no reply before **Ask
 * Ollama**; the most recent row is kept in the server's memory until the lab stops, and a page
 * opened again follows it from the setup's `ollama.latest`.
 */
import { useEffect, useRef, useState } from "react";
import { ApiError } from "../../api/client";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { PassRate } from "../../components/PassRate";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import {
  askOllama, lookForOllama, ollamaStatus, POLL_MS,
  type OllamaChecks, type OllamaCounts, type OllamaLook, type OllamaRowResult, type OllamaStatus, type Setup,
} from "./inferenceApi";

const WAYS = [["plain", "Without a schema"], ["schema", "With the record’s schema in format"]] as const;
const marks = (checks: OllamaChecks) => [checks.valid ? "valid" : "not valid", checks.whole ? "the whole reply one object" : "not one object alone",
  checks.shaped ? "shaped" : "not shaped", checks.right ? "right" : "not right"].join(", ");

function Counted({ counts, way }: { counts: OllamaCounts; way: string }) {
  const total = counts.replies;
  return <div className="inside-part">
    <h4>{way}</h4>
    <ul>
      <li>Valid (the free replies’ rule): <PassRate right={counts.valid} total={total} unit="cases" of="card" />
        <ul>
          <li>and shaped: <PassRate right={counts.shaped} total={total} unit="cases" of="card" explain={false} />
            <ul><li>and right: <PassRate right={counts.right} total={total} unit="cases" of="card" explain={false} /></li></ul>
          </li>
        </ul>
      </li>
      <li>The whole reply one JSON object, nothing before or after it: {formatCount(counts.whole)} of {formatCount(total)}</li>
    </ul>
  </div>;
}

/** Load averages as the page says them elsewhere: the 1-minute figure, or that the computer gave none. */
const load = (values: number[] | null) => values?.length ? values[0]!.toFixed(1) : "not reported";

export function OllamaResult({ result }: { result: OllamaRowResult }) {
  const s = result.settings;
  return <div className="inside-part">
    <p>{result.model} (digest {result.digest.slice(0, 12)}) in Ollama {result.ollama_version ?? "of an unreported version"} at {result.address}: {formatCount(s.cards)} record cards, each asked twice with the card’s number as the seed, at temperature {s.temperature}, with at most {formatCount(s.num_predict)} tokens a reply. Asked at {result.made_at.replace("T", " ").replace("+00:00", " UTC")}; it took {result.seconds > 0 ? `${result.seconds} s` : "under 0.1 s"}. The 1-minute load average was {load(result.conditions.load_before)} before and {load(result.conditions.load_after)} after.</p>
    <p role="note">This is measured from the outside, on one model at one version of Ollama: the lab sends each request and reads the text back. It says nothing about how Ollama makes a reply fit the schema.</p>
    <div className="inside-charts">
      {WAYS.map(([way, title]) => <Counted key={way} counts={result.tally[way]} way={title} />)}
    </div>
    <p className="inside-caption">Both ways are counted by section 9’s own checks, none of them Ollama’s: valid is the free replies’ rule (leading spaces removed, then the first JSON value read, and only an object counts); shaped is exactly the keys name (text) and count (a whole number); right is the card’s own name and count.</p>
    <p>The one message sent, the same both ways:</p>
    <p className="inside-quote">{result.instruction}{"\n\n"}{result.replies[0]?.prompt ?? ""}</p>
    <p>With the schema, the request also carries Ollama’s <code>format</code> field:</p>
    <pre tabIndex={0} aria-label="The schema sent in format" className="inside-quote">{JSON.stringify(result.schema, null, 1)}</pre>
    <TableScroll label="Section 9's Ollama replies">
      <table className="data-table teaching-table inside-replies">
        <caption>Each card’s reply without and with the schema, with its checks (shown as written)</caption>
        <thead><tr><th scope="col">Card</th><th scope="col">Without a schema</th><th scope="col">Checks</th><th scope="col">With the schema</th><th scope="col">Checks</th></tr></thead>
        <tbody>{result.replies.map(row => <tr key={row.seed}>
          <th scope="row" data-label="Card">{row.seed + 1}: {row.values.name}, {formatCount(row.values.count)}</th>
          <td className="inside-quote" data-label="Without a schema">{row.plain.content}</td><td data-label="Checks">{marks(row.plain.checks)}</td>
          <td className="inside-quote" data-label="With the schema">{row.schema.content}</td><td data-label="Checks">{marks(row.schema.checks)}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </div>;
}

export function OllamaRow({ setup }: { setup: Setup }) {
  const info = setup.ollama;
  const [looked, setLooked] = useState<OllamaLook | null>(null);
  const [looking, setLooking] = useState(false);
  const [lookError, setLookError] = useState<unknown>(null);
  const [model, setModel] = useState("");
  const [cards, setCards] = useState(String(info.defaults.cards));
  const [temperature, setTemperature] = useState(String(info.defaults.temperature));
  const [status, setStatus] = useState<OllamaStatus | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [starting, setStarting] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const work = useRef<AbortController | null>(null);
  const line = useRef<HTMLParagraphElement>(null);
  const [ended, setEnded] = useState(0);
  // The row this page follows, the newest read asked of it (an older reply that comes back
  // later is dropped, so one row is followed by one chain of reads), and whether the person
  // asked or stopped it here: only then does its end take the focus.
  const followed = useRef<string | null>(null);
  const reads = useRef(0);
  const acted = useRef(false);
  // Ask is disabled while the row starts, so the browser drops its focus: the "Asking" line
  // takes it once drawn, so a keyboard user keeps their place (and can reach Stop from it).
  const asking = useRef<HTMLParagraphElement>(null);
  const justAsked = useRef(false);
  const [started, setStarted] = useState(0);
  useEffect(() => { if (started) asking.current?.focus(); }, [started]);
  useEffect(() => () => { work.current?.abort(); clearTimeout(timer.current); }, []);
  // The status line takes the focus once the row the person asked or stopped has ended and the line is drawn.
  useEffect(() => { if (ended && acted.current) line.current?.focus(); }, [ended]);

  async function follow(id: string, stop = false) {
    clearTimeout(timer.current);
    followed.current = id;
    const read = reads.current += 1;
    const controller = work.current ?? new AbortController();
    work.current = controller;
    try {
      const next = await ollamaStatus(id, stop, controller.signal);
      if (controller.signal.aborted || read !== reads.current) return;
      setStatus(next);
      if (justAsked.current && next.state === "running") { justAsked.current = false; setStarted(n => n + 1); }
      if (next.state === "running") timer.current = setTimeout(() => void follow(id), POLL_MS);
      else setEnded(n => n + 1);
    } catch (cause) {
      if (!controller.signal.aborted && read === reads.current) setError(cause);
    }
  }

  // A page opened again finds the row the server keeps: running, or its finished result. A
  // setup read again while this page already follows that row starts no second chain.
  const latest = info.latest?.id;
  useEffect(() => { if (latest && latest !== followed.current) void follow(latest); }, [latest]);

  async function look() {
    setLooking(true); setLookError(null);
    try {
      const found = await lookForOllama();
      setLooked(found);
      setModel(current => current || found.installed[0]?.name || "");
    } catch (cause) {
      setLookError(cause);
    } finally {
      setLooking(false);
    }
  }

  async function ask() {
    setStarting(true); setError(null); setStatus(null);
    acted.current = true;
    justAsked.current = true;
    try {
      const { job_id } = await askOllama({ model, cards: Number(cards), temperature: Number(temperature), num_predict: info.defaults.num_predict });
      await follow(job_id);
    } catch (cause) {
      setError(cause);
    } finally {
      setStarting(false);
    }
  }

  const running = starting || status?.state === "running";
  const cardsOk = Number.isInteger(Number(cards)) && Number(cards) >= 1 && Number(cards) <= info.caps.cards;
  const temperatureOk = cards !== "" && temperature !== "" && Number(temperature) >= 0 && Number(temperature) <= info.caps.temperature;
  const failed = status?.error ? new ApiError({ status: 409, ...status.error }) : null;
  return <div className="inside-part">
    <h3>The same cards in Ollama</h3>
    <p>Ollama’s answers, as the lab asks for them, are text, not scores, so a Qwen3 model cannot be forced token by token here. What can be done is to ask it from the outside: each record card once as a plain request and once with the record’s JSON schema in Ollama’s <code>format</code> field, with the same seed and settings, and count the replies with the checks above. This needs {info.tags.join(" or ")} installed in the Ollama on this computer; the lab downloads nothing. Nothing is sent until you press Look for Ollama.</p>
    <div className="inside-actions">
      <Explained action="inference.ollama.look">{control => <button {...control} type="button" className="button" disabled={looking || running} onClick={() => void look()}>Look for Ollama</button>}</Explained>
    </div>
    {looking && <Loading label="Asking Ollama which models it has" />}
    {lookError != null && <ErrorState error={lookError} retry={() => void look()} />}
    {looked && (looked.installed.length === 0
      ? <p role="status">The Ollama at {looked.address} (version {looked.version ?? "not reported"}) has neither {info.tags.join(" nor ")} installed, so this row cannot be asked. Install one with Ollama yourself, then look again.</p>
      : <>
        <p role="status">The Ollama at {looked.address} (version {looked.version ?? "not reported"}) has {looked.installed.map(entry => `${entry.name}${entry.parameter_size ? ` (${entry.parameter_size}${entry.quantization ? `, ${entry.quantization}` : ""})` : ""}`).join(" and ")}.{looked.local_only_attested ? "" : " The lab was not started with MODELLAB_OLLAMA_LOCAL_ONLY=1, so it will refuse to ask for a reply until it is."}</p>
        <fieldset className="inside-fields" disabled={running}>
          <legend>The row’s settings</legend>
          <Explained id="inference.ollama.model">{control => <label>Model<select {...control} value={model} onChange={event => setModel(event.target.value)}>
            {looked.installed.map(entry => <option key={entry.name} value={entry.name}>{entry.name}</option>)}
          </select></label>}</Explained>
          <Explained id="inference.ollama.cards">{control => <label>Record cards<input {...control} type="number" min={1} max={info.caps.cards} inputMode="numeric" value={cards} onChange={event => setCards(event.target.value)} /></label>}</Explained>
          <Explained id="inference.ollama.temperature">{control => <label>Temperature<input {...control} type="number" min={0} max={info.caps.temperature} step={0.1} inputMode="decimal" value={temperature} onChange={event => setTemperature(event.target.value)} /></label>}</Explained>
        </fieldset>
        <p className="inside-caption">Each card is asked twice, so {cardsOk ? formatCount(2 * Number(cards)) : "twice the cards’"} replies, each of at most {formatCount(info.defaults.num_predict)} tokens. The message tells the model the keys in words both ways (“{info.instruction}”), because without the schema it would have no other way to know them.</p>
        <div className="inside-actions">
          <Explained action="inference.ollama.ask">{control => <button {...control} type="button" className="button button--primary" disabled={running || !model || !cardsOk || !temperatureOk} onClick={() => void ask()}>Ask Ollama</button>}</Explained>
          {!cardsOk && <span className="inside-caption">Record cards: a whole number from 1 to {formatCount(info.caps.cards)}.</span>}
        </div>
      </>)}
    {starting && !status && <Loading label="Starting the row" />}
    {status?.state === "running" && <div className="inside-actions">
      <p role="status" aria-live="polite" tabIndex={-1} ref={asking}>Asking {status.model}: {formatCount(status.done)} of {formatCount(status.total || 2 * Number(cards))} replies so far.</p>
      <Explained action="inference.ollama.stop">{control => <button {...control} type="button" className="button" onClick={() => { acted.current = true; void follow(status.id, true); }}>Stop</button>}</Explained>
    </div>}
    {status?.state === "cancelled" && <p role="status" tabIndex={-1} ref={line}>The row was stopped after the reply being written; nothing of it is kept.</p>}
    {status?.state === "failed" && <div>
      <p role="status" tabIndex={-1} ref={line}>The row did not finish, and nothing of it is kept.</p>
      {failed && <ErrorState error={failed} />}
    </div>}
    {error != null && <ErrorState error={error} />}
    {status?.state === "completed" && status.result && <>
      <p role="status" tabIndex={-1} ref={line}>The row was asked; it is kept until the lab stops, not saved.</p>
      <OllamaResult result={status.result} />
    </>}
  </div>;
}
