/**
 * What counts as the same: each pair of this tab's sends, one after the other, with what
 * differed between the two bodies in what goes in the cache key, whether the gateway gave
 * them the same key (the keys in their log lines), what the second got, and, when both went
 * to a model, whether the replies' text was the same. From those pairs, the seed's
 * repeatability as measured on this computer.
 *
 * Everything here is held in this tab's memory: the exact bodies it sent and the exact
 * replies it received. It sends nothing and reads nothing.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { formatCount } from "../../components/format";
import { differences } from "./gatewayMeasures";
import { SEND_WORDS, type Sent } from "./GatewaySend";
import { CACHE_WORDS, replyText } from "./gatewayWords";

/** Whether a send's request went to a model and was answered: a 200 that was not a hit. */
const reachedModel = (s: Sent) => s.exchange.status === 200 && s.exchange.headers["x-gateway-cache"] !== "hit";
const parsed = (s: Sent): unknown => { try { return JSON.parse(s.exchange.sentText); } catch { return null; } };
const seeded = (s: Sent) => (parsed(s) as { options?: { seed?: unknown } } | null)?.options?.seed !== undefined;

export interface Pair {
  a: Sent; b: Sent; fields: string[]; sameKey: boolean | null;
  /** True or false when both went to a model with the same key; null otherwise. */
  sameText: boolean | null; seeded: boolean;
}

export function pairsOf(sends: readonly Sent[]): Pair[] {
  return sends.slice(1).map((b, i) => {
    const a = sends[i]!;
    const fields = differences(parsed(a), parsed(b));
    const ka = a.line?.key, kb = b.line?.key;
    const sameKey = ka && kb ? ka === kb : null;
    const textA = replyText(a.exchange.text), textB = replyText(b.exchange.text);
    const sameText = sameKey && reachedModel(a) && reachedModel(b) && textA != null && textB != null ? textA === textB : null;
    return { a, b, fields, sameKey, sameText, seeded: seeded(a) && seeded(b) };
  });
}

function keyWords(p: Pair): string {
  if (p.sameKey == null) return "Not known: a line was not kept, or a request was refused before its key was worked out";
  if (p.sameKey) return "Same key";
  return p.fields.length ? "Different key" : "Different key, though the bodies are the same: the model’s digest changed between them";
}

function textWords(p: Pair): string {
  if (p.b.exchange.headers["x-gateway-cache"] === "hit") return "The first reply again, byte for byte, from the cache";
  if (p.sameText == null) return "—";
  return p.sameText ? "The same text" : "Different text";
}

function Repeatability({ pairs, version }: { pairs: Pair[]; version: string | null }) {
  const measured = pairs.filter(p => p.sameText != null);
  const groups = [["With a seed", measured.filter(p => p.seeded)], ["Without a seed", measured.filter(p => !p.seeded)]] as const;
  if (!measured.length) return <Empty title="No request has gone to the model twice yet"
    hint="To measure it: turn the cache off in the settings and save, then press Send through the gateway and then Send the same again. Both go to the model, and their replies are compared here. Tick Send with no seed to try it without a seed." />;
  return <TableScroll label="The seed’s repeatability on this computer">
    <table className="data-table teaching-table ag-table">
      <caption>Did the model repeat itself? The same request sent to the model twice, replies’ text compared (measured by this tab{version ? `, Ollama ${version}` : ""})</caption>
      <thead><tr><th scope="col">Requests</th><th scope="col">Pairs sent to the model twice</th><th scope="col">Same text</th><th scope="col">Different text</th></tr></thead>
      <tbody>{groups.map(([label, list]) => <tr key={label}>
        <th scope="row">{label}</th><td className="data-table__num">{formatCount(list.length)}</td>
        <td className="data-table__num">{formatCount(list.filter(p => p.sameText).length)}</td><td className="data-table__num">{formatCount(list.filter(p => !p.sameText).length)}</td>
      </tr>)}</tbody>
    </table>
  </TableScroll>;
}

export function GatewaySame({ sends, version }: { sends: readonly Sent[]; version: string | null }) {
  const pairs = pairsOf(sends);
  return <div className="ag-stack">
    <p>The gateway finds a kept reply by its <GlossaryTerm term="Cache key">cache key</GlossaryTerm>: the SHA-256 of everything in the request that can
      change the reply, written the same way every time. In it: the model the attempt goes to and its <GlossaryTerm term="Model digest">digest</GlossaryTerm>,
      every message exactly, the options as sent, and <code>think</code>. Not in it: the caller, the time and <code>stream</code>. So one space, one capital
      letter or one changed option makes a different key, and an option left out is not the same as one given at Ollama’s default, because the gateway
      does not know Ollama’s defaults.</p>
    <p>An exact-match cache also misses a question asked in other words: “How many litres is that a day?” and “How many litres do they need each day?”
      are two keys. A cache that matched by meaning (a semantic cache, see <GlossaryTerm term="Response cache">response cache</GlossaryTerm>) would
      treat them as one, and would then answer one question with the reply to another; this gateway does not.</p>
    {pairs.length === 0 ? <Empty title={sends.length ? "One send so far: a pair needs two" : "No pair of sends yet"}
      hint="Send one request above, then Send the same again or Send with one space added. Each send is compared with the one before it here." />
      : <TableScroll label="Each send beside the one before it">
        <table className="data-table teaching-table ag-table ag-gw-wide">
          <caption>Each send beside the one before it: what differed was worked out by this tab from the two bodies it sent; the keys are the gateway’s, from their log lines</caption>
          <thead><tr><th scope="col">Sends</th><th scope="col">What the second was</th><th scope="col">What differed</th><th scope="col">Cache key</th>
            <th scope="col">What the second got</th><th scope="col">The replies</th></tr></thead>
          <tbody>{pairs.map(p => <tr key={p.b.n}>
            <th scope="row">{p.a.n} and {p.b.n}</th><td>{SEND_WORDS[p.b.kind]}</td>
            <td>{p.fields.length ? p.fields.map(f => <code key={f} className="ag-gw-field">{f}</code>) : "Nothing"}</td>
            <td>{keyWords(p)}</td>
            <td>{p.b.exchange.headers["x-gateway-cache"] ? CACHE_WORDS[p.b.exchange.headers["x-gateway-cache"] as keyof typeof CACHE_WORDS] ?? p.b.exchange.headers["x-gateway-cache"] : `HTTP ${p.b.exchange.status}`}</td>
            <td>{textWords(p)}</td>
          </tr>)}</tbody>
        </table>
      </TableScroll>}
    <h3>Does the model repeat itself?</h3>
    <p>A hit returns the first reply again. Without the cache, a model sampling at random might have written another. With a fixed seed Ollama is
      expected to repeat itself, but the lab has not verified that: this table says what happened on this computer, from this tab’s own sends.</p>
    <Repeatability pairs={pairs} version={version} />
  </div>;
}
