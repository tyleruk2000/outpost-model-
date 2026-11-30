import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import { LearningFlow } from "../../components/LearningFlow";
import { ErrorState } from "../../components/StateViews";
import { type AddSource, SourceField } from "./SourceFields";

interface Hit { passage_id: number; kind: string; label: string; excerpt: string; display_text?: string }
interface Results { results: Hit[]; next_page: number | null }
interface Preview { receipt_id: string; passage_id: number; heading: string; text: string }

/** Show the same direct destination the server accepts, before making any request. */
function canonicalEndpoint(entered: string): string | null {
  if (!entered || entered.length > 256 || /[^\x21-\x7e]/.test(entered)) return null;
  const bareIpv6 = /^[0-9a-f:]+$/i.test(entered) && entered.split(":").length > 2;
  const address = bareIpv6 ? `[${entered}]` : entered;
  const separator = address.indexOf("://");
  const scheme = separator < 0 ? "http" : address.slice(0, separator).toLowerCase();
  const rest = separator < 0 ? address : address.slice(separator + 3);
  if (!["http", "https"].includes(scheme)) return null;
  // URL accepts short and octal IPv4 and resolves dot paths. Validate the literal
  // host and path first, then use URL for IPv6 compression and default ports.
  const match = /^(localhost|[0-9.]+|\[[0-9a-fA-F:]+\])(?::[1-9][0-9]{0,4})?(?:\/|\/mcp\/?)?$/.exec(rest);
  if (!match) return null;
  try {
    const url = new URL(scheme + "://" + rest);
    const host = url.hostname;
    if (host.startsWith("[")) {
      if (host !== "[::1]" && !/^\[f[cd][0-9a-f]{2}:/.test(host)) return null;
    } else if (host !== "localhost") {
      const parts = host.split(".");
      const first = Number(parts[0]);
      const second = Number(parts[1]);
      if (match[1] !== host || !(first === 127 || first === 10 || (first === 172 && second >= 16 && second <= 31)
          || (first === 192 && second === 168))) return null;
    }
    return url.origin + "/mcp";
  } catch {
    return null;
  }
}

export function OutpostMcpSource({ onAdd }: { onAdd: AddSource }) {
  const [address, setAddress] = useState("");
  const [endpoint, setEndpoint] = useState("");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Results | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const [pending, setPending] = useState("");
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);

  function cancel() {
    active.current?.abort();
    active.current = null;
    setPending("");
    setError(null);
  }

  async function action<T>(operation: string, body: object, status: string, accept: (value: T) => void) {
    cancel();
    const controller = new AbortController();
    active.current = controller;
    setPending(status);
    try {
      const value = await api.post<T>("/api/datasets/outpost-mcp/" + operation, body, { signal: controller.signal });
      if (!controller.signal.aborted) accept(value);
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure instanceof Error ? failure : new Error("The request failed."));
    } finally {
      if (active.current === controller && !controller.signal.aborted) {
        active.current = null;
        setPending("");
      }
    }
  }

  function connect() {
    if (!destination) return;
    setEndpoint(""); setResults(null); setPreview(null);
    void action<{ endpoint: string; available: boolean }>("connect", { address: destination }, "Connecting to Outpost…", reply => {
      if (reply.available) setEndpoint(reply.endpoint);
      else setError(new Error("Outpost answered, but its library search and passage tools are unavailable."));
    });
  }

  function search(page: number) {
    setResults(null); setPreview(null);
    void action<Results>("search", { address: endpoint, query: query.trim(), page }, "Searching the library…", setResults);
  }

  function read(passage: number) {
    setPreview(null);
    void action<Preview>("read", { address: endpoint, passage_id: passage }, "Reading the selected passage…", setPreview);
  }

  const entered = address.trim();
  const destination = canonicalEndpoint(entered);
  return <div className="form-panel__form">
    <p className="field__help">Model Context Protocol (MCP) lets the lab ask Outpost to search and read individual passages.
      This imports selected text. Training starts separately on the Train screen.</p>
    <details><summary>How a passage reaches your dataset</summary>
      <LearningFlow label="From Outpost to the lab" steps={[
        { label: "Connect and search", detail: "Check the library tools, then send your search words to Outpost." },
        { label: "Read a result", detail: "See the whole reply Outpost sent. The lab saves it here." },
        { label: "Add and make", detail: "Add the passage, then make a dataset from that local copy. Outpost can be offline." },
      ]} />
    </details>
    <form className="form-panel__form" onSubmit={event => { event.preventDefault(); connect(); }}>
      <SourceField label="Outpost address" placeholder="http://192.168.1.10:8080" value={address} maxLength={256}
        spellCheck={false} onChange={event => {
          cancel(); setAddress(event.target.value); setEndpoint(""); setQuery(""); setResults(null); setPreview(null);
        }} />
      <p className="field__help">{destination ? `Connect checks the library tools at ${destination}.`
        : entered ? "Enter a supported local address with an optional port and /mcp."
        : "Enter the local IP address and port of Outpost, or localhost if it runs on the lab computer."}</p>
      <button className="button" type="submit" disabled={!destination || Boolean(pending)}>Connect</button>
    </form>
    {endpoint && <>
      <p role="status">Connected to {endpoint}</p>
      <form className="form-panel__form" onSubmit={event => { event.preventDefault(); search(1); }}>
        <SourceField label="Search words" value={query} maxLength={200} onChange={event => {
          cancel(); setQuery(event.target.value); setResults(null); setPreview(null);
        }} />
        <p className="field__help">Search finds up to 30 matching passages, six at a time. Outpost can shorten long passages.
          Its search and read tools do not export the whole library.</p>
        <button className="button" type="submit" disabled={!query.trim() || Boolean(pending)}>Search</button>
      </form>
    </>}
    {pending && <div><p role="status">{pending}</p><button type="button" className="button" onClick={cancel}>Cancel request</button></div>}
    {error && <ErrorState error={error} />}
    {results && (results.results.length ? <>
      <ul className="source-list">{results.results.map(hit => <li key={hit.passage_id}>
        {hit.display_text !== undefined ? <p>{hit.display_text}</p> : <>
          <strong>{hit.label}</strong> · {hit.kind}
          <p>{hit.excerpt}</p>
        </>}
        <button type="button" className="button" disabled={Boolean(pending)} onClick={() => read(hit.passage_id)}>Read passage {hit.passage_id}</button>
      </li>)}</ul>
      {results.next_page !== null && <button className="button" type="button" disabled={Boolean(pending)}
        onClick={() => search(results.next_page!)}>Next six results</button>}
    </> : <p role="status">No passages matched those words.</p>)}
    {preview && <section aria-label="Passage preview">
      <h3>Text returned by Outpost</h3>
      <pre className="outpost-passage">{preview.text}</pre>
      <p className="field__help">The lab saved this reply as a local passage upload. Add it to use these exact words as a source.
        Unused previews can be removed in Storage.</p>
      <button className="button" type="button" onClick={() => {
        onAdd({ type: "outpost_mcp", receipt_id: preview.receipt_id }, `Passage ${preview.passage_id} · ${preview.heading}`);
        setPreview(null);
      }}>Add passage</button>
    </section>}
  </div>;
}
