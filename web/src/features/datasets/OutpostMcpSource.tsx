import { useEffect, useId, useRef, useState } from "react";
import { api } from "../../api/client";
import { LearningFlow } from "../../components/LearningFlow";
import { ErrorState } from "../../components/StateViews";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { type OutpostPassage, type SourcePickerProps } from "./SourceFields";

interface Hit { passage_id: number; kind: string; label: string; excerpt: string; display_text?: string }
interface Results { results: Hit[]; next_page: number | null }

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

export function OutpostMcpSource({ onAdd, addedPassages }: SourcePickerProps) {
  const [address, setAddress] = useState("");
  const readHelp = useExplained("datasets.outpost.read", "action");
  const readName = useId();
  const [endpoint, setEndpoint] = useState("");
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Results | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [preview, setPreview] = useState<OutpostPassage | null>(null);
  const selectedButton = useRef<HTMLButtonElement | null>(null);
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

  function closePreview() {
    cancel();
    setSelected(null);
    setPreview(null);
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
    closePreview(); setEndpoint(""); setResults(null);
    void action<{ endpoint: string; available: boolean }>("connect", { address: destination }, "Connecting to Outpost…", reply => {
      if (reply.available) setEndpoint(reply.endpoint);
      else setError(new Error("Outpost answered, but its library search and passage tools are unavailable."));
    });
  }

  function search(page: number) {
    closePreview(); setResults(null);
    void action<Results>("search", { address: endpoint, query: query.trim(), page }, "Searching the library…", setResults);
  }

  function read(passage: number, added?: OutpostPassage) {
    setSelected(passage);
    setPreview(added ?? null);
    if (added) { cancel(); return; }
    void action<OutpostPassage>("read", { address: endpoint, passage_id: passage }, "Reading the selected passage…", setPreview);
  }

  const entered = address.trim();
  const destination = canonicalEndpoint(entered);
  return <div className="form-panel__form">
    <p className="field__help">Model Context Protocol (MCP) lets the lab ask Outpost to search and read individual passages.
      This imports selected text. Training starts separately on the Train screen.</p>
    <details><summary>How a passage reaches your dataset</summary>
      <LearningFlow label="From Outpost to the lab" steps={[
        { label: "Connect and search", detail: "Check the library tools, then send your search words to Outpost.",
          why: "Search helps you find relevant passages in the library before choosing which text to collect." },
        { label: "Select a result", detail: "Read the reply beneath that result. The lab saves the text here.",
          why: "You can check the passage itself before deciding whether it belongs in your dataset." },
        { label: "Add and make", detail: "Add the passage, then make a dataset from that local copy. Outpost can be offline.",
          why: "The local copy keeps the chosen text available even if the library changes later." },
      ]} />
    </details>
    <form className="form-panel__form" onSubmit={event => { event.preventDefault(); connect(); }}>
      <Explained id="datasets.outpost.address">
        {control => <label className="field"><span className="field__label">Outpost address</span>
          <input {...control} className="field__input" placeholder="http://192.168.1.10:8080" value={address} maxLength={256}
            spellCheck={false} onChange={event => {
              closePreview(); setAddress(event.target.value); setEndpoint(""); setQuery(""); setResults(null);
            }} /></label>}
      </Explained>
      <p className="field__help">{destination ? `Connect checks the library tools at ${destination}.`
        : entered ? "Enter a supported local address with an optional port and /mcp."
        : "Enter the local IP address and port of Outpost, or localhost if it runs on the lab computer."}</p>
      <Explained action="datasets.outpost.connect">
        {control => <button {...control} className="button" type="submit" disabled={!destination || Boolean(pending)}>Connect</button>}
      </Explained>
    </form>
    {endpoint && <>
      <p role="status">Connected to {endpoint}</p>
      <form className="form-panel__form" onSubmit={event => { event.preventDefault(); search(1); }}>
        <Explained id="datasets.outpost.query">
          {control => <label className="field"><span className="field__label">Search words</span>
            <input {...control} className="field__input" value={query} maxLength={200} onChange={event => {
              closePreview(); setQuery(event.target.value); setResults(null);
            }} /></label>}
        </Explained>
        <p className="field__help">Search finds up to 30 matching passages, six at a time. Outpost can shorten long passages.
          Its search and read tools do not export the whole library.</p>
        <Explained action="datasets.outpost.search">
          {control => <button {...control} className="button" type="submit" disabled={!query.trim() || Boolean(pending)}>Search</button>}
        </Explained>
      </form>
    </>}
    {pending && selected === null && <div><p role="status">{pending}</p><Explained action="datasets.outpost.cancel">
      {control => <button {...control} type="button" className="button" onClick={cancel}>Cancel request</button>}
    </Explained></div>}
    {error && selected === null && <ErrorState error={error} />}
    {results && (results.results.length ? <>
      <p className="field__help">Select a result to preview the passage and add it to your sources.</p>
      <ControlHelp {...readHelp.help} />
      <span id={`${readName}-label`} hidden>Read this passage</span>
      <ul className="outpost-results">{results.results.map((hit, index) => {
        const expanded = selected === hit.passage_id;
        const added = addedPassages.find(item => item.endpoint === endpoint && item.passage_id === hit.passage_id);
        return <li key={hit.passage_id}>
          <button type="button" className="button outpost-result" aria-expanded={expanded}
            data-action="datasets.outpost.read" aria-labelledby={`${readName}-label ${readName}-${index}`}
            aria-describedby={readHelp.control["aria-describedby"]} onClick={event => {
            selectedButton.current = event.currentTarget;
            if (expanded) closePreview();
            else read(hit.passage_id, added);
          }}>
            <span className="outpost-result__text" id={`${readName}-${index}`}>
              {hit.display_text !== undefined ? <span>{hit.display_text}</span> : <>
                <strong>Passage {hit.passage_id} · {hit.label}</strong>
                <span>{hit.kind} · {hit.excerpt}</span>
              </>}
              {added && !expanded && <strong>Added</strong>}
            </span>
          </button>
          {expanded && <section className="outpost-preview" aria-label="Passage preview">
            {pending && <><p role="status">{pending}</p>
              <Explained action="datasets.outpost.cancel">
                {control => <button {...control} type="button" className="button" onClick={() => {
                  selectedButton.current?.focus(); closePreview();
                }}>Cancel request</button>}
              </Explained></>}
            {error && <ErrorState error={error} retry={() => {
              selectedButton.current?.focus(); read(hit.passage_id);
            }} />}
            {preview && <>
              <div className="source-chips">
                <h3>Text returned by Outpost</h3>
                <Explained action="datasets.outpost.add">
                  {control => <button {...control} className="button" type="button" disabled={Boolean(added)} onClick={() => {
                    onAdd({ type: "outpost_mcp", receipt_id: preview.receipt_id }, `Passage ${preview.passage_id} · ${preview.heading}`, preview);
                  }}>{added ? "Added" : "Add passage"}</button>}
                </Explained>
              </div>
              <pre className="outpost-passage" tabIndex={0} aria-label="Passage text">{preview.text}</pre>
              <p className="field__help">The lab saved this reply as a local passage upload. Unused previews can be removed in Storage.</p>
            </>}
          </section>}
        </li>;
      })}</ul>
      {results.next_page !== null && <Explained action="datasets.outpost.next">
        {control => <button {...control} className="button" type="button" disabled={Boolean(pending)}
          onClick={() => search(results.next_page!)}>Next six results</button>}
      </Explained>}
    </> : <p role="status">No passages matched those words.</p>)}
  </div>;
}
