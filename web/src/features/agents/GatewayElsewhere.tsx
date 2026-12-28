/**
 * The same idea elsewhere: for each idea, what this lab's gateway code does, and beside it
 * what Cloudflare's AI Gateway and LiteLLM's proxy say in their own documentation, quoted
 * word for word with the page and the date it was read (gatewaySources.ts). Only verified
 * quotations are shown; an idea a product's pages were not found to speak to says so.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { type Idea, type Product, PRODUCTS, READ, type Source, SOURCES } from "./gatewaySources";

export const IDEAS: { id: Idea; idea: string; lab: string }[] = [
  { id: "log", idea: "Request log", lab: "One line per request in agents/gateway/log.jsonl, whatever happened to it: the caller, the models and their digests, the cache key, the outcome, the times and Ollama’s counts. Never the message or the reply; their exact bytes are kept apart, for the newest 200 requests." },
  { id: "cache", idea: "Exact-match cache", lab: "Kept replies on this computer’s disk, at most 64. A hit returns the kept reply’s bytes and no model is asked. Each is kept for its time to live: 1, 10 or 60 minutes or a day." },
  { id: "key", idea: "Cache key", lab: "SHA-256 of the model, its digest, the messages, the options and think, written in one fixed form. The caller and the time are not in it; one space more is another key." },
  { id: "semantic", idea: "Matching by meaning", lab: "Not built: two questions that mean the same are two keys." },
  { id: "rate", idea: "Rate limit", lab: "A bucket of 1 to 10 permits per caller, one more every 1 to 60 s. With none left the answer is 429 at once, with Retry-After. A hit takes a permit too." },
  { id: "fallback", idea: "Fallback", lab: "One second model, tried when the first attempt timed out, Ollama was not answering, or it answered with a server error; not when the request itself was wrong." },
  { id: "timeout", idea: "Time limit", lab: "An attempt limit (2 to 60 s) and an overall limit (5 to 180 s), on the whole reply: the gateway asks Ollama for the reply in one piece, so nothing arrives before it is finished." },
  { id: "cost", idea: "Cost", lab: "Ollama’s token counts and model time added up (measured), what hits did not spend (estimated), and money only from a price, currency and date you type." },
];
const ORDER: Product[] = ["cloudflare", "litellm"];

function Quote({ source }: { source: Source }) {
  return <p className="ag-note">“{source.quote}” (<a href={source.href}>{source.label}</a>, read {source.read})</p>;
}

export function GatewayElsewhere({ sources = SOURCES }: { sources?: readonly Source[] }) {
  const checked = sources.filter(s => s.verified);
  const products = ORDER.filter(p => checked.some(s => s.product === p));
  return <div className="ag-stack">
    <p>This lab’s gateway is a small one, built to be read. The same ideas are in gateways people run for real work, such as Cloudflare’s{" "}
      <GlossaryTerm term="AI gateway">AI gateway</GlossaryTerm>, a hosted service, and LiteLLM’s proxy, an open-source program. Each row says what
      this lab’s code does, and beside it what each product’s own documentation says, quoted word for word from the page on the date given.
      A cell that says “Not stated in the pages read” is not a claim that the product lacks the idea.</p>
    {products.length === 0 ? <p className="ag-note">No product’s page has been checked word for word yet, so only what this lab does is shown.</p> : null}
    <TableScroll label="The same idea elsewhere">
      <table className="data-table teaching-table ag-table ag-gw-wide">
        <caption>One row per idea: what this lab’s code does{products.length ? ", and what each product’s documentation says" : ""}</caption>
        <thead><tr><th scope="col">Idea</th><th scope="col">This lab (what the code does)</th>
          {products.map(p => <th key={p} scope="col">{PRODUCTS[p]}, quoted</th>)}</tr></thead>
        <tbody>{IDEAS.map(row => <tr key={row.id}><th scope="row">{row.idea}</th><td>{row.lab}</td>
          {products.map(p => {
            const quotes = checked.filter(s => s.idea === row.id && s.product === p);
            return <td key={p}>{quotes.length ? quotes.map(s => <Quote key={s.id} source={s} />) : "Not stated in the pages read."}</td>;
          })}</tr>)}</tbody>
      </table>
    </TableScroll>
    <ul className="ag-list ag-note">
      <li>Each page was read on {READ} as its site served it (Cloudflare’s in the plain-text form its documentation offers beside each page), and
        each quotation was found in it word for word, with spacing and link marks set aside.</li>
      <li>One difference the quotations show: Cloudflare’s request timeout counts to the first part of the reply, while this lab’s time limit covers
        the whole reply, because the gateway asks Ollama for it in one piece. LiteLLM’s timeout, as its page says, is for the complete response.</li>
      <li>None of this lab’s figures are a hosted gateway’s: they are this lab’s code on one computer. What either product does beyond these quotations
        was not checked.</li>
    </ul>
  </div>;
}
