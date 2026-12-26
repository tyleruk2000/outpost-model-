/**
 * The same shape elsewhere: what this lab's code does for each idea, and, once each has
 * been checked word for word on its page, the dated quotation from Durable Objects and the
 * Agents SDK, Orleans and Temporal. A quotation not yet checked is never shown.
 */
import { Link } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { type Source, SOURCES } from "./actorSources";

export const IDEAS: { id: string; idea: string; lab: string }[] = [
  { id: "identity", idea: "A name it is found by", lab: "A name of 2 to 32 lower-case letters, digits and hyphens; the folder agents/actors/<name>/ is the agent." },
  { id: "storage", idea: "Its own storage", lab: "Small files in that folder, each replaced whole when written. The lab’s server writes actor.json, the mailbox, deliveries.json and wakes.json; the wake’s process writes the rest, which the server changes only to discard or settle an unfinished turn, holding the agent’s lock." },
  { id: "one-at-a-time", idea: "One message at a time", lab: "A wake handles the mailbox oldest first, one turn after another, at most 4 messages; a file lock lets only one process hold the agent on this computer." },
  { id: "asleep", idea: "Asleep", lab: "No process exists, and the lab’s server holds nothing of the agent beyond its files (the server’s tests check it)." },
  { id: "message", idea: "Woken by a message", lab: "Send and wake writes the message to the mailbox, then starts a new process." },
  { id: "timer", idea: "Woken by its own timer", lab: "The agent sets a timer with a tool; it is kept in timers.json and survives a lab restart. It becomes due by itself but is delivered only when you press Deliver due timers." },
  { id: "crash", idea: "Crash and carry on", lab: "A chosen point makes the process send itself SIGKILL. The next wake replays every journalled step without sending it again, and each change carries a key so it is made once. If the files a step was built from were changed by hand in between, the turn ends failed rather than replay it." },
  { id: "billing", idea: "What waiting costs", lab: "Nothing is billed. The lab measures the wake’s time awake and its processor time, which leaves out the time spent waiting for Ollama." },
];

function Quote({ source }: { source: Source }) {
  return <>“{source.quote}” (<a href={source.href}>{source.label}</a>, read {source.read})</>;
}

export function ActorElsewhere({ sources = SOURCES }: { sources?: readonly Source[] }) {
  const checked = sources.filter(s => s.verified);
  const waiting = sources.filter(s => !s.verified);
  return <div className="ag-stack">
    <p>These ideas have names in systems built for real work: Cloudflare’s Agents SDK and Durable Objects, Microsoft Orleans, and Temporal’s
      {" "}<GlossaryTerm term="Durable execution">durable execution</GlossaryTerm>. Each row says what this lab’s code does for one idea{checked.length
        ? ", and beside it what those systems’ own pages say, quoted word for word from each page on the date given. A row with no quotation is one the pages read do not speak to; it is not a claim that the system lacks it."
        : "; the systems’ own words are added beside it once they have been checked."}</p>
    <TableScroll label="The same shape elsewhere">
      <table className="data-table teaching-table ag-table">
        <caption>One row per idea: what this lab’s code does{checked.length ? ", and what each provider’s page says" : ""}</caption>
        <thead><tr><th scope="col">Idea</th><th scope="col">This lab (what the code does)</th>{checked.length > 0 && <th scope="col">Provider pages, quoted</th>}</tr></thead>
        <tbody>{IDEAS.map(row => {
          const quotes = checked.filter(s => s.idea === row.id);
          return <tr key={row.id}><th scope="row">{row.idea}</th><td>{row.lab}</td>
            {checked.length > 0 && <td>{quotes.length ? quotes.map(s => <p key={s.id} className="ag-note"><Quote source={s} /></p>) : "Not stated in the pages read."}</td>}</tr>;
        })}</tbody>
      </table>
    </TableScroll>
    {waiting.length > 0 && <p className="ag-note">What the providers’ pages say is not shown yet. Each quotation was read through a tool that summarises,
      so it is shown here only once it has been read again on its page and matches word for word. The pages to be read:{" "}
      {[...new Map(waiting.map(s => [s.href, s])).values()].map((s, i, all) => <span key={s.href}><a href={s.href}>{s.label}</a>{i < all.length - 1 ? ", " : "."}</span>)}</p>}
    <h3>What this lab does not do</h3>
    <ul className="ag-list">
      <li>Run the agent anywhere but this computer, or move it between machines.</li>
      <li>Keep its files anywhere but this one disk; nothing is copied elsewhere.</li>
      <li>Deliver a timer while nobody presses a button, or retry a failed wake by itself.</li>
      <li>Keep a live connection open to the agent while it sleeps.</li>
      <li>Let agents send messages to each other.</li>
      <li>Change the agent’s code while it sleeps and keep its earlier turns working (versioning).</li>
      <li>Show that its files survive a power cut: they are written whole and synced to disk, but the lab has not tested what happens when the power goes.</li>
    </ul>
    <p className="ag-note">The journal and the replay are the same idea as the <Link to="/agents/workflows?workflow=durable">durable steps workflow</Link>,
      which also shows what goes wrong when a run is resumed without its journal.</p>
  </div>;
}
