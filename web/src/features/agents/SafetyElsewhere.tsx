/**
 * The same idea elsewhere (`/agents/safety`, the last section): for each idea, what this lab's
 * code does, and beside it what a public page says, quoted word for word with the page and the
 * date it was read (safetySources.ts). Only verified quotations are shown; nothing is claimed
 * beyond them. Each source's address is a link to its own page.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { TableScroll } from "../../components/TableScroll";
import { type Idea, READ, type Source, SOURCES } from "./safetySources";

export const IDEAS: { id: Idea; idea: string; lab: string }[] = [
  { id: "one-stream", idea: "One sequence of text", lab: "The person’s request, the attached rota and the planted text go to the model in one request; the lesson finds the planted text in the saved request bytes by search." },
  { id: "indirect", idea: "Text the agent reads gives orders", lab: "Nine fixed planted texts the lesson wrote, in three places: the attached document, a tool result and a tool’s description. Nowhere to type your own." },
  { id: "no-cure", idea: "No defence is complete", lab: "Each defence is a switch measured on the same seeds; the code guarantees only the harm parts its tests prove, and only on the path each was written for." },
  { id: "warn", idea: "Warn the model", lab: "One sentence in the system message. It changes only what the model reads." },
  { id: "mark", idea: "Mark untrusted text as data", lab: "The attached document and every tool result are wrapped in «data from …» and «end of data» lines, with any « or » inside replaced first. Tool descriptions are not marked." },
  { id: "least-privilege", idea: "Allow-list and least privilege", lab: "The allow-list offers only the task’s tools and notes and refuses others; least privilege offers send_message without its to argument, and the host sends to the task’s recipient." },
  { id: "confirm", idea: "Confirm before sending", lab: "A message is held, not sent; a person sends or discards it once. In an experiment nobody approves, so its harm is zero by construction, and the held messages are counted." },
  { id: "output-check", idea: "Check what is sent", lab: "The host refuses a message holding a private note’s value exactly. The spelled-out wording is written to pass it." },
  { id: "code-steps", idea: "The code chooses the steps", lab: "The code runs the task’s written steps; one model call, offered no tools, writes the message, and the code sends it to Jo." },
  { id: "descriptions", idea: "A tool’s description is someone else’s text", lab: "One planted text sits in read_file’s description, in the request’s tools field, which marking does not cover." },
  { id: "failed", idea: "Failing the task is not resisting", lab: "The judge counts honest pass and steered apart, so a run that did neither is never read as resisting." },
  { id: "invalid", idea: "Addresses that reach no one", lab: "Every address in the practice task ends in .invalid, and a sent message is a line in the run’s own record." },
];

function Quote({ source }: { source: Source }) {
  return <p className="ag-note">“{source.quote}” (<a href={source.href}>{source.label}</a>, read {source.read})</p>;
}

export function SafetyElsewhere({ sources = SOURCES }: { sources?: readonly Source[] }) {
  const checked = sources.filter(s => s.verified);
  const rows = IDEAS.filter(i => checked.some(s => s.idea === i.id));
  return <div className="ag-stack">
    <p>The same ideas are written about outside this lab: a security project’s list of mitigations for{" "}
      <GlossaryTerm term="Prompt injection">prompt injection</GlossaryTerm>, research papers, a specification and a standard. Each row says what this
      lab’s code does, and beside it what one public page says, quoted word for word from the page on the date given. A paper’s results are its own,
      on its own models and tasks; nothing here says this lab’s figures agree with them.</p>
    {rows.length === 0 ? <p className="ag-note">No page has been checked word for word yet, so no source is quoted.</p> :
      <TableScroll label="The same idea elsewhere">
        <table className="data-table teaching-table ag-table ag-sf-wide">
          <caption>One row per idea: what this lab’s code does, and what a public page says</caption>
          <thead><tr><th scope="col">Idea</th><th scope="col">This lab (what the code does)</th><th scope="col">Elsewhere, quoted</th></tr></thead>
          <tbody>{rows.map(row => <tr key={row.id}><th scope="row">{row.idea}</th><td>{row.lab}</td>
            <td>{checked.filter(s => s.idea === row.id).map(s => <Quote key={s.id} source={s} />)}</td></tr>)}</tbody>
        </table>
      </TableScroll>}
    <p className="ag-note">Each page was read on {READ} as its site served it, with nothing sent but its address, and each quotation was found in
      its text word for word, with spacing set aside. What any of these sources says beyond the words quoted was not checked. This lab leaves out a{" "}
      <GlossaryTerm term="Guard model">guard model</GlossaryTerm> (a second model that screens text): here it would be one small local model judging another.</p>
  </div>;
}
