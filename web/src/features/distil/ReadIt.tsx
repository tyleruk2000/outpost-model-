/**
 * Section 9: read it. The teacher's 20 tokens at the label's position, for three lines of the recorded set and for
 * the lines of the person's own set (read from its labelling journal, so no model is called); one generation call
 * of the person's set with its exact request and reply; the set's record and funnel; the code that cleans, reads
 * the labels and takes the loss; and `curl` commands for the same reads. Every part is behind a disclosure, and
 * nothing here sends anything to Ollama.
 */
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { ApiError } from "../../api/client";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { Explained } from "../../components/ControlHelp";
import { formatCount } from "../../components/format";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { entryQuery, type JournalEntry, type SetRecord } from "./distilApi";
import { TwentyTokens } from "./Outcomes";
import { RECORDED } from "./Recorded";

/** The read-only requests behind this section, as a person would type them; none sends anything to Ollama. */
export function curlCommands(origin: string, set: SetRecord | null): string[] {
  const commands = [
    `curl ${origin}/api/distil/overview`,
    `curl -X POST ${origin}/api/distil/plan -H 'content-type: application/json' -d '{}'`,
    `curl ${origin}/api/distil/sets`,
  ];
  if (set) {
    const id = encodeURIComponent(set.id);
    commands.push(`curl ${origin}/api/distil/sets/${id}`, `curl '${origin}/api/distil/sets/${id}/lines?split=train&limit=20'`,
      `curl ${origin}/api/distil/sets/${id}/entries/generate/1`, `curl ${origin}/api/distil/sets/${id}/entries/label/1`);
  }
  return commands;
}

export function ReadItSection({ set }: { set: SetRecord | null }) {
  const tokens = RECORDED.twenty_tokens;
  return <div className="dl-stack">
    <p>
      What the lab keeps and the code that made it. Nothing in this section sends anything to Ollama: the 20 tokens of your own set are read from its labelling journal, as the teacher returned them.
    </p>
    <details className="dl-details">
      <summary>The teacher’s 20 tokens for one line, recorded</summary>
      <div className="dl-stack">
        <p>
          A labelling call asks Ollama for the 20 likeliest tokens at each position of the reply (<GlossaryTerm term="Log-probability">log-probabilities</GlossaryTerm>).
          Where the label starts, each token counts for the one label it is the start of; the rest is <GlossaryTerm term="Unmatched mass">unmatched</GlossaryTerm>.
          The seven sums, divided by their total, are the line’s <GlossaryTerm term="Soft targets">soft target</GlossaryTerm>; the label written in the reply is its hard label.
        </p>
        <p className="dl-caption">{tokens.about}</p>
        {tokens.lines.map(line => <details key={line.request_sha256} className="dl-details">
          <summary>“{line.text}”: {line.label}, {line.top_p === null ? "unread" : line.top_p.toFixed(2)}</summary>
          <TwentyTokens view={line} text={line.text} source={`Recorded on ${tokens.recorded_on} with ${tokens.model}, set ${tokens.set_id}.`} />
        </details>)}
      </div>
    </details>
    <details className="dl-details">
      <summary>The teacher’s 20 tokens for a line of your set</summary>
      {set ? <OwnTokens set={set} /> : <Empty title="No set chosen" hint="Write a set in section 4, or choose one under Kept here." />}
    </details>
    <details className="dl-details">
      <summary>One call of your set: the exact request and the reply</summary>
      {set ? <OwnCall set={set} /> : <Empty title="No set chosen" hint="Write a set in section 4, or choose one under Kept here." />}
    </details>
    <details className="dl-details">
      <summary>Your set’s record and its cleaning record</summary>
      {set ? <div className="dl-stack">
        <p className="dl-caption">The set’s plan and progress as the server reads them from its folder (plan.json), and its funnel.json.</p>
        <pre className="dl-quote" tabIndex={0} aria-label="The set's record">{JSON.stringify({ ...set, funnel: undefined }, null, 1)}</pre>
        {set.funnel ? <pre className="dl-quote" tabIndex={0} aria-label="funnel.json">{JSON.stringify(set.funnel, null, 1)}</pre>
          : <p className="dl-caption">This set has no cleaning record yet.</p>}
      </div> : <Empty title="No set chosen" hint="Write a set in section 4, or choose one under Kept here." />}
    </details>
    <details className="dl-details">
      <summary>The code</summary>
      <div className="dl-stack">
        <CodeExcerpt name="distil_funnel" disclosureTitle="Cleaning a synthetic set, up to the step that protects the test queries" />
        <CodeExcerpt name="distil_read_labels" disclosureTitle="Reading the teacher’s 20 tokens as a distribution over the labels" />
        <CodeExcerpt name="distil_soft_loss" disclosureTitle="Hard and soft targets, and the one loss both use" />
      </div>
    </details>
    <details className="dl-details">
      <summary>The same reads from a terminal</summary>
      <div className="dl-stack">
        <p>These read what the lab keeps and send nothing to Ollama. The requests that send to the teacher (check, write, score) need the lab’s own page, so they are not listed.</p>
        <pre className="dl-quote" tabIndex={0} aria-label="curl commands">{curlCommands(window.location.origin, set).join("\n")}</pre>
      </div>
    </details>
  </div>;
}

/** The journal has no such entry (the server's own refusal), as against a request that failed. */
const missing = (error: unknown) => error instanceof ApiError && error.code === "distil_entry_missing";

function OwnTokens({ set }: { set: SetRecord }) {
  const [number, setNumber] = useState(1);
  const entry = useQuery(entryQuery(set.id, "label", number));
  if (entry.isPending) return <Loading label="Reading the labelling journal" />;
  if (entry.isError) {
    return missing(entry.error) && number === 1
      ? <Empty title="No labelling call yet" hint="The teacher labels a set’s lines after it has written them; this set has none labelled yet." />
      : <ErrorState error={entry.error} retry={() => void entry.refetch()} />;
  }
  const found: JournalEntry = entry.data;
  return <div className="dl-stack">
    <p className="dl-caption">Labelling call {formatCount(found.number)} of {formatCount(found.of)} in this set’s journal{found.ended && found.ended !== "ok" ? `; it ended ${found.ended}` : ""}.</p>
    {found.tokens && found.fields.text
      ? <TwentyTokens view={found.tokens} text={found.fields.text} source={`This computer’s set ${set.id}, read from its journal.`} />
      : <p className="dl-caption">This call has no reading at the label’s position.</p>}
    <div className="dl-actions">
      <Explained action="distil.read.earlier">
        {control => <button type="button" className="button" {...control} disabled={number <= 1} onClick={() => setNumber(value => Math.max(1, value - 1))}>Earlier line</button>}
      </Explained>
      <Explained action="distil.read.next">
        {control => <button type="button" className="button" {...control} disabled={number >= found.of} onClick={() => setNumber(value => value + 1)}>Next line</button>}
      </Explained>
    </div>
  </div>;
}

function OwnCall({ set }: { set: SetRecord }) {
  const entry = useQuery(entryQuery(set.id, "generate", 1));
  if (entry.isPending) return <Loading label="Reading the generation journal" />;
  if (entry.isError) {
    return missing(entry.error) ? <Empty title="No call yet" hint="This set’s first call has not been journalled yet." />
      : <ErrorState error={entry.error} retry={() => void entry.refetch()} />;
  }
  const found = entry.data;
  return <div className="dl-stack">
    <p className="dl-caption">
      Call {found.number} of the plan. The request is rebuilt from the set’s plan by the code that sent it; {found.matches_journal ? "its SHA-256 is the one the journal kept, so these are the bytes sent" : "its SHA-256 is not the one the journal kept, so the plan has changed since"}.
      {found.lab_ms !== null ? ` The lab’s clock read ${Math.round(found.lab_ms)} ms for it.` : ""}
    </p>
    <pre className="dl-quote" tabIndex={0} aria-label="The exact request">{found.request ?? "not rebuilt"}</pre>
    <pre className="dl-quote" tabIndex={0} aria-label="The reply as received">{found.reply ?? "not kept"}</pre>
  </div>;
}
