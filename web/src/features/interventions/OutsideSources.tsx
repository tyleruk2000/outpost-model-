/**
 * Section 9's "Where the method comes from": the outside work in `outsideSources.json`, each
 * with its year, where it was published, the part read and the date, what it says in plain words
 * and what on this page it is cited for. Nothing here is fetched: the addresses are links the
 * person may follow.
 */
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { citation, citedFor, CLAIMS, SOURCES, type Claim, type OutsideSource } from "./sourceList";

export function OutsideSources({ sources = SOURCES, claims = CLAIMS }: { sources?: readonly OutsideSource[]; claims?: readonly Claim[] }) {
  if (!sources.length) return <p>No outside source has been read for this lesson yet, so every sentence on this page rests on the lab’s own runs and code.</p>;
  return <div className="intervene-part">
    <p>Where a sentence on this page rests on outside work rather than on the lab’s own runs, this is the work: studies of <GlossaryTerm term="Language model">language models</GlossaryTerm> and the probes and patches run on them, several scoring a run by its <GlossaryTerm term="Logit difference">logit difference</GlossaryTerm>, the margin this page uses. Each was read on the date given; what it says is put in plain words, and its results are its own, on its own models and tasks, not this lab’s.</p>
    <ul aria-label="Outside work this lesson cites">
      {sources.map(source => <li key={source.id}>
        {source.authors}, <a href={source.address} target="_blank" rel="noreferrer">{source.title}</a>, {citation(source)} {source.says} {citedFor(source, claims)}
      </li>)}
    </ul>
  </div>;
}
