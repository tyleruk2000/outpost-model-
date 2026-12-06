import { GlossaryTerm } from "../../../components/GlossaryTerm";
import { useId, useState } from "react";

type Note = { id: string; title: string; text: string; start: number; end: number };
type Rank = { id: string; rank: number | null };
export type RankContext = { kind: "supplied" | "prepared" | "preview"; ids: string[] };
type PassagePath = { note: Note; before: number; after: number; slot: number | null };

const shortlistSize = 5;
export const answerPassageLimit = 2;
const contextTitles = { supplied: "Supplied to Qwen", prepared: "Prepared answer input", preview: "Would supply (not generated)" };

export function RankMovement({ inventory, fused, reranked, supportingIds, context }: {
  inventory: Note[]; fused: Rank[] | null; reranked: Rank[] | null; supportingIds: string[]; context: RankContext;
}) {
  if (!fused || !reranked) return <p>Passage movement requires both saved rankings.</p>;
  const shortlist = fused.filter(row => row.rank !== null && row.rank >= 1 && row.rank <= shortlistSize);
  const paths: PassagePath[] = [];
  for (const row of shortlist) {
    const note = inventory.find(item => item.id === row.id);
    const after = reranked.find(item => item.id === row.id)?.rank;
    if (!note || row.rank === null || !after) break;
    const slot = context.ids.indexOf(note.id);
    paths.push({ note, before: row.rank, after, slot: slot < 0 ? null : slot + 1 });
  }
  const sameRanks = new Set(paths.map(path => path.before)).size === paths.length
    && new Set(paths.map(path => path.after)).size === paths.length;
  const unmatchedContext = context.ids.length > answerPassageLimit || new Set(context.ids).size !== context.ids.length
    || context.ids.some(id => !paths.some(path => path.note.id === id));
  if (!sameRanks || unmatchedContext || paths.length !== shortlist.length || paths.length !== reranked.length
    || paths.some(path => path.before > paths.length || path.after < 1 || path.after > paths.length)) {
    return <p>The saved rankings describe a different shortlist.</p>;
  }
  if (!paths.length) return <p>The saved rankings have no shortlist to follow.</p>;
  return <PassageDiagram paths={paths} supportingIds={supportingIds} context={context.kind} />;
}

function PassageDiagram({ paths, supportingIds, context }: {
  paths: PassagePath[]; supportingIds: string[]; context: RankContext["kind"];
}) {
  const title = useId();
  const detail = useId();
  const before = paths.slice().sort((a, b) => a.before - b.before);
  const after = paths.slice().sort((a, b) => a.after - b.after);
  const supplied = paths.filter(path => path.slot !== null).sort((a, b) => (a.slot ?? 0) - (b.slot ?? 0));
  const leftOut = paths.length - supplied.length;
  const omittedRow = Math.min(paths.length, Math.max(supplied.length + 1, 4));
  const [choice, choose] = useState<string>();
  const selected = paths.find(path => path.note.id === choice)
    ?? before.find(path => supportingIds.includes(path.note.id)) ?? before[0]!;
  const active = selected.note.id;
  const lines = [...paths.filter(path => path.note.id !== active), selected];

  function passageButton(path: PassagePath, rank: number, stage: string, status?: string) {
    return <button type="button" className="kb-rank-node" data-no-explain="selection" aria-label={`${stage} ${rank}: ${path.note.title}`}
      aria-pressed={path.note.id === active} aria-controls={detail} onClick={() => choose(path.note.id)}>
      <span className="kb-rank-position">{rank}</span>
      <span>{path.note.title}{status && <small>{status}</small>}</span>
    </button>;
  }

  return <figure className="kb-rank-figure" aria-labelledby={title}>
    <figcaption id={title}>Passage movement from fusion to answer</figcaption>
    <p>Reordering tries to move better matches to the front. The two-passage limit keeps the model input short.</p>
    <div role="group" aria-label="What the three columns are"><dl className="kb-rank-terms">
      <dt>Fused shortlist</dt>
      <dd><GlossaryTerm term="reciprocal rank fusion">Fusion</GlossaryTerm> combines two rankings of the same passages: word search and{" "}
        <GlossaryTerm term="MiniLM" />, a small pretrained encoder that runs on this computer and turns text into numbers. Each passage adds a share
        from each ranking, larger the nearer it is to the top; the {shortlistSize} highest totals form the shortlist.</dd>
      <dt>Reordered shortlist</dt>
      <dd><GlossaryTerm term="Reranking" /> scores only those {shortlistSize} again, here by counting the pairs of neighbouring words each shares with
        the question, and sorts them by that count. Ties keep the fused order.</dd>
      <dt>Answer input</dt>
      <dd>The passages put in the input of <GlossaryTerm term="Qwen">Qwen3-0.6B</GlossaryTerm>, a small pretrained chat model run locally
        through Ollama{context === "supplied" ? ", which wrote the answer from them" : ""}. There is room for at most {answerPassageLimit === 2 ? "two" : answerPassageLimit}.</dd>
    </dl></div>
    <p className="kb-rank-key">Each line follows one passage. Read rank from top to bottom. The outlined path shows its source below.</p>
    <p className="kb-rank-mobile">Scroll within the diagram to see all three columns.</p>
    <div className="kb-rank-scroll" role="region" aria-label="Scrollable passage ranks" tabIndex={0}>
      <div className="kb-rank-grid">
        <strong>Fused shortlist</strong>
        <strong>Reordered shortlist</strong>
        <strong>{contextTitles[context]}</strong>
        <ol className="kb-rank-column" aria-label="Fused shortlist">
          {before.map(path => <li key={path.note.id}>{passageButton(path, path.before, "Fused rank")}</li>)}
        </ol>
        <RankLinks paths={lines} active={active} from={path => path.before} to={path => path.after} />
        <ol className="kb-rank-column" aria-label="Reordered shortlist">
          {after.map(path => <li key={path.note.id}>{passageButton(path, path.after, "Reordered rank",
            path.slot === null ? "Left out" : context === "supplied" ? "Supplied" : context === "prepared" ? "Selected" : "Would supply")}</li>)}
        </ol>
        <RankLinks paths={lines} active={active} from={path => path.after} to={path => path.slot ?? omittedRow} />
        <ol className="kb-rank-column" aria-label={contextTitles[context]}>
          {supplied.map(path => <li key={path.note.id}>{passageButton(path, path.slot!, "Answer slot")}</li>)}
          {leftOut > 0 && <li className="kb-rank-omitted" style={{ gridRow: omittedRow }} data-selected={selected.slot === null}>
            <strong>{leftOut} left out</strong><span>The answer has room for up to two passages.</span>
          </li>}
        </ol>
      </div>
    </div>
    <section className="kb-rank-detail" id={detail} aria-label="Selected passage">
      <strong>{selected.note.title}</strong>
      <p role="status">Fused rank {selected.before} → reordered rank {selected.after}</p>
      <p>{inclusion(selected, context)}</p>
      <blockquote>{selected.note.text}</blockquote>
      <p className="kb-rank-key">Saved characters {selected.note.start}–{selected.note.end}</p>
    </section>
  </figure>;
}

function inclusion(path: PassagePath, context: RankContext["kind"]) {
  if (path.slot === null) {
    const excluded = context === "preview" ? "Would be left out" : "Left out";
    return `${excluded} at reordered rank ${path.after}.`
      + (path.after > answerPassageLimit ? " The two-passage limit takes the first two." : " Read the answer input for the selected notes.");
  }
  const included = context === "supplied" ? "Supplied" : context === "prepared" ? "Selected" : "Would be supplied";
  return `${included} as passage ${path.slot} within the two-passage limit.`;
}

function RankLinks({ paths, active, from, to }: {
  paths: PassagePath[]; active: string; from: (path: PassagePath) => number; to: (path: PassagePath) => number;
}) {
  return <div className="kb-rank-connector"><svg className="kb-rank-links" viewBox={`0 0 100 ${paths.length * 100}`} preserveAspectRatio="none"
    aria-hidden="true" focusable="false">
    {paths.map(path => {
      const start = (from(path) - 0.5) * 100;
      const end = (to(path) - 0.5) * 100;
      return <path key={path.note.id} data-selected={path.note.id === active}
        d={`M0 ${start} C 42 ${start}, 58 ${end}, 100 ${end}`} vectorEffect="non-scaling-stroke" />;
    })}
  </svg></div>;
}
