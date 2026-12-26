/**
 * Word search, word by word, on the snapshot the person's saved search for the lesson's
 * question used (`useSearchFor`): they type a question and the lab scores it with its own
 * BM25 (`POST /api/courses/word-scores`: `knowledge.lexical.rank_bm25`, nothing saved).
 * They predict which of the best passages ranks first, then see each passage's score
 * split into its words' parts; then they change one word and see the ranking move.
 * `showIdf` draws instead the counts one word's IDF is worked out from
 * (`idfWord`), for the step that asks for it (`compute.ts`, `bm25-idf`).
 */
import { useMutation } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { Link } from "react-router";
import { api } from "../../../api/client";
import { BarList } from "../../../components/BarList";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useSearchFor } from "../assistantData";
import { moveBetween } from "../exercises/Choice";
import { Feedback } from "../exercises/shared";
import type { SearchReceipt, Snapshot } from "../../knowledge";

export interface WordPart { term: string; count: number; score: number }
export interface ScoredPassage { chunk_id: string; rank: number; score: number; position: number; text: string; length: number; length_correction: number | null; words: WordPart[] }
export interface QueryTerm { term: string; query_count: number; document_frequency: number; idf: number }
export interface WordScores {
  snapshot_id: string; dataset: string; private: boolean; k1: number; b: number; passages: number; average_length: number;
  terms: QueryTerm[]; ranked: number; top: ScoredPassage[];
}

/** How many of the best passages the person chooses the first from. */
export const CHOICES = 3;

export function wordScores(snapshotId: string, query: string, signal?: AbortSignal) {
  return api.post<WordScores>("/api/courses/word-scores", { snapshot_id: snapshotId, query }, { signal });
}

/** The word whose IDF the person works out: of the saved search's question, the one the most passages hold (the first such, in the
 * question's order); when no word of the question is in any passage, the word the most of the snapshot's passages hold (the first
 * such, alphabetically, as the snapshot lists its counts). `fromQuestion` says which. */
export function idfWord(search: SearchReceipt, snapshot: Snapshot): { term: string; document_frequency: number; passages: number; fromQuestion: boolean } | null {
  const found = search.query_terms.filter(term => term.document_frequency > 0);
  const best = found.reduce<QueryTerm | null>((most, term) => !most || term.document_frequency > most.document_frequency ? term : most, null);
  if (best) return { term: best.term, document_frequency: best.document_frequency, passages: search.candidate_count, fromQuestion: true };
  const counts = snapshot.lexical?.document_frequencies ?? [];
  const common = counts.reduce<[string, number] | null>((most, entry) => !most || entry[1] > most[1] ? entry : most, null);
  return common ? { term: common[0], document_frequency: common[1], passages: snapshot.lexical.chunk_count, fromQuestion: false } : null;
}

/** IDF as the knowledge-base lab works it out: ln(1 + (N − n + 0.5) ÷ (n + 0.5)). */
export const idfOf = (passages: number, holding: number) => Math.log1p((passages - holding + 0.5) / (holding + 0.5));

const excerpt = (text: string) => { const flat = text.replace(/\s+/g, " ").trim(); return flat.length > 140 ? `${flat.slice(0, 140)}…` : flat; };
const three = (value: number) => value.toFixed(3);
const listed = (positions: number[]) => positions.length < 2 ? String(positions[0]) : `${positions.slice(0, -1).join(", ")} and ${positions.at(-1)}`;

export function WordScoresWidget({ question, showIdf = false, onRan }: { question: string; showIdf?: boolean; onRan: () => void }) {
  const found = useSearchFor(question);
  if (found.isPending) return <Loading label="Finding your saved search" />;
  if (found.isError) return <ErrorState error={found.error} retry={() => void found.refetch()} />;
  if (!found.data) return <Empty title="No saved search for this question yet"
    hint={`This step reads the snapshot your word search for “${question}” used. Make that search two steps back, then come back.`}
    action={<Link className="button" to="/knowledge">Open the Knowledge-base lab</Link>} />;
  const { search, snapshot } = found.data;
  if (showIdf) return <IdfCounts search={search} snapshot={snapshot} />;
  if (snapshot.private) return <p className="course-missing">Your snapshot was made from private data, so this step does not score it. Search it in the Knowledge-base lab, where you confirm private data first.</p>;
  return <Scorer snapshotId={snapshot.id} dataset={snapshot.dataset.name} passages={snapshot.chunks.length} question={question} onRan={onRan} />;
}

function IdfCounts({ search, snapshot }: { search: SearchReceipt; snapshot: Snapshot }) {
  const word = idfWord(search, snapshot);
  if (!word) return <p className="course-missing">Your snapshot's passages hold no words, so no word has an IDF to work out here.</p>;
  return <figure className="course-widget">
    <dl className="course-facts">
      <div><dt>The word</dt><dd className="course-token">{word.term}</dd></div>
      <div><dt>Passages in your snapshot, N</dt><dd className="num">{word.passages.toLocaleString("en-GB")}</dd></div>
      <div><dt>Passages that hold it, n</dt><dd className="num">{word.document_frequency.toLocaleString("en-GB")}</dd></div>
    </dl>
    <figcaption>{word.fromQuestion
      ? "The word of your saved search's question that the most passages hold, with the counts that search recorded."
      : "No word of your saved search's question is in any passage, so here is instead the word the most of your snapshot's passages hold, with the snapshot's own counts."}</figcaption>
  </figure>;
}

function Scorer({ snapshotId, dataset, passages, question, onRan }: { snapshotId: string; dataset: string; passages: number; question: string; onRan: () => void }) {
  const [query, setQuery] = useState(question);
  const [picked, setPicked] = useState<string | null>(null);
  const [revealed, setRevealed] = useState(false);
  const [changed, setChanged] = useState("");
  const queryId = useId(), changedId = useId();
  const first = useMutation({
    mutationFn: (text: string) => wordScores(snapshotId, text),
    onSuccess: data => { if (data.top.length === 1) onRan(); },
  });
  const second = useMutation({ mutationFn: (text: string) => wordScores(snapshotId, text) });
  const score = (event: FormEvent) => {
    event.preventDefault();
    if (!query.trim()) return;
    setPicked(null); setRevealed(false); second.reset(); setChanged(query);
    first.mutate(query);
  };
  const rescore = (event: FormEvent) => { event.preventDefault(); if (changed.trim()) second.mutate(changed); };
  const data = first.data;
  const choices = data ? [...data.top.slice(0, CHOICES)].sort((a, b) => a.position - b.position) : [];
  return <figure className="course-widget course-words">
    <form className="course-words__form" onSubmit={score}>
      <Explained id="courses.words.query">
        {control => <label className="field" htmlFor={queryId}>
          <span className="field__label">Your question</span>
          <input {...control} id={queryId} className="field__input" type="text" maxLength={200} value={query} onChange={event => setQuery(event.target.value)} />
        </label>}
      </Explained>
      <Explained action="courses.words.score">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!query.trim() || first.isPending}>Score the passages</button>}
      </Explained>
    </form>
    {first.isPending && <Loading label="Scoring your passages" />}
    {first.isError && <ErrorState error={first.error} retry={() => first.mutate(query)} />}
    {data && data.ranked === 0 && <p role="status">No passage holds any word of “{query.trim()}”, so word search ranks nothing: every passage scores 0.</p>}
    {data && data.ranked > 0 && <div role="status">
      <p>{data.ranked === 1 ? "One passage holds" : `${data.ranked.toLocaleString("en-GB")} of your ${data.passages.toLocaleString("en-GB")} passages hold`} at least one word of your question.{choices.length > 1 ? ` Here ${choices.length === data.ranked ? (choices.length === 2 ? "are both" : `are all ${choices.length}`) : `are the best ${choices.length}`}, in the order they come in your notes.` : ""}</p>
      {choices.length > 1 && <>
        <p className="course-exercise__prompt">Which do you expect word search ranks first?</p>
        <div className="course-options" role="group" aria-label="Passages: choose the one you expect first" onKeyDown={moveBetween}>
          {choices.map(passage => <button key={passage.chunk_id} type="button" className="course-option selectable" data-option="" data-no-explain="selection" disabled={revealed}
            aria-pressed={picked === passage.chunk_id} onClick={() => setPicked(passage.chunk_id)}>
            <span className="course-option__box" aria-hidden="true">{picked === passage.chunk_id ? "◉" : "○"}</span>
            <span><strong>Passage {passage.position}</strong>: {excerpt(passage.text)}</span>
          </button>)}
        </div>
        {!revealed && <div className="course-exercise__actions">
          <Explained action="courses.words.reveal">
            {control => <button {...control} type="button" className="button" disabled={picked === null} onClick={() => { setRevealed(true); onRan(); }}>Show the ranking</button>}
          </Explained>
        </div>}
      </>}
      {(revealed || choices.length === 1) && <Ranking data={data} picked={picked} />}
    </div>}
    {data && data.ranked > 0 && (revealed || choices.length === 1) && <form className="course-words__form" onSubmit={rescore}>
      <Explained id="courses.words.changed">
        {control => <label className="field" htmlFor={changedId}>
          <span className="field__label">Change one word</span>
          <input {...control} id={changedId} className="field__input" type="text" maxLength={200} value={changed} onChange={event => setChanged(event.target.value)} />
        </label>}
      </Explained>
      <Explained action="courses.words.rescore">
        {control => <button {...control} type="submit" className="button" disabled={!changed.trim() || second.isPending}>Score again</button>}
      </Explained>
    </form>}
    {second.isPending && <Loading label="Scoring your passages again" />}
    {second.isError && <ErrorState error={second.error} retry={() => second.mutate(changed)} />}
    {data && second.data && <Moved before={data} after={second.data} query={changed.trim()} />}
    <figcaption>Scored now by the knowledge-base lab's own word search (BM25, k1 {data?.k1 ?? 1.2}, b {data?.b ?? 0.75}) on the snapshot your search for “{question}” used: {passages.toLocaleString("en-GB")} passages of “{dataset}”. Nothing is saved.</figcaption>
  </figure>;
}

/** The best passages with each word's part of their score, the first one's sum written out. */
function Ranking({ data, picked }: { data: WordScores; picked: string | null }) {
  const top = data.top[0]!;
  const shown = data.top.slice(0, CHOICES);
  // Passages with the same score as the first share first place; the lab orders ties by passage id.
  const first = data.top.filter(passage => passage.score === top.score);
  const chosen = data.top.find(passage => passage.chunk_id === picked);
  const guessed = picked === null ? null : first.some(passage => passage.chunk_id === picked);
  const tied = first.length > 1;
  const repeated = data.terms.filter(term => term.query_count > 1);
  const word = top.words.reduce((best, part) => part.score > best.score ? part : best, top.words[0]!);
  const idf = data.terms.find(term => term.term === word.term)!;
  return <>
    {guessed !== null && <Feedback verdict={guessed ? "right" : "wrong"} attempt={1}
      title={guessed ? `Right: passage ${chosen!.position} ${tied ? "ties for first" : "ranks first"}` : `Passage ${top.position} ranks first`}>
      <p>{tied ? `Passages ${listed(first.map(passage => passage.position))} score the same, ${three(top.score)}: they share first place, and the list puts the one with the smaller passage id first. ` : ""}
        {guessed ? "Your pick scored highest." : `You picked passage ${chosen?.position ?? "?"}, which ranks ${chosen?.rank ?? "lower"}.`} Each bar below is one word's part of a passage's score; the parts add up to the score.</p>
    </Feedback>}
    {shown.map(passage => <div key={passage.chunk_id} className="course-words__passage">
      <p><strong>Rank {passage.rank}: passage {passage.position}</strong>, score <span className="num">{three(passage.score)}</span>, {passage.length.toLocaleString("en-GB")} words</p>
      <BarList label={`Each word's part of passage ${passage.position}'s score`} format={three} max={data.top[0]!.score}
        items={passage.words.map(part => ({ key: part.term, label: `“${part.term}” × ${part.count}`, value: part.score }))} />
      <p className="num">Sum: {passage.words.map(part => three(part.score)).join(" + ")} = {three(passage.score)}</p>
    </div>)}
    <p className="course-widget__note">Each number is rounded to three decimal places, so a written sum can differ from its total in the last place.</p>
    {repeated.map(term => <p key={term.term}>“{term.term}” is in your question {term.query_count} times but counts once: the lab scores each different word of the question once.</p>)}
    <p>The words of your question, each with how many of the {data.passages.toLocaleString("en-GB")} passages hold it and its IDF: {data.terms.map(term => `“${term.term}” ${term.document_frequency}, ${three(term.idf)}`).join("; ")}.</p>
    <p className="num">“{word.term}” in passage {top.position}: IDF {three(idf.idf)} × {word.count} × ({data.k1} + 1) ÷ ({word.count} + {three(top.length_correction ?? 0)}) = {three(word.score)}</p>
    <p className="course-widget__note">{three(top.length_correction ?? 0)} is the length correction, k1 × (1 − b + b × the passage's {top.length} words ÷ the average {three(data.average_length)}): a longer passage gets a larger one, so each match in it counts a little less, and each repeat of a word adds less than the one before.</p>
  </>;
}

/** The ranking after one word changed, beside where each passage was before. */
function Moved({ before, after, query }: { before: WordScores; after: WordScores; query: string }) {
  if (after.ranked === 0) return <p role="status">No passage holds any word of “{query}”: nothing is ranked now.</p>;
  const was = new Map(before.top.map(passage => [passage.chunk_id, passage.rank]));
  return <div role="status">
    <p>Scored again for “{query}”:</p>
    <ol className="course-feedback__list" aria-label="The best passages now, with their rank before">
      {after.top.slice(0, CHOICES).map(passage => <li key={passage.chunk_id}>
        Passage {passage.position}, score <span className="num">{three(passage.score)}</span>: {was.has(passage.chunk_id) ? was.get(passage.chunk_id) === passage.rank ? `rank ${passage.rank}, as before` : `rank ${passage.rank}, was ${was.get(passage.chunk_id)}` : `rank ${passage.rank}, was not in the best ${before.top.length}`}
        {" "}({passage.words.map(part => `“${part.term}” ${three(part.score)}`).join(", ")})
      </li>)}
    </ol>
  </div>;
}
