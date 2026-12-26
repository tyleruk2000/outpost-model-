/**
 * Search by meaning beside word search, for the person's own sentence, on the snapshot
 * their saved search for the lesson's question used: the lab ranks the passages with the
 * newest finished scratch encoder's last saved step and with BM25
 * (`POST /api/courses/meaning-scores`: `knowledge.dense.rank_dense` and
 * `knowledge.lexical.rank_bm25`, nothing saved). The person predicts whether the two put
 * the same passage first before the lab answers.
 */
import { useMutation, useQuery } from "@tanstack/react-query";
import { type FormEvent, useId, useState } from "react";
import { Link } from "react-router";
import { api } from "../../../api/client";
import type { RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { useSearchFor } from "../assistantData";
import { moveBetween } from "../exercises/Choice";
import { Feedback } from "../exercises/shared";

interface Ranked { chunk_id: string; rank: number; score: number; position: number; text: string }
export interface MeaningScores {
  snapshot_id: string; dataset: string; passages: number;
  encoder: { run_id: string; step: number; context: number; dimensions: number };
  meaning: Ranked[]; words: Ranked[];
}

/** How many passages each list shows. */
const SHOWN = 3;
export const PREDICTIONS = ["Both put the same passage first", "They put different passages first"] as const;

/** The newest finished encoder trained from scratch with a saved step, and that step (the `encoder_ready` check's choice). */
export function newestEncoder(runs: readonly RunInfo[]): { run: RunInfo; step: number } | null {
  const done = runs.filter(run => run.kind === "embedding" && run.status === "finished" && (run.steps_available ?? []).length > 0)
    .sort((a, b) => a.created_at === b.created_at ? (a.id < b.id ? 1 : -1) : a.created_at < b.created_at ? 1 : -1);
  const run = done[0];
  return run ? { run, step: Math.max(...run.steps_available!) } : null;
}

const excerpt = (text: string) => { const flat = text.replace(/\s+/g, " ").trim(); return flat.length > 120 ? `${flat.slice(0, 120)}…` : flat; };

export function MeaningVsWords({ question, onRan }: { question: string; onRan: () => void }) {
  const found = useSearchFor(question);
  const runs = useQuery({ queryKey: ["courses", "runs-for-encoder"] as const, queryFn: ({ signal }) => api.get<RunInfo[]>("/api/runs", { signal }) });
  if (found.isPending || runs.isPending) return <Loading label="Finding your snapshot and your encoder" />;
  if (found.isError) return <ErrorState error={found.error} retry={() => void found.refetch()} />;
  if (runs.isError) return <ErrorState error={runs.error} retry={() => void runs.refetch()} />;
  if (!found.data) return <Empty title="No saved search for this question yet"
    hint={`This step reads the snapshot your word search for “${question}” used. Make that search in the lesson before this one, then come back.`}
    action={<Link className="button" to="/knowledge">Open the Knowledge-base lab</Link>} />;
  const encoder = newestEncoder(runs.data);
  if (!encoder) return <p className="course-missing">This step needs an encoder trained from scratch, and the lab holds no finished one. The step before this one says how to train one.</p>;
  const { snapshot } = found.data;
  if (snapshot.private) return <p className="course-missing">Your snapshot was made from private data, so this step does not search it. Search it in the Knowledge-base lab, where you confirm private data first.</p>;
  return <Compare snapshotId={snapshot.id} encoder={encoder} question={question} onRan={onRan} />;
}

function Compare({ snapshotId, encoder, question, onRan }: { snapshotId: string; encoder: { run: RunInfo; step: number }; question: string; onRan: () => void }) {
  const [sentence, setSentence] = useState("How much should each person drink in a day?");
  const [picked, setPicked] = useState<number | null>(null);
  const sentenceId = useId();
  const scores = useMutation({
    mutationFn: (text: string) => api.post<MeaningScores>("/api/courses/meaning-scores", { snapshot_id: snapshotId, query: text, run_id: encoder.run.id, step: encoder.step }),
    onSuccess: () => onRan(),
  });
  const submit = (event: FormEvent) => { event.preventDefault(); if (sentence.trim() && picked !== null) scores.mutate(sentence); };
  const data = scores.data;
  return <figure className="course-widget">
    <form className="course-words__form" onSubmit={submit}>
      <Explained id="courses.meaning.sentence">
        {control => <label className="field" htmlFor={sentenceId}>
          <span className="field__label">Your sentence</span>
          <input {...control} id={sentenceId} className="field__input" type="text" maxLength={200} value={sentence} onChange={event => { setSentence(event.target.value); scores.reset(); }} />
        </label>}
      </Explained>
      <p className="course-exercise__prompt">Before the lab answers: do you expect the two searches to put the same passage first?</p>
      <div className="course-options" role="group" aria-label="Your prediction: choose one" onKeyDown={moveBetween}>
        {PREDICTIONS.map((text, index) => <button key={text} type="button" className="course-option selectable" data-option="" data-no-explain="selection"
          aria-pressed={picked === index} disabled={scores.data !== undefined} onClick={() => setPicked(index)}>
          <span className="course-option__box" aria-hidden="true">{picked === index ? "◉" : "○"}</span><span>{text}</span>
        </button>)}
      </div>
      <div className="course-exercise__actions">
        <Explained action="courses.meaning.compare">
          {control => <button {...control} type="submit" className="button button--primary" disabled={!sentence.trim() || picked === null || scores.isPending}>Compare the two searches</button>}
        </Explained>
      </div>
    </form>
    {scores.isPending && <Loading label="Ranking your passages both ways" />}
    {scores.isError && <ErrorState error={scores.error} retry={() => scores.mutate(sentence)} />}
    {data && picked !== null && (data.meaning.length ? <Result data={data} picked={picked} updates={encoder.run.step} />
      : <p role="status">Search by meaning ranks nothing for this sentence: the encoder gives it no direction to compare (it is empty once read, or its vector is too close to zero). Try a sentence with more words.</p>)}
    <figcaption>Search by meaning with your scratch encoder (run {encoder.run.id}, its saved update {encoder.step}), which reads only the first 64 characters of each text, beside the knowledge-base lab's word search, on the snapshot your search for “{question}” used. Nothing is saved.</figcaption>
  </figure>;
}

function Result({ data, picked, updates }: { data: MeaningScores; picked: number; updates: number }) {
  const meaningFirst = data.meaning[0], wordsFirst = data.words[0];
  const same = !!meaningFirst && !!wordsFirst && meaningFirst.chunk_id === wordsFirst.chunk_id;
  const right = picked === (same ? 0 : 1);
  const list = (rows: Ranked[], label: string, format: (row: Ranked) => string) => <ol className="course-feedback__list" aria-label={label}>
    {rows.slice(0, SHOWN).map(row => <li key={row.chunk_id}><strong>Passage {row.position}</strong>, {format(row)}: {excerpt(row.text)}</li>)}
  </ol>;
  return <Feedback verdict={right ? "right" : "wrong"} attempt={1}
    title={`${right ? "Your prediction matches" : "Your prediction does not match"}: ${!wordsFirst ? "word search found no passage" : same ? "both put the same passage first" : "they put different passages first"}`}>
    <div className="course-compare">
      <div>
        <p><strong>Search by meaning</strong> (cosine similarity, −1 to 1)</p>
        {list(data.meaning, "Search by meaning, best first", row => `cosine ${row.score.toFixed(3)}`)}
      </div>
      <div>
        <p><strong>Word search</strong> (BM25 score)</p>
        {data.words.length ? list(data.words, "Word search, best first", row => `score ${row.score.toFixed(3)}`)
          : <p>No passage holds any word of your sentence, so word search ranks nothing.</p>}
      </div>
    </div>
    <p>Word search can only find passages that share a word with your sentence; search by meaning ranks every passage by how alike the encoder makes their directions, shared words or not.</p>
    <p>Your encoder was trained from scratch for {updates.toLocaleString("en-GB")} update{updates === 1 ? "" : "s"} on the pairs of the corpus you chose in Embeddings, and reads only the first {data.encoder.context} characters of each passage, which in a snapshot often begin mid-sentence. So its order shows how search by meaning works, not that it found the answer: read the passages to judge.</p>
  </Feedback>;
}
