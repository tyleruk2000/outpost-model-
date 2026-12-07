/**
 * The computed answers and reveals of "From model to assistant", read from the lab at run
 * time: an element's number on the Agents lab's shop page, the exact chat script the lab
 * gives a model (`POST /api/chat`'s first event), and a saved word search's words with
 * how much each counts. Kept apart from `Predict.tsx` and `compute.ts`, which call them.
 */
import type { ReactNode } from "react";
import { api, streamPost } from "../../api/client";
import { BarList } from "../../components/BarList";
import type { Option, Reveal } from "../../content/courses/types";
import type { Overview } from "../agents/api";
import type { SearchReceipt } from "../knowledge/types";
import { findSearch } from "./assistantData";
import type { CourseLab } from "./labData";
import { wordScores, type WordScores } from "./widgets/WordScores";

/** The number the shop page `page` gives its element whose text is `text`. */
export async function agentElement(page: string, text: string, signal?: AbortSignal): Promise<{ value: number; source: string }> {
  const overview = await api.get<Overview>("/api/agents", { signal });
  const element = overview.browser.starts[page]?.elements.find(item => item.text === text && item.number != null);
  if (!element) throw new Error(`The agents lab's page ${page} has no numbered “${text}” now.`);
  return { value: element.number!, source: `the agents lab's shop page ${page}, as its browser numbers it now` };
}

export type AssistantRevealData =
  | { kind: "chat-script"; prompt: string; total: number; window: number; dropped: number }
  | { kind: "rarest-term"; search: SearchReceipt }
  | { kind: "word-query"; query: string; absent: string; dataset: string; scores: WordScores };

export async function assistantRevealData(reveal: Reveal, lab: CourseLab, signal: AbortSignal): Promise<AssistantRevealData> {
  if (reveal.kind === "chat-script") {
    type Script = { prompt: string; total: number; window: number; dropped: number };
    const holder: { first: Script | null } = { first: null };
    const controller = new AbortController();
    signal.addEventListener("abort", () => controller.abort(), { once: true });
    // One new token at temperature 0: only the first event, the script the model reads, is used.
    await streamPost<Partial<Script>>("/api/chat",
      { run_id: lab.run!.id, messages: reveal.messages, max_new_tokens: 1, temperature: 0 },
      event => { if (holder.first === null && typeof event.prompt === "string") holder.first = event as Script; },
      { signal: controller.signal });
    const first = holder.first as Script | null;
    if (!first) throw new Error("The lab's chat did not say what the model was given.");
    return { kind: "chat-script", prompt: first.prompt, total: first.total, window: first.window, dropped: first.dropped };
  }
  if (reveal.kind === "rarest-term") {
    const found = await findSearch(reveal.question, signal);
    if (!found) throw new Error(`You have no saved word search for “${reveal.question}” yet. Go back a step and make it, then come back.`);
    return { kind: "rarest-term", search: found.search };
  }
  if (reveal.kind === "word-query") {
    const found = await findSearch(reveal.question, signal);
    if (!found) throw new Error(`You have no saved word search for “${reveal.question}” yet. Go back to the step that makes it, then come back.`);
    if (found.snapshot.private) throw new Error("Your snapshot was made from private data, so this step does not score it. Search it in the Knowledge-base lab, where you confirm private data first.");
    return { kind: "word-query", query: reveal.query, absent: reveal.absent, dataset: found.snapshot.dataset.name, scores: await wordScores(found.snapshot.id, reveal.query, signal) };
  }
  throw new Error("Not a reveal of this course.");
}

/** A string shown so its line breaks can be seen: each new line is written ↵ and then broken. */
const visibleLines = (text: string) => text.split("\n").map((line, index, all) => index < all.length - 1 ? `${line}↵` : line).join("\n");

export function assistantRevealView(data: Exclude<AssistantRevealData, { kind: "word-query" }>, guess: string): { title: string; body: ReactNode } {
  if (data.kind === "chat-script") {
    const guessed = Number(guess.trim());
    return {
      title: guessed === data.total ? "Exactly right" : `The script is ${data.total.toLocaleString("en-GB")} tokens`,
      body: <>
        <p>You predicted {guess.trim()}. This is the exact script your model reads:</p>
        <pre className="course-pre">{visibleLines(data.prompt)}</pre>
        <p>It is {data.total.toLocaleString("en-GB")} tokens; your model reads at most {data.window.toLocaleString("en-GB")}{data.dropped > 0 ? `, so the first ${data.dropped.toLocaleString("en-GB")} are out of its sight` : ", so it reads all of it"}. ↵ marks a new line.</p>
      </>,
    };
  }
  const terms = [...data.search.query_terms].sort((a, b) => b.idf - a.idf);
  const top = terms[0];
  const guessed = terms.find(term => term.term === guess.trim().toLocaleLowerCase("en-GB"));
  return {
    title: !top ? "No word of your question was in any passage" : guessed?.term === top.term ? `Right: “${top.term}” counts most` : `“${top?.term}” counts most`,
    body: <>
      <p>{guessed ? `You chose “${guessed.term}”, found in ${guessed.document_frequency} of ${data.search.candidate_count} passages.` : `“${guess.trim()}” is not one of the words the search used.`}
        {top ? ` “${top.term}” is in only ${top.document_frequency} of them, so a match on it counts most.` : ""}</p>
      <div className="course-idf">
        <BarList label="How much each word of your question counts (its IDF)" format={value => value.toFixed(2)}
          items={terms.map(term => ({ key: term.term, label: `“${term.term}” · ${term.document_frequency}`, value: term.idf }))} />
      </div>
      <p className="course-feedback__source">Each word is followed by how many of the {data.search.candidate_count} passages hold it; the bar is its weight.</p>
    </>,
  };
}

/** A question scored now by word search, set beside the person's prediction. */
export function wordQueryView(data: Extract<AssistantRevealData, { kind: "word-query" }>, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const { scores } = data;
  const three = (value: number) => value.toFixed(3);
  // The right option says no passage holds `absent`: on a snapshot of the person's own text it may.
  const held = scores.terms.find(term => term.term === data.absent)?.document_frequency ?? 0;
  return {
    title: held > 0 ? `Your snapshot holds “${data.absent}”, in ${held.toLocaleString("en-GB")} passage${held === 1 ? "" : "s"}`
      : picked?.right ? "Your prediction matches" : "Your prediction does not match",
    body: <>
      {held > 0 && <p>The expected answer assumes no passage holds “{data.absent}”; yours does, so here it adds to their scores.</p>}
      {why && <p>{why}</p>}
      <p>Scored just now on your snapshot of “{data.dataset}” ({scores.passages.toLocaleString("en-GB")} passages): {scores.ranked === 0
        ? `no passage holds any word of “${data.query}”, so word search ranks nothing.`
        : `${scores.ranked.toLocaleString("en-GB")} passage${scores.ranked === 1 ? "" : "s"} hold at least one word of “${data.query}”.`}</p>
      <p>Each word of the question, with how many passages hold it: {scores.terms.map(term => `“${term.term}” ${term.document_frequency}`).join("; ")}.{" "}
        {scores.terms.some(term => term.document_frequency === 0) ? `A word no passage holds adds nothing to any score.` : ""}</p>
      {scores.top.length > 0 && <ol className="course-feedback__list" aria-label="Word search's best passages, with each word's part">
        {scores.top.slice(0, 3).map(passage => <li key={passage.chunk_id}>Passage {passage.position}, score <span className="num">{three(passage.score)}</span>: {passage.words.map(part => `“${part.term}” ${three(part.score)}`).join(", ")}</li>)}
      </ol>}
    </>,
  };
}
