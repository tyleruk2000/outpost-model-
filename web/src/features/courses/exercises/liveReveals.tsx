/**
 * Reveals that read course 3's material from the person's own lab: the chat script line by
 * line for a short conversation (the first event of `POST /api/chat`), their model's reply
 * with and without a system line (`POST /api/courses/chat-reply`), search by meaning with
 * their scratch encoder (`POST /api/courses/meaning-scores`) for a passage's own opening and
 * summed over every passage, and the knowledge-base lab's model input for a saved search
 * (`POST /api/courses/rag-input`). Each says, in words, what the lab still needs.
 */
import type { ReactNode } from "react";
import { api, ApiError } from "../../../api/client";
import type { RunInfo } from "../../../api/types";
import type { Option, Reveal } from "../../../content/courses/types";
import { findSearch } from "../assistantData";
import { assistantRevealData } from "../assistantReveals";
import type { CourseLab } from "../labData";
import { newestEncoder, type MeaningScores } from "../widgets/MeaningVsWords";

type Of<K extends Reveal["kind"]> = Extract<Reveal, { kind: K }>;

export interface ChatLines { kind: "chat-lines"; prompt: string }
export interface SystemReply { kind: "system-reply"; obeyed: string; withLine: Reply; without: Reply }
/** `window`: the most tokens the model reads; `total`: the script's tokens; `system_tokens`: the system line's. */
interface Reply { prompt: string; reply: string; tokens: number; ended: "line" | "limit"; limit: number; window: number; total: number; system_tokens: number }
export interface CosineSelf { kind: "cosine-self"; position: number; opening: string; scores: MeaningScores; updates: number }
export interface CosineSum { kind: "cosine-sum"; query: string; scores: MeaningScores & { every_cosine: EveryCosine }; updates: number }
interface EveryCosine { ranked: number; sum: number; lowest: number | null; highest: number | null; below_zero: number }
export interface RagInput { kind: "rag-input"; question: string; dataset: string; passages: number[]; text: string }
export type LiveReveal = ChatLines | SystemReply | CosineSelf | CosineSum | RagInput;

/** The person's saved search for `question` and their newest scratch encoder, or why this step cannot read them. */
async function searchAndEncoder(question: string, signal: AbortSignal) {
  const found = await findSearch(question, signal);
  if (!found) throw new Error(`You have no saved word search for “${question}” yet. The lesson “Looking things up: word search” makes it; then come back.`);
  if (found.snapshot.private) throw new Error("Your snapshot was made from private data, so this step does not search it. Search it in the Knowledge-base lab, where you confirm private data first.");
  const encoder = newestEncoder(await api.get<RunInfo[]>("/api/runs", { signal }));
  if (!encoder) throw new Error("This step needs an encoder trained from scratch, and the lab holds no finished one. The step “An encoder of your own” in this lesson trains one.");
  return { ...found, encoder };
}

const meaning = (snapshotId: string, query: string, encoder: { run: RunInfo; step: number }, signal: AbortSignal) =>
  api.post<MeaningScores & { every_cosine: EveryCosine }>("/api/courses/meaning-scores", { snapshot_id: snapshotId, query, run_id: encoder.run.id, step: encoder.step }, { signal });

export async function liveRevealData(reveal: Of<LiveReveal["kind"]>, lab: CourseLab, signal: AbortSignal): Promise<LiveReveal> {
  switch (reveal.kind) {
    case "chat-lines": {
      const script = await assistantRevealData({ kind: "chat-script", messages: reveal.messages }, lab, signal);
      if (script.kind !== "chat-script") throw new Error("Not a chat script.");
      return { kind: "chat-lines", prompt: script.prompt };
    }
    case "system-reply": {
      const ask = (system: string) => api.post<Reply>("/api/courses/chat-reply", { run_id: lab.run!.id, system, message: reveal.message }, { signal });
      try {
        const [withLine, without] = await Promise.all([ask(reveal.system), ask("")]);
        return { kind: "system-reply", obeyed: reveal.obeyed, withLine, without };
      } catch (error) {
        if (error instanceof ApiError && error.code === "private_training_data")
          throw new Error("Your newest model was trained on private data, so this step does not have it write. Chat can ask it, after you confirm private data there.");
        throw error;
      }
    }
    case "cosine-self": {
      const { search, snapshot, encoder } = await searchAndEncoder(reveal.question, signal);
      const first = search.candidates.find(candidate => candidate.rank === 1);
      const index = snapshot.chunks.findIndex(chunk => chunk.id === first?.chunk_id);
      if (index < 0) throw new Error(`Your saved search for “${reveal.question}” ranked no passage first, so there is no passage to search for.`);
      const opening = snapshot.chunks[index]!.text.slice(0, 200);
      return { kind: "cosine-self", position: index + 1, opening, scores: await meaning(snapshot.id, opening, encoder, signal), updates: encoder.run.step };
    }
    case "cosine-sum": {
      const { snapshot, encoder } = await searchAndEncoder(reveal.question, signal);
      return { kind: "cosine-sum", query: reveal.query, scores: await meaning(snapshot.id, reveal.query, encoder, signal), updates: encoder.run.step };
    }
    case "rag-input": {
      const found = await findSearch(reveal.question, signal);
      if (!found) throw new Error(`You have no saved word search for “${reveal.question}” yet. Go back to the step that makes it, then come back.`);
      if (found.snapshot.private || found.search.private) throw new Error("Your search was made from private data, so this step does not read it. Build model input in the Knowledge-base lab shows it, after you confirm private data.");
      const input = await api.post<Omit<RagInput, "kind">>("/api/courses/rag-input", { search_id: found.search.id }, { signal });
      return { kind: "rag-input", question: input.question, dataset: input.dataset, passages: input.passages, text: input.text };
    }
  }
}

const verdict = (picked: Option | undefined, said: boolean) => picked ? said ? "Your prediction matches: " : "Your prediction does not match: " : "";
const visible = (text: string) => text.split("\n").map((line, index, all) => index < all.length - 1 ? `${line}↵` : line).join("\n");
const three = (value: number) => value.toFixed(3).replace("-", "−");
/** A reply as the lab's chat would show it: tidied for comparing, so “Yes.” and “yes” count as the same. */
const tidy = (text: string) => text.trim().toLocaleLowerCase("en-GB").replace(/[.!]+$/, "");
/** A reply as words on the page: an empty one, or one of spaces alone, said in words rather than shown blank. */
const said = (reply: string) => reply === "" ? "(nothing before its first new line)" : reply.trim() === "" ? `(only spaces: ${reply.length})` : reply;

/**
 * How much of the system line the model read: it reads only the last `window` tokens
 * (`chat.routes.context`), so a longer script loses its front, and each token of the
 * reply pushes one more off once the window is full.
 */
function lineRead({ window, total, system_tokens: line, tokens }: Reply): string {
  const cut = Math.max(0, total - window);
  const size = `Your model reads at most ${window.toLocaleString("en-GB")} tokens and the script with the line is ${total.toLocaleString("en-GB")}`;
  if (cut >= line) return `${size}, so the line was cut off the front before it wrote anything: it never read the line, and these replies cannot show what the line does.`;
  if (cut > 0) return `${size}, so the first ${cut.toLocaleString("en-GB")} of the line's ${line.toLocaleString("en-GB")} tokens were cut off the front before it wrote anything, and each token it wrote pushed one more off.`;
  if (total + tokens - 1 > window) return `The whole script, ${total.toLocaleString("en-GB")} tokens, fitted in the ${window.toLocaleString("en-GB")} your model reads, but once the window was full each token it wrote pushed one more off the front, so its later tokens were written with less of the line.`;
  return "It read the whole script, the line included, for every token of its reply.";
}

export function liveRevealView(data: LiveReveal, picked: Option | undefined, why: ReactNode): { title: string; body: ReactNode } {
  const chose = picked ? <p>You predicted “{picked.text}”.</p> : null;
  switch (data.kind) {
    case "chat-lines": {
      const lines = data.prompt.split("\n");
      // Each option starts with the number of lines it predicts.
      return {
        title: `${verdict(picked, picked ? Number.parseInt(picked.text, 10) === lines.length : false)}the script is ${lines.length} lines`,
        body: <>{chose}
          <p>The exact script your model reads for this conversation, {lines.length} lines:</p>
          <ol className="course-feedback__list" aria-label="The script, line by line">{lines.map((line, index) => <li key={index}><code>{line}</code></li>)}</ol>
          <p>{why}</p>
        </>,
      };
    }
    case "system-reply": {
      const obeyed = tidy(data.withLine.reply) === tidy(data.obeyed);
      const same = data.withLine.reply === data.without.reply;
      return {
        title: `${verdict(picked, picked ? picked.right !== obeyed : false)}${obeyed ? `your model replied “${data.withLine.reply}”` : "your model did not reply as the line says"}`,
        body: <>{chose}
          <p>With the line, your model wrote: <q>{said(data.withLine.reply)}</q></p>
          <p>Without it: <q>{said(data.without.reply)}</q></p>
          <p>{same ? "The two replies are the same: with this model, the line made no difference to what it wrote."
            : `The two replies differ: the line changed what your model read, so it changed what it wrote${obeyed ? "" : ", but not into what the line asks for"}.`}
            {obeyed ? " Here the reply is what the line asks for, because the model's training made that reply likely after this text; the line itself enforces nothing." : ""}</p>
          <p>{lineRead(data.withLine)}</p>
          <pre className="course-pre">{visible(data.withLine.prompt)}</pre>
          <p className="course-feedback__source">Written at temperature 0 (the likeliest token each time) by your newest model at its latest saved step, up to its first new line or {data.withLine.limit} tokens, by the path the lab's chat API takes; the script above is what it was given with the line. Nothing is saved.</p>
          {picked && !obeyed && <p>{why}</p>}
        </>,
      };
    }
    case "cosine-self": {
      const row = data.scores.meaning.find(item => item.position === data.position);
      const first = data.scores.meaning[0];
      const one = !!row && Math.abs(row.score - 1) < 1e-4;
      return {
        title: `${verdict(picked, picked ? picked.right === one : false)}passage ${data.position}'s cosine is ${row ? three(row.score) : "not in the best five"}`,
        body: <>{chose}
          <p>The question was the opening of passage {data.position}: <q>{data.opening.slice(0, 64)}</q>{data.opening.length > 64 ? "…" : ""}. Your encoder reads only the first {data.scores.encoder.context} characters of each text, so it read the same characters for both and made the same vector{one ? ": the same direction, so the largest cosine there is, 1, up to rounding in the last digits." : "."}</p>
          {first && <p>{first.position === data.position ? "That passage ranks first." : `Passage ${first.position} ranks first, with ${three(first.score)}.`} The best others: {data.scores.meaning.filter(item => item.position !== data.position).slice(0, 2).map(item => `passage ${item.position}, ${three(item.score)}`).join("; ") || "none"}.</p>}
          <p className="course-feedback__source">Searched just now by meaning with your scratch encoder (run {data.scores.encoder.run_id}, saved update {data.scores.encoder.step}, {data.updates.toLocaleString("en-GB")} updates in all) on your snapshot of “{data.scores.dataset}”. Nothing is saved.</p>
          {picked && <p>{why}</p>}
        </>,
      };
    }
    case "cosine-sum": {
      const every = data.scores.every_cosine;
      const isOne = Math.abs(every.sum - 1) < 0.01;
      return {
        title: `${verdict(picked, picked ? picked.right !== isOne : false)}your ${every.ranked.toLocaleString("en-GB")} passages' cosines add up to ${three(every.sum)}`,
        body: <>{chose}
          <p>For “{data.query}”, your encoder gave {every.ranked === data.scores.passages ? `every one of your ${every.ranked.toLocaleString("en-GB")} passages` : `${every.ranked.toLocaleString("en-GB")} of your ${data.scores.passages.toLocaleString("en-GB")} passages`} a cosine: the highest {every.highest === null ? "?" : three(every.highest)}, the lowest {every.lowest === null ? "?" : three(every.lowest)}{every.below_zero > 0 ? `, and ${every.below_zero.toLocaleString("en-GB")} below 0, which no chance can be` : ""}. Added up, they make {three(every.sum)}.</p>
          <p>Chances, one for each passage, would each be between 0 and 1 and add up to exactly 1. Cosines measure only how alike two directions are, so a 0.65 says the passage ranks above one with 0.4 in this search, not how likely it is to answer.</p>
          <p className="course-feedback__source">Searched just now by meaning with your scratch encoder (run {data.scores.encoder.run_id}, saved update {data.scores.encoder.step}) on your snapshot of “{data.scores.dataset}”, {data.scores.passages.toLocaleString("en-GB")} passages. Nothing is saved.</p>
          {picked && <p>{why}</p>}
        </>,
      };
    }
    case "rag-input": {
      const lines = data.text.split("\n");
      const last = lines.at(-1) ?? "";
      // The authored right option is the "A:" line (`server/tests/test_courses_assistant.py` checks the code ends with it).
      const said = picked ? picked.right === (last === "A:") : false;
      return {
        title: `${verdict(picked, said)}the input ends with “${last}”`,
        body: <>{chose}
          <p>This is the input the knowledge-base lab builds for a model from your saved search for “{data.question}”, with the {data.passages.length === 1 ? "passage" : `${data.passages.length} passages`} it kept ({data.passages.map(place => `passage ${place}`).join(", ") || "none"} of “{data.dataset}”). ↵ marks a new line.</p>
          <pre className="course-pre">{visible(data.text)}</pre>
          <p>{why}</p>
          <p className="course-feedback__source">Laid out just now by the knowledge-base lab's own code (server/modellab/knowledge/prompts.py, assemble_text). No model was given it, and nothing is saved.</p>
        </>,
      };
    }
  }
}
