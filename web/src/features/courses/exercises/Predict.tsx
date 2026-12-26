/**
 * Predict, then reveal: the person commits to a prediction (typed, or one of a few
 * options), then the lab runs the real thing on their own tokeniser or model and the
 * feedback sets the two side by side. Nothing is marked wrong: a prediction is done once
 * it has been compared with what happened.
 */
import { type FormEvent, useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import type { Option, Reveal } from "../../../content/courses/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { formatAnswer, parseNumber } from "../compute";
import { allTokens, contextLength, encode, readPrompt, type CourseLab } from "../labData";
import { chancesAt, OddsBars, oddsQuery, percent, savedAt, shownToken } from "../widgets/Odds";
import { Pieces } from "../widgets/Pieces";
import { moveBetween } from "./Choice";
import { firstLossData, firstLossView } from "./learnsReveals";
import { firstBatchLossData, firstBatchLossView, systemChangeData, systemChangeView, treeData, treeView, runsLowerData, runsLowerView, splitCountsData, splitCountsView, updateAfterData, updateAfterView, weightMovesData, weightMovesView, windowEndsData, windowEndsView } from "./handsonReveals";
import { assistantRevealData, assistantRevealView, wordQueryView } from "../assistantReveals";
import { Missing } from "./Fill";
import { liveRevealData, liveRevealView } from "./liveReveals";
import { budgetData, budgetView, contextCharsData, contextCharsView } from "./contextReveals";
import { Feedback, Hint, type ExerciseContext } from "./shared";

const needOf = (reveal: Reveal) => reveal.kind === "token-count" || reveal.kind === "context-chars" ? "tokeniser" as const
  : reveal.kind === "rarest-term" || reveal.kind === "word-query" || reveal.kind === "tree" || reveal.kind === "cosine-self" || reveal.kind === "cosine-sum" || reveal.kind === "rag-input" ? null : "run" as const;
/** Moves the keyboard to a button that takes the place of the one just pressed (Run it and
 *  compare goes when the writing starts, Stop when it is stopped), so focus is not lost to the page. */
const focusOnce = (node: HTMLButtonElement | null) => { node?.focus(); };
const typed = (reveal: Reveal) => reveal.kind === "next-token" || reveal.kind === "rarest-term" ? "text" as const : "number" as const;

export function Predict({ reveal, options, lab, makeHref, context }: {
  reveal: Reveal; options?: readonly Option[]; lab: CourseLab | undefined;
  makeHref: Record<"tokeniser" | "run", string | undefined>; context: ExerciseContext;
}) {
  const [guess, setGuess] = useState("");
  const [picked, setPicked] = useState<number | null>(null);
  const [committed, setCommitted] = useState<{ guess: string; picked: number | null; attempt: number } | null>(null);
  const attempts = useRef(0);
  const need = needOf(reveal);
  if (lab && need && !lab[need]) return <div className="course-exercise"><p className="course-exercise__prompt">{context.gloss("prompt")}</p><Missing need={need} makeHref={makeHref[need]} lab={lab} /></div>;
  const ready = options ? picked !== null : typed(reveal) === "number" ? parseNumber(guess) !== null : guess !== "";
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!ready || committed) return;
    attempts.current += 1;
    setCommitted({ guess, picked, attempt: attempts.current });
  };
  return <form className="course-exercise" onSubmit={submit}>
    <p className="course-exercise__prompt">{context.gloss("prompt")}</p>
    {options ? <div className="course-options" role="group" aria-label="Your prediction: choose one" onKeyDown={moveBetween}>
      {options.map((option, index) => <button key={option.text} type="button" className="course-option selectable" data-option="" data-no-explain="selection"
        aria-pressed={picked === index} disabled={committed !== null} onClick={() => setPicked(index)}>
        <span className="course-option__box" aria-hidden="true">{picked === index ? "◉" : "○"}</span><span>{option.text}</span>
      </button>)}
    </div> : <Explained id="courses.predict.guess">
      {control => <label className="field course-fill__field">
        <span className="field__label">Your prediction</span>
        <input {...control} className="field__input course-fill__input" type="text" inputMode={typed(reveal) === "number" ? "numeric" : "text"}
          autoComplete="off" spellCheck={false} maxLength={40} value={guess} readOnly={committed !== null} onChange={event => setGuess(event.target.value)} />
      </label>}
    </Explained>}
    {!committed && <div className="course-exercise__actions">
      <Explained action="courses.predict.reveal">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!ready || !lab}>Run it and compare</button>}
      </Explained>
    </div>}
    {!committed && <Hint>{context.gloss("hint")}</Hint>}
    {committed && lab && <Revealed reveal={reveal} lab={lab} committed={committed} options={options} context={context} />}
  </form>;
}

function Revealed({ reveal, lab, committed, options, context }: {
  reveal: Reveal; lab: CourseLab; committed: { guess: string; picked: number | null; attempt: number }; options?: readonly Option[]; context: ExerciseContext;
}) {
  const recorded = useRef(false);
  const client = useQueryClient();
  const queryKey = ["courses", "reveal", reveal, lab.run?.id, lab.run?.step, lab.tokeniser?.id] as const;
  // Only a reveal that has the model write for a while can be stopped: cancelling aborts
  // its request, and the server stops writing when the page stops reading (lab-8hv).
  const stoppable = reveal.kind === "budget";
  const [stopped, setStopped] = useState(false);
  const result = useQuery({
    queryKey,
    queryFn: async ({ signal }) => {
      switch (reveal.kind) {
        case "next-token": return { kind: reveal.kind, inspect: await queryOdds(lab, reveal.prompt, 1, signal) };
        case "temperature": return { kind: reveal.kind, at1: await queryOdds(lab, reveal.prompt, 1, signal), atT: await queryOdds(lab, reveal.prompt, reveal.temperature, signal) };
        case "token-count": return { kind: reveal.kind, encoded: await encode(lab.tokeniser!, reveal.text, signal) };
        case "context-cut": return { kind: reveal.kind, read: await readPrompt(lab.run!, reveal.prompt, signal), all: await allTokens(lab.run!, reveal.prompt, signal) };
        case "context-chars": return contextCharsData(reveal, lab, signal);
        case "budget": return budgetData(reveal, lab, signal);
        case "first-loss": return firstLossData(lab, signal);
        case "chat-script":
        case "rarest-term":
        case "word-query": return assistantRevealData(reveal, lab, signal);
        case "window-ends": return windowEndsData(lab, reveal.prompt, signal);
        case "update-after": return updateAfterData(lab, client);
        case "first-batch-loss": return firstBatchLossData(lab, client, signal);
        case "weight-moves": return weightMovesData(lab, client);
        case "split-counts": return splitCountsData(lab, client, signal);
        case "runs-lower": return runsLowerData(lab, client);
        case "tree": return treeData(client);
        case "system-change": return systemChangeData(lab, reveal, signal);
        case "chat-lines":
        case "system-reply":
        case "cosine-self":
        case "cosine-sum":
        case "rag-input": return liveRevealData(reveal, lab, signal);
        default: throw new Error(`This lab cannot run the reveal “${(reveal as Reveal).kind}” yet.`);
      }
    },
    staleTime: Infinity,
    retry: false,
  });
  const { record } = context;
  useEffect(() => {
    if (result.isSuccess && !recorded.current) { recorded.current = true; record("done"); }
  }, [result.isSuccess, record]);
  if (stopped && result.isPending) return <div className="state state--empty course-exercise__stopped">
    <p className="state__hint">You stopped it before your model finished writing. The step is not marked done.</p>
    <Explained action="courses.predict.again">
      {control => <button {...control} ref={focusOnce} type="button" className="button" onClick={() => { setStopped(false); void result.refetch(); }}>Run it again</button>}
    </Explained>
  </div>;
  if (result.isPending) return stoppable ? <div className="course-exercise__running">
    <Loading label="Running it in your lab" />
    <Explained action="courses.predict.stop">
      {control => <button {...control} ref={focusOnce} type="button" className="button" onClick={() => { setStopped(true); void client.cancelQueries({ queryKey, exact: true }); }}>Stop</button>}
    </Explained>
  </div> : <Loading label="Running it in your lab" />;
  if (result.isError) return <ErrorState error={result.error} retry={() => void result.refetch()} />;
  const data = result.data;
  let title = "Here is what happened";
  let body;
  if (data.kind === "next-token") {
    const candidates = chancesAt(data.inspect, 1);
    const guess = committed.guess;
    const exact = candidates.findIndex(candidate => candidate.text === guess);
    const loose = exact >= 0 ? exact : candidates.findIndex(candidate => candidate.text.trim() !== "" && candidate.text.trim().toLowerCase() === guess.trim().toLowerCase());
    // The longest of the model's pieces that the guess begins with, its leading space kept:
    // after "and", "d" is not the start of " dark", but " " is.
    const typedStart = guess.replace(/\s+$/, "").toLowerCase();
    const start = loose >= 0 ? -1 : candidates.reduce((best, candidate, index) =>
      candidate.text !== "" && typedStart.startsWith(candidate.text.toLowerCase()) && (best < 0 || candidate.text.length > candidates[best]!.text.length) ? index : best, -1);
    const v = data.inspect.arch.vocab_size;
    // Down to the guess's place when it is below the tenth, so the choice named is drawn too.
    const shownCount = Math.max(10, (loose >= 0 ? loose : start) + 1);
    title = loose >= 0 ? `Your guess is your model's choice number ${loose + 1}` : start >= 0 ? `Your model's tokens are shorter than your guess` : `Your guess is not in your model's top ${candidates.length}`;
    body = <>
      <p>You guessed {shownToken(guess)}.{" "}
        {loose >= 0 ? `Your model gives ${shownToken(candidates[loose]!.text)} a chance of ${percent(candidates[loose]!.prob)}.`
          : start >= 0 ? `${shownToken(candidates[start]!.text)}, the start of your guess, is its choice number ${start + 1}, with ${percent(candidates[start]!.prob)}.`
          : `Your model's top choice is ${shownToken(candidates[0]!.text)}, with ${percent(candidates[0]!.prob)}.`}{" "}
        Knowing nothing, it would give each of its {v.toLocaleString("en-GB")} tokens {percent(1 / v)}.</p>
      <OddsBars candidates={candidates} count={shownCount} label={shownCount === 10 ? "Your model's ten likeliest next tokens" : `Your model's ${shownCount} likeliest next tokens`} />
      <p className="course-feedback__source">{savedAt(lab.run!)}</p>
    </>;
  } else if (data.kind === "temperature" && reveal.kind === "temperature") {
    const top1 = chancesAt(data.at1, 1)[0]!;
    const topT = chancesAt(data.atT, reveal.temperature).find(candidate => candidate.id === top1.id);
    const option = options && committed.picked !== null ? options[committed.picked] : undefined;
    title = option?.right ? "Your prediction matches" : "Your prediction does not match";
    body = <>
      <p>Your model's top token is {shownToken(top1.text)}: {percent(top1.prob)} at temperature 1, {topT ? percent(topT.prob) : "?"} at temperature {reveal.temperature}.</p>
      {committed.picked !== null && <p>{context.gloss(`option.${committed.picked}.why`)}</p>}
      {option && !option.right && options && <p>The prediction that matches is “{options.find(entry => entry.right)!.text}”: {context.gloss(`option.${options.findIndex(entry => entry.right)}.why`)}</p>}
      <OddsBars candidates={chancesAt(data.atT, reveal.temperature)} count={5} label={`Five likeliest at temperature ${reveal.temperature}`} />
      <p className="course-feedback__source">{savedAt(lab.run!)}</p>
    </>;
  } else if (data.kind === "token-count") {
    const count = data.encoded.tokens.length;
    const guessed = parseNumber(committed.guess);
    title = guessed === count ? "Exactly right" : `Your tokeniser made ${count} tokens`;
    body = <>
      <p>You predicted {committed.guess.trim()}; it made {count}.</p>
      <Pieces tokens={data.encoded.tokens} label={`The ${count} tokens your tokeniser made, each with its ID`} />
    </>;
  } else if (data.kind === "context-cut") {
    const total = data.all.tokens.length;
    const kept = data.read.tokens.length;
    const guessed = parseNumber(committed.guess);
    title = guessed === kept ? "Exactly right" : `Your model reads ${kept} of its tokens`;
    body = <>
      <p>You predicted {committed.guess.trim()}. The prompt is {formatAnswer(total)} tokens with your run's tokeniser; your model's context is {formatAnswer(contextLength(lab.run!))}, so it reads {data.read.truncated ? `only the last ${formatAnswer(kept)}` : `all ${formatAnswer(kept)}`}.</p>
      {data.read.truncated && <p>It starts reading at {shownToken(data.read.tokens.slice(0, 6).map(token => token.text).join(""))}…</p>}
    </>;
  } else if (data.kind === "context-chars") {
    ({ title, body } = contextCharsView(data, committed.guess));
  } else if (data.kind === "budget") {
    ({ title, body } = budgetView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "chat-script" || data.kind === "rarest-term") {
    ({ title, body } = assistantRevealView(data, committed.guess));
  } else if (data.kind === "word-query") {
    ({ title, body } = wordQueryView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "first-loss") {
    ({ title, body } = firstLossView(data, committed.guess, lab));
  } else if (data.kind === "system-change") {
    ({ title, body } = systemChangeView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "tree" && reveal.kind === "tree") {
    ({ title, body } = treeView(data, reveal.ask, options && committed.picked !== null ? options[committed.picked] : undefined, committed.guess,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "split-counts") {
    ({ title, body } = splitCountsView(data, committed.guess));
  } else if (data.kind === "runs-lower") {
    ({ title, body } = runsLowerView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "weight-moves") {
    ({ title, body } = weightMovesView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "first-batch-loss") {
    ({ title, body } = firstBatchLossView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "chat-lines" || data.kind === "system-reply" || data.kind === "cosine-self" || data.kind === "cosine-sum" || data.kind === "rag-input") {
    ({ title, body } = liveRevealView(data, options && committed.picked !== null ? options[committed.picked] : undefined,
      committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null));
  } else if (data.kind === "window-ends" || data.kind === "update-after") {
    const picked = options && committed.picked !== null ? options[committed.picked] : undefined;
    const why = committed.picked !== null ? context.gloss(`option.${committed.picked}.why`) : null;
    ({ title, body } = data.kind === "window-ends" ? windowEndsView(data, lab, picked, why) : updateAfterView(data, picked, why));
  }
  return <Feedback verdict="info" title={title} attempt={committed.attempt} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}>
    {body}
    <p>{context.gloss("afterwards")}</p>
  </Feedback>;
}

async function queryOdds(lab: CourseLab, prompt: string, temperature: number, signal: AbortSignal) {
  return oddsQuery(lab.run!, prompt, temperature).queryFn({ signal });
}
