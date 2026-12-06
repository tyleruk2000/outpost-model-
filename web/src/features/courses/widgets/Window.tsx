/**
 * The context window on the person's own text and model: the text is cut into tokens
 * with the newest run's tokeniser (`POST /api/runs/{id}/encode`); a slider drops tokens
 * from its start, and the rest is sent as token IDs to `POST /api/inspect`, which keeps
 * only the run's last context-length tokens (`resolve_prompt`). The strip marks each
 * token dropped, outside the window, or read, and the bars show the model's chances
 * after what is left, compared with the chances after the whole text.
 */
import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { useEffect, useId, useState } from "react";
import type { Candidate, RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { partNumber } from "../../../components/partNumbers";
import { ErrorState, Loading } from "../../../components/StateViews";
import { allTokens, contextLength, oddsOfIds } from "../labData";
import { OddsBars, percent, savedAt, shownToken } from "./Odds";

/** Whether two answers give the same tokens the same chances, to the precision the server sends. */
export function sameChances(a: readonly Candidate[], b: readonly Candidate[]): boolean {
  return a.length === b.length && a.every((candidate, index) => candidate.id === b[index]!.id && Math.abs(candidate.prob - b[index]!.prob) < 1e-9);
}

export type WindowPlace = "dropped" | "outside" | "read";

/** Where each of `total` tokens stands with `dropped` cut from the start and a window of `context`. */
export function windowPlaces(total: number, dropped: number, context: number): WindowPlace[] {
  const firstRead = Math.max(dropped, total - context);
  return Array.from({ length: total }, (_, index) => index < dropped ? "dropped" : index < firstRead ? "outside" : "read");
}

const top = (result: { odds?: { raw: Candidate[] } } | undefined) => result?.odds?.raw[0];

const PLACE_WORDS: Record<WindowPlace, string> = { dropped: "dropped", outside: "outside the window", read: "read" };

export function WindowWidget({ run, text }: { run: RunInfo; text: string }) {
  const tokens = useQuery({
    queryKey: ["courses", "window", "tokens", run.id, run.step, text] as const,
    queryFn: ({ signal }) => allTokens(run, text, signal),
    staleTime: Infinity,
    retry: false,
  });
  if (tokens.isPending) return <Loading label="Cutting the text with your run's tokeniser" />;
  if (tokens.isError) return <ErrorState error={tokens.error} retry={() => void tokens.refetch()} />;
  return <Window run={run} ids={tokens.data.tokens.map(token => token.id)} texts={tokens.data.tokens.map(token => token.text)} />;
}

function Window({ run, ids, texts }: { run: RunInfo; ids: number[]; texts: string[] }) {
  const total = ids.length;
  const context = contextLength(run);
  const [dropped, setDropped] = useState(0);
  const sliderId = useId();
  const [settled, setSettled] = useState(0);
  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(dropped), 250);
    return () => window.clearTimeout(timer);
  }, [dropped]);
  const ask = (from: number) => ({
    queryKey: ["courses", "window", "odds", run.id, run.step, ids.join(","), from] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => oddsOfIds(run, ids.slice(from), signal),
    staleTime: Infinity,
    retry: false,
  });
  const whole = useQuery(ask(0));
  const now = useQuery({ ...ask(settled), placeholderData: keepPreviousData });
  const places = windowPlaces(total, dropped, context);
  const count = (place: WindowPlace) => places.filter(each => each === place).length;
  const same = whole.data?.odds && now.data?.odds && !now.isPlaceholderData ? sameChances(whole.data.odds.raw, now.data.odds.raw) : undefined;
  return <figure className="course-widget course-window">
    <Explained id="courses.window.drop">
      {control => <div className="field">
        <label className="field__label" htmlFor={sliderId}>Tokens dropped from the start</label>
        <span className="course-window__slider">
          <input {...control} id={sliderId} type="range" min={0} max={Math.max(0, total - 1)} step={1} value={dropped}
            aria-valuetext={`${dropped} of ${total} tokens dropped`} onChange={event => setDropped(Number(event.target.value))} />
          <output className="num" htmlFor={sliderId}>{dropped}</output>
        </span>
      </div>}
    </Explained>
    <p className="course-window__counts">
      <span className="num">{total}</span> tokens in the text. Your model's window is <span className="num">{context}</span>.{" "}
      Dropped <span className="num">{count("dropped")}</span>, outside the window <span className="num">{count("outside")}</span>, read <span className="num">{count("read")}</span>.
    </p>
    <p className="course-window__strip" aria-label="The text's tokens: dropped, outside the window, or read">
      {texts.map((piece, index) => <span key={index} className="course-window__token" data-place={places[index]}
        title={`Token position ${partNumber(index)}: ${PLACE_WORDS[places[index]!]}`}>{piece.replace(/\n/g, "↵")}</span>)}
    </p>
    <p className="course-window__legend" aria-hidden="true">
      <span className="course-window__token" data-place="dropped">dropped</span>{" "}
      <span className="course-window__token" data-place="outside">outside the window</span>{" "}
      <span className="course-window__token" data-place="read">read</span>
    </p>
    {now.isPending ? <Loading label="Asking your model" /> : now.isError ? <ErrorState error={now.error} retry={() => void now.refetch()} />
      : <>
        <p className="course-window__verdict" role="status">{same === undefined ? "Asking your model…" : same
          ? `The same chances as with nothing dropped: every token it reads is still there.`
          : `Different from the chances with nothing dropped: a token it read is gone.`}
          {same === false && top(now.data) && top(whole.data) ? ` Its top token is now ${shownToken(top(now.data)!.text)} at ${percent(top(now.data)!.prob)}; with nothing dropped it was ${shownToken(top(whole.data)!.text)} at ${percent(top(whole.data)!.prob)}.` : ""}</p>
        <OddsBars candidates={now.data.odds?.raw ?? []} count={5} label={`Your model's five likeliest next tokens with ${settled} dropped`} />
      </>}
    <figcaption>The text is the sample's opening, cut by your newest run's own tokeniser. {savedAt(run)}</figcaption>
  </figure>;
}
