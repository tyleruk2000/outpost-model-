/**
 * The writing loop on the newest run, one turn per press: the tokens so far go through the
 * model (`POST /api/inspect` with their IDs, at its latest saved step), its chances come
 * back, the likeliest is picked, as the lab's sampler picks at temperature 0
 * (`server/modellab/model/sampling.py`), and it is added to the end for the next turn.
 * The IDs are sent as they are, so a picked token is never cut afresh.
 */
import { useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import type { Candidate, RunInfo, Token } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { allTokens, contextLength, oddsOfIds } from "../labData";
import { chancesAt, OddsBars, savedAt, shownToken } from "./Odds";

/** `sent`: the tokens so far; `read`: how many of the last of them the model read, its context at most. */
interface Turn { sent: number; read: number; chances: Candidate[]; picked: Candidate }

export function LoopWidget({ run, starter, turns, onRan }: { run: RunInfo; starter: string; turns: number; onRan: () => void }) {
  const start = useQuery({ queryKey: ["courses", "loop-start", run.id, starter] as const, queryFn: ({ signal }) => allTokens(run, starter, signal), staleTime: Infinity, retry: false });
  if (start.isPending) return <Loading label="Cutting the start into your model's tokens" />;
  if (start.isError) return <ErrorState error={start.error} retry={() => void start.refetch()} />;
  return <Turns run={run} starter={starter} first={start.data.tokens} turns={turns} onRan={onRan} />;
}

function Turns({ run, starter, first, turns, onRan }: { run: RunInfo; starter: string; first: Token[]; turns: number; onRan: () => void }) {
  const [done, setDone] = useState<Turn[]>([]);
  const ids = [...first.map(token => token.id), ...done.map(turn => turn.picked.id)];
  const turn = useMutation({
    mutationFn: async () => {
      const result = await oddsOfIds(run, ids);
      const chances = chancesAt(result, 1);
      if (!chances[0]) throw new Error("Your model gave no chances for this text.");
      return { sent: ids.length, read: result.tokens.length, chances, picked: chances[0] } satisfies Turn;
    },
    onSuccess: next => { setDone(list => [...list, next]); if (done.length + 1 >= turns) onRan(); },
  });
  const last = done.at(-1);
  const text = starter + done.map(item => item.picked.text).join("");
  return <figure className="course-widget course-odds">
    <figcaption>The writing loop on your model, one turn per press, starting from {shownToken(starter)}: {first.length} tokens. {savedAt(run)}</figcaption>
    <p className="course-loop__text"><span className="visually-hidden">The text so far: </span>{shownToken(text)}</p>
    <div className="course-exercise__actions">
      <Explained action="courses.writing.turn">
        {control => <button {...control} type="button" className="button button--primary" disabled={turn.isPending} onClick={() => turn.mutate()}>
          {done.length === 0 ? "Take one turn" : "Take another turn"}</button>}
      </Explained>
      <span className="course-widget__note" aria-live="polite">{done.length === 0 ? `Take ${turns} turns.` : `${done.length} turn${done.length === 1 ? "" : "s"} taken${done.length < turns ? `, ${turns - done.length} to go` : ""}.`}</span>
    </div>
    {turn.isPending && <Loading label="Running the tokens so far through your model" />}
    {turn.isError && <ErrorState error={turn.error} retry={() => turn.mutate()} />}
    {last && <div role="status">
      <ol className="course-feedback__list" aria-label="The parts of the last turn">
        <li>Run the tokens so far through the model: it read {last.read} token{last.read === 1 ? "" : "s"}{last.read >= contextLength(run) ? `, its whole context of ${contextLength(run)}` : ""}{last.sent > last.read
          ? `; the first ${last.sent - last.read} token${last.sent - last.read === 1 ? " of the text no longer fits" : "s of the text no longer fit"}, so the model did not read ${last.sent - last.read === 1 ? "it" : "them"}` : ""}.</li>
        <li>Turn the scores into chances: its five likeliest are below.</li>
        <li>Pick one token: at temperature 0, always the likeliest, {shownToken(last.picked.text)}.</li>
        <li>Add it to the end and go round again: the text above now ends with it.</li>
      </ol>
      <OddsBars candidates={last.chances} count={5} label={`Your model's five likeliest next tokens at turn ${done.length}`} />
    </div>}
    <p className="course-widget__note">Each turn sends the token IDs so far, the picked ones included, as they are. At temperature 0 the lab takes the likeliest token every time, so the same start always gives the same turns; at a higher temperature the pick would be drawn from the chances.</p>
  </figure>;
}
