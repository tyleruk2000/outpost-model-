/**
 * Your run's first batch, scored: on a press, the server takes the run's first update
 * again in memory from its saved step 0 (`POST /api/runs/{id}/one-step`, the loop's own
 * `get_batch` and `compute_gradients`; nothing is written to the run) and reports every
 * position's penalty, −ln p, where p is the chance the untrained model gave the token
 * that really came next.
 *
 * `show: "pick"`: the person picks a position of the first window and sees p, works out
 * −ln p, and checks it against the lab's own penalty for that position.
 * `show: "all"`: every penalty of the batch as a map; whether the loss the run recorded
 * for its first update is their average is the step's prediction (`firstBatchLossView`).
 */
import { useQuery } from "@tanstack/react-query";
import { type FormEvent, useId, useRef, useState } from "react";
import type { OneStepResult, RunInfo } from "../../../api/types";
import { Explained } from "../../../components/ControlHelp";
import { Heatmap } from "../../../components/Heatmap";
import { ErrorState, Loading } from "../../../components/StateViews";
import { formatAnswer, parseNumber } from "../compute";
import { Feedback } from "../exercises/shared";
import { moveBetween } from "../exercises/Choice";
import { firstBatch, firstBatchFrom } from "../labData";
import { figure } from "./OneUpdate";
import { shownToken } from "./Odds";

/** How many positions of the first window the person can pick from. */
export const PICKABLE = 16;
/** How close a worked-out −ln p must be to the lab's penalty. */
export const PENALTY_TOLERANCE = 0.01;

export function firstBatchQuery(run: RunInfo) {
  return {
    queryKey: ["courses", "first-batch", run.id, firstBatchFrom(run)] as const,
    queryFn: ({ signal }: { signal: AbortSignal }) => firstBatch(run, signal),
    staleTime: Infinity,
    retry: false,
  };
}

/** The chance behind a penalty: p = e^(−penalty), since the penalty is −ln p. */
export const chanceOf = (penalty: number) => Math.exp(-penalty);
/** A chance written to four significant figures, as the person reads it and works from it. */
export const writtenChance = (p: number) => Number(p.toPrecision(4)).toString();

/** Where the replayed update started, for the caption. */
export function firstBatchSource(run: RunInfo) {
  return firstBatchFrom(run) === 0
    ? "Your run's first update, taken again now on a copy in memory from its saved step 0 (its random starting weights), with the batch the run drew for it; your run is not changed."
    : `Your run's first update, taken again now on a copy in memory from the starting weights its settings make (seed ${String(run.config.seed ?? "?")}), with the batch it drew; your run is not changed.`;
}

export function FirstBatchWidget({ run, show, onRan }: { run: RunInfo; show: "pick" | "all"; onRan: () => void }) {
  const [asked, setAsked] = useState(false);
  const result = useQuery({ ...firstBatchQuery(run), enabled: asked });
  const has = result.data !== undefined;
  if (run.status !== "finished" && run.step < 1) return <p className="course-widget__note">Your run has not taken its first update yet. Check again in a moment.</p>;
  return <figure className="course-widget course-batch">
    {!has && <Explained action="courses.batch.score">
      {control => <button {...control} type="button" className="button button--primary" disabled={asked && result.isPending}
        onClick={() => setAsked(true)}>Score your run's first batch</button>}
    </Explained>}
    {asked && result.isPending && <Loading label="Scoring your run's first batch on this computer" />}
    {result.isError && <ErrorState error={result.error} retry={() => void result.refetch()} />}
    {result.data && (show === "pick" ? <Pick result={result.data} onRan={onRan} /> : <Every result={result.data} />)}
    <figcaption>{firstBatchSource(run)}</figcaption>
  </figure>;
}

function Pick({ result, onRan }: { result: OneStepResult; onRan: () => void }) {
  const window = result.batch[0];
  const penalties = result.forward.per_position[0] ?? [];
  const [at, setAt] = useState<number | null>(null);
  const [text, setText] = useState("");
  const [checked, setChecked] = useState<{ attempt: number; right: boolean; given: string } | null>(null);
  const [shown, setShown] = useState(false);
  const attempts = useRef(0);
  const boxId = useId();
  if (!window || penalties.length === 0) return <p className="course-widget__note">The lab sent no positions for this batch.</p>;
  const count = Math.min(PICKABLE, window.targets.length, penalties.length);
  const penalty = at === null ? undefined : penalties[at];
  const p = penalty === undefined ? undefined : Number(writtenChance(chanceOf(penalty)));
  const choose = (index: number) => { setAt(index); setText(""); setChecked(null); setShown(false); };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const given = parseNumber(text);
    if (given === null || penalty === undefined) return;
    attempts.current += 1;
    const right = Math.abs(given - penalty) <= PENALTY_TOLERANCE;
    setChecked({ attempt: attempts.current, right, given: text.trim() });
    setShown(false);
    if (right) onRan();
  };
  return <div className="course-batch__pick">
    <p>The first window of the batch. Each button is a token; pick one to see the chance your untrained run gave the token that really came after it.</p>
    <div className="course-batch__tokens" role="group" aria-label={`The first ${count} tokens of the first window: pick one`} onKeyDown={moveBetween}>
      {window.inputs.slice(0, count).map((token, index) => <button key={index} type="button" className="course-batch__token selectable" data-option=""
        data-no-explain="selection" aria-pressed={at === index} onClick={() => choose(index)}>
        <span className="visually-hidden">Position {index}: </span>{shownToken(token.text)}
      </button>)}
    </div>
    {at !== null && p !== undefined && <form className="course-batch__sum" onSubmit={submit}>
      <p role="status">After {shownToken(window.inputs.slice(Math.max(0, at - 5), at + 1).map(token => token.text).join(""))}, the real next token was {shownToken(window.targets[at]!.text)}.
        Your run gave it a chance of <strong className="num">p = {writtenChance(p)}</strong>.</p>
      <Explained id="courses.batch.penalty">
        {control => <label className="field course-fill__field">
          <span className="field__label">Its penalty, −ln p</span>
          <input {...control} id={boxId} className="field__input course-fill__input" type="text" inputMode="decimal" autoComplete="off" spellCheck={false}
            maxLength={40} value={text} onChange={event => { setText(event.target.value); setChecked(null); }} />
        </label>}
      </Explained>
      <p className="course-exercise__note">Within {formatAnswer(PENALTY_TOLERANCE)} counts as right.</p>
      <div className="course-exercise__actions">
        <Explained action="courses.batch.check">
          {control => <button {...control} type="submit" className="button button--primary" disabled={parseNumber(text) === null}>Check the penalty</button>}
        </Explained>
      </div>
      {checked && penalty !== undefined && <Feedback verdict={checked.right ? "right" : "wrong"} attempt={checked.attempt}
        title={checked.right ? `Right: −ln ${writtenChance(p)} = ${figure(penalty, 4)}` : `Not quite: ${checked.given} is too ${Number(parseNumber(checked.given)) > penalty ? "high" : "low"}`}>
        {checked.right
          ? <p>That is the lab's own penalty for this position, {figure(penalty, 6)}, worked out from the model's scores before rounding p. A smaller chance would cost more; a chance of 1 would cost 0.</p>
          : <>
            <p>Use the natural log (ln, not log base 10) of p, then drop its minus sign.</p>
            <button type="button" className="button button--small" aria-expanded={shown} data-no-explain="disclosure"
              onClick={() => { setShown(value => !value); if (!shown) onRan(); }}>{shown ? "Hide the answer" : "Show the answer"}</button>
            {shown && <p><strong>{figure(penalty, 4)}.</strong> ln {writtenChance(p)} is {figure(-penalty, 4)}, so −ln p is {figure(penalty, 4)}.</p>}
          </>}
      </Feedback>}
    </form>}
  </div>;
}

function Every({ result }: { result: OneStepResult }) {
  const rows = result.forward.per_position;
  const all = rows.flat();
  const low = Math.min(...all), high = Math.max(...all);
  const whole = rows.length === result.batch_size;
  return <div className="course-batch__every">
    <p>{whole ? `Every one of the batch's ${formatAnswer(all.length)} penalties` : `The penalties of the first ${rows.length} of its ${result.batch_size} windows`}: {rows.length} windows of {formatAnswer(rows[0]?.length ?? 0)} positions,
      from <span className="num">{figure(low, 4)}</span> to <span className="num">{figure(high, 4)}</span>. Darker is a larger penalty.</p>
    <Heatmap values={rows} label="Penalty, −ln p, at every position of your run's first batch" rowLabels={rows.map((_, index) => `Window ${index}`)}
      colLabels={(rows[0] ?? []).map((_, index) => `Position ${index}`)} drawLabels={false} rowHeight={18} strongest={0}
      formatValue={value => figure(value, 4)} domain={[low, high]} />
  </div>;
}
