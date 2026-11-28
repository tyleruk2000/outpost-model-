/**
 * The conversation so far: the person's messages as typed, and each reply as the
 * tokens the model wrote (or, if asked, as plain text), with how it ended. A reply
 * stopped or failed part-way keeps what arrived, is marked incomplete, and if it is
 * the last can be asked for again.
 */

import { formatCount } from "../../components/format";
import { ErrorState } from "../../components/StateViews";
import { TokenStrip } from "../../components/TokenStrip";
import { howItEnded, inScript, isIncomplete, type Reply, replyText, type TokenRef, type Turn } from "./conversation";

export interface TranscriptProps {
  turns: Turn[];
  plain: boolean;
  selection: TokenRef | null;
  onSelect: (token: TokenRef) => void;
  /** Ask for the last reply again; null while a reply is being written. */
  onRetry: (() => void) | null;
}

function tokens(count: number): string {
  return `${formatCount(count)} ${count === 1 ? "token" : "tokens"}`;
}

/** A line on how the reply came to end, or how far it has got. */
function summary(reply: Reply): string {
  const count = reply.steps.length;
  switch (reply.status) {
    case "streaming":
      return count === 0 ? "Waiting for the first token…" : `Writing: ${tokens(count)} so far…`;
    case "stopped":
      return `Stopped after ${tokens(count)}.`;
    case "failed":
      return count === 0 ? "No tokens arrived." : `Failed after ${tokens(count)}.`;
    case "done": {
      const ended = howItEnded(reply);
      if (ended === "newline") return `${tokens(count)}. Ended at the new line in the last token: the script's next line would be yours.`;
      if (ended === "limit") return `${tokens(count)}. Stopped at the limit of ${tokens(reply.maxNewTokens)} before writing a new line.`;
      return `${tokens(count)}.`;
    }
  }
}

/**
 * What a screen reader hears: the last reply, once, when it has ended; nothing while
 * it is being written, so it is never read out token by token.
 */
export function announcement(turns: Turn[]): string {
  const last = turns.at(-1);
  if (last?.role !== "model" || last.reply.status === "streaming") return "";
  const text = replyText(last.reply);
  const said = text === "" ? "(nothing)" : text;
  return isIncomplete(last.reply) ? `Model (incomplete): ${said}` : `Model: ${said}`;
}

export function Transcript({ turns, plain, selection, onSelect, onRetry }: TranscriptProps) {
  const live = (
    <p className="visually-hidden" role="status" aria-live="polite">
      {announcement(turns)}
    </p>
  );
  if (turns.length === 0) {
    return (
      <>
        {live}
        <p className="chat-transcript__empty">Write a message below. The model's reply appears token by token, and each token's candidates show beside it.</p>
      </>
    );
  }
  let replies = 0;
  return (
    <>
      {live}
      <ol className="chat-transcript" aria-label="Messages">
        {turns.map((turn, index) => {
          if (turn.role === "you") {
            return (
              <li key={index} className="chat-turn chat-turn--you">
                <span className="chat-turn__who">You</span>
                <p className="chat-turn__text">{turn.text}</p>
              </li>
            );
          }
          replies += 1;
          const { reply } = turn;
          const incomplete = isIncomplete(reply);
          const isLast = index === turns.length - 1;
          const text = replyText(reply);
          return (
            <li
              key={index}
              className={incomplete ? "chat-turn chat-turn--model chat-turn--incomplete" : "chat-turn chat-turn--model"}
              aria-busy={reply.status === "streaming"}
            >
              <span className="chat-turn__who">
                Model
                {incomplete ? <span className="chat-turn__badge">Incomplete</span> : null}
              </span>
              <div className="chat-turn__body">
                {reply.steps.length === 0 ? null : plain ? (
                  <p className="chat-turn__text">{text === "" ? <span className="chat-turn__none">(nothing before the new line)</span> : text}</p>
                ) : (
                  <TokenStrip
                    tokens={reply.steps.map((step) => step.token)}
                    selected={selection?.turn === index ? selection.step : undefined}
                    onSelect={(step) => onSelect({ turn: index, step })}
                    showIds={false}
                    label={`Reply ${replies}, token by token`}
                  />
                )}
                {reply.status === "failed" ? <ErrorState error={reply.error} /> : null}
                <p className="chat-turn__meta">
                  <span>
                    {summary(reply)}
                    {incomplete ? (inScript(reply) ? " This partial reply stays in the script." : " It is left out of the script.") : null}
                  </span>
                  {incomplete && isLast && onRetry ? (
                    <button type="button" className="button button--small" onClick={onRetry}>
                      Retry
                    </button>
                  ) : null}
                </p>
              </div>
            </li>
          );
        })}
      </ol>
    </>
  );
}
