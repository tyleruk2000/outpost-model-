/**
 * The conversation so far: the person's messages as typed, and each reply as the
 * tokens the model wrote (or, if asked, as plain text), with how it ended. A reply
 * stopped or failed part-way keeps what arrived, is marked incomplete, and if it is
 * the last can be asked for again.
 */

import { formatCount } from "../../components/format";
import { ControlHelp, Explained, useExplained } from "../../components/ControlHelp";
import { ErrorState } from "../../components/StateViews";
import { TokenStrip } from "../../components/TokenStrip";
import { GenerationSpeedPanel } from "./GenerationSpeedPanel";
import { InferenceMeasurements } from "./InferenceMeasurements";
import { howItEnded, inScript, isIncomplete, type Reply, replyText, type TokenRef, type Turn } from "./conversation";

export interface TranscriptProps {
  turns: Turn[];
  plain: boolean;
  selection: TokenRef | null;
  onSelect: (token: TokenRef) => void;
  onExplain?: (token: TokenRef) => void;
  onContinue?: (token: TokenRef) => void;
  historical?: boolean;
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
      if (ended === "limit") return `${tokens(count)}. Stopped at the limit of ${tokens(reply.maxNewTokens)} before writing a new line. This is a work limit, not evidence that the answer is complete.`;
      return `${tokens(count)}.`;
    }
  }
}

/**
 * A reply can hold a token whose text cannot be shown, drawn as "�": the unknown token
 * (ID 0 of a character or word tokeniser, `tokenisers/char.py`, `word.py`) or a
 * byte-pair token whose bytes hold part of a character (`tokenisers/bpe.py` `token_text`
 * decodes with `errors="replace"`, so a token can also be "a�").
 */
export function NoTextNote({ reply }: { reply: Reply }) {
  const ids = [...new Set(reply.steps.filter((step) => step.token.text.includes("\uFFFD")).map((step) => step.token.id))];
  if (ids.length === 0) return null;
  return (
    <p className="field__help">
      � marks text the tokeniser cannot show (token ID {ids.join(", ")}): its unknown token, which is ID 0 for a character or word
      tokeniser, or bytes of a byte-pair token that are only part of a character.
    </p>
  );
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

export function Transcript({ turns, plain, selection, onSelect, onRetry, onExplain, onContinue, historical = false }: TranscriptProps) {
  // One explanation for every reply's token strip, drawn once above the conversation.
  const choose = useExplained("chat.reply.token");
  const strips = !plain && turns.some((turn) => turn.role === "model" && turn.reply.steps.length > 0);
  const live = (
    <p className="visually-hidden" role="status" aria-live="polite">
      {announcement(turns)}
    </p>
  );
  if (turns.length === 0) {
    return (
      <>
        {live}
        <p className="chat-transcript__empty">Write a message below. The reply appears as it is generated. Inspect reply tokens shows its text pieces and their alternatives; the first reply on this page turns it on.</p>
      </>
    );
  }
  let replies = 0;
  return (
    <>
      {live}
      {strips ? <ControlHelp {...choose.help} /> : null}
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
          const continuation = howItEnded(reply) === "limit" && reply.steps.length > 0;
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
                    explain="chat.reply.token"
                    sharedHelp={choose.help.describedId}
                    showIds={false}
                    label="Reply"
                    qualifier={`${replies}, token by token`}
                  />
                )}
                <NoTextNote reply={reply} />
                {reply.status === "failed" && !historical ? <ErrorState error={reply.error} /> : null}
                {!historical && (reply.measureRequested || reply.measurement) &&
                  <InferenceMeasurements value={reply.measurement} running={reply.status === "streaming"} />}
                {reply.steps.length > 0 &&
                  <GenerationSpeedPanel steps={reply.steps} measurement={reply.measurement} running={reply.status === "streaming"} />}
                <p className="chat-turn__meta">
                  <span>
                    {summary(reply)}
                    {incomplete && !historical ? (inScript(reply) ? " This partial reply stays in the script." : " It is left out of the script.") : null}
                    {reply.loweredFrom !== undefined ? ` The lab lowered this reply's limit from ${formatCount(reply.loweredFrom)} to ${formatCount(reply.maxNewTokens)} new ${reply.maxNewTokens === 1 ? "token" : "tokens"}, the most that fit the lab's limit of 600 million estimated multiply-adds.` : null}
                  </span>
                  {reply.steps.length > 0 && onExplain && <button type="button" className="button button--small" data-no-explain="view"
                    onClick={() => onExplain({ turn: index, step: 0 })}>Explain this reply</button>}
                  {continuation && onContinue && <Explained action="chat.transcript.continue">
                    {control => <button type="button" className="button button--small" {...control}
                      onClick={() => onContinue({ turn: index, step: reply.steps.length - 1 })}>Continue this text in Explore</button>}
                  </Explained>}
                  {incomplete && isLast && onRetry ? (
                    <Explained action="chat.transcript.retry">
                      {control => <button type="button" className="button button--small" {...control} onClick={onRetry}>
                        Retry
                      </button>}
                    </Explained>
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
