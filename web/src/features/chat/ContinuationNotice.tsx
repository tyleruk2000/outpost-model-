/**
 * The standing notice above the conversation: what the person is talking to, said
 * plainly; what the model reads for one reply, its context, drawn as a bar against its
 * window; the exact text and the exact tokens it was given, on request; and the
 * teaching text behind them.
 */

import { useId, useState } from "react";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount } from "../../components/format";
import { VisibleWhitespace } from "../../components/TokenStrip";
import { ContextBar } from "./ContextBar";
import { ContextTokens } from "./ContextTokens";
import { contextOf, partNames } from "./context";
import { replyCount, type Turn } from "./conversation";

export interface ContinuationNoticeProps {
  /** The name of the dataset the model was trained on, once known. */
  datasetName: string | null;
  runId: string;
  checkpoint: number;
  turns: Turn[];
  /** The turn of the reply whose script is shown (one whose prompt event has arrived), or null before any has. */
  shown: number | null;
}

/** Where the context stands when no reply's script can be shown: nothing sent, waiting for the first event, or failed before it. */
function contextPending(turns: Turn[]): string {
  const last = turns.at(-1);
  if (last?.role === "model" && last.reply.status === "streaming") return "Waiting for the server to say what it sent the model…";
  if (last?.role === "model" && last.reply.status === "failed") return "The request failed before the server said what it sent the model, so there is no context to show. Retry the reply.";
  return "Nothing has been sent yet. Send a message, and this shows everything the model reads for its reply, against the most it can read at once.";
}

export function ContinuationNotice({ datasetName, runId, checkpoint, turns, shown }: ContinuationNoticeProps) {
  const [showPrompt, setShowPrompt] = useState(false);
  const [showTokens, setShowTokens] = useState(false);
  const titleId = useId();
  const promptId = useId();
  const tokensId = useId();
  const turn = shown === null ? undefined : turns[shown];
  const reply = turn?.role === "model" && turn.reply.prompt !== null ? turn.reply : null;
  const replyNumber = shown === null ? 0 : replyCount(turns, shown) + 1;
  const prompt = reply && reply.prompt !== null ? { text: reply.prompt, replyNumber } : null;
  const context = reply ? contextOf(reply) : null;
  const label = prompt ? `The exact text sent to the model for reply ${formatCount(prompt.replyNumber)}` : "";
  return (
    <section className="chat-notice" aria-labelledby={titleId}>
      <h2 className="chat-notice__title" id={titleId}>
        What you are talking to
      </h2>
      <p className="chat-notice__text">
        This model continues text; it does not understand questions. It has only ever read{" "}
        {datasetName ? (
          <>
            the text of <strong>{datasetName}</strong>
          </>
        ) : (
          "its training text"
        )}
        . The app writes this conversation out as a script, a line for you and a line for the model, and the model carries on from
        "Model:" one token at a time, until it starts a new line or reaches the maximum new tokens. It does not look anything up or change its saved weights when you send a message. Earlier messages can affect the reply only while they fit in the context. Treat its output as a text experiment, not reliable advice.
      </p>
      <ol className="chat-process" aria-label="How a reply is made">
        <li>Your message becomes a script.</li>
        <li>The tokeniser turns the script into numbered text pieces.</li>
        <li>The saved model predicts and picks one next token, then repeats.</li>
        <li>A new line, the reply limit or Stop ends the reply.</li>
      </ol>
      <p className="chat-notice__text">Using saved weights is called inference. Training changes those weights; chatting here does not teach the model. Select a reply token to inspect the alternatives it could have picked.</p>
      <p className="chat-notice__text">Replies can write up to 500 tokens by default. This work limit prevents endless generation; it is separate from the context window (how much text the model can read at once). A character token is about one character, not one word. If the limit ends a reply, continue the text in Explore. The link carries the original tokens when they fit; otherwise it warns that the text will be cut into tokens again.</p>
      <div className="chat-context">
        <h3 className="chat-context__title">What the model reads: its context</h3>
        {reply && context && shown !== null ? (
          <ContextBar context={context} names={partNames(turns, shown, context.segments)} replyNumber={replyNumber} streaming={reply.status === "streaming"} />
        ) : reply ? (
          <p className="chat-notice__text">This server did not say how the script divides into parts or how much of it the model reads; the exact text and tokens are below.</p>
        ) : (
          <p className="chat-notice__text">{contextPending(turns)}</p>
        )}
      </div>
      <div className="chat-notice__actions">
        <button type="button" className="button button--small" aria-expanded={showPrompt} aria-controls={promptId} onClick={() => setShowPrompt(!showPrompt)}>
          {showPrompt ? "Hide the exact text sent to the model" : "Show the exact text sent to the model"}
        </button>
        <button type="button" className="button button--small" aria-expanded={showTokens} aria-controls={tokensId} onClick={() => setShowTokens(!showTokens)}>
          {showTokens ? "Hide the tokens the model read" : "Show the tokens the model read"}
        </button>
      </div>
      <div id={promptId} hidden={!showPrompt}>
        {showPrompt && prompt ? (
          <figure className="chat-prompt">
            <figcaption className="chat-prompt__caption">
              {label}, character for character: spaces drawn as ␣, new lines as ↵.
            </figcaption>
            <pre className="chat-prompt__text" aria-label={label} tabIndex={0}>
              <VisibleWhitespace text={prompt.text} />
            </pre>
          </figure>
        ) : showPrompt ? (
          <p className="chat-notice__text">Nothing has been sent yet. Send a message and the script the model was given appears here.</p>
        ) : null}
      </div>
      <div id={tokensId} hidden={!showTokens}>
        {showTokens && reply ? (
          <ContextTokens runId={runId} checkpoint={checkpoint} reply={reply} replyNumber={replyNumber} context={context} />
        ) : showTokens ? (
          <p className="chat-notice__text">Nothing has been sent yet. Send a message and the tokens the model read appear here.</p>
        ) : null}
      </div>
      <details className="chat-notice__more">
        <summary>Why it answers like this</summary>
        <ExplainPanel topic="chat_is_continuation" />
      </details>
      <details className="chat-notice__more">
        <summary>What context is, and what is in it</summary>
        <ExplainPanel topic="context" />
      </details>
    </section>
  );
}
