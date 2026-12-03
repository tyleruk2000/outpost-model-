import { useId, useState } from "react";
import { Link } from "react-router";
import { formatCount } from "../../components/format";
import { VisibleWhitespace } from "../../components/TokenStrip";
import { ContextBar } from "./ContextBar";
import { ContextTokens } from "./ContextTokens";
import { contextOf, partNames } from "./context";
import { replyCount, type Reply, type Turn } from "./conversation";

interface ReplyContextPanelProps {
  runId: string;
  checkpoint: number;
  turns: Turn[];
  /** Index of the reply on display, or −1 for a conversation without a reply. */
  shown: number;
  blocked: boolean;
}

function contextPending(reply: Reply | null): string {
  if (reply?.status === "streaming") return "Waiting for the server to say what it sent the model…";
  if (reply?.status === "failed") return "The request failed before the server said what it sent the model, so there is no context to show. Retry the reply.";
  if (reply?.status === "stopped") return "The reply stopped before the server sent its input. Retry the reply to see its context.";
  return "Send a message to see which tokens fit and which fall outside the model’s input.";
}

export function ReplyContextPanel({ runId, checkpoint, turns, shown, blocked }: ReplyContextPanelProps) {
  const [showPrompt, setShowPrompt] = useState(false);
  const [showTokens, setShowTokens] = useState(false);
  const titleId = useId();
  const promptId = useId();
  const tokensId = useId();
  const turn = turns[shown];
  const reply = !blocked && turn?.role === "model" ? turn.reply : null;
  const context = reply ? contextOf(reply) : null;
  const replyNumber = reply ? replyCount(turns, shown) + 1 : 0;
  const scriptLabel = `Full script for reply ${formatCount(replyNumber)}`;
  const tokenLabel = context ? "the tokens in the window" : "the recorded tokens";

  return (
    <section className="chat-context__body" aria-labelledby={titleId}>
      <h3 className="chat-context__title" id={titleId}>What the model reads: its context</h3>
      <p className="chat-notice__text">
        The context window is how many tokens the model can read for one prediction. If the conversation grows beyond it, Chat keeps the last tokens that fit.
      </p>
      {blocked ? <p className="note">Allow use of this private model to see its reply context.</p> : null}
      {!blocked && reply?.prompt == null ? <p className="note" role="status">{contextPending(reply)}</p> : null}
      {reply?.prompt != null && <>
        <p className="chat-notice__text">
          <strong>Reply {formatCount(replyNumber)} · {reply.steps.length === 0 ? "input for the first prediction" : "latest prediction"}</strong>
          {context && <><br />Read from the dropped tokens on the left through the input window to any new token on the right.</>}
        </p>
        {context ? (
          <ContextBar context={context} names={partNames(turns, shown, context.segments)} replyNumber={replyNumber} streaming={reply.status === "streaming"} />
        ) : (
          <p className="note">This server did not say how the script divides into parts or which tokens fit. You can still open what it recorded.</p>
        )}
        <div className="chat-notice__actions">
          <button type="button" className="button button--small" aria-expanded={showPrompt} aria-controls={promptId} onClick={() => setShowPrompt(!showPrompt)}>
            {showPrompt ? "Hide the full script" : "Show the full script"}
          </button>
          <button type="button" className="button button--small" aria-expanded={showTokens} aria-controls={tokensId} onClick={() => setShowTokens(!showTokens)}>
            {showTokens ? `Hide ${tokenLabel}` : `Show ${tokenLabel}`}
          </button>
        </div>
        <div id={promptId} hidden={!showPrompt}>
          {showPrompt && <figure className="chat-prompt">
            <figcaption className="chat-prompt__caption">
              {scriptLabel}, before cropping to the window. Spaces are drawn as ␣ and new lines as ↵.
            </figcaption>
            <pre className="chat-prompt__text" aria-label={scriptLabel} tabIndex={0}>
              <VisibleWhitespace text={reply.prompt} />
            </pre>
          </figure>}
        </div>
        <div id={tokensId} hidden={!showTokens}>
          {showTokens && <ContextTokens runId={runId} checkpoint={checkpoint} reply={reply} replyNumber={replyNumber} context={context} />}
        </div>
      </>}
      <Link className="chat-context__guide" to="/guides/concepts-context#follow-one-question-through-saved-inputs">
        Follow one question through saved inputs
      </Link>
    </section>
  );
}
