/**
 * The standing notice above the conversation: what the person is talking to, said
 * plainly; the exact text the model was given, on request; and the teaching text
 * behind it.
 */

import { useId, useState } from "react";
import { ExplainPanel } from "../../components/ExplainPanel";
import { formatCount } from "../../components/format";
import { VisibleWhitespace } from "../../components/TokenStrip";

export interface ContinuationNoticeProps {
  /** The name of the dataset the model was trained on, once known. */
  datasetName: string | null;
  /** The script sent for one reply (the `prompt` event), or null before any was sent. */
  prompt: { text: string; replyNumber: number } | null;
}

export function ContinuationNotice({ datasetName, prompt }: ContinuationNoticeProps) {
  const [showPrompt, setShowPrompt] = useState(false);
  const titleId = useId();
  const promptId = useId();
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
        , and never a conversation. The app writes this conversation out as a script, a line for you and a line for the model, and the model carries on from
        "Model:" one token at a time, until it starts a new line or reaches the maximum new tokens. It cannot remember, look anything up or understand what you
        ask; what it can show you is the machinery behind real assistants, at a scale you can inspect. Real question answering comes in a later part of this
        project, fine-tuning an open model.
      </p>
      <div className="chat-notice__actions">
        <button type="button" className="button button--small" aria-expanded={showPrompt} aria-controls={promptId} onClick={() => setShowPrompt(!showPrompt)}>
          {showPrompt ? "Hide the exact text sent to the model" : "Show the exact text sent to the model"}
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
      <details className="chat-notice__more">
        <summary>Why it answers like this</summary>
        <ExplainPanel topic="chat_is_continuation" />
      </details>
    </section>
  );
}
