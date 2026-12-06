/** How Chat builds a script and what happens when the saved model continues it. */

import { useId } from "react";
import { ExplainPanel } from "../../components/ExplainPanel";

export function ContinuationNotice({ datasetName }: { datasetName: string | null }) {
  const titleId = useId();

  return (
    <section className="chat-notice" aria-labelledby={titleId}>
      <h2 className="chat-notice__title" id={titleId}>
        What you are talking to
      </h2>
      <p className="chat-notice__text">
        This model learns to predict the next token from{" "}
        {datasetName ? (
          <>
            the text of <strong>{datasetName}</strong>
          </>
        ) : (
          "its training text"
        )}
        . The app writes this conversation out as a script, a line for you and a line for the model. The model uses its saved weights to carry on from
        "Model:" one token at a time. Earlier messages are part of the model’s direct input only while they fit in the context window. Treat the output as a text experiment and check any factual claims separately.
      </p>
      <ol className="chat-process" aria-label="How a reply is made">
        <li>Your message becomes a script.</li>
        <li>The tokeniser turns the script into numbered text pieces.</li>
        <li>The saved model predicts and picks one next token, then repeats.</li>
        <li>A new line, the reply limit or Stop ends the reply.</li>
      </ol>
      <p className="chat-notice__text">Using saved weights is called inference. Training changes those weights; chatting here does not teach the model. Select a reply token to inspect the alternatives it could have picked.</p>
      <p className="chat-notice__text">Replies can write up to the maximum new tokens in the reply settings, 100 unless you change it. This work limit prevents endless generation; it is separate from the context window (how much text the model can read at once). A character token is about one character, not one word. If the limit ends a reply, continue the text in Explore. The retained token ids travel in this tab’s memory. An older reply that lacks ids is identified before its text is cut into tokens again.</p>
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
