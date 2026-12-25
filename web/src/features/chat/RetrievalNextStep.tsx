/**
 * Where to go after Chat: a model that only continues text cannot look anything up, and
 * retrieval is the step that gives it passages to read. The Knowledge-base lab does that
 * with a lab model (`features/knowledge`: "Model only" against "Model with RAG").
 */

import { useId } from "react";
import { Link } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { shortId } from "../../components/recordNames";

/** The flow the Knowledge-base lab follows, as plain steps (an outline, not data). */
const FLOW = ["Your question", "Search your documents", "Passages and question", "The model's answer"];

export function RetrievalNextStep({ runId, kind }: { runId: string; kind: string }) {
  const title = useId();
  return (
    <section className="chat-next" aria-labelledby={title}>
      <h2 className="section__title" id={title}>
        Next step: let the model read your documents
      </h2>
      <ol className="chat-next__flow" aria-label="What retrieval adds">
        {FLOW.map((step, index) => (
          <li key={step}>
            {index > 0 ? <span className="chat-next__arrow" aria-hidden="true">→</span> : null}
            <span className="chat-next__step">{step}</span>
          </li>
        ))}
      </ol>
      <p>
        This model only continues text like its training text: it cannot look anything up. <GlossaryTerm term="Retrieval" /> finds passages of your own
        documents that match a question, and the ones you choose go into the model's input. The Knowledge-base lab does that with a saved GPT or a
        local Ollama model, and can show that model's answer without the passages (Model only) and with them (Model with RAG).
      </p>
      <p className="chat-next__action">
        <Link to="/knowledge">Open the Knowledge-base lab</Link>
        {kind === "gpt" ? (
          <span>
            {" "}
            To ask the model you are chatting with, choose the run listed with <code>{shortId(runId, "run")}</code> under Answer model run.
          </span>
        ) : null}
      </p>
    </section>
  );
}
