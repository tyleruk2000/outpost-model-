import type { Reply } from "./conversation";
import "./RecordedChatEvidence.css";

export function OriginalReplyText({ message, prompt, reply, status, canonical, imported = false }: {
  message: string | null; prompt: string | null; reply: string; status: Reply["status"]; canonical: boolean; imported?: boolean;
}) {
  const partial = status === "stopped" || status === "failed";
  return <section className="recorded-chat__original" aria-label="Original message and reply">
    <div>
      <h3>Original message</h3>
      {message === null ? <p>Unavailable.</p> : <pre aria-label="Exact original message">{message}</pre>}
    </div>
    <div>
      <h3>{partial ? "Original partial reply" : status === "streaming" ? "Reply so far" : "Original reply"}</h3>
      <pre aria-label="Exact reply text">{reply}</pre>
      {reply === "" && <p>No reply text arrived.</p>}
      {partial && !canonical && <p>{imported ? "The file gives no cumulative decode." : "The original display is kept. The older stream supplied no cumulative decode."}</p>}
      {partial && canonical && <p>{imported ? "The file identifies this text as its last decoded prefix." : "This is the last prefix decoded by the server."}
        {" "}An incomplete UTF-8 character can appear as �.</p>}
    </div>
    {prompt !== null && <div>
      <h3>Exact formatted prompt</h3>
      <pre aria-label="Exact formatted prompt">{prompt}</pre>
    </div>}
  </section>;
}
