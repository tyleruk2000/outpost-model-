import { DataText, Facts, object, shown } from "./Display";
import type { ConfirmedResult, Fields, SavedResult } from "./types";

/** Readable text projection of known Outpost display nodes. Never follow links, render markup or fetch media. */
function blockText(value: unknown, depth = 0): string {
  if (depth > 32) return "[Nested content: see saved block fields]";
  if (Array.isArray(value)) return value.map(item => blockText(item, depth + 1)).join("");
  const node = object(value);
  if (!node) return "";
  if (typeof node.v === "string") return node.v;
  if (node.t === "break" || node.t === "rule") return "\n";
  if (Array.isArray(node.rows)) return node.rows.map(row => Array.isArray(row)
    ? row.map(cell => blockText(cell, depth + 1)).join(" | ") : "").join("\n");
  if (Array.isArray(node.items)) return node.items.map(item => "• " + blockText(item, depth + 1)).join("\n");
  if (Array.isArray(node.c)) return blockText(node.c, depth + 1);
  return typeof node.alt === "string" ? node.alt : typeof node.text === "string" ? node.text : "[See saved block fields]";
}
export function SourceList({ message }: { message?: Fields | null }) {
  return <section className="rec-section"><h3>Sources saved by Outpost</h3>
    <p>Final source metadata describes selected passages and any tool lookups Outpost recorded. Read the actual exchange to see which text reached a request. Unseen search candidates and ranking scores are unavailable.</p>
    {Array.isArray(message?.sources) ? message.sources.length ? <ol className="rec-list">{message.sources.slice(0, 64).map((value, i) => {
      const source = object(value);
      return <li key={i}><strong>{shown(source?.title ?? source?.kind ?? "Source")} · marker {shown(source?.marker)}</strong>
        <DataText value={source?.quote} label="Saved source quotation" /><details><summary>Source fields</summary><DataText value={value} /></details></li>;
    })}</ol> : <p>Outpost saved an empty source list.</p> : <p>Source metadata unavailable.</p>}
    {Array.isArray(message?.sources) && message.sources.length > 64 && <p>Showing the first 64 sources. Open the export for all sources.</p>}
  </section>;
}
export function FinalAnswer({ result, observation, count }: { result?: SavedResult | null; observation?: ConfirmedResult; count: number }) {
  const message = result?.message;
  const state = observation?.state ?? message?.state;
  const blocks = message?.blocks;
  const unsupported = message?.unsupported;
  const repointed = message?.repointed;
  const omittedMarkers = Array.isArray(unsupported) && Array.isArray(repointed)
    ? unsupported.filter(marker => !repointed.some(move => object(move)?.from === marker)) : undefined;
  return <section className="rec-section"><h3>Final Outpost answer</h3>
    <p>{observation ? `Confirmed by Outpost’s ${observation.source} operation at ${observation.observed_at}.` :
      result ? "From the original capture manifest." : "No final Outpost row is available in this record."}</p>
    {result && <Facts rows={[["Outpost reply state", state], ["Conversation ID", result.conversation_id], ["Assistant reply ID", result.assistant_id]]} />}
    {state === "nothing-found" && !count && <p>Outpost found no passage for this question and saved a refusal. It made zero model calls for this turn.</p>}
    {observation && result !== observation && message && <p>The answer text below comes from the capture manifest.</p>}
    {observation?.result_error && <p role="alert">{observation.result_error}</p>}
    {result !== observation && result?.result_error && <p role="alert">{result.result_error}</p>}
    {message && <><h4>Saved answer text</h4><DataText value={message.text} label="Saved answer text" />
      <h4>Text in the displayed citation blocks</h4>
      {Array.isArray(blocks) ? blocks.length ? <DataText value={blocks.map(value => blockText(value)).join("\n\n")} /> : <p>Outpost saved no display blocks.</p> : <p>Unavailable</p>}
      <p>Outpost can drop an unsupported marker or repoint it to a source. Compare the wording in the model reply, the saved text and these blocks. Read the quoted passage and decide whether it actually supports the claim beside the marker.</p>
      <Facts rows={[["Used citation markers", message.used], ["Unsupported citation markers", message.unsupported],
        ["Repointed markers (from → to)", message.repointed], ["Reply declined", message.declined],
        ["Unsupported marker numbers without a recorded replacement", omittedMarkers],
        ["Earlier history messages omitted", message.omitted], ["Saved search wording", message.searchedFor],
        ["Failure", message.failure], ["Notice", message.notice]]} />
      <details><summary>Saved answer and display block fields</summary><DataText value={message} /></details>
    </>}
  </section>;
}
