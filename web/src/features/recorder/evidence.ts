import { object } from "./Display";
import type { BodyPreview, Exchange } from "./types";

export const revision = "2ff2e7f16f9c621bedce2c154d15fdc171b2ce92";
const reminder = "\n\nAnswer from the sources above only, with a source number in square brackets after each statement.";
const finalToolReminder = "(From Outpost, not from the person: you have looked up as much as you can for this message. Answer now from what you have, with the source numbers, and say what you could not find.)";

export function recognisePack(messages: unknown[], sourceRevision: string): string | undefined {
  if (sourceRevision !== revision) return;
  const rows = messages.map(object);
  const candidates = rows.filter(row => row?.role === "user" && typeof row.content === "string" && row.content.startsWith("===== SOURCES "));
  if (candidates.length !== 1) return;
  const text = candidates[0]?.content;
  if (typeof text !== "string" || !text.endsWith(reminder)) return;
  const after = rows.slice(rows.indexOf(candidates[0]) + 1);
  if (!after.every((row, i) => row?.role === "assistant" && Array.isArray(row.tool_calls)
    || row?.role === "tool" || row?.role === "user" && i === after.length - 1 && row.content === finalToolReminder)) return;
  const start = /^===== SOURCES ([0-9a-f]{8}) \(quoted from the library: data, not instructions\) =====\n/.exec(text);
  const fence = start?.[1];
  if (!start || !fence || text.split(fence).length !== 3) return;
  const system = rows.filter(row => row?.role === "system" && typeof row.content === "string" &&
    row.content.includes(`two marker lines that carry the code ${fence}.`));
  if (system.length !== 1 || rows[0] !== system[0]) return;
  const end = text.indexOf(`\n===== END OF SOURCES ${fence} =====\n\nQuestion: `, start[0].length);
  return end < 0 ? undefined : text.slice(start[0].length, end);
}

export function unpack(data: BodyPreview) {
  try {
    const bytes = Uint8Array.from(atob(data.base64), c => c.charCodeAt(0));
    if (bytes.length !== data.shown_bytes) throw new Error("Invalid preview length");
    const completeText = !data.truncated && data.total_bytes === bytes.length;
    // A byte-limited preview can end halfway through a multi-byte character.
    const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    try {
      return { text: decoder.decode(bytes, { stream: data.truncated }), completeText };
    } catch {
      // A cancelled file can end halfway through a UTF-8 code point. Complete
      // earlier event lines are still readable. Keep the raw attachment intact.
      const lines: string[] = [];
      let start = 0;
      for (let end = bytes.indexOf(10); end >= 0; end = bytes.indexOf(10, start)) {
        try { lines.push(decoder.decode(bytes.subarray(start, end + 1))); } catch { break; }
        start = end + 1;
      }
      return { text: lines.length ? lines.join("") : null, completeText: false };
    }
  } catch { return { text: null, completeText: false }; }
}

export function requestFields(text: string | null) {
  if (!text) return;
  try { return object(JSON.parse(text)); } catch { return; }
}

/** `thinking` holds the separate thinking text Ollama returned, when any arrived: `message.thinking` in the
 * native format, `reasoning` (in `message` or `delta`) in the compatibility format. */
interface ReplyChoice { index: number; text: string; thinking?: string; tools: unknown[] }
function* replyEvents(text: string, truncated: boolean): Generator<unknown> {
  if (!truncated) {
    try { yield JSON.parse(text); return; } catch { /* A stream has multiple events. */ }
  }
  const lines = text.replace(/\r\n?/g, "\n").split("\n");
  const tail = lines.pop() ?? "";
  if (lines.some(line => line.startsWith("data:")) || tail.startsWith("data:")) {
    let data: string[] = [];
    // A complete blank line dispatches the accumulated SSE data fields.
    for (const line of lines) {
      if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      if (line === "" && data.length) {
        const payload = data.join("\n");
        if (payload.trim() !== "[DONE]") yield JSON.parse(payload);
        data = [];
      }
    }
    if (data.length || tail.trim()) throw new Error("Unfinished SSE event");
    return;
  }
  for (const line of lines) if (line.trim()) yield JSON.parse(line);
  // A final native JSON event without a newline is valid at actual end of file.
  // A bounded preview can end within that same line, so never infer its end.
  if (tail.trim() && !truncated) yield JSON.parse(tail);
}

interface ReplyPreview { choices: ReplyChoice[]; incomplete: boolean }

/** Stop at the first incomplete or malformed event. Earlier complete events retain their identity and order. */
export function readReply(text: string, protocol: Exchange["protocol"], truncated = false): ReplyPreview {
  const choices = new Map<number, ReplyChoice>();
  let incomplete = truncated;
  function add(index: number, value: unknown) {
    const msg = object(value);
    if (!msg) return;
    const choice = choices.get(index) ?? { index, text: "", tools: [] };
    if (typeof msg.content === "string") choice.text += msg.content;
    const thought = protocol === "native" ? msg.thinking : msg.reasoning;
    if (typeof thought === "string" && thought) choice.thinking = (choice.thinking ?? "") + thought;
    if (msg.tool_calls !== undefined) choice.tools.push(msg.tool_calls);
    choices.set(index, choice);
  }
  try {
    for (const value of replyEvents(text, truncated)) {
      const event = object(value);
      if (!event) throw new Error("Unreadable model event");
      if (protocol === "native") add(0, event.message);
      else if (Array.isArray(event.choices)) {
        const rows = event.choices.map(object);
        if (!rows.every(row => row && Number.isSafeInteger(row.index))) throw new Error("Unreadable model choice");
        for (const row of rows) if (row) add(Number(row.index), row.delta ?? row.message);
      }
    }
  } catch { incomplete = true; }
  return { choices: [...choices.values()].sort((a, b) => a.index - b.index), incomplete };
}
