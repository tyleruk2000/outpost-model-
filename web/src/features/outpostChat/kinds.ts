import type { PartKind } from "./types";

/** Each kind of part: its plain name, its colour token and one line on where it came from. */
export const KINDS: Record<PartKind | "template", { name: string; colour: string; from: string }> = {
  system: { name: "System prompt", colour: "var(--series-1)",
    from: "Outpost's standing instructions, sent first as a system message on every request." },
  tool_definition: { name: "Tool definitions", colour: "var(--series-7)",
    from: "Outpost's description of each operation the model may ask it to run, sent in the request's tools field." },
  history: { name: "Earlier turns", colour: "var(--series-4)",
    from: "Earlier questions and replies of this conversation that Outpost chose to send again." },
  passage: { name: "Retrieved passages", colour: "var(--series-3)",
    from: "Pieces of the person's documents that Outpost's search found and pasted into the message." },
  question: { name: "The person's message", colour: "var(--series-2)",
    from: "What the person typed, as Outpost passed it on." },
  instructions: { name: "Outpost's wording around the passages", colour: "var(--series-5)",
    from: "The fence lines, labels and reminders Outpost wraps around the passages and question." },
  tool_call: { name: "Tool calls", colour: "var(--series-6)",
    from: "An earlier reply in this turn in which the model asked Outpost to run a tool." },
  tool_result: { name: "Tool results", colour: "var(--series-8)",
    from: "What Outpost's tool returned, sent back for the model to read." },
  thinking: { name: "Earlier thinking text", colour: "var(--status-info)",
    from: "Thinking text from an earlier reply that the request carried back." },
  template: { name: "Template wrapping", colour: "var(--status-idle)",
    from: "Marker tokens the chat template adds around each message, such as <|im_start|>user. Ollama adds them; Outpost never writes them." },
};
