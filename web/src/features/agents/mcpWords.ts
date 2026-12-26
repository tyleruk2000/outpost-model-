/** Plain words for what an MCP run's record holds: program endings, the interpreter's limits and capped results. */
import { formatCount } from "../../components/format";
import type { Capped, ProgramState } from "./mcpApi";

export const programWord: Record<ProgramState, string> = {
  running: "Running", done: "Ran to the end", refused: "Refused before it ran", not_called: "Not run: its functions were never called", limit: "Stopped at a limit",
  error: "Failed while running", crashed: "The program’s process failed", stopped: "Stopped: Stop was pressed", no_program: "No program in the reply",
};
export const programTone: Record<ProgramState, "ok" | "warn" | "danger"> = {
  running: "warn", done: "ok", refused: "danger", not_called: "danger", limit: "danger", error: "danger", crashed: "danger", stopped: "warn", no_program: "danger",
};

/** The interpreter's limits by the names the server records (`interpreter.LIMIT_NAMES`), in plain words. */
export const LIMIT_WORDS: Record<string, string> = {
  program_size: "program length", program_nodes: "parts in the parse tree", program_nesting: "nesting depth", steps: "steps",
  tool_calls: "tool calls", string_size: "string length", list_size: "list size", integer_size: "whole-number size",
  value_nesting: "value nesting", value_size: "value size", values_made: "values made", argument_size: "tool-call arguments",
  output: "printed output", wall: "wall time", call_depth: "function calls inside function calls",
  call_nesting: "nesting of function calls", cpu: "CPU time (the operating system’s limit)", memory: "memory (the operating system’s limit)",
};

/** What a capped result says, in words, for either shape the record holds. */
export function cappedWords(capped: Capped): string {
  if ("reply_bytes" in capped) return `The reply was ${formatCount(capped.reply_bytes)} bytes, more than the ${formatCount(capped.limit)} the host reads, so nothing of it was sent on.`;
  return `The text was ${formatCount(capped.text_chars)} characters; the host sent only the first ${formatCount(capped.sent_chars)}, with a note saying the rest was not sent.`;
}
