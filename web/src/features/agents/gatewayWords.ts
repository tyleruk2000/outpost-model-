/**
 * Plain words for the gateway's records (`server/modellab/agents/gateway/core.py` OUTCOMES,
 * `upstream.py` outcomes, `routes.py` `from`). Each says what the code did, nothing more.
 */
import type { AttemptEnd, CacheState, ExperimentKind, ExperimentState, Failure, From, LogLine, Outcome } from "./gatewayApi";

export const OUTCOME_WORDS: Record<Outcome, string> = {
  answered: "Answered by the first model",
  answered_by_fallback: "Answered by the fallback",
  cached: "Answered from the cache",
  limited: "Refused: no permit left",
  timed_out: "Ended by a time limit",
  failed: "Failed: no model answered",
  refused_request: "Refused before any model was asked",
  full: "Refused: the gateway was full",
};

export const CACHE_WORDS: Record<CacheState, string> = {
  hit: "Hit: answered from a kept reply",
  miss: "Miss: sent to a model",
  off: "Not looked up",
  skip: "Skipped for this request",
  damaged: "Not used: the cache's index is damaged",
};

/** The x-gateway-cache header's value and what it means, as the terminal section says it: "miss (sent to a model)". */
export function cacheHeaderWords(value: string): string {
  const words = CACHE_WORDS[value as CacheState];
  if (!words) return value;
  const meaning = words.replace(new RegExp(`^${value}: `, "i"), "");
  return `${value} (${meaning.charAt(0).toLowerCase()}${meaning.slice(1)})`;
}

export const ATTEMPT_WORDS: Record<AttemptEnd, string> = {
  ok: "Answered",
  timed_out: "Ended at its time limit",
  not_answering: "Ollama did not answer",
  refused: "Ollama refused it (4xx)",
  server_error: "Ollama failed (5xx)",
  too_large: "Reply over the size bound",
  bad_reply: "Reply was not a JSON object",
  injected: "The lab refused this attempt itself, before sending it: no model was asked",
  refused_by_lab: "Not sent: the lab has not been told Ollama is local-only",
};

/** The four experiments (`experiments.py` KINDS), named as their buttons name them. */
export const EXPERIMENT_WORDS: Record<ExperimentKind, string> = {
  cache: "Cache: one miss, then hits",
  burst: "A burst",
  fallback: "Fallback",
  time_limit: "A time limit",
};

export const STATE_WORDS: Record<ExperimentState, string> = {
  running: "Running",
  stopping: "Stopping: no further request is sent; one already sent ends at its limit",
  complete: "Complete",
  stopped: "Stopped before all its requests were sent",
  failed: "Failed",
  interrupted: "Interrupted: the lab stopped while it ran",
};

/** What each step of an experiment sent (`experiments.py` `_run`). */
export const ROLE_WORDS: Record<string, string> = {
  miss: "The example, its kept reply removed first",
  hit: "The example again",
  burst: "One of the burst’s questions",
  direct_to_fallback: "The example sent straight to the fallback model (the baseline)",
  fallback: "The example through the route, first model first",
  long: "The long answer (up to 512 tokens), 3 s limit, no fallback",
  probe: "The one-token probe to the same model",
};

export const FAILURE_WORDS: Record<Failure, string> = {
  time: "The first model’s attempt given 1 s",
  injected: "The first attempt refused by the lab itself, before it is sent",
};

export const TTL_WORDS:Record<number, string> = { 60: "1 minute", 600: "10 minutes", 3600: "1 hour", 86400: "1 day" };
export const ttlWords = (seconds: number) => TTL_WORDS[seconds] ?? `${seconds.toLocaleString("en-GB")} seconds`;

export const fromWords = (from: From) => from ?? "the lab’s own code";

/**
 * Who sent a line, honestly. The gateway knows only the caller's name and whether the
 * socket was this computer's own: a program can send the page's header and be caller
 * page, so only a request this tab sent (its id is known here) is said to be yours. The
 * ids are held in this tab's memory only, so after a reload the tab's earlier requests
 * are among the page lines it cannot place, and the words never say whose they are not.
 */
export function senderWords(line: Pick<LogLine, "id" | "caller" | "from" | "source">, sentHere: ReadonlySet<string>): string {
  if (sentHere.has(line.id)) return "Sent from this tab";
  if (line.caller === "page") {
    // The gateway refuses every other computer before it writes a line (local_only.py), so a network line was kept from before that rule.
    return line.from === "network"
      ? "Caller page, from the network: a line kept from before the gateway answered this computer only. It may have been this page open in a browser on another computer, or a program on the network that sent the page’s header; the gateway cannot tell them apart."
      : "Caller page, from this computer, not among this tab’s sends since it was opened: this tab before it was reloaded, another tab, or a program on this computer sending the page’s header.";
  }
  if (line.source === "experiment") return "An experiment of this lab";
  return line.from === "network" ? "A program on another computer, in a line kept from before the gateway answered this computer only" : line.from === "this computer" ? "A program on this computer" : "—";
}

/** The answer in the lab's error shape, if it is one. */
export function errorOf(text: string): { code: string; message: string; hint: string | null } | null {
  try {
    const value = JSON.parse(text) as { error?: { code?: unknown; message?: unknown; hint?: unknown } };
    const e = value?.error;
    if (e && typeof e.code === "string" && typeof e.message === "string") return { code: e.code, message: e.message, hint: typeof e.hint === "string" ? e.hint : null };
  } catch { /* not JSON */ }
  return null;
}

/** The reply's text from an Ollama chat reply, if it holds one. */
export function replyText(text: string): string | null {
  try {
    const value = JSON.parse(text) as { message?: { content?: unknown } };
    return typeof value?.message?.content === "string" ? value.message.content : null;
  } catch { return null; }
}
