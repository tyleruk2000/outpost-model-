/**
 * One gateway request as a process flow (lab-e5i phase 1): the steps of `Gateway.handle` in
 * `server/modellab/agents/gateway/core.py`, in its order ("1. check", "3. limit", "4. cache",
 * "5. in flight", the attempts, "7. store and answer"), each box's state from the request's
 * log line and the edge the request took marked taken. Every box is set by a field of the
 * line; none is written without one.
 *
 * Boxes after the one where the request ended are "not reached" (not "skipped": the code
 * never got to them); a step the code reached and chose not to run (the cache off, a request
 * that takes no permit) is "skipped". Only the end box the request reached is drawn.
 *
 * An attempt's time is `ended_ms − started_ms`, two readings of the gateway's clock: a
 * lab-refused attempt has no `wall_ms` and an injected one a `wall_ms` of 0 never measured.
 * `figures: true` gives every figure the line holds; `"time"` (the gateway tab) one per box,
 * the step's own time (the permits left, on the limit, which the code does not time), and the
 * gateway's time as the total, so a hit's flow and a miss's can be compared on the boxes; the
 * time bars and the attempts table beside it give the rest. `false` gives states and words only.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { LogLine, Outcome } from "./gatewayApi";
import { ATTEMPT_WORDS, CACHE_WORDS } from "./gatewayWords";

/** The end box for each outcome (`core.py` OUTCOMES): a test compares these with the server's list. */
export const END_BOXES: Record<Outcome, { id: string; label: string; ok: boolean }> = {
  answered: { id: "answer", label: "Answer", ok: true },
  answered_by_fallback: { id: "answer", label: "Answer", ok: true },
  cached: { id: "answer", label: "Answer", ok: true },
  refused_request: { id: "refused", label: "Refused", ok: false },
  limited: { id: "limited", label: "Limited", ok: false },
  full: { id: "full", label: "Full", ok: false },
  timed_out: { id: "timed_out", label: "Timed out", ok: false },
  failed: { id: "failed", label: "Failed", ok: false },
};

const when = (iso: string) => new Date(iso).toLocaleString("en-GB", { timeZone: "UTC", hour12: false }) + " UTC";
const ms = (label: string, value: number | null, basis: Figure["basis"] = "measured"): Figure => ({ label, value, unit: "ms", basis });
/** Rounded as the server's `_ms` rounds (0.1 ms), so a difference of two readings is not shown with float noise. */
const tenth = (value: number) => Math.round(value * 10) / 10;

export function gatewayFlow(line: LogLine, { figures = true }: { figures?: boolean | "time" } = {}): FlowRecord {
  const end = END_BOXES[line.outcome];
  const refusedAtCheck = line.outcome === "refused_request";
  const limited = line.outcome === "limited";
  const cached = line.outcome === "cached";
  const full = line.outcome === "full";
  const pastCache = !refusedAtCheck && !limited && !cached;
  const nodes: FlowNode[] = [];
  const edges: FlowEdge[] = [];
  const fig = (list: Figure[]) => figures === true ? list : undefined;
  /** The one figure a box carries on the tab. */
  const one = (figure: Figure | null) => figures === "time" && figure ? [figure] : undefined;

  nodes.push({ id: "check", label: "Check the request", kind: "code", state: refusedAtCheck ? "failed" : "done",
    stateNote: refusedAtCheck ? `${line.status}, ${line.error ?? "refused"}` : undefined,
    figures: fig([ms("time, from the start to the end of the checks and the key", line.check_ms)]) ?? one(ms("time", line.check_ms)) });

  const bucket = line.bucket;
  nodes.push({ id: "limit", label: "Rate limit", kind: "check",
    state: refusedAtCheck ? "not_reached" : limited ? "failed" : bucket ? "done" : "skipped",
    stateNote: refusedAtCheck ? undefined : limited
      ? (line.retry_after != null ? `429, retry after ${line.retry_after} s` : "429, the gateway keeps no more callers’ buckets")
      : bucket ? undefined : "This experiment takes no permit",
    figures: bucket ? fig([{ label: `permits before (of ${bucket.capacity})`, value: bucket.before, unit: "permits", basis: "measured" },
      { label: "permits after", value: bucket.after, unit: "permits", basis: "measured" }])
      ?? one({ label: `permits left (of ${bucket.capacity})`, value: bucket.after, unit: "permits", basis: "measured" }) : undefined });

  const cacheState = line.cache;
  nodes.push({ id: "cache", label: "Look in the cache", kind: "check",
    state: refusedAtCheck || limited || !cacheState ? "not_reached" : cacheState === "hit" || cacheState === "miss" ? "done" : "skipped",
    stateNote: !cacheState || refusedAtCheck || limited ? undefined : cacheState === "hit" ? "Hit" : cacheState === "miss" ? "Miss" : CACHE_WORDS[cacheState],
    figures: refusedAtCheck || limited ? undefined : fig([ms("lookup time", line.lookup_ms)]) ?? one(line.lookup_ms != null ? ms("time", line.lookup_ms) : null) });

  nodes.push({ id: "room", label: "Room with Ollama", kind: "check", state: !pastCache ? "not_reached" : full ? "failed" : "done",
    stateNote: !pastCache ? undefined : full ? "503, the gateway is full" : line.other_ollama_work ? "Ollama was also working on something else" : undefined });

  const attempts = line.attempts;
  const firstModel = attempts[0]?.model ?? line.model_asked ?? "the first model";
  const attemptIds: string[] = [];
  for (const [i, a] of (attempts.length ? attempts : [null]).entries()) {
    const id = `attempt${i + 1}`;
    attemptIds.push(id);
    if (!a) {
      nodes.push({ id, label: `Attempt 1, ${firstModel}`, kind: "model", state: "not_reached" });
      continue;
    }
    const note = a.ended === "ok" ? undefined
      : a.ended === "refused_by_lab" ? "Refused by the lab before sending: Ollama’s cloud features are not attested off"
        : a.ended === "injected" ? "The lab refused this attempt itself (the experiment’s planted failure)"
          : `${ATTEMPT_WORDS[a.ended]}${a.status != null ? ` (HTTP ${a.status})` : ""}`;
    const reported = (label: string, value: number | null | undefined): Figure => ({ label, value: value ?? null, unit: "tokens", basis: "reported" });
    nodes.push({ id, label: `Attempt ${a.n}, ${a.model}`, kind: "model", state: a.ended === "ok" ? "done" : "failed", stateNote: note,
      figures: fig([ms("time", tenth(a.ended_ms - a.started_ms)),
        reported("tokens read, Ollama’s count", a.usage?.prompt_eval_count), reported("tokens written, Ollama’s count", a.usage?.eval_count)])
        ?? one(ms("time", tenth(a.ended_ms - a.started_ms))) });
  }

  // Where the request ended, and the end box it reached.
  const endsAt = refusedAtCheck ? "check" : limited ? "limit" : cached ? "cache" : full ? "room"
    : attempts.length ? attemptIds.at(-1)! : "room";
  const cacheWord = cacheState === "miss" ? "miss" : cacheState === "skip" ? "cache skipped" : cacheState === "off" ? "cache off" : cacheState === "damaged" ? "cache damaged" : undefined;
  const chain: [string, string, string | undefined][] = [
    ["check", "limit", "checks passed"],
    ["limit", "cache", bucket ? "permit taken" : "no permit needed"],
    ["cache", "room", cacheWord],
    ["room", "attempt1", "room free"],
  ];
  for (let k = 1; k < attemptIds.length; k++) {
    chain.push([attemptIds[k - 1]!, attemptIds[k]!, `${ATTEMPT_WORDS[attempts[k - 1]!.ended].toLowerCase()}: trying the fallback`]);
  }
  const order = ["check", "limit", "cache", "room", ...attemptIds];
  const reached = order.slice(0, order.indexOf(endsAt) + 1);
  for (const [from, to, label] of chain) {
    edges.push({ from, to, taken: reached.includes(to), ...(label ? { label } : {}) });
  }
  nodes.push({ id: end.id, label: end.label, kind: "end", state: end.ok ? "done" : "failed",
    stateNote: line.outcome === "cached" ? "From the cache" : line.outcome === "answered_by_fallback" ? "By the fallback model"
      : end.ok ? undefined : `HTTP ${line.status}`,
    figures: end.ok ? undefined : fig([{ label: "HTTP status", value: line.status, unit: "count", basis: "measured" }]) });
  const endLabel: Record<string, string> = { check: `refused: ${line.error ?? "the checks"}`, limit: line.retry_after != null ? "no permit left" : "no bucket for this caller",
    room: full ? "gateway full" : "no attempt made", cache: "hit" };
  if (end.ok) {
    // A hit's edge goes from the cache past the attempts (a long edge); the last attempt's edge to the answer is drawn too, not taken.
    if (cached) edges.push({ from: "cache", to: "answer", taken: true, label: "hit" });
    edges.push({ from: attemptIds.at(-1)!, to: "answer", taken: !cached, ...(cached ? {} : { label: "answered" }) });
  } else {
    const last = attempts.at(-1);
    const label = endLabel[endsAt] ?? (last ? ATTEMPT_WORDS[last.ended].toLowerCase() : "no attempt made");
    edges.push({ from: endsAt, to: end.id, taken: true, label });
  }
  if (line.check) {
    nodes.push({ id: "answer_check", label: "Check the answer", kind: "check", state: line.check.passed ? "done" : "failed",
      stateNote: `${line.check.passed ? "Passed" : "Failed"}: the reply must contain ${line.check.rule.number}` });
    edges.push({ from: "answer", to: "answer_check", taken: true });
  }
  // A step with more than one way on chooses one.
  for (const n of nodes) if (edges.filter(e => e.from === n.id).length > 1) n.fanOut = "one";
  // The steps before the end were reached; the rest, not.
  for (const n of nodes) if (n.kind !== "end" && n.id !== "answer_check" && !reached.includes(n.id)) n.state = "not_reached";

  const total: Figure[] = figures === "time" ? [ms("time in the gateway", line.gateway_ms)] : [];
  if (figures === true) {
    const steps = (line.check_ms ?? 0) + (line.lookup_ms ?? 0) + attempts.reduce((sum, a) => sum + (a.ended_ms - a.started_ms), 0);
    const left = tenth(line.gateway_ms - steps);
    total.push(ms("time in the gateway", line.gateway_ms), ms("the steps’ times added up", tenth(steps), "worked_out"),
      left < 0 ? { label: "the gateway’s own work between steps", value: null, text: "under 0.5 ms", unit: "ms", basis: "worked_out" }
        : ms("the gateway’s own work between steps", left, "worked_out"));
  }
  return {
    mode: "recorded",
    source: `Request ${line.id}, logged ${when(line.at)}, from the gateway’s request log`,
    nodes, edges,
    ...(total.length ? { total } : {}),
    ...(figures && line.other_ollama_work ? { note: "Ollama was also working on something else during this request" } : {}),
  };
}
