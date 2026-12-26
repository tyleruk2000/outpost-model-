/**
 * What the page works out from an agent's wakes and a turn's record: each wake's awake
 * time and processor share, the asleep gaps between wakes (drawn and tabled; their sums
 * are the server's `totals`, worked out by the same rule in actor_host.py `_totals`), and
 * which model calls each attempt of a turn sent and which it replayed from the journal.
 * Pure functions of what the server returned.
 */
import type { ActorView, TurnRecordPart, Wake } from "./actorApi";
import type { RunRecord } from "./api";

const seconds = (from: string, to: string) => (Date.parse(to) - Date.parse(from)) / 1000;
const round3 = (value: number) => Math.round(value * 1000) / 1000;

/** A wake has a known end when it has its end time; a wake left by a stopped lab may not. */
const known = (wake: Wake) => !!wake.started_at && (wake.outcome !== "ended_with_lab" || !!wake.ended_at);
/** The wake that is running now: no outcome yet and no end. */
const running = (wake: Wake) => wake.outcome == null && !wake.ended_at;

export interface WakeRow {
  wake: Wake; awake_s: number | null; cpu_s: number | null; wall_ms: number | null; cpu_share: number | null;
  first_request_ms: number | null; first_request: "sent" | "replayed" | null; maxrss_bytes: number | null;
  state_bytes_start: number | null; sent: number | null; replayed: number | null;
}

export function wakeRows(view: ActorView): WakeRow[] {
  return view.wakes.map(wake => {
    const end = wake.ended_at ?? (running(wake) ? view.now : null);
    const awake = known(wake) && end ? round3(seconds(wake.started_at, end)) : null;
    const m = wake.report?.measures;
    const cpu = m && typeof m.end_cpu_s === "number" ? m.end_cpu_s : null;
    const wall = typeof wake.wall_ms === "number" ? wake.wall_ms : null;
    return {
      wake, awake_s: awake, cpu_s: cpu, wall_ms: wall, cpu_share: cpu != null && wall ? cpu / (wall / 1000) : null,
      first_request_ms: m?.first_request_ms ?? null, first_request: m?.first_request ?? null,
      maxrss_bytes: m?.maxrss_bytes ?? null, state_bytes_start: m?.state_bytes_start ?? null,
      sent: wake.report ? wake.report.turns.reduce((t, x) => t + x.sent, 0) : null,
      replayed: wake.report ? wake.report.turns.reduce((t, x) => t + x.replayed, 0) : null,
    };
  });
}

export interface Interval { kind: "asleep" | "awake" | "unknown"; from: string; to: string; seconds: number; wake?: number }

/**
 * From the agent's creation to the state's `now`: each wake (awake, or unknown when the
 * lab stopped while it ran and its end was not recorded: up to when the lab's start found
 * its lock free and settled it, else the next wake's start, else now) and the gaps
 * between them (asleep). The same rule as the server's totals.
 */
export function sleepIntervals(view: ActorView): Interval[] {
  if (!view.actor) return [];
  const out: Interval[] = [];
  let at = view.actor.created_at;
  const wakes = [...view.wakes].filter(w => w.started_at).sort((a, b) => Date.parse(a.started_at) - Date.parse(b.started_at));
  wakes.forEach((wake, i) => {
    if (Date.parse(wake.started_at) > Date.parse(at)) out.push({ kind: "asleep", from: at, to: wake.started_at, seconds: seconds(at, wake.started_at) });
    const end = known(wake) ? wake.ended_at ?? view.now : wake.settled_at ?? wakes[i + 1]?.started_at ?? view.now;
    out.push({ kind: known(wake) ? "awake" : "unknown", from: wake.started_at, to: end, seconds: Math.max(0, seconds(wake.started_at, end)), wake: wake.n });
    if (Date.parse(end) > Date.parse(at)) at = end;
  });
  if (Date.parse(view.now) > Date.parse(at)) out.push({ kind: "asleep", from: at, to: view.now, seconds: seconds(at, view.now) });
  return out;
}

export interface WakeTotals {
  wakes: number; end_unknown: number; awake_s: number; asleep_s: number; unknown_s: number;
  cpu_s: number; cpu_wakes: number; reported_wall_s: number; cpu_share: number | null;
}

/** The server's totals of awake, asleep and not known, with the processor share of the wakes that reported. */
export function wakeTotals(view: ActorView): WakeTotals {
  const t = view.totals;
  const reported = wakeRows(view).filter(r => r.cpu_s != null && r.wall_ms != null);
  const cpu = reported.reduce((t, r) => t + r.cpu_s!, 0);
  const wall = reported.reduce((t, r) => t + r.wall_ms! / 1000, 0);
  return {
    wakes: t.wakes, end_unknown: t.end_unknown, awake_s: t.awake_s, asleep_s: t.asleep_s, unknown_s: t.unknown_s,
    cpu_s: t.cpu_s, cpu_wakes: t.cpu_wakes, reported_wall_s: wall, cpu_share: wall > 0 ? cpu / wall : null,
  };
}

/**
 * 128 MB in GB as Cloudflare's Durable Objects pricing page counts it in its own examples
 * ("1,000,000 seconds * 128 MB / 1 GB = 128,000 GB-s.", read word for word 26 December
 * 2026): 0.128, not 128/1024.
 */
export const DURABLE_OBJECT_GB = 128 / 1000;
/** Memory held over time as that page's examples count it: seconds × 128 MB / 1 GB. Not a bill. */
export const gbSeconds = (awakeSeconds: number) => awakeSeconds * DURABLE_OBJECT_GB;

export interface CallCell { how: "sent" | "replayed"; call: number | null }
export interface CallTable { attempts: number[]; rows: { step: string; cells: (CallCell | null)[] }[]; sent: number; replayed: number }

/**
 * Each attempt of a turn asks for its model calls in order, c1, c2, ...: the first ones
 * it finds in the journal are replayed (nothing sent), the rest are sent. The calls the
 * record holds are the sent ones, in order, so they are numbered when the counts match.
 */
export function callTable(record: RunRecord & { actor?: TurnRecordPart }): CallTable {
  const attempts = record.actor?.attempts ?? [];
  const steps = Math.max(0, ...attempts.map(a => a.sent + a.replayed));
  const sent = attempts.reduce((t, a) => t + a.sent, 0);
  const numbered = sent === record.calls.length;
  let next = 0;
  const columns = attempts.map(a => {
    const cells: (CallCell | null)[] = [];
    for (let k = 0; k < steps; k++) {
      if (k < a.replayed) cells.push({ how: "replayed", call: null });
      else if (k < a.replayed + a.sent) cells.push({ how: "sent", call: numbered ? record.calls[next++]?.n ?? null : null });
      else cells.push(null);
    }
    return cells;
  });
  return {
    attempts: attempts.map(a => a.n),
    rows: Array.from({ length: steps }, (_, k) => ({ step: `c${k + 1}`, cells: columns.map(c => c[k] ?? null) })),
    sent, replayed: attempts.reduce((t, a) => t + a.replayed, 0),
  };
}
