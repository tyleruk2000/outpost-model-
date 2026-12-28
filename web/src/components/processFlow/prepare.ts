/**
 * What the component does with a record before drawing it: the rules it enforces (a source
 * line, at most one highlighted box, no unmarked cycle, the arrows between lanes naming real
 * boxes), plan mode's states, each lane's layout (memoised on ids and edges only) and the
 * rows by which lanes are shifted so boxes that share an id line up.
 */
import { FlowRefused, isTooLarge, layoutFlow, type FlowLayout } from "./layout";
import type { FlowAcross, FlowLane, FlowRecord } from "./types";

export interface PreparedLane {
  title: string | null;
  record: FlowRecord;
  /** null when the lane is too large to draw: it is shown as a table only. */
  layout: FlowLayout | null;
  /** Its layout without the size limit, for the table's order. */
  order: string[];
  /** Layers by which the lane is moved down, so boxes it shares with the first lane line up. */
  shift: number;
}

export type Prepared = { ok: true; lanes: PreparedLane[] } | { ok: false; reason: string };

const cache = new Map<string, FlowLayout>();
const CACHE_SIZE = 64;

/** The layout depends only on ids and edges (and whether an edge carries words), so a poll that changes states reuses it. */
function layoutOf(record: FlowRecord, limits: boolean): FlowLayout {
  const key = JSON.stringify([limits, record.nodes.map(n => n.id),
    record.edges.map(e => [e.from, e.to, e.back ?? false, !!(e.label || e.figure)])]);
  const kept = cache.get(key);
  if (kept) return kept;
  const made = layoutFlow(record.nodes, record.edges, { limits });
  if (cache.size >= CACHE_SIZE) cache.delete(cache.keys().next().value!);
  cache.set(key, made);
  return made;
}

/** Plan mode draws every step not started and every edge before a run, whatever the record says. */
function normalised(record: FlowRecord): FlowRecord {
  if (record.mode !== "plan") return record;
  return { ...record, nodes: record.nodes.map(n => ({ ...n, state: "not_started" })), edges: record.edges.map(e => ({ ...e, taken: null })) };
}

export function prepare(lanes: readonly FlowLane[], across: readonly FlowAcross[] = []): Prepared {
  const prepared: PreparedLane[] = [];
  for (const lane of lanes) {
    const where = lanes.length > 1 ? `${lane.title}: ` : "";
    if (!lane.record.source?.trim()) {
      return { ok: false, reason: `${where}this flow has no source line, so it is not drawn: every flow says which record or code its steps come from.` };
    }
    const highlighted = lane.record.nodes.filter(n => n.highlight);
    if (highlighted.length > 1) {
      return { ok: false, reason: `${where}more than one step is highlighted (${highlighted.map(n => n.label).join(", ")}); a flow highlights one at most.` };
    }
    const record = normalised(lane.record);
    try {
      const tooLarge = isTooLarge(record.nodes, record.edges);
      const layout = tooLarge ? null : layoutOf(record, true);
      const order = layout ? layout.order : layoutOf(record, false).order;
      prepared.push({ title: lanes.length > 1 || lane.title ? lane.title : null, record, layout, order, shift: 0 });
    } catch (error) {
      if (error instanceof FlowRefused) return { ok: false, reason: `${where}${error.message}` };
      throw error;
    }
  }
  for (const a of across) {
    for (const [l, id] of [[a.fromLane, a.from], [a.toLane, a.to]] as const) {
      if (!prepared[l]?.record.nodes.some(n => n.id === id)) return { ok: false, reason: `An arrow between lanes names a step that is not in them: lane ${l + 1}, ${id}.` };
    }
  }
  // Line up boxes that share an id with the first lane's.
  const first = prepared[0]?.layout;
  if (first && prepared.length > 1) {
    const offsets = prepared.map((lane, i) => {
      if (i === 0 || !lane.layout) return 0;
      const shared = Object.keys(lane.layout.place).filter(id => first.place[id]);
      return shared.length ? Math.max(...shared.map(id => first.place[id]!.layer - lane.layout!.place[id]!.layer)) : 0;
    });
    const lowest = Math.min(0, ...offsets);
    for (const [i, lane] of prepared.entries()) lane.shift = offsets[i]! - lowest;
  }
  return { ok: true, lanes: prepared };
}
