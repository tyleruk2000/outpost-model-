/**
 * The process flow's layered layout: pure functions, no React, no measuring in the browser
 * (docs/superpowers/specs/2026-12-28-flow-diagrams-design.md, "The layout").
 *
 * 1. Check: unique ids, every edge names two nodes, the edges not marked `back` have no
 *    cycle (Kahn's algorithm), within the limits.
 * 2. Layers: a node's layer is the longest path to it from a node with no incoming edge.
 * 3. Long edges: an edge over more than one layer gets a pass-through cell in each layer
 *    between, so it never crosses a box.
 * 4. Order: one sweep down. Within a layer the nodes, then the pass-through cells, are placed
 *    in the order the adapter gave them, each at the median of its parents' columns (the
 *    lower one of two) or the nearest free column to its right. An item is placed only after
 *    every item given before it, so appending nodes and edges never moves an earlier box.
 * 5. Loops: each back edge gets its own gutter lane, the shortest span innermost.
 * 6. Narrow form: every layer with more than one box is one group.
 * 7. Edge labels: one per receiving box; where several labelled edges arrive, none.
 *
 * It reads only ids and edges, so a screen can memoise it on those and a poll that changes
 * states or figures does not lay the flow out again.
 */
import { LIMITS } from "./types";

export interface LayoutNode { id: string }
export interface LayoutEdge { from: string; to: string; back?: true; label?: string; figure?: unknown; times?: number }

export interface Place { layer: number; col: number }
/** A pass-through cell of a long edge (by its index in the edges). */
export interface Pass { edge: number; layer: number; col: number }
/** One piece of a forward edge in the channel above layer `gap`, from a column of layer gap − 1 to one of layer gap. */
export interface Segment { edge: number; gap: number; fromCol: number; toCol: number }
/** A back edge's bracket in the gutter, from the earlier layer to the later. */
export interface Loop { edge: number; fromLayer: number; toLayer: number; lane: number }
export interface NarrowLayer { layer: number; ids: string[]; grouped: boolean }

export interface FlowLayout {
  /** Node ids by layer, each layer left to right. */
  layers: string[][];
  /** The reading order: by layer, then by column. */
  order: string[];
  place: Record<string, Place>;
  passes: Pass[];
  segments: Segment[];
  loops: Loop[];
  /** Columns of the grid (at least 1); the gutter's lanes are `loops.length` more. */
  cols: number;
  narrow: NarrowLayer[];
  /** For each box with one labelled edge arriving, that edge's index. */
  labelled: Record<string, number>;
}

/** A record the component will not draw: thrown by `layoutFlow`, shown as the error state. */
export class FlowRefused extends Error {}

/** True when a lane has more steps or arrows than are drawn (the table is shown instead). */
export function isTooLarge(nodes: readonly LayoutNode[], edges: readonly LayoutEdge[]): boolean {
  return nodes.length > LIMITS.nodes || edges.length > LIMITS.edges;
}

/** Why a flow cannot be drawn, in words, or null. */
export function checkFlow(nodes: readonly LayoutNode[], edges: readonly LayoutEdge[]): string | null {
  const structure = checkStructure(nodes, edges);
  if (structure) return structure;
  if (nodes.length > LIMITS.nodes) return `Too many steps to draw (${nodes.length}; at most ${LIMITS.nodes}).`;
  if (edges.length > LIMITS.edges) return `Too many arrows to draw (${edges.length}; at most ${LIMITS.edges}).`;
  return null;
}

function checkStructure(nodes: readonly LayoutNode[], edges: readonly LayoutEdge[]): string | null {
  const seen = new Set<string>();
  for (const { id } of nodes) {
    if (seen.has(id)) return `The record names a step twice: ${id}.`;
    seen.add(id);
  }
  for (const edge of edges) {
    for (const end of [edge.from, edge.to]) if (!seen.has(end)) return `An arrow names a step that is not in it: ${end}.`;
  }
  return topological(nodes, edges) ? null
    : "The record goes round in a loop that is not marked as one (an arrow back to an earlier step must be marked back).";
}

/** Kahn's algorithm over the forward edges: the nodes in an order with every edge forward, or null on a cycle. */
function topological(nodes: readonly LayoutNode[], edges: readonly LayoutEdge[]): string[] | null {
  const incoming = new Map(nodes.map(n => [n.id, 0]));
  const out = new Map<string, string[]>(nodes.map(n => [n.id, []]));
  for (const edge of edges) {
    if (edge.back) continue;
    incoming.set(edge.to, incoming.get(edge.to)! + 1);
    out.get(edge.from)!.push(edge.to);
  }
  const ready = nodes.filter(n => incoming.get(n.id) === 0).map(n => n.id);
  const sorted: string[] = [];
  while (ready.length) {
    const id = ready.shift()!;
    sorted.push(id);
    for (const next of out.get(id)!) {
      const left = incoming.get(next)! - 1;
      incoming.set(next, left);
      if (left === 0) ready.push(next);
    }
  }
  return sorted.length === nodes.length ? sorted : null;
}

const lowerMedian = (values: number[]) => {
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) / 2)]!;
};

/**
 * Lays out one flow. Throws `FlowRefused` for a record that cannot be drawn; with
 * `limits: false` (the table of a flow too large to draw) the size is not checked.
 */
export function layoutFlow(nodes: readonly LayoutNode[], edges: readonly LayoutEdge[], { limits = true } = {}): FlowLayout {
  const problem = limits ? checkFlow(nodes, edges) : checkStructure(nodes, edges);
  if (problem) throw new FlowRefused(problem);
  const sorted = topological(nodes, edges)!;
  const index = new Map(nodes.map((n, i) => [n.id, i]));

  // 2. Longest-path layers.
  const layerOf = new Map(nodes.map(n => [n.id, 0]));
  const forward = edges.map((edge, i) => ({ ...edge, i })).filter(edge => !edge.back);
  for (const id of sorted) {
    for (const edge of forward) {
      if (edge.from === id) layerOf.set(edge.to, Math.max(layerOf.get(edge.to)!, layerOf.get(id)! + 1));
    }
  }
  const depth = Math.max(0, ...layerOf.values()) + 1;

  // 3. Long edges' chains of cells: [from node, passes…, to node].
  type Cell = { node: string } | { pass: number; layer: number };
  const chains = new Map<number, Cell[]>();
  for (const edge of forward) {
    const from = layerOf.get(edge.from)!, to = layerOf.get(edge.to)!;
    const cells: Cell[] = [{ node: edge.from }];
    for (let layer = from + 1; layer < to; layer++) cells.push({ pass: edge.i, layer });
    cells.push({ node: edge.to });
    chains.set(edge.i, cells);
  }

  // 4. One sweep down.
  const place: Record<string, Place> = {};
  const passCol = new Map<string, number>();
  const colOf = (cell: Cell) => "node" in cell ? place[cell.node]!.col : passCol.get(`${cell.pass}:${cell.layer}`)!;
  const passes: Pass[] = [];
  for (let layer = 0; layer < depth; layer++) {
    const taken = new Set<number>();
    const take = (wanted: number) => {
      let col = wanted;
      while (taken.has(col)) col++;
      taken.add(col);
      return col;
    };
    for (const node of nodes) {
      if (layerOf.get(node.id) !== layer) continue;
      const parents = [...chains.values()].filter(cells => "node" in cells.at(-1)! && (cells.at(-1) as { node: string }).node === node.id)
        .map(cells => colOf(cells.at(-2)!));
      place[node.id] = { layer, col: take(parents.length ? lowerMedian(parents) : 0) };
    }
    for (const [edge, cells] of [...chains.entries()].sort((a, b) => a[0] - b[0])) {
      const at = cells.findIndex(cell => "pass" in cell && cell.layer === layer);
      if (at < 0) continue;
      const col = take(colOf(cells[at - 1]!));
      passCol.set(`${edge}:${layer}`, col);
      passes.push({ edge, layer, col });
    }
  }

  const segments: Segment[] = [];
  for (const [edge, cells] of [...chains.entries()].sort((a, b) => a[0] - b[0])) {
    const startLayer = layerOf.get(edges[edge]!.from)!;
    for (let k = 0; k + 1 < cells.length; k++) {
      segments.push({ edge, gap: startLayer + k + 1, fromCol: colOf(cells[k]!), toCol: colOf(cells[k + 1]!) });
    }
  }

  const layers = Array.from({ length: depth }, (_, layer) => nodes.map(n => n.id).filter(id => place[id]!.layer === layer)
    .sort((a, b) => place[a]!.col - place[b]!.col || index.get(a)! - index.get(b)!));

  // 5. Loops: the shortest span innermost; ties in the adapter's order.
  const loops = edges.map((edge, i) => ({ edge, i })).filter(({ edge }) => edge.back).map(({ edge, i }) => {
    const a = layerOf.get(edge.from)!, b = layerOf.get(edge.to)!;
    return { edge: i, fromLayer: Math.min(a, b), toLayer: Math.max(a, b) };
  }).sort((x, y) => (x.toLayer - x.fromLayer) - (y.toLayer - y.fromLayer) || x.edge - y.edge)
    .map((loop, lane) => ({ ...loop, lane }));

  // 7. Labels: one labelled forward edge arriving.
  const labelled: Record<string, number> = {};
  for (const node of nodes) {
    const arriving = forward.filter(edge => edge.to === node.id && (edge.label || edge.figure));
    if (arriving.length === 1) labelled[node.id] = arriving[0]!.i;
  }

  const cols = Math.max(1, ...Object.values(place).map(p => p.col + 1), ...passes.map(p => p.col + 1));
  return {
    layers, order: layers.flat(), place, passes, segments, loops, cols, labelled,
    narrow: layers.map((ids, layer) => ({ layer, ids, grouped: ids.length > 1 })),
  };
}
