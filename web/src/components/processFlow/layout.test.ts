/**
 * The layered layout, each step alone on small graphs whose answer is worked out by hand
 * here. The layout reads only ids and edges, never states or figures.
 */
import { describe, expect, it } from "vitest";
import { checkFlow, FlowRefused, layoutFlow, type LayoutEdge } from "./layout";

const ids = (...names: string[]) => names.map(id => ({ id }));
const e = (from: string, to: string, more: Partial<LayoutEdge> = {}): LayoutEdge => ({ from, to, ...more });

describe("checkFlow", () => {
  it("accepts a chain, and a loop marked as one", () => {
    expect(checkFlow(ids("a", "b"), [e("a", "b")])).toBeNull();
    expect(checkFlow(ids("a", "b"), [e("a", "b"), e("b", "a", { back: true })])).toBeNull();
  });

  it("refuses repeated ids, an edge to a missing node, and a cycle not marked as a loop", () => {
    expect(checkFlow(ids("a", "a"), [])).toMatch(/twice: a/);
    expect(checkFlow(ids("a"), [e("a", "b")])).toMatch(/names a step that is not in it: b/);
    expect(checkFlow(ids("a", "b", "c"), [e("a", "b"), e("b", "c"), e("c", "a")])).toMatch(/goes round in a loop/);
    expect(checkFlow(ids("a"), [e("a", "a")])).toMatch(/goes round in a loop/);
    expect(() => layoutFlow(ids("a", "b"), [e("a", "b"), e("b", "a")])).toThrow(FlowRefused);
  });

  it("refuses more than 40 nodes or 60 edges", () => {
    const many = Array.from({ length: 41 }, (_, n) => ({ id: `n${n}` }));
    expect(checkFlow(many, [])).toMatch(/too many steps/i);
    const forty = many.slice(0, 40);
    const edges = Array.from({ length: 61 }, (_, n) => e(`n${n % 39}`, "n39"));
    expect(checkFlow(forty, edges)).toMatch(/too many arrows/i);
  });
});

describe("layers", () => {
  it("puts each node at the longest path to it from a node with no incoming edge", () => {
    // a → b → c, and a → c: c is two layers down, not one.
    const layout = layoutFlow(ids("a", "b", "c"), [e("a", "b"), e("b", "c"), e("a", "c")]);
    expect(layout.layers).toEqual([["a"], ["b"], ["c"]]);
    expect(layout.order).toEqual(["a", "b", "c"]);
  });

  it("ignores loops when layering", () => {
    const layout = layoutFlow(ids("a", "b", "c"), [e("a", "b"), e("b", "c"), e("c", "a", { back: true })]);
    expect(layout.layers).toEqual([["a"], ["b"], ["c"]]);
  });
});

describe("long edges", () => {
  it("gives an edge over more than one layer a pass-through cell in each layer between", () => {
    // a → b → c → d, and a → d (edge 3): passes in layers 1 and 2, beside b and c.
    const layout = layoutFlow(ids("a", "b", "c", "d"), [e("a", "b"), e("b", "c"), e("c", "d"), e("a", "d")]);
    expect(layout.passes).toEqual([{ edge: 3, layer: 1, col: 1 }, { edge: 3, layer: 2, col: 1 }]);
    // Its pieces: a (0,0) → pass (1,1) → pass (2,1) → d (3,0).
    expect(layout.segments.filter(s => s.edge === 3)).toEqual([
      { edge: 3, gap: 1, fromCol: 0, toCol: 1 }, { edge: 3, gap: 2, fromCol: 1, toCol: 1 }, { edge: 3, gap: 3, fromCol: 1, toCol: 0 }]);
    expect(layout.cols).toBe(2);
  });
});

describe("order within a layer", () => {
  it("wants the median of the parents' columns and keeps the adapter's order on ties", () => {
    // Layer 1: x, y, z from a; layer 2: q from y and z (median of 1 and 2 is the lower, 1), p from x.
    const layout = layoutFlow(ids("a", "x", "y", "z", "q", "p"),
      [e("a", "x"), e("a", "y"), e("a", "z"), e("y", "q"), e("z", "q"), e("x", "p")]);
    expect(layout.layers).toEqual([["a"], ["x", "y", "z"], ["p", "q"]]);
    expect(layout.place.q).toEqual({ layer: 2, col: 1 });
    expect(layout.place.p).toEqual({ layer: 2, col: 0 });
  });

  it("takes the nearest free column to the right when the wanted one is taken", () => {
    const layout = layoutFlow(ids("a", "b", "c"), [e("a", "b"), e("a", "c")]);
    expect(layout.place.b).toEqual({ layer: 1, col: 0 });
    expect(layout.place.c).toEqual({ layer: 1, col: 1 });
    expect(layout.cols).toBe(2);
  });

  it("is deterministic: the same record draws the same way", () => {
    const nodes = ids("a", "b", "c", "d", "e");
    const edges = [e("a", "b"), e("a", "c"), e("b", "d"), e("c", "d"), e("a", "e"), e("d", "e")];
    expect(layoutFlow(nodes, edges)).toEqual(layoutFlow(structuredClone(nodes), structuredClone(edges)));
  });

  it("is append-stable: an agent run grown one round at a time never moves an earlier box", () => {
    // Each round: a model call, the tool it asked for, its result; the next round's call follows the result.
    const nodes: { id: string }[] = [{ id: "task" }];
    const edges: LayoutEdge[] = [];
    let previous = "task";
    let before: Record<string, { layer: number; col: number }> = {};
    for (let round = 1; round <= 10; round++) {
      const [call, tool, result] = [`call${round}`, `tool${round}`, `result${round}`];
      nodes.push({ id: call }, { id: tool }, { id: result });
      edges.push(e(previous, call), e(call, tool), e(tool, result));
      // A refused tool ends nothing, but a side box (the host's verdict) branches off it.
      if (round % 3 === 0) { nodes.push({ id: `verdict${round}` }); edges.push(e(tool, `verdict${round}`)); }
      const layout = layoutFlow(nodes, edges);
      for (const [id, place] of Object.entries(before)) expect(layout.place[id], `${id} after round ${round}`).toEqual(place);
      before = { ...layout.place };
      previous = result;
    }
    // Last, an end box reached from the first call by a long edge too (as a hit skips the
    // attempts): its pass-through cells come after every box in their layers.
    nodes.push({ id: "end" });
    edges.push(e(previous, "end"), e("call1", "end", { label: "stopped early" }));
    const layout = layoutFlow(nodes, edges);
    for (const [id, place] of Object.entries(before)) expect(layout.place[id], `${id} after the end`).toEqual(place);
    expect(layout.passes.filter(p => p.edge === edges.length - 1)).toHaveLength(layout.place.end!.layer - layout.place.call1!.layer - 1);
  });
});

describe("append-stability with branches", () => {
  it("a node appended beside an earlier edge's pass-through cell does not take its column (found in review)", () => {
    // n2 → n5 passes layer 2; n6, appended later into layer 2, used to be placed before that pass and move it, and n5 with it.
    const edges = ["n0>n1", "n0>n2", "n0>n3", "n0>n4", "n3>n4", "n4>n5", "n2>n5"].map(p => e(p.split(">")[0]!, p.split(">")[1]!));
    const before = layoutFlow(ids("n0", "n1", "n2", "n3", "n4", "n5"), edges);
    const after = layoutFlow(ids("n0", "n1", "n2", "n3", "n4", "n5", "n6"), [...edges, e("n2", "n6")]);
    for (const [id, place] of Object.entries(before.place)) expect(after.place[id]).toEqual(place);
    for (const pass of before.passes) expect(after.passes).toContainEqual(pass);
  });

  it("holds on 300 random graphs grown one node at a time, each with one or two edges from earlier nodes", () => {
    let seed = 7;
    const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
    for (let graph = 0; graph < 300; graph++) {
      const nodes = [{ id: "n0" }];
      const edges: LayoutEdge[] = [];
      let before = layoutFlow(nodes, edges);
      for (let k = 1; k < 14; k++) {
        nodes.push({ id: `n${k}` });
        for (const parent of new Set([Math.floor(random() * k), Math.floor(random() * k)].slice(0, 1 + Math.floor(random() * 2)))) {
          edges.push(e(`n${parent}`, `n${k}`));
        }
        const now = layoutFlow(nodes, edges);
        for (const [id, place] of Object.entries(before.place)) expect(now.place[id], `graph ${graph}, node ${id}`).toEqual(place);
        before = now;
      }
    }
  });
});

describe("loops", () => {
  it("draws each back edge in its own gutter lane, the shortest span innermost", () => {
    // b ← c spans one layer; a ← d spans three.
    const layout = layoutFlow(ids("a", "b", "c", "d"),
      [e("a", "b"), e("b", "c"), e("c", "d"), e("d", "a", { back: true, times: 2, label: "not approved" }), e("c", "b", { back: true })]);
    expect(layout.loops).toEqual([
      { edge: 4, fromLayer: 1, toLayer: 2, lane: 0 },
      { edge: 3, fromLayer: 0, toLayer: 3, lane: 1 },
    ]);
  });

  it("puts a lone loop beside its boxes when a wider row below leaves a column free in its rows", () => {
    // a → b → c, back from c to a; c fans out to x, y, z below, so the grid is three columns wide.
    const wide = layoutFlow(ids("a", "b", "c", "x", "y", "z"),
      [e("a", "b"), e("b", "c"), e("c", "a", { back: true }), e("c", "x"), e("c", "y"), e("c", "z")]);
    expect(wide.cols).toBe(3);
    expect(wide.loops).toEqual([{ edge: 2, fromLayer: 0, toLayer: 2, lane: 0, beside: 1 }]);
    // No column free in its rows (a chain one column wide): the gutter, as before.
    expect(layoutFlow(ids("a", "b"), [e("a", "b"), e("b", "a", { back: true })]).loops[0]!.beside).toBeUndefined();
    // Two loops keep their gutter lanes.
    expect(layoutFlow(ids("a", "b", "c", "x", "y"), [e("a", "b"), e("b", "c"), e("c", "a", { back: true }), e("b", "a", { back: true }),
      e("c", "x"), e("c", "y")]).loops.every(l => l.beside === undefined)).toBe(true);
  });
});

describe("narrow form", () => {
  it("groups every layer with more than one box", () => {
    const layout = layoutFlow(ids("a", "b", "c", "d"), [e("a", "b"), e("a", "c"), e("b", "d"), e("c", "d")]);
    expect(layout.narrow).toEqual([
      { layer: 0, ids: ["a"], grouped: false },
      { layer: 1, ids: ["b", "c"], grouped: true },
      { layer: 2, ids: ["d"], grouped: false },
    ]);
  });
});

describe("edge labels", () => {
  it("shows one label per receiving box, and none where several labelled edges arrive", () => {
    const layout = layoutFlow(ids("a", "b", "c", "t"),
      [e("a", "b", { label: "x" }), e("a", "c", { label: "y" }), e("b", "t", { label: "vote" }), e("c", "t", { label: "vote" })]);
    expect(layout.labelled).toEqual({ b: { edge: 0, col: 0 }, c: { edge: 1, col: 1 } });
  });

  it("puts the one labelled edge into a box that has others on that edge's own line, where its last piece starts", () => {
    // a → b → c, and a long edge a → c labelled "hit": its pass-through cell is in column 1, so its label is too.
    const layout = layoutFlow(ids("a", "b", "c"), [e("a", "b"), e("b", "c"), e("a", "c", { label: "hit" })]);
    expect(layout.passes).toEqual([{ edge: 2, layer: 1, col: 1 }]);
    expect(layout.labelled).toEqual({ c: { edge: 2, col: 1 } });
  });

  it("drops such a label where a box's own label already sits", () => {
    // d sits in column 1 of layer 2 with its own labelled edge; c's labelled long edge would start from column 1 too.
    const layout = layoutFlow(ids("a", "b", "c", "d"),
      [e("a", "b"), e("b", "c"), e("a", "c", { label: "hit" }), e("b", "d", { label: "own" })]);
    expect(layout.passes).toEqual([{ edge: 2, layer: 1, col: 1 }]);
    expect(layout.place.d).toEqual({ layer: 2, col: 1 });
    expect(layout.labelled.d).toEqual({ edge: 3, col: 1 });
    expect(layout.labelled.c).toBeUndefined();
  });
});
