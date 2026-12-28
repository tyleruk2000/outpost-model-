/**
 * Section 4 of "Swap one activation": the clean run, the corrupted run and the corrupted run
 * with one patch, as three lanes of the shared process flow (`components/processFlow/`).
 *
 * Every box is one operation of the forward pass in the order `server/modellab/model/gpt.py`
 * runs it (`GPT.forward`, `Block.forward`): the tokens, the embeddings, for each block its
 * attention, the add (or, with the residual connections off, the replacement), its MLP and
 * the second add, the final norm, the scores. Which boxes there are comes from the saved
 * step's architecture in the server's record, never from words: a model without MLPs has no
 * MLP box. The ids are the microscope's architecture map's where it has one
 * (`microscope/architecture/architectureModel.ts`: `input`, `embedding`,
 * `block-<i>-attention`, `block-<i>-feed-forward`, `output`). Heads are not boxes: drawing
 * them across three lanes needs about 20 columns (the component's known limit), so the chosen
 * head is named in the box's tag, the across-arrow and the detail.
 *
 * The figures are the record's: each lane's margin and top token from the check (`margins`,
 * `top`), the patched lane's margin, restored share and flip from the chosen cell of the map.
 * Before a map, the patched lane is the plan of what will run, its boxes not started.
 */
import type { Figure, FlowAcross, FlowEdge, FlowLane, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { SavedArchitecture } from "../microscope";
import type { CheckReply, MapResult } from "./interventionsApi";
import { positionName, signed, three } from "./sentences";

export type MapKind = "resid" | "outputs" | "heads" | "head_by_position";

/** One cell of one map: the place a vector is copied. */
export interface Site {
  map: MapKind;
  row: number;
  col: number;
}

interface Place {
  /** The box the patch replaces the output of. */
  box: string;
  /** The head, for a head's patch. */
  head: number | null;
  /** "the residual stream after block 0", "head 1 of block 0". */
  words: string;
  /** The position, or null for a head patched at every position. */
  position: number | null;
  /** How many numbers are copied at each position. */
  width: number;
}

const blockOutput = (layer: number, a: SavedArchitecture) => a.use_mlp ? `block-${layer}-add-mlp` : `block-${layer}-add-attn`;

/** Where a cell's patch goes, from the map's own row and column; null for a cell not on the map. */
export function placeOf(site: Site, result: MapResult): Place | null {
  const a = result.architecture;
  const maps = result.maps;
  if (site.map === "resid") {
    if (site.row < 0 || site.row > a.n_layer || site.col < 0 || site.col >= maps.resid.columns.length) return null;
    return { box: site.row === 0 ? "embedding" : blockOutput(site.row - 1, a), head: null,
      words: `the residual stream ${maps.resid.rows[site.row] ?? `after layer ${site.row}`}`, position: site.col, width: a.n_embd };
  }
  if (site.map === "outputs") {
    const match = /^(attention|MLP), block (\d+)$/.exec(maps.outputs.rows[site.row] ?? "");
    if (!match || site.col < 0 || site.col >= maps.outputs.columns.length) return null;
    const layer = Number(match[2]);
    const attention = match[1] === "attention";
    return { box: `block-${layer}-${attention ? "attention" : "feed-forward"}`, head: null,
      words: `the ${attention ? "attention" : "MLP"} output of block ${layer}`, position: site.col, width: a.n_embd };
  }
  if (site.map === "heads") {
    if (site.row < 0 || site.row >= a.n_layer || site.col < 0 || site.col >= a.n_head) return null;
    return { box: `block-${site.row}-attention`, head: site.col, words: `head ${site.col} of block ${site.row}`, position: null, width: a.head_size };
  }
  const row = maps.head_by_position[site.row];
  if (!row || site.col < 0 || site.col >= row.restored.length) return null;
  return { box: `block-${row.layer}-attention`, head: row.head, words: `head ${row.head} of block ${row.layer}`, position: site.col, width: a.head_size };
}

/** The words on the replaced box: the head, if one, and the position (at most two, the component's limit). */
function placeTags(place: Place): string[] {
  return [...(place.head === null ? [] : [`head ${place.head}`]), place.position === null ? "every position" : `position ${place.position}`];
}

/** The chosen cell's patched run: its raw margin, restored share and whether its top token is the clean answer. */
export function patchedRun(site: Site, result: MapResult): { margin: number; restored: number; flip: boolean } | null {
  const maps = result.maps;
  if (site.map === "head_by_position") {
    const row = maps.head_by_position[site.row];
    if (!row || row.margins[site.col] === undefined) return null;
    return { margin: row.margins[site.col]!, restored: row.restored[site.col]!, flip: row.flips[site.col]! };
  }
  const table = maps[site.map];
  const margin = table.margins[site.row]?.[site.col];
  if (margin === undefined) return null;
  return { margin, restored: table.restored[site.row]![site.col]!, flip: table.flips[site.row]![site.col]! };
}

/** The forward pass's boxes for this architecture, in the order `gpt.py` runs them. */
export function passBoxes(a: SavedArchitecture): Pick<FlowNode, "id" | "label" | "kind">[] {
  const join = a.use_residual ? "add" : "replace";
  const boxes: Pick<FlowNode, "id" | "label" | "kind">[] = [
    { id: "input", label: "Tokens", kind: "data" },
    { id: "embedding", label: a.use_position ? "Embeddings, token and position" : "Embeddings, token only", kind: "model" },
  ];
  for (let layer = 0; layer < a.n_layer; layer++) {
    boxes.push({ id: `block-${layer}-attention`, label: `Block ${layer} attention`, kind: "model" });
    boxes.push({ id: `block-${layer}-add-attn`, label: `Block ${layer} ${join}`, kind: "code" });
    if (a.use_mlp) {
      boxes.push({ id: `block-${layer}-feed-forward`, label: `Block ${layer} MLP`, kind: "model" });
      boxes.push({ id: `block-${layer}-add-mlp`, label: `Block ${layer} ${join}`, kind: "code" });
    }
  }
  if (a.use_layer_norm) boxes.push({ id: "final-norm", label: "Final norm", kind: "model" });
  boxes.push({ id: "output", label: "Scores", kind: "model" });
  return boxes;
}

function chain(nodes: FlowNode[], taken: boolean | null): FlowEdge[] {
  return nodes.slice(1).map((node, index) => ({ from: nodes[index]!.id, to: node.id, taken }));
}

const quoted = (piece: string | undefined) => `“${piece ?? "?"}”`;

function scores(margin: number | null, top: Figure | null, answers: string[]): Figure[] {
  return [
    { label: `margin, ${quoted(answers[0])} minus ${quoted(answers[1])}`, value: margin, unit: "score", basis: "measured" },
    ...(top ? [top] : []),
  ];
}

export interface ThreeRuns {
  lanes: FlowLane[];
  across: FlowAcross[];
  /** The text alternative: every lane's margin and top token, and the patch, in words. */
  summary: string;
}

/**
 * The three lanes from a usable check and, once a map is drawn, its chosen cell. `source`
 * names the record the boxes come from.
 */
export function threeRunsFlow(check: CheckReply, map: { result: MapResult; site: Site } | null, source: string): ThreeRuns | null {
  if (!check.usable || !check.margins || !check.answers) return null;
  const a = check.architecture;
  const answers = check.answers.pieces;
  const tokens = check.prompts.clean.ids.length;
  const boxes = passBoxes(a);
  const top = (piece: string | undefined): Figure => ({ label: "top token", value: null, text: quoted(piece), unit: "count", basis: "measured" });
  const plain = (scoreFigures: Figure[], state: FlowNode["state"]): FlowNode[] => boxes.map(box => ({
    ...box, state,
    ...(box.id === "input" ? { figures: [{ label: "tokens", value: tokens, unit: "tokens", basis: "measured" } satisfies Figure] } : {}),
    ...(box.id === "output" ? { figures: scoreFigures } : {}),
  }));
  const record = (nodes: FlowNode[], mode: FlowRecord["mode"], note?: string): FlowRecord =>
    ({ mode, source: /[.!?]$/.test(source) ? source : `${source}.`, nodes, edges: chain(nodes, mode === "plan" ? null : true), ...(note ? { note } : {}) });

  const clean = plain(scores(check.margins.clean, top(check.top?.[0]), answers), "done");
  const corrupted = plain(scores(check.margins.corrupted, top(check.top?.[1]), answers), "done");
  const words = [`Clean run: margin ${signed(check.margins.clean)}, top token ${quoted(check.top?.[0])}.`,
    `Corrupted run: margin ${signed(check.margins.corrupted)}, top token ${quoted(check.top?.[1])}.`];

  const place = map ? placeOf(map.site, map.result) : null;
  const patched = map && place ? patchedRun(map.site, map.result) : null;
  if (!map || !place || !patched) {
    const plan = plain(scores(null, null, answers), "not_started");
    words.push("Corrupted run with one patch: not run yet. Patch every place, then choose a cell of a map.");
    return { lanes: [{ title: "Clean", record: record(clean, "recorded") }, { title: "Corrupted", record: record(corrupted, "recorded") },
      { title: "Corrupted with one patch", record: record(plan, "plan", "Nothing patched yet: these are the steps a patched run takes.") }],
    across: [], summary: words.join(" ") };
  }

  const at = boxes.findIndex(box => box.id === place.box);
  const where = place.position === null ? `${place.words}, at every position`
    : `${place.words}, ${positionName(place.position, check.prompts.corrupted?.pieces ?? check.prompts.clean.pieces)}`;
  const flipWords = patched.flip ? "its top token is the clean answer" : "its top token is not the clean answer";
  clean[at] = { ...clean[at]!, highlight: "copied from here" };
  const patchedNodes = plain(scores(patched.margin, null, answers), "done").map((node, index) => index < at
    ? { ...node, tags: ["same as corrupted"] }
    : index === at
      ? { ...node, highlight: "replaced here", tags: placeTags(place) }
      : { ...node, tags: ["recomputed"],
        ...(node.id === "output" ? { figures: [...(node.figures ?? []), { label: "restored share", value: null, text: three(patched.restored), unit: "score", basis: "worked_out" } satisfies Figure],
          marks: [patched.flip ? "top token is the clean answer" : "top token is not the clean answer"] } : {}) });
  const size = place.position === null
    ? `${place.width} numbers at each of ${tokens} positions, ${place.words}`
    : `one vector of ${place.width} numbers, ${where}`;
  words.push(`Patched at ${where}: margin ${signed(patched.margin)}, restored share ${three(patched.restored)}, ${flipWords}.`);
  const changed = check.prompts.changed ?? [];
  if (a.use_causal_mask && place.position !== null && changed.length && place.position < Math.min(...changed)) {
    words.push(`Position ${place.position} comes before the first changed position, and the model reads only earlier tokens, so at this position the three runs are the same.`);
  }
  return {
    lanes: [{ title: "Clean", record: record(clean, "recorded") }, { title: "Corrupted", record: record(corrupted, "recorded") },
      { title: "Corrupted with one patch", record: record(patchedNodes, "recorded") }],
    across: [{ fromLane: 0, from: place.box, toLane: 2, to: place.box, label: size }],
    summary: words.join(" "),
  };
}
