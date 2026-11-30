/**
 * What is switched off, as the address writes it: `off=h0.1,m2,b3&mode=mean`.
 *
 * - `h<layer>.<head>`: one attention head;
 * - `m<layer>`: one layer's MLP;
 * - `b<layer>`: a whole block (the server switches off its heads, its attention bias
 *   and its MLP, `inspect/service.py` `switch_off`).
 *
 * Layers and heads count from 0, as the server's do; the screen names them from 1.
 * Everything here is pure: parsing, writing, toggling, and checking against a model.
 */

import type { AblationEcho, AblationMode, AblationRequest, AppliedComponent, ArchInfo, SwitchedOff } from "../../api/types";

const KIND_ORDER: Record<SwitchedOff["kind"], number> = { block: 0, head: 1, mlp: 2 };

function same(a: SwitchedOff, b: SwitchedOff): boolean {
  return a.kind === b.kind && a.layer === b.layer && (a.kind !== "head" || b.kind !== "head" || a.head === b.head);
}

function compare(a: SwitchedOff, b: SwitchedOff): number {
  if (a.layer !== b.layer) return a.layer - b.layer;
  if (a.kind !== b.kind) return KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
  return a.kind === "head" && b.kind === "head" ? a.head - b.head : 0;
}

/**
 * Each part once, in model order: by layer, then the whole block, its heads, its MLP.
 * A block holds its own heads and MLP, so those are left out where their block is off.
 */
function tidy(parts: SwitchedOff[]): SwitchedOff[] {
  const blocks = new Set(parts.filter((part) => part.kind === "block").map((part) => part.layer));
  const kept: SwitchedOff[] = [];
  for (const part of [...parts].sort(compare)) {
    if (part.kind !== "block" && blocks.has(part.layer)) continue;
    if (!kept.some((one) => same(one, part))) kept.push(part);
  }
  return kept;
}

/** The parts the address names (`parts`), and the entries it could not read (`unreadable`), as written. */
export function readOff(value: string | null): { parts: SwitchedOff[]; unreadable: string[] } {
  const parts: SwitchedOff[] = [];
  const unreadable: string[] = [];
  if (!value) return { parts, unreadable };
  for (const entry of value.split(",")) {
    const head = /^h(\d+)\.(\d+)$/.exec(entry);
    const layer = /^([mb])(\d+)$/.exec(entry);
    if (head) parts.push({ kind: "head", layer: Number(head[1]), head: Number(head[2]) });
    else if (layer) parts.push({ kind: layer[1] === "m" ? "mlp" : "block", layer: Number(layer[2]) });
    else unreadable.push(entry);
  }
  return { parts: tidy(parts), unreadable };
}

/** The parts the address names; anything it cannot read is left out (`readOff` says what). */
export function parseOff(value: string | null): SwitchedOff[] {
  return readOff(value).parts;
}

/** The parts as the address writes them, in model order; "" for none. */
export function formatOff(parts: SwitchedOff[]): string {
  return tidy(parts)
    .map((part) => (part.kind === "head" ? `h${part.layer}.${part.head}` : `${part.kind === "mlp" ? "m" : "b"}${part.layer}`))
    .join(",");
}

/** The address's mode: "mean" when it says so, else "zero" (the default, left out of the address). */
export function parseMode(value: string | null): AblationMode {
  return value === "mean" ? "mean" : "zero";
}

/** Whether `part` is selected to switch off, on its own or as part of its whole block. */
export function isOff(parts: SwitchedOff[], part: SwitchedOff): boolean {
  return parts.some((one) => same(one, part) || (one.kind === "block" && one.layer === part.layer));
}

/**
 * `parts` with `part` switched off if it was on, or back on if it was off on its own.
 * Switching a whole block off takes that layer's single heads and MLP out of the list,
 * since the block holds them.
 */
export function toggle(parts: SwitchedOff[], part: SwitchedOff): SwitchedOff[] {
  if (parts.some((one) => same(one, part))) return tidy(parts.filter((one) => !same(one, part)));
  if (part.kind === "block") return tidy([...parts.filter((one) => one.layer !== part.layer), part]);
  return tidy([...parts, part]);
}

/** The parts this model has (`kept`), and those it has not (`dropped`): a layer or head past its own, or an MLP it was built without. */
export function fitOff(parts: SwitchedOff[], arch: Pick<ArchInfo, "n_layer" | "n_head" | "has_mlp">): { kept: SwitchedOff[]; dropped: SwitchedOff[] } {
  const kept: SwitchedOff[] = [];
  const dropped: SwitchedOff[] = [];
  for (const part of parts) {
    const fits = part.layer < arch.n_layer && (part.kind !== "head" || part.head < arch.n_head) && (part.kind !== "mlp" || arch.has_mlp !== false);
    (fits ? kept : dropped).push(part);
  }
  return { kept, dropped };
}

/** The request's ablation; null when nothing is switched off, so the whole model answers. */
export function toRequest(parts: SwitchedOff[], mode: AblationMode): AblationRequest | null {
  if (parts.length === 0) return null;
  return { components: tidy(parts), mode };
}

/** A part as the screen names it, counting from 1: "Layer 1, head 2", "Layer 2 MLP", "Block 3". */
export function partName(part: SwitchedOff | AppliedComponent): string {
  switch (part.kind) {
    case "head":
      return `Layer ${part.layer + 1}, head ${(part.head ?? 0) + 1}`;
    case "mlp":
      return `Layer ${part.layer + 1} MLP`;
    case "attn_bias":
      return `Layer ${part.layer + 1} attention bias`;
    case "block":
      return `Block ${part.layer + 1}`;
  }
}

/** Names in a sentence: "a", "a and b", "a, b and c". */
export function listed(names: string[]): string {
  return names.length <= 1 ? (names[0] ?? "") : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** Parts counted by kind: "4 heads, 1 attention bias and 1 MLP". */
export function countApplied(components: AppliedComponent[]): string {
  const count = (kind: AppliedComponent["kind"]) => components.filter((one) => one.kind === kind).length;
  const said: string[] = [];
  const heads = count("head");
  const biases = count("attn_bias");
  const mlps = count("mlp");
  if (heads) said.push(`${heads} ${heads === 1 ? "head" : "heads"}`);
  if (biases) said.push(`${biases} ${biases === 1 ? "attention bias" : "attention biases"}`);
  if (mlps) said.push(`${mlps} ${mlps === 1 ? "MLP" : "MLPs"}`);
  return said.length === 0 ? "nothing" : listed(said);
}

/**
 * What the server's echo really changed. In "mean" mode an attention bias is replaced
 * by its own average, which is itself (`edits.py` `edit_attn_bias` leaves it as it is
 * unless the mode is "zero"), so it is `unchanged` though the echo names it; every
 * other part is `changed`.
 */
export function appliedEffect(echo: AblationEcho): { changed: AppliedComponent[]; unchanged: AppliedComponent[] } {
  const keeps = (part: AppliedComponent) => echo.mode === "mean" && part.kind === "attn_bias";
  return { changed: echo.components.filter((part) => !keeps(part)), unchanged: echo.components.filter(keeps) };
}

/** The most parts one request may name (`inspect/service.py` `MAX_SWITCHED_OFF`, before blocks are expanded). */
export const MAX_SWITCHED_OFF = 200;

/** What is switched off, resolved against a model: the parts it has, the request, and a note for anything left out. */
export interface ResolvedOff {
  off: SwitchedOff[];
  ablation: AblationRequest | null;
  /** In sentences, what the address asked for that is not sent. */
  notes: string[];
}

/**
 * The address's `off` and `mode` against `arch`: only parts the model has, nothing for
 * a model that cannot switch parts off (`switching` false), and nothing sent when
 * more parts are named than one request may carry.
 */
export function resolveOff(value: string | null, mode: AblationMode, arch: Pick<ArchInfo, "n_layer" | "n_head" | "has_mlp"> | undefined, switching: boolean): ResolvedOff {
  if (!arch || !switching) return { off: [], ablation: null, notes: [] };
  const { parts, unreadable } = readOff(value);
  const { kept, dropped } = fitOff(parts, arch);
  const notes: string[] = [];
  if (dropped.length) notes.push(`This model has no ${listed(dropped.map(partName))}: ${dropped.length === 1 ? "it is" : "they are"} left out.`);
  if (unreadable.length) notes.push(`The address names ${listed(unreadable.map((entry) => `"${entry}"`))}, which ${unreadable.length === 1 ? "is not a part" : "are not parts"}: left out.`);
  if (kept.length > MAX_SWITCHED_OFF) {
    notes.push(`${kept.length} parts are chosen, and the server takes at most ${MAX_SWITCHED_OFF} at once, so nothing is switched off. Switch off whole blocks instead of their heads one by one.`);
    return { off: kept, ablation: null, notes };
  }
  return { off: kept, ablation: toRequest(kept, mode), notes };
}
