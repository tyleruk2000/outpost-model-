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

import type { AblationMode, AblationRequest, AppliedComponent, ArchInfo, SwitchedOff } from "../../api/types";

const KIND_ORDER: Record<SwitchedOff["kind"], number> = { block: 0, head: 1, mlp: 2 };

function same(a: SwitchedOff, b: SwitchedOff): boolean {
  return a.kind === b.kind && a.layer === b.layer && (a.kind !== "head" || b.kind !== "head" || a.head === b.head);
}

function compare(a: SwitchedOff, b: SwitchedOff): number {
  if (a.layer !== b.layer) return a.layer - b.layer;
  if (a.kind !== b.kind) return KIND_ORDER[a.kind] - KIND_ORDER[b.kind];
  return a.kind === "head" && b.kind === "head" ? a.head - b.head : 0;
}

/** Each part once, in model order: by layer, then the whole block, its heads, its MLP. */
function tidy(parts: SwitchedOff[]): SwitchedOff[] {
  const kept: SwitchedOff[] = [];
  for (const part of [...parts].sort(compare)) if (!kept.some((one) => same(one, part))) kept.push(part);
  return kept;
}

/** The parts the address names; anything it cannot read is left out. */
export function parseOff(value: string | null): SwitchedOff[] {
  if (!value) return [];
  const parts: SwitchedOff[] = [];
  for (const entry of value.split(",")) {
    const head = /^h(\d+)\.(\d+)$/.exec(entry);
    if (head) parts.push({ kind: "head", layer: Number(head[1]), head: Number(head[2]) });
    const layer = /^([mb])(\d+)$/.exec(entry);
    if (layer) parts.push({ kind: layer[1] === "m" ? "mlp" : "block", layer: Number(layer[2]) });
  }
  return tidy(parts);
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

/** Whether `part` is switched off, on its own or because its whole block is. */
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

/** What the server switched off, counted by kind: "4 heads, 1 attention bias and 1 MLP". */
export function countApplied(components: AppliedComponent[]): string {
  const count = (kind: AppliedComponent["kind"]) => components.filter((one) => one.kind === kind).length;
  const said: string[] = [];
  const heads = count("head");
  const biases = count("attn_bias");
  const mlps = count("mlp");
  if (heads) said.push(`${heads} ${heads === 1 ? "head" : "heads"}`);
  if (biases) said.push(`${biases} ${biases === 1 ? "attention bias" : "attention biases"}`);
  if (mlps) said.push(`${mlps} ${mlps === 1 ? "MLP" : "MLPs"}`);
  if (said.length <= 1) return said[0] ?? "nothing";
  return `${said.slice(0, -1).join(", ")} and ${said[said.length - 1]}`;
}
