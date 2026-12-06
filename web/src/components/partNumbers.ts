/**
 * How the parts of a model and the positions of tokens are numbered on every screen
 * (DESIGN.md, "Numbering the parts of a model"). Layers, blocks, attention heads,
 * neurons, token positions and the rows (windows) of a batch are written from 0: the
 * index the saved weights use (`blocks.0`) and the inspect routes take. Things counted
 * in order (lessons, steps of generation, replies, rules, pages) are not parts of a
 * model or its input and stay from 1.
 *
 * Screens write these numbers with this file (or print the index unchanged) and never
 * add 1 themselves; `partNumbers.sites.test.ts` finds a screen that does.
 */
import { formatCount } from "./format";

/** A layer, block, head, neuron, token position or batch row, written as its index: 0, 1, 1,499. */
export function partNumber(index: number): string {
  return formatCount(index);
}

/** The positions of `count` tokens as a range from 0: "0–2"; "0" for a single token. */
export function positionRange(count: number): string {
  return count <= 1 ? "0" : `0–${formatCount(count - 1)}`;
}

/** The place of the item at `index` in a list counted from 1: lesson, step of generation, reply. */
export function countNumber(index: number): string {
  return formatCount(index + 1);
}

/**
 * A part's name as the training loop saved it in a run's step rows, shown numbered from 0.
 * `layer_gradient_norms` (`server/modellab/training/loop.py`) writes "block 1" for
 * `blocks.0`, in every run old and new; the saved rows are left as they are and the
 * number is converted here. Other names ("embeddings", "output") pass through.
 */
export function savedPartLabel(label: string): string {
  const block = /^block (\d+)$/.exec(label);
  return block ? `block ${partNumber(Number(block[1]) - 1)}` : label;
}
