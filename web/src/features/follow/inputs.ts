import { readTargets, type TargetData, type TargetSelection } from "../microscope/targets/targetsApi";
import type { MicroscopeSelection } from "../microscope/selection";

/** Join verified display pages before using an input for any calculation. */
export async function readLessonInputs(source: MicroscopeSelection, selection: TargetSelection,
  signal: AbortSignal, confirmPrivate = false): Promise<TargetData> {
  const first = await readTargets(source, selection, signal, confirmPrivate);
  if (selection.mode !== "next_batch" || first.next_batch.status !== "reproduced") return first;
  const width = first.saved_shape[1];
  if (selection.column !== 0 || width > 64) throw new Error("Follow one example supports complete training rows up to 64 tokens. Choose a shorter saved window or use the Model microscope for this model.");
  if (first.shown_shape[1] === width) return first;
  const rows = first.rows.map(row => ({ ...row, inputs: [...row.inputs], targets: [...row.targets], pieces: [...row.pieces] }));
  const positions = [...first.mask.positions], visible = [...first.mask.visible_counts];
  let column = first.shown_shape[1];
  while (column < width) {
    const page = await readTargets(source, { ...selection, column }, signal, confirmPrivate);
    if (page.next_batch.status !== "reproduced" || page.tokeniser.sha256 !== first.tokeniser.sha256 ||
        page.dataset?.stream_ids_sha256 !== first.dataset?.stream_ids_sha256 ||
        page.dataset?.current_fingerprint !== first.dataset?.current_fingerprint ||
        page.saved_shape[1] !== width || page.rows.length !== rows.length || !page.shown_shape[1] ||
        page.mask.enabled !== first.mask.enabled) throw new Error("The training source changed while its pages were read. Open the example again.");
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i]!, next = page.rows[i]!;
      if (next.column !== column || next.batch_row !== row.batch_row || next.stream_start !== row.stream_start ||
          row.targets.at(-1) !== next.inputs[0]) throw new Error("The training pages do not form the same verified input row.");
      row.inputs.push(...next.inputs); row.targets.push(...next.targets);
      row.pieces.pop(); row.pieces.push(...next.pieces);
    }
    positions.push(...page.mask.positions); visible.push(...page.mask.visible_counts);
    column += page.shown_shape[1];
  }
  if (rows.some(row => row.inputs.length !== width)) throw new Error("The complete training row was not available.");
  return { ...first, shown_shape: [rows.length, width], rows: rows.map(row => ({ ...row,
    ids: [...row.inputs, row.targets.at(-1)!],
    decoded_text: first.tokeniser.type === "bpe" && row.pieces.every(piece => piece.bytes_hex !== null)
      ? new TextDecoder().decode(Uint8Array.from(row.pieces.flatMap(piece =>
        piece.bytes_hex!.replace(/\s/g, "").match(/../g)?.map(byte => parseInt(byte, 16)) ?? [])))
      : row.pieces.map(piece => piece.text).join(""),
  })), mask: { ...first.mask, positions, visible_counts: visible,
    cells: visible.map(count => positions.map(position => !first.mask.enabled || position < count)) } };
}
