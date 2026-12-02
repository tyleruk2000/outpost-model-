import original from "../../../../../examples/changed_note/original/Falcon.txt?raw";
import revised from "../../../../../examples/changed_note/revised/Falcon.txt?raw";
import garden from "../../../../../examples/changed_note/Garden.txt?raw";
import type { Model, PromptArm, PromptRequest, SearchReceipt, Snapshot, SourceCopy, SourceRecord } from "../types";

export const question = "How many servers does Falcon have?";
export const recipe = { size: 600, overlap: 80 };
export const topK = 2;
export const generation = { max_new_tokens: 8, temperature: 0, seed: 0, top_k: null, num_ctx: 4096 };
export type Edition = "original" | "revised" | "removed";
export function sampleNotes(edition: Edition) {
  const notes = [{ type: "text" as const, title: "Garden.txt", text: garden }];
  if (edition !== "removed") notes.unshift({ type: "text", title: "Falcon.txt", text: edition === "original" ? original : revised });
  return notes;
}
export function verifiedSearch(snapshot: Snapshot, search: SearchReceipt, asked: string) {
  if (search.snapshot_id !== snapshot.id || search.snapshot_digest !== snapshot.digest || search.question !== asked ||
      search.retrieval.kind !== "bm25" || search.top_k !== topK) {
    throw new Error("The saved search belongs to a different snapshot, question or search setup.");
  }
  return search;
}

export function sameSearchPolicy(before: Snapshot, first: SearchReceipt, after: Snapshot, next: SearchReceipt) {
  const a = first.retrieval, b = next.retrieval;
  // Average passage length is measured from each edition and can legitimately change.
  return before.recipe.size === after.recipe.size && before.recipe.overlap === after.recipe.overlap &&
    a.kind === "bm25" && b.kind === "bm25" && first.top_k === next.top_k &&
    a.normalisation_version === b.normalisation_version && a.k1 === b.k1 && a.b === b.b;
}

export function promptRequest(search: SearchReceipt, model: Model, consent: boolean): PromptRequest {
  return { search_id: search.id, selected_chunk_ids: search.selected_chunk_ids, model, generation,
    window_policy: "require_fit", mode: search.selected_chunk_ids.length ? "with_without" : "model_only", confirm_private: consent };
}

type Difference = { status: "added" | "removed" | "changed" | "unchanged"; before?: SourceRecord; after?: SourceRecord };
function groupedRecords(snapshot: Snapshot) {
  const groups = new Map<string, SourceRecord[]>();
  for (const row of snapshot.records) {
    const source = row.source_index === null ? undefined : snapshot.dataset.sources[row.source_index];
    // A copied source name plus its document/member and split can survive reimport.
    // Flattened text and duplicated names have no trustworthy cross-edition identity.
    const key = source && row.origin === "prepared_document" && (source.label || source.archive_path) ?
      JSON.stringify([source.kind, source.archive_path ?? source.label, row.document, row.split]) :
      JSON.stringify([snapshot.id, row.id]);
    const group = groups.get(key) ?? [];
    group.push(row);
    groups.set(key, group);
  }
  return groups;
}

export function compareRecords(before: Snapshot, after: Snapshot): Difference[] {
  const left = groupedRecords(before), right = groupedRecords(after);
  const rows: Difference[] = [];
  for (const key of new Set([...left.keys(), ...right.keys()])) {
    const a = left.get(key) ?? [], b = right.get(key) ?? [];
    if (a.length === 1 && b.length === 1) {
      rows.push({ status: a[0]!.digest === b[0]!.digest ? "unchanged" : "changed", before: a[0]!, after: b[0]! });
    } else {
      for (const record of a) rows.push({ status: "removed", before: record });
      for (const record of b) rows.push({ status: "added", after: record });
    }
  }
  return rows;
}

export function firstInputChange(before?: PromptArm, after?: PromptArm) {
  if (!before?.ids || !after?.ids) return "The exact token comparison is unavailable for these inputs.";
  const left = before.ids.slice(before.context.omitted_input_tokens ?? 0);
  const right = after.ids.slice(after.context.omitted_input_tokens ?? 0);
  if (left.length === right.length && left.every((id, i) => id === right[i])) {
    return "The first model inputs have identical token IDs. These two inputs give the model exactly the same starting pieces.";
  }
  return "The first model inputs have different token IDs. Read the decoded windows to see which words and digits reached the model.";
}

/** Read the source digit's UTF-8 span in this recorded passage, including unknown pieces. */
export function digitEvidence(arm: PromptArm, source: SourceCopy): string | null {
  const fact = /Falcon has ([35]) servers\./.exec(source.text);
  if (!fact) return null;
  const segment = arm.segments.find(part => part.chunk_id === source.id && part.kind === "passage");
  if (!segment) return "The selected Falcon passage was omitted from the assembled input.";
  const digit = fact[1]!;
  if (!arm.pieces || !arm.ids) return `The prepared passage says ${digit}. The provider's token IDs are unavailable.`;
  const characters = Array.from(arm.text);
  const passage = characters.slice(segment.start, segment.end).join("");
  const start = passage.indexOf(fact[0]);
  if (start < 0) return "The saved passage segment does not contain the selected fact.";
  const prefix = characters.slice(0, segment.start).join("") + passage.slice(0, start) + "Falcon has ";
  const byte = new TextEncoder().encode(prefix).length;
  const index = arm.pieces.findIndex(piece => piece.byte_start <= byte && byte < piece.byte_end);
  const piece = arm.pieces[index];
  if (!piece || arm.ids[index] !== piece.id) return "The saved digit-to-token mapping is unavailable.";
  if (index < (arm.context.omitted_input_tokens ?? 0)) return `The digit ${digit} was outside the model’s first window.`;
  return piece.kind === "unknown" ? `The digit ${digit} became an unknown token (ID ${piece.id}) in the model’s first window.` :
    `The digit ${digit} is represented by token ID ${piece.id} in the model’s first window.`;
}
