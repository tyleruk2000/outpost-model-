import { expect, it } from "vitest";
import { compareRecords, firstInputChange, verifiedSearch, sampleNotes, sameSearchPolicy, digitEvidence } from "./evidence";
import { search, snapshot, preview } from "../testEvidence";
import type { PromptArm, SearchReceipt, Snapshot } from "../types";

const base = snapshot as unknown as Snapshot;
function edition(entries: [string, string][], id: string): Snapshot {
  return { ...base, id, dataset: { ...base.dataset, sources: entries.map(([label]) => ({
    label, kind: "text", archive_name: null, archive_path: null, portable_import: false })) },
    records: entries.map(([document, text], i) => ({ ...base.records[0]!, id: id + i, document, text,
      origin: "prepared_document", source_index: i, digest: text })) };
}
it("matches stable named records across fresh ids and leaves renames and ambiguous names unpaired", () => {
  const old = edition([["Falcon","3"], ["Garden","owl"], ["Spare","cord"], ["Log","a"], ["Log","b"]], "old");
  const next = edition([["Falcon","5"], ["Garden","owl"], ["Cable","cord"], ["Log","b"]], "new");
  expect(compareRecords(old, next).map(row => row.status).sort()).toEqual(
    ["changed", "unchanged", "removed", "added", "removed", "removed", "added"].sort());
  expect(sampleNotes("removed").some(note => note.text.includes("Falcon"))).toBe(false);
});
it("refuses a search associated with a different source digest or question", () => {
  const item = search as unknown as SearchReceipt;
  expect(() => verifiedSearch(base, item, "some other question")).toThrow();
  expect(() => verifiedSearch({...base, digest: "wrong"}, item, item.question)).toThrow();
});
it("reports identical effective inputs even when different assembled digits became unknown", () => {
  const original = { ...preview.arms[0], ids: [9,0], first_window_decoded_input: "A�" } as unknown as PromptArm;
  expect(firstInputChange(original, {...original, text:"A5"})).toMatch(/identical/);
  expect(firstInputChange(original, {...original, ids: undefined} as unknown as PromptArm)).toMatch(/unavailable/);
});

it("locates a Falcon digit in its own passage, even after multibyte instructions", () => {
  const arm = preview.arms[0] as unknown as PromptArm;
  const prefix = "🪶[1] ";
  const text = prefix + "Falcon has 5 servers.";
  const start = new TextEncoder().encode(prefix + "Falcon has ").length;
  const current: PromptArm = {...arm, text, segments:[{kind:"passage", start:1,end:Array.from(text).length,chunk_id:"r"}],
    ids:[91], pieces:[{kind:"unknown", text:"�", id:91, byte_start:start,byte_end:start+1}]};
  expect(digitEvidence(current,{id:"r",text:"Falcon has 5 servers."})).toMatch(/5 became an unknown token/);
  expect(digitEvidence({...current,pieces:current.pieces!.map(p=>({...p,kind:"piece"}))},{id:"r",text:"Falcon has 5 servers."})).toMatch(/5 is represented.*91/);
  expect(digitEvidence(current,{id:"other",text:"Falcon has 5 servers."})).toMatch(/omitted/);
});

it("checks the retrieval algorithm and chunk policy when reopening records from different runs", () => {
  const a = {...search,top_k:2} as unknown as SearchReceipt;
  const k = {...search.retrieval,kind:"bm25" as const};
  expect(sameSearchPolicy(base,a,base,{...a,retrieval:{...k, average_chunk_length:30}})).toBe(true);
  expect(sameSearchPolicy(base,a,base,{...a,retrieval:{...k, b:0.5}})).toBe(false);
  expect(sameSearchPolicy(base,a,{...base,recipe:{size:48,overlap:8}},a)).toBe(false);
});
