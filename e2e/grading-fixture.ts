/** A private corpus made from authored notes, for the browser grading view. */

import { mkdir, mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { expect, type APIRequestContext } from "@playwright/test";
import type { Summary } from "../web/src/features/embeddings/api";

export const gradingApi = "/api/embeddings/bundles";
export const gradingNotes = {
  prime: "Open the bleed valve, fill the brass pump housing with water and close it again.",
  lantern: "The red lantern on the mast is lit at dusk by the duty keeper.",
  radio: "Call the harbour office on channel sixteen when the fog bell sounds.",
  valve: "A stuck gate valve is freed with penetrating oil and patience.",
};

/** Writes three Train families and one Validation family to a new temporary folder and prepares it. */
export async function gradingCorpus(request: APIRequestContext): Promise<Summary> {
  const root = await mkdtemp(join(tmpdir(), "modellab-grading-notes-"));
  for (const [relative, heading, text] of [
    ["train/pumps/prime.md", "Priming the pump", gradingNotes.prime],
    ["train/lamps/lantern.md", "Mast lantern", gradingNotes.lantern],
    ["train/radio/radio.md", "Fog radio", gradingNotes.radio],
    ["validation/valves/valve.md", "Stuck valves", gradingNotes.valve],
  ] as const) {
    const path = join(root, relative);
    await mkdir(dirname(path), { recursive: true });
    await writeFile(path, `# ${heading}\n\n${text}\n`);
  }
  const selection = { kind: "local", root };
  const preview = await request.post(`${gradingApi}/preview`, { data: selection });
  expect(preview.ok(), await preview.text()).toBeTruthy();
  const saved = await request.post(`${gradingApi}/prepare`, { data: { ...selection, expected_corpus_id: (await preview.json()).corpus_id } });
  expect(saved.ok(), await saved.text()).toBeTruthy();
  return saved.json() as Promise<Summary>;
}
