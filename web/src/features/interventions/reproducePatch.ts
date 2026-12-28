/**
 * "Reproduce this" for a patch: the chosen cell of a map as the `patch` snippet's request
 * (`server/modellab/snippets/routes.py` `PatchSite`). The program it returns runs the clean
 * and corrupted prompts, copies that one vector, and prints the margins and the restored
 * share; `server/tests/test_interventions_reproduce.py` runs it for a cell of every map and
 * checks it prints the saved map's numbers.
 */
import type { SnippetRequest } from "../../api/types";
import type { MapResult } from "./interventionsApi";
import type { Site } from "./threeRunsFlow";

export function patchRequest(result: MapResult, site: Site): SnippetRequest | null {
  const corrupted = result.prompts.corrupted?.ids;
  const answers = result.answers?.ids;
  if (!corrupted || !answers || answers.length !== 2) return null;
  const common = { run_id: result.source.run_id, step: result.source.step, ids: result.prompts.clean.ids };
  const ask = (kind: "resid" | "attn" | "mlp" | "head", layer: number, positions: number[], head = 0): SnippetRequest =>
    ({ ...common, layer, head, patch: { corrupted_ids: corrupted, answers, kind, positions } });
  const { maps } = result;
  if (site.map === "resid") return site.row <= result.architecture.n_layer && site.col < maps.resid.columns.length ? ask("resid", site.row, [site.col]) : null;
  if (site.map === "outputs") {
    const match = /^(attention|MLP), block (\d+)$/.exec(maps.outputs.rows[site.row] ?? "");
    if (!match || site.col >= maps.outputs.columns.length) return null;
    return ask(match[1] === "attention" ? "attn" : "mlp", Number(match[2]), [site.col]);
  }
  if (site.map === "heads") {
    if (site.row >= result.architecture.n_layer || site.col >= result.architecture.n_head) return null;
    return ask("head", site.row, corrupted.map((_, position) => position), site.col);
  }
  const row = maps.head_by_position[site.row];
  if (!row || site.col >= row.restored.length) return null;
  return ask("head", row.layer, [site.col], row.head);
}
