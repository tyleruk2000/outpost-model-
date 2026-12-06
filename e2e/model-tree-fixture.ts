import { expect, type APIRequestContext } from "@playwright/test";
import type { RunInfo } from "../web/src/api/types";

async function post(request: APIRequestContext, path: string, data: unknown) {
  const response = await request.post(path, { data });
  expect(response.ok(), await response.text()).toBe(true);
  return response.json();
}

async function ready(request: APIRequestContext, path: string) {
  await expect.poll(async () => (await (await request.get(path)).json()).status, { timeout: 60_000 }).toBe("ready");
}

/** A small GPT on authored text, then a real native fine-tune of it on other authored text: the root of a model tree. */
export async function fineTune(request: APIRequestContext): Promise<RunInfo> {
  const source = await post(request, "/api/datasets", { name: "Tree base notes", sources: [{ type: "text", title: "Base notes", text: "the hen found a grain of wheat. ".repeat(80) }] });
  await ready(request, `/api/datasets/${source.id}`);
  const tokeniser = await post(request, "/api/tokenisers", { dataset_id: source.id, type: "char" });
  await ready(request, `/api/tokenisers/${tokeniser.id}`);
  const parent = await post(request, "/api/runs", { kind: "gpt", config: {
    dataset_id: source.id, tokeniser_id: tokeniser.id, n_layer: 1, n_head: 2, n_embd: 16, block_size: 16, dropout: 0, batch_size: 4,
    steps: 20, learning_rate: 0.003, warmup_steps: 0, weight_decay: 0.1, grad_clip: 1, seed: 3, sampling: "random", eval_interval: 20,
    checkpoint_interval: 20, snapshot_interval: 0, sample_prompt: "the", device: "cpu",
  } });
  await expect.poll(async () => (await (await request.get(`/api/runs/${parent.id}`)).json()).status, { timeout: 60_000 }).toBe("finished");
  const notes = await post(request, "/api/datasets", { name: "Tree new notes", sources: [{ type: "text", title: "New notes", text: "the cat ate the wheat at the farm. ".repeat(60) }] });
  await ready(request, `/api/datasets/${notes.id}`);
  const state = await post(request, `/api/runs/${parent.id}/model-state`, { step: 20, format: "checkpoint", confirm_private: false });
  const selection = { run_id: parent.id, step: 20, format: "checkpoint", expected_revision: state.revision, dataset_id: notes.id, confirm_private: false };
  const preview = await post(request, "/api/fine-tuning/native/preview", selection);
  expect(preview.available, JSON.stringify(preview.unavailable)).toBe(true);
  const child: RunInfo = await post(request, "/api/fine-tuning/native/runs", { ...selection, preparation_id: preview.preparation_id, steps: 30, learning_rate: 0.003, seed: 7 });
  await expect.poll(async () => (await (await request.get(`/api/runs/${child.id}`)).json()).status, { timeout: 60_000 }).toBe("finished");
  return child;
}
