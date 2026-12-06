import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { CheckpointPicker } from "./CheckpointPicker";

function run(id: string, config: Record<string, unknown>): RunInfo {
  return { id, kind: "gpt", status: "finished", config, checkpoints: [0, 500], snapshots: [] } as unknown as RunInfo;
}

it("names the dataset and tokeniser type each run learned from, so the run stays recognisable after Train", async () => {
  fakeFetch({ "/api/tokenisers": { body: [{ id: "t1", type: "bpe", dataset_id: "d1", vocab_size: 300 }] } });
  const shape = { n_layer: 2, n_embd: 64, block_size: 64 };
  const named = run("37dae85052ca", { ...shape, tokeniser_id: "t1", trained_on: { dataset_name: "My first dataset" } });
  const older = run("123456789abc", shape);
  renderWithApp(<CheckpointPicker runs={[named, older]} run={named} step={500} runLabel="Run" stepLabel="Checkpoint" onChange={() => {}} />);
  expect(await screen.findByRole("option", { name: "My first dataset · byte-pair tokeniser · 2 layers of width 64, context 64 · Finished · 37dae8" })).toBeInTheDocument();
  expect(screen.getByRole("option", { name: "Run 123456 · 2 layers of width 64, context 64 · Finished" })).toBeInTheDocument();
});
