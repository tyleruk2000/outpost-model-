import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import type { RunInfo } from "../../api/types";
import { renderWithApp } from "../../test/render";
import { CheckpointPicker } from "./CheckpointPicker";

function run(id: string, config: Record<string, unknown>): RunInfo {
  return { id, kind: "gpt", status: "finished", config, checkpoints: [0, 500], snapshots: [] } as unknown as RunInfo;
}

it("names the dataset each run learned from, so the run stays recognisable after Train", () => {
  const shape = { n_layer: 2, n_embd: 64, block_size: 64 };
  const named = run("37dae85052ca", { ...shape, trained_on: { dataset_name: "My first dataset" } });
  const older = run("123456789abc", shape);
  renderWithApp(<CheckpointPicker runs={[named, older]} run={named} step={500} runLabel="Run" stepLabel="Checkpoint" onChange={() => {}} />);
  const options = screen.getAllByRole("option").map(option => option.textContent);
  expect(options).toContain("37dae8 · My first dataset · 2 layers of width 64, context 64 · Finished");
  expect(options).toContain("123456 · 2 layers of width 64, context 64 · Finished");
});
