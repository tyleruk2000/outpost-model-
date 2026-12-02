import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import type { ChatMeasurement } from "../../api/types";
import { InferenceMeasurements } from "./InferenceMeasurements";

it("plots the retained process samples without drawing the later aggregate as a reading", async () => {
  const value: ChatMeasurement = {
    version: 1, scope: "lab_server_process", device: "cpu", complete: true,
    model_load: "cached", model_load_ms: 12, token_preparation_ms: 22, first_token_wall_ms: 300,
    time_to_first_token_ms: 334, later_tokens_wall_ms: 600, reply_work_wall_ms: 61_000, process_cpu_ms: 700,
    prompt_tokens: 10, generated_tokens: 20, baseline_rss_bytes: 220_000_000, peak_sampled_rss_bytes: 255_000_000,
    rss_samples_taken: 601, minimum_sample_interval_ms: 100, overlap: { native_chat: true, training: false, knowledge: false },
    samples: [{ elapsed_ms: 0, rss_bytes: 220_000_000 }, { elapsed_ms: 250, rss_bytes: 234_000_000 }],
    overflow: { count: 1, from_ms: 60_000, through_ms: 60_000, min_rss_bytes: 255_000_000, max_rss_bytes: 255_000_000 },
  };
  const user = userEvent.setup();
  render(<InferenceMeasurements value={value} />);
  await user.click(screen.getByText("Native inference measurements"));
  expect(screen.getByRole("img", { name: "Server process RSS (MB) against elapsed wall time (ms)" })).toBeInTheDocument();
  const plot = screen.getByRole("group", { name: /use the arrow keys to read the values/ });
  await user.tab();
  expect(screen.getByText("Where these numbers come from, and their limits")).toHaveFocus();
  await user.tab();
  expect(plot).toHaveFocus();
  expect(screen.getByTestId("chart-readout")).toHaveTextContent(/250.*234/);
  await user.keyboard("{Home}");
  expect(screen.getByTestId("chart-readout")).toHaveTextContent(/0.*220/);
  await user.click(screen.getByText("Read the retained RSS samples"));
  const table = screen.getByRole("table", { name: "Resident memory samples from the lab server process" });
  expect(within(table).getByRole("row", { name: "250 ms 234,000,000" })).toBeInTheDocument();
  expect(within(table).getAllByRole("row")).toHaveLength(3);
  expect(screen.getByText(/RSS ranged.*255 MB/)).toBeInTheDocument();
});
