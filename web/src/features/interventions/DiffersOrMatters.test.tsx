import { render, screen, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import trained from "./copyingTrainedFixture.json";
import fixture from "./interventionsFixture.json";
import type { MapResult } from "./interventionsApi";
import { DiffersOrMatters, OUTLINE } from "./DiffersOrMatters";
import { readsButNotNeeded } from "./copyingWords";

// The server's own maps (server/tests/test_interventions_*fixture.py): one on a run that learnt the
// copying task, with the probe beside it, and one on a run trained on other text.
const probed = trained.map_ready.result as unknown as MapResult;
const other = fixture.job_ready.result as unknown as MapResult;

beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({ fillStyle: "", clearRect: vi.fn(), fillRect: vi.fn() } as unknown as CanvasRenderingContext2D);
});

it("draws the probe as a third map beside a written pair's maps on a copying run, with its numbers in the table", () => {
  const probe = probed.readings.probe!;
  render(<DiffersOrMatters result={probed} />);
  const region = screen.getByRole("region", { name: "How well a probe reads the changed letter" });
  expect(within(region).getByRole("group", { name: /^Held-out accuracy of a linear probe for the changed letter/ })).toBeInTheDocument();
  expect(screen.getByText(/Outlined on all three maps:/)).toBeInTheDocument();
  expect(screen.getByText(/so it is the same beside every pair of this shape on this saved step\./)).toHaveTextContent(
    `on the clean prompts of 1,500 other written pairs (seed ${probe.train.seed}) and scored on ${probe.test.pairs} more (seed ${probe.test.seed})`);
  // Every outlined "reads" cell is one the rule picks from this pair's own shares, and says so.
  const reads = readsButNotNeeded(probe, probed.maps.resid.restored);
  expect(reads.length).toBeGreaterThan(0);
  for (const item of screen.queryAllByText(new RegExp(`^${OUTLINE.reads} `))) {
    expect(item.textContent).toContain("for this pair:");
    expect(item.textContent).not.toContain("on average");
  }
  expect(screen.queryAllByText(new RegExp(`^${OUTLINE.reads} `))).toHaveLength(reads.length);
  const table = screen.getByRole("table", { hidden: true });
  const cells = within(table).getAllByRole("cell", { hidden: true });
  expect(cells).toHaveLength(probe.accuracy.flat().length);
  probe.accuracy.flat().forEach((accuracy, index) => expect(cells[index]!.textContent!.endsWith(accuracy.toFixed(3))).toBe(true));
});

it("says why there is no probe on a run not trained on the copying text, and on a map saved before it was drawn", () => {
  expect(other.readings.probe).toBeNull();
  const { unmount } = render(<DiffersOrMatters result={other} />);
  expect(screen.queryByRole("region", { name: "How well a probe reads the changed letter" })).toBeNull();
  expect(screen.getByText(/This run was not trained on that text, so no probe is drawn\.$/)).toBeInTheDocument();
  expect(screen.getByText(/Outlined on both maps:/)).toBeInTheDocument();
  // Each kind of outline marks at most two cells (the server's and the page's rules), and the text says so.
  expect(screen.getByText(/Outlined on both maps: up to two cells of each kind,/)).toBeInTheDocument();
  unmount();
  const { probe: _probe, probe_reason: _reason, ...older } = other.readings;
  render(<DiffersOrMatters result={{ ...other, readings: older }} />);
  expect(screen.getByText(/This map was saved before the lab drew one\.$/)).toBeInTheDocument();
});
