import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import { formatDuration } from "../../components/format";
import { burstRuns, cacheRuns, EVIDENCE, fallbackRuns, loadWords, timeLimitRuns } from "./gatewayEvidence";
import { GatewayRecorded } from "./GatewayRecorded";

const draw = () => render(<MemoryRouter><GatewayRecorded /></MemoryRouter>);

it("says when, where and with what the runs were made, and that the machine was busy, with the load", () => {
  draw();
  expect(screen.getByText(new RegExp(`made once on ${EVIDENCE.about.date}`))).toBeVisible();
  expect(screen.getByText(/made once on/)).toHaveTextContent(EVIDENCE.about.machine);
  for (const m of EVIDENCE.about.models) expect(screen.getByText(m.digest.slice(0, 12))).toBeVisible();
  const busy = screen.getByRole("note");
  expect(busy).toHaveTextContent("The machine was busy.");
  expect(busy).toHaveTextContent(`between ${EVIDENCE.about.load.lowest} and ${EVIDENCE.about.load.highest}`);
  expect(busy).toHaveTextContent("not a best case");
});

it("shows each run's figures from the evidence, with its own load beside them", () => {
  draw();
  const cache = screen.getByRole("table", { name: /^One miss, then four hits/ });
  for (const run of cacheRuns()) {
    const row = within(cache).getByRole("rowheader", { name: run.step.name === "cache-1" ? "First run" : "Second run" }).closest("tr")!;
    const cells = within(row).getAllByRole("cell").map(c => c.textContent);
    expect(cells[0]).toBe(formatDuration(run.missMs!, "ms"));
    expect(cells[4]).toBe(String(run.reachedModel));
    expect(cells[5]).toBe(loadWords(run.step));
  }
  const burst = screen.getByRole("table", { name: /^Eight different questions/ });
  for (const run of burstRuns()) {
    const row = within(burst).getByRole("rowheader", { name: `${run.capacity} permits` }).closest("tr")!;
    expect(within(row).getAllByRole("cell").map(c => c.textContent).slice(0, 3)).toEqual([run.admitted, run.refused, run.reachedModel].map(String));
  }
  const fallback = screen.getByRole("table", { name: /^The example sent straight to the fallback/ });
  expect(within(fallback).getAllByRole("rowheader")).toHaveLength(fallbackRuns().length);
  expect(within(fallback).getAllByText("refused by the lab, before it was sent")).toHaveLength(fallbackRuns().filter(r => r.failure === "injected").length);
  const [limit] = timeLimitRuns();
  expect(screen.getByText(/A long answer \(up to 512 tokens\)/)).toHaveTextContent(`ended at ${formatDuration(limit!.endedMs!, "ms")}`);
});

it("says what was not measured and does not claim more than one pair shows about seeds", () => {
  draw();
  expect(screen.getByText(/^Not measured: the same runs on a quiet machine/)).toBeVisible();
  // Both pairs matched, the unseeded one too, so the page says the check shows nothing about the seed.
  const seeds = screen.getByText(/Two pairs were sent with the cache skipped/);
  expect(seeds).toHaveTextContent("this check shows nothing about what the seed did: it does not show that a seed makes a reply repeat, nor that a model with no seed always repeats itself.");
  expect(screen.getByText(/the lab does not know how many requests this Ollama works on at once|The lab does not know how many requests this Ollama works on at once/)).toBeVisible();
});
