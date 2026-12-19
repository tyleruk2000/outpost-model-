import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { useLocation } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { guideHref } from "../guides/guideSlugs";
import { MapScreen } from "./MapScreen";
import { patterns } from "./patterns";

function Address() {
  const location = useLocation();
  return <output aria-label="Address">{location.pathname + location.search}</output>;
}

const show = (path = "/map?view=patterns") => renderWithApp(<><MapScreen /><Address /></>, { path });

const run = {
  id: "abcdef1234567890", kind: "gpt", status: "finished", step: 400, total_steps: 400, error: null,
  created_at: "2026-12-05T10:00:00Z", checkpoints: [200, 400], snapshots: [100], last_train_loss: 1.712, last_val_loss: 1.905,
  config: { trained_on: { dataset_name: "Sample", dataset_fingerprint: "f".repeat(64), tokeniser_sha256: "a".repeat(64) } },
};

beforeEach(() => {
  fakeFetch({ "/api/runs?read_only=true": { body: [run] } });
});

describe("Map, Patterns tab", () => {
  it("lists the example patterns once, in the page guide, not again above the table", () => {
    show();
    expect(screen.getAllByText(/look things up before answering/)).toHaveLength(1);
    expect(screen.getByText(/The gaps are shown on purpose/)).toBeVisible();
    // The lede and the page guide already say each pattern is marked by what the lab does with it.
    expect(screen.queryByText(/marked by what this lab does/)).not.toBeInTheDocument();
  });

  it("switches between the two views by links that keep the view in the address", () => {
    show("/map");
    const views = within(screen.getByRole("navigation", { name: "Map views" }));
    expect(views.getByRole("link", { name: "Application layers" })).toHaveAttribute("aria-current", "page");
    expect(views.getByRole("link", { name: "Engineering patterns" })).toHaveAttribute("href", "/map?view=patterns");
    fireEvent.click(views.getByRole("link", { name: "Engineering patterns" }));
    expect(views.getByRole("link", { name: "Engineering patterns" })).toHaveAttribute("aria-current", "page");
    expect(screen.getByRole("table", { name: "Engineering patterns" })).toBeVisible();
  });

  it("lists every pattern with its status, and counts the statuses in a chart with its reading", async () => {
    show();
    const table = within(screen.getByRole("table", { name: "Engineering patterns" }));
    for (const pattern of patterns) expect(table.getByRole("button", { name: pattern.name })).toBeVisible();
    expect(table.getAllByText("Not in the lab yet").length).toBe(patterns.filter(p => p.status === "missing").length);
    const chart = within(screen.getByRole("figure", { name: "What the lab covers" }));
    const runs = patterns.filter(p => p.status === "runs").length;
    expect(chart.getByText(new RegExp(`^${runs} of ${patterns.length} run here`))).toBeVisible();
    expect(chart.getByText("What you are seeing")).toBeVisible();
    expect((await screen.findAllByText("1.905")).length).toBeGreaterThan(0);
    // No setting or acting button here: the row and filter buttons are exempted in content/controls/exempt/map.json.
    expect(document.querySelectorAll("[data-explain], [data-action]")).toHaveLength(0);
  });

  it("gives each view its own learning guide", () => {
    show();
    expect(screen.getByRole("heading", { name: "The ideas AI systems are built from" })).toBeVisible();
    expect(screen.queryByText("Select a layer to see what it does.")).toBeNull();
    expect(screen.getByRole("link", { name: "Read the engineering patterns guide" })).toHaveAttribute("href", guideHref("docs/engineering-patterns.md"));
  });

  it("filters by status, so the gaps can be read on their own", () => {
    show();
    fireEvent.click(screen.getByRole("button", { name: /^Not in the lab yet \(\d+\)$/ }));
    const rows = within(screen.getByRole("table", { name: "Engineering patterns" })).getAllByRole("button");
    expect(rows.map(row => row.textContent)).toEqual(patterns.filter(p => p.status === "missing").map(p => p.name));
    expect(screen.getByRole("button", { name: /^Not in the lab yet \(\d+\)$/ })).toHaveAttribute("aria-pressed", "true");
  });

  it("opens a pattern's card from its row, keeps it in the address and moves focus to it", async () => {
    show();
    const row = screen.getByRole("button", { name: "Guardrails" });
    row.focus();
    fireEvent.click(row);
    const heading = await screen.findByRole("heading", { level: 2, name: "Guardrails" });
    await waitFor(() => expect(heading).toHaveFocus());
    expect(screen.getByLabelText("Address")).toHaveTextContent("/map?view=patterns&pattern=guardrails");
    expect(row).toHaveAttribute("aria-pressed", "true");
    const card = within(screen.getByRole("region", { name: "Guardrails" }));
    expect(card.getByText("Not in the lab yet")).toBeVisible();
    expect(card.queryByRole("heading", { name: "See it working" })).toBeNull();
    expect(card.getByRole("link", { name: "Anthropic, Building effective agents" })).toHaveAttribute("href", "https://www.anthropic.com/research/building-effective-agents");
    expect(within(card.getByRole("list", { name: "Steps of Guardrails" })).getAllByRole("listitem")).toHaveLength(3);
  });

  it("opens the pattern named in the address", () => {
    show("/map?view=patterns&pattern=streaming");
    const card = within(screen.getByRole("region", { name: "Streaming" }));
    expect(card.getByRole("link", { name: "Chat" })).toHaveAttribute("href", "/chat");
    expect(card.getByText("Not saved: Chat measures each reply while it streams.")).toBeVisible();
  });

  it("shows the latest saved run's losses from the runs list, with where they came from", async () => {
    show("/map?view=patterns&pattern=held-back-evaluation");
    const card = within(screen.getByRole("region", { name: "Held-back evaluation" }));
    expect(await card.findAllByText("1.905")).toHaveLength(2);
    expect(card.getAllByText("1.712")).toHaveLength(2);
    expect(card.getByRole("list", { name: "Latest evaluation’s losses" })).toBeVisible();
    expect(card.getByText("0.193")).toBeVisible();
    expect(card.getByRole("link", { name: "Open run abcdef123456" })).toHaveAttribute("href", "/runs/abcdef1234567890");
    expect(card.getByText(/^Read from GET \/api\/runs/)).toBeVisible();
    expect(card.getByText(/^The validation loss is the higher\. .*\(overfitting\)\.$/)).toBeVisible();
  });

  it("says while it reads the latest measurement", () => {
    fakeFetch({ "/api/runs?read_only=true": () => new Promise(() => undefined) });
    show("/map?view=patterns&pattern=checkpoints");
    expect(screen.getByText("Reading your latest saved measurement…").closest("[role=status]")).toBeVisible();
  });

  it("says when nothing is saved yet and names the screen that would save one", async () => {
    fakeFetch({ "/api/runs?read_only=true": { body: [] } });
    show("/map?view=patterns&pattern=checkpoints");
    expect(await screen.findByRole("heading", { name: "Nothing saved yet" })).toBeVisible();
    expect(screen.getByRole("link", { name: "Train a GPT" })).toHaveAttribute("href", "/train");
  });

  it("shows the server's error and offers to read again", async () => {
    fakeFetch({ "/api/runs?read_only=true": { status: 500, body: { error: { code: "runs_unreadable", message: "The runs could not be read.", hint: "Check the data folder." } } } });
    show("/map?view=patterns&pattern=checkpoints");
    expect(await screen.findByRole("alert")).toHaveTextContent("The runs could not be read.");
    expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  });

  it("reads a training run's speed from its step rows, with the median over all steps", async () => {
    fakeFetch({
      "/api/runs?read_only=true": { body: [run] },
      "/api/runs/abcdef1234567890/metrics": { body: { steps: [
        { step: 1, input_tokens: 2048, step_duration_s: 0.5, tokens_per_s: 4096 },
        { step: 2, input_tokens: 2048, step_duration_s: 0.25, tokens_per_s: 8192 },
        { step: 3, input_tokens: 2048, step_duration_s: 0.2, tokens_per_s: 10240 },
      ], evals: [] } },
    });
    show("/map?view=patterns&pattern=training-batches");
    const card = within(screen.getByRole("region", { name: "Training in batches" }));
    expect(await card.findByText("10,240")).toBeVisible();
    expect(card.getByText("Median over 3 steps")).toBeVisible();
    expect(card.getByText("8,192 tokens per second")).toBeVisible();
    expect(card.getByText("200.0 ms")).toBeVisible();
  });
  it("reads the latest Thinking run's times and says when they included loading the model", async () => {
    fakeFetch({
      "/api/runs?read_only=true": { body: [] },
      "/api/thinking?runs=1": { body: { runs: [{ id: "t1", created_at: "2026-12-05T10:00:00Z", model: "qwen3:0.6b", think: true,
        verdict: "right", state: "complete", eval_count: 120, prompt_eval_count: 19, prompt_eval_cached_count: 18,
        load_duration: 900_000_000, wall_ms: 2000, first_answer_ms: null }] } },
    });
    show("/map?view=patterns&pattern=latency");
    const card = within(screen.getByRole("region", { name: "Latency budget" }));
    expect(await card.findByText("no answer arrived")).toBeVisible();
    expect(card.getByText("2,000 ms")).toBeVisible();
    expect(card.getByText("900 ms")).toBeVisible();
    expect(card.getByText(/^This run included loading the model into memory/)).toBeVisible();
  });
});
