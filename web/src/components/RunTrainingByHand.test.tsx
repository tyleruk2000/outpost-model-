import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { eventSources, fakeEventSource, fakeFetch } from "../test/fakes";
import { expectEveryControlExplained } from "../test/explained";
import { renderWithApp } from "../test/render";
import { RunTrainingByHand } from "./RunTrainingByHand";

const title = "Practise this workflow in Terminal";
const setup = "First-time setup in Terminal 1";
const commands = [
  ["Install and build", "Copy setup commands"],
  ["Start the practice lab", "Copy server commands"],
  ["Run the lesson script", "Copy lesson commands"],
] as const;

it("opens only when asked, explains the separate practice lab and makes no requests", async () => {
  const user = userEvent.setup();
  fakeEventSource();
  const fetch = fakeFetch({});
  renderWithApp(<RunTrainingByHand stage="training" />);

  const summary = screen.getByText(title);
  const details = summary.closest("details");
  expect(details).not.toHaveAttribute("open");
  expect(screen.queryByText(/separate practice lab on the lab computer/)).not.toBeInTheDocument();
  await user.tab();
  expect(summary).toHaveFocus();
  await user.click(summary);
  expect(details).toHaveAttribute("open");
  expect(await screen.findByText(/separate practice lab on the lab computer.*built-in sample/)).toBeVisible();
  expect(screen.getByText(/server extracts the text and trains/)).toBeVisible();
  const flow = within(screen.getByRole("figure", { name: "Where the work happens" }));
  expect(flow.getAllByRole("listitem").map(item => item.querySelector("strong")?.textContent))
    .toEqual(["Terminal 1: server", "Terminal 2: lesson client", "Browser: inspect saved results"]);
  expect(screen.getByText(/paste the exact path printed by Terminal 1/)).toBeVisible();
  expect(screen.getByText(/The script prints the dataset, tokeniser and run IDs/)).toBeVisible();
  expect(screen.getByText(setup).closest("details")).not.toHaveAttribute("open");
  expect(screen.getByRole("link", { name: "Read the complete Terminal guide" }))
    .toHaveAttribute("href", "/guides/run-a-training-lesson");
  expect(screen.getByRole("link", { name: "Find the saved results in the browser" }))
    .toHaveAttribute("href", "/guides/run-a-training-lesson#3-read-the-evidence-and-find-it-in-the-browser");
  expect(screen.getByRole("link", { name: "Handle a failure or repeat the lesson" }))
    .toHaveAttribute("href", "/guides/run-a-training-lesson#4-failure-repetition-and-stopping");
  expect(screen.getByRole("link", { name: "Read examples/lab_lifecycle.py" }))
    .toHaveAttribute("href", "/guides/source/examples/lab_lifecycle.py");
  expect(screen.getByRole("link", { name: "Send training requests yourself" }))
    .toHaveAttribute("href", "/guides/manual-training-requests");

  await user.click(summary);
  expect(details).not.toHaveAttribute("open");
  expect(fetch).not.toHaveBeenCalled();
  expect(eventSources).toHaveLength(0);
});

it.each([
  ["data", /training and validation text/, false],
  ["tokens", /temporary byte-pair rules.*saved Character tokeniser/, false],
  ["training", /updates Tiny GPT weights.*checkpoints/, true],
  ["comparison", /two saved steps from one run.*two separately trained runs/, true],
  ["export", /results in a JSON record.*dataset ZIP.*model export/, false],
] as const)("explains the %s stage and shows relevant further practice", async (stage, meaning, hasRequestsGuide) => {
  renderWithApp(<RunTrainingByHand stage={stage} />);
  await userEvent.click(screen.getByText(title));
  expect(await screen.findByText(meaning)).toBeVisible();
  expect(Boolean(screen.queryByRole("link", { name: "Send training requests yourself" }))).toBe(hasRequestsGuide);
  const exportGuide = screen.queryByRole("link", { name: "Export the practice dataset from Terminal" });
  if (stage === "export") expect(exportGuide).toHaveAttribute("href", "/guides/export-a-dataset-by-hand");
  else expect(exportGuide).not.toBeInTheDocument();
});

function guideShellBlocks() {
  const guide = readFileSync(resolve("../docs/run-a-training-lesson.md"), "utf8");
  return [...guide.matchAll(/^```sh\n([\s\S]*?)\n```$/gm)].map(match => match[1]!);
}

function startPractice(temporaryDirectory: string, setup = "") {
  // The stub records the environment and never starts a server.
  return spawnSync("sh", ["-c", `${setup}
uv() { printf 'uv received: %s\\n' "$MODELLAB_DATA"; }
${guideShellBlocks()[1]!}
`], { encoding: "utf8", env: { ...process.env, TMPDIR: temporaryDirectory }, timeout: 5000 });
}

it("shows and copies the first three shell blocks byte for byte from the guide", async () => {
  const user = userEvent.setup();
  const blocks = guideShellBlocks().slice(0, 3);
  expect(blocks).toHaveLength(3);

  renderWithApp(<RunTrainingByHand stage="data" />);
  await user.click(screen.getByText(title));
  await user.click(await screen.findByText(setup));

  for (const [index, [label, copyLabel]] of commands.entries()) {
    const block = screen.getByRole("region", { name: label });
    const listing = within(block).getByRole("region", { name: `${label} shell commands` });
    expect(listing).toHaveAttribute("tabindex", "0");
    expect(listing.querySelector("code")?.textContent).toBe(blocks[index]);
    await user.click(within(block).getByRole("button", { name: copyLabel }));
    expect(await navigator.clipboard.readText()).toBe(blocks[index]);
    expect(within(block).getByRole("status")).toHaveTextContent("Copied");
  }
  expectEveryControlExplained();
});

it("leaves the selectable command visible when clipboard access is denied", async () => {
  const user = userEvent.setup();
  vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("Permission denied"));
  renderWithApp(<RunTrainingByHand stage="export" />);
  await user.click(screen.getByText(title));
  const block = within(await screen.findByRole("region", { name: "Run the lesson script" }));
  const copy = block.getByRole("button", { name: "Copy lesson commands" });
  await user.click(copy);
  expect(block.getByRole("status")).toHaveTextContent("Clipboard unavailable. Select the commands and copy them manually.");
  expect(copy).toHaveFocus();
  expect(block.getByRole("region", { name: "Run the lesson script shell commands" })).toBeVisible();
});

it.each(["failed creation", "empty creation result"])("refuses to start a lab after %s", failure => {
  const result = startPractice("/dev/null/invalid-temporary-directory",
    failure === "empty creation result" ? "mktemp() { return 0; }" : "");
  expect(result.error).toBeUndefined();
  expect(result.status).toBe(1);
  expect(result.stderr).toContain("Could not prepare a practice folder");
  expect(result.stdout).toBe("");
});

it("starts with the same physical practice path that it prints", () => {
  const temporaryDirectory = mkdtempSync(join(tmpdir(), "modellab-terminal-test-"));
  try {
    const physical = join(temporaryDirectory, "Learner's temp");
    const alias = join(temporaryDirectory, "temp alias");
    mkdirSync(physical);
    symlinkSync(physical, alias, "dir");
    const result = startPractice(alias);
    expect(result.error).toBeUndefined();
    expect(result.status, result.stderr).toBe(0);
    const [printed, recorded] = result.stdout.trimEnd().split("\n");
    const folder = printed!.replace(/^Practice folder: /, "");
    expect(dirname(folder)).toBe(realpathSync(physical));
    expect(basename(folder)).toMatch(/^modellab-practice\./);
    expect(realpathSync(folder)).toBe(folder);
    expect(recorded).toBe(`uv received: ${folder}`);
  } finally {
    rmSync(temporaryDirectory, { recursive: true, force: true });
  }
});
