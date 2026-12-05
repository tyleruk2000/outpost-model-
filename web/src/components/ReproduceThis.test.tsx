import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import { fakeFetch } from "../test/fakes";
import { expectEveryControlExplained } from "../test/explained";
import { renderWithApp } from "../test/render";
import { ReproduceThis } from "./ReproduceThis";

const request = { run_id: "aaaaaaaaaaaa", step: 20, ids: [1, 3], position: 0 };
const snippet = { name: "tokens", code: "ids = [1, 3]\nprint(ids[0])  # chosen token\n", expects: "Prints the chosen id." };
const toggle = { name: "Reproduce this in Python" };

it("shows a saved-file workflow for the requested programme", async () => {
  const user = userEvent.setup();
  const fetch = fakeFetch({ "POST /api/snippets/tokens": { body: snippet } });
  renderWithApp(<ReproduceThis name="tokens" request={request} />);
  expect(screen.getByRole("button", toggle)).toHaveAttribute("aria-expanded", "false");
  expect(screen.queryByRole("heading", { name: "Run this yourself" })).not.toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
  await user.tab();
  expect(screen.getByRole("button", toggle)).toHaveFocus();
  await user.keyboard("{Enter}");
  expect(await screen.findByRole("heading", { name: "Run this yourself" })).toBeVisible();
  const copy = await screen.findByRole("button", { name: "Copy Python" });
  expectEveryControlExplained();
  const workflow = screen.getByRole("figure", { name: "From setup to output" });
  expect(within(workflow).getAllByRole("listitem").map(stage => stage.querySelector("strong")?.textContent)).toEqual([
    "Terminal setup", "Plain-text editor", "Terminal run",
  ]);
  expect(within(workflow).getByText("Prepare Python and make a practice folder.")).toBeVisible();
  expect(within(workflow).getByText("Save the complete Python program.")).toBeVisible();
  expect(within(workflow).getByText("Run the file and read its output.")).toBeVisible();
  expect(screen.getByRole("heading", { name: "In Terminal" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "In your editor" })).toBeVisible();
  expect(screen.getByRole("heading", { name: "Back in the same Terminal" })).toBeVisible();
  expect(fetch.mock.calls[0]?.[0]).toBe("/api/snippets/tokens");
  expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual(request);
  expect(screen.getByText(snippet.expects, { exact: false })).toBeInTheDocument();
  expect(screen.getByText("cd ./server")).toBeVisible();
  expect(screen.getByText(/the first time you use this checkout/i)).toHaveTextContent("uv sync --locked");
  expect(screen.getByText("IFS= read -r modellab_checkout")).toBeVisible();
  expect(screen.getByText('cd "$modellab_checkout/server"')).toBeVisible();
  expect(screen.getByLabelText("Terminal commands to make a practice folder").textContent).toBe(
    'modellab_practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-reproduce.XXXXXX")" &&\n  printf \'%s\\n\' "$modellab_practice/tokens.py"',
  );
  expect(screen.getByLabelText("Terminal command to run the Python file").textContent).toBe(
    'uv run --offline --no-sync python "$modellab_practice/tokens.py"',
  );
  expect(screen.getByText(/paste it into a plain-text editor/i)).toHaveTextContent("tokens.py");
  expect(screen.getByText(/machine that holds the selected run’s data/i)).toHaveTextContent("matching Model lab checkout");
  expect(screen.getByText(/does not need the lab server/i)).toHaveTextContent("matching tokeniser");
  expect(screen.getByText(/a snapshot saves model weights/i)).toHaveTextContent("optimiser state");
  expect(screen.getByText(/reconnect the archive in the lab/i)).toHaveTextContent("supported inspection programs");
  const program = screen.getByRole("region", { name: "The program" });
  expect(within(program).getByText("tokens.py")).toBeVisible();
  const shownCode = program.querySelector("code");
  expect(shownCode?.textContent).toBe(snippet.code);
  expect(shownCode?.querySelector(".source-comment")).toHaveTextContent("# chosen token");
  await user.click(copy);
  expect(await navigator.clipboard.readText()).toBe(snippet.code);
  expect(screen.getByText("Copied")).toBeInTheDocument();
  await user.click(screen.getByRole("button", toggle));
  expect(screen.queryByRole("button", { name: "Copy Python" })).toBeNull();
});

it.each([
  ["loss_curve", "Loss needs the saved training and validation split files.", /reconnect the archive in the lab/i],
  ["one_step", "One step needs the saved training split file.", /restore the run in the lab before using one step, even if the archive is connected/i],
] as const)("explains local training inputs, cache and archive recovery for %s", async (name, splits, recovery) => {
  fakeFetch({ [`POST /api/snippets/${name}`]: { body: { ...snippet, name } } });
  renderWithApp(<ReproduceThis name={name} request={request} />);
  await userEvent.click(screen.getByRole("button", toggle));
  const trainingInputs = await screen.findByText(splits, { exact: false });
  expect(trainingInputs).toHaveTextContent("reuse matching token IDs from the encoded cache");
  expect(trainingInputs).toHaveTextContent("rebuild the token files in the run’s configured token storage location");
  expect(screen.getByText(recovery)).toBeVisible();
  expect(screen.getByLabelText("Terminal command to run the Python file").textContent).toBe(
    `uv run --offline --no-sync python "$modellab_practice/${name}.py"`,
  );
});

it("takes the previous program off screen while the new selection loads", async () => {
  const fetch = fakeFetch({
    "POST /api/snippets/tokens": (init) =>
      JSON.parse(String(init?.body)).position === 0 ? { body: snippet } : new Promise(() => {}),
  });
  function Panel() {
    const [position, setPosition] = useState(0);
    return <>
      <button onClick={() => setPosition(1)}>Next position</button>
      <ReproduceThis name="tokens" request={{ ...request, position }} />
    </>;
  }
  renderWithApp(<Panel />);
  await userEvent.click(screen.getByRole("button", toggle));
  await screen.findByRole("button", { name: "Copy Python" });
  await userEvent.click(screen.getByRole("button", { name: "Next position" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
  expect(screen.queryByText("tokens.py")).toBeNull();
  expect(screen.queryByRole("region", { name: "The program" })).not.toBeInTheDocument();
  expect(screen.getByText(/Writing the snippet/)).toBeInTheDocument();
});

it("explains an empty selection without requesting a program", async () => {
  const fetch = fakeFetch({});
  renderWithApp(<ReproduceThis name="loss_curve" request={null} emptyReason="No evaluations yet." />);
  await userEvent.click(screen.getByRole("button", toggle));
  expect(await screen.findByText("No evaluations yet.")).toBeInTheDocument();
  expect(fetch).not.toHaveBeenCalled();
});

it("can retry a failed request and explains how to copy when clipboard access fails", async () => {
  const user = userEvent.setup();
  vi.spyOn(navigator.clipboard, "writeText").mockRejectedValueOnce(new Error("Permission denied"));
  let calls = 0;
  fakeFetch({
    "POST /api/snippets/tokens": () => ++calls === 1
      ? { status: 404, body: { error: { code: "checkpoint_not_found", message: "Checkpoint missing", hint: "Choose a saved checkpoint." } } }
      : { body: snippet },
  });
  renderWithApp(<ReproduceThis name="tokens" request={request} />);
  await user.click(screen.getByRole("button", toggle));
  expect(await screen.findByRole("alert")).toHaveTextContent("Choose a saved checkpoint.");
  await user.click(screen.getByRole("button", { name: "Try again" }));
  await user.click(await screen.findByRole("button", { name: "Copy Python" }));
  expect(await screen.findByText(/select the code and copy/i)).toBeInTheDocument();
});
