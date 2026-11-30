import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { expect, it, vi } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { ReproduceThis } from "./ReproduceThis";

const request = { run_id: "aaaaaaaaaaaa", step: 20, ids: [1, 3], position: 0 };
const snippet = { name: "tokens", code: "ids = [1, 3]\nprint(ids[0])  # chosen token\n", expects: "Prints the chosen id." };
const toggle = { name: "Reproduce this in Python" };

it("asks only when opened, shows how to run the program, and copies its exact source", async () => {
  const user = userEvent.setup();
  const fetch = fakeFetch({ "POST /api/snippets/tokens": { body: snippet } });
  renderWithApp(<ReproduceThis name="tokens" request={request} />);
  expect(fetch).not.toHaveBeenCalled();
  await user.tab();
  await user.keyboard("{Enter}");
  const copy = await screen.findByRole("button", { name: "Copy" });
  expect(fetch.mock.calls[0]?.[0]).toBe("/api/snippets/tokens");
  expect(JSON.parse(String(fetch.mock.calls[0]?.[1]?.body))).toEqual(request);
  expect(screen.getByText(snippet.expects, { exact: false })).toBeInTheDocument();
  expect(screen.getByText("cd server && uv run python")).toBeInTheDocument();
  const shownCode = screen.getByRole("region", { name: "The program" }).querySelector("code");
  expect(shownCode?.textContent).toBe(snippet.code);
  expect(shownCode?.querySelector(".source-comment")).toHaveTextContent("# chosen token");
  await user.click(copy);
  expect(await navigator.clipboard.readText()).toBe(snippet.code);
  expect(screen.getByText("Copied")).toBeInTheDocument();
  await user.click(screen.getByRole("button", toggle));
  expect(screen.queryByRole("button", { name: "Copy" })).toBeNull();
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
  await screen.findByRole("button", { name: "Copy" });
  await userEvent.click(screen.getByRole("button", { name: "Next position" }));
  await waitFor(() => expect(fetch).toHaveBeenCalledTimes(2));
  expect(screen.queryByText("tokens.py")).toBeNull();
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
  await user.click(await screen.findByRole("button", { name: "Copy" }));
  expect(await screen.findByText(/select the code and copy/i)).toBeInTheDocument();
});
