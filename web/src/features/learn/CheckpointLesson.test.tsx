import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import { expectEveryControlExplained } from "../../test/explained";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { CheckpointLesson } from "./CheckpointLesson";

const run = { id: "abcdef123456", kind: "gpt", config: {}, checkpoints: [4, 8] };
const answer = {
  run_id: run.id, step: 8, position: 1, layer: 0, neuron: 0, truncated: true,
  tokens: [{ id: 1, text: " " }, { id: 2, text: "�" }], inputs: [0.5, 1], weights: [-1, 2], products: [-0.5, 2],
  weighted_sum: 1.5, bias: 0.5, pre_activation: 2, activation: 1.9544997, activation_function: "gelu",
  dimensions: { input_width: 2, layers: 2, neurons: 8, context: 2 }, uses_layer_norm: true, uses_residual: false,
};
const path = `POST /api/runs/${run.id}/neurons/calculation`;

it("shows only the calculation for the current selection, with all inputs and the retained tokens", async () => {
  const requests: Record<string, unknown>[] = [];
  fakeFetch({
    "/api/runs": { body: [run] },
    [path]: (init) => {
      const body = JSON.parse(String(init?.body));
      requests.push(body);
      return { body: { ...answer, ...body, position: body.position ?? 1 } };
    },
  });
  renderWithApp(<CheckpointLesson />);
  const prompt = await screen.findByRole("textbox", { name: "Prompt" });
  expectEveryControlExplained();
  await userEvent.type(prompt, "a b");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  expect(await screen.findByText(/Only the last 2 tokens/)).toBeVisible();
  expect(screen.getByRole("list", { name: "Retained prompt tokens" })).toBeVisible();
  const result = screen.getByRole("region", { name: "Measured neuron calculation" });
  expect(result).toHaveTextContent("Run abcdef · saved step 8 · layer 0 · neuron 0.");
  expect(result).not.toHaveTextContent(run.id);
  await userEvent.click(screen.getByText(/Inspect all 2 inputs/));
  const table = screen.getByRole("table", { name: /All inputs/ });
  expect(within(table).getAllByRole("row")).toHaveLength(3);
  expect(within(table).getByRole("cell", { name: "-0.5" })).toBeVisible();
  expect(screen.getByRole("button", { name: "Reproduce this in Python" })).toBeVisible();
  await userEvent.clear(prompt);
  expect(screen.queryByText(/Inspect all/)).toBeNull();
  await userEvent.type(prompt, "changed");
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Saved step" }), "4");
  for (const [name, value] of [["Token position", "0"], ["Layer", "1"], ["Neuron", "3"]]) {
    const field = screen.getByRole("spinbutton", { name: name! });
    await userEvent.clear(field);
    await userEvent.type(field, value!);
  }
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  await screen.findByText(/Inspect all 2 inputs/);
  expect(requests).toEqual([
    { step: 8, text: "a b", layer: 0, neuron: 0, position: null },
    { step: 4, text: "changed", layer: 1, neuron: 3, position: 0 },
  ]);
});

it("names each run by its dataset and tokeniser, and leaves out runs this lesson cannot read", async () => {
  const named = { ...run, status: "finished", config: { dataset_id: "d1", tokeniser_id: "t1", trained_on: { dataset_name: "Hen story" } } };
  const encoder = { ...run, id: "0123456789ab", kind: "embedding" };
  fakeFetch({ "/api/runs": { body: [encoder, named] }, "/api/tokenisers": { body: [{ id: "t1", type: "char", dataset_id: "d1", vocab_size: 30 }] } });
  renderWithApp(<CheckpointLesson />);
  const picker = await screen.findByRole("combobox", { name: "Run" });
  expect(await within(picker).findByRole("option", { name: "Hen story · character tokeniser · Finished · abcdef" })).toBeInTheDocument();
  expect(within(picker).getAllByRole("option")).toHaveLength(1);
});

it("says why the lesson is empty when the lab has runs but no hand-written GPT", async () => {
  fakeFetch({ "/api/runs": { body: [{ ...run, kind: "embedding" }] } });
  renderWithApp(<CheckpointLesson />);
  expect(await screen.findByText("No text generator yet")).toBeVisible();
  expect(screen.getByText(/only Text generator \(GPT\) runs are listed/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Train a model" })).toHaveAttribute("href", "/train");
  expect(screen.queryByRole("combobox", { name: "Run" })).toBeNull();
});

it.each([
  [{ ...run, checkpoint_location_connected: false }, /Disconnected/],
  [{ ...run, config: { use_mlp: false } }, /attention only/i],
  [{ ...run, kind: "dummy" }, /hand-written GPT/],
])("explains an unavailable model without a result", async (row, note) => {
  fakeFetch({ "/api/runs": { body: [row] } });
  renderWithApp(<CheckpointLesson />);
  expect(await screen.findByText(note as RegExp)).toBeVisible();
  expect(screen.queryByRole("button", { name: "Calculate" })).toBeNull();
});

it("shows the server's failure and a retry for the same selection", async () => {
  fakeFetch({ "/api/runs": { body: [run] }, [path]: { status: 409, body: { error: {
    code: "location_unavailable", message: "The drive is disconnected.", hint: "Reconnect the original drive.",
  } } } });
  renderWithApp(<CheckpointLesson />);
  await userEvent.type(await screen.findByRole("textbox", { name: "Prompt" }), "hey");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("Reconnect the original drive.");
  expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
});

it("keeps a slow earlier prompt out of the result after a new calculation", async () => {
  let finishOld!: () => void;
  const pending = new Promise<void>(resolve => { finishOld = resolve; });
  fakeFetch({
    "/api/runs": { body: [run] },
    [path]: async init => {
      const { text } = JSON.parse(String(init?.body));
      if (text === "first") await pending;
      return { body: { ...answer, tokens: [{ id: 1, text }], position: 0, truncated: false } };
    },
  });
  renderWithApp(<CheckpointLesson />);
  const prompt = await screen.findByRole("textbox", { name: "Prompt" });
  await userEvent.type(prompt, "first");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  expect(screen.getByRole("status")).toHaveTextContent("Calculating the neuron");
  await userEvent.clear(prompt);
  await userEvent.type(prompt, "current");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  const tokens = await screen.findByRole("list", { name: "Retained prompt tokens" });
  expect(tokens).toHaveTextContent("current");
  await act(async () => { finishOld(); await pending; });
  expect(tokens).toHaveTextContent("current");
  expect(tokens).not.toHaveTextContent("first");
});

it("keeps the first selected run when another run saves its first weights", async () => {
  const newer = { ...run, id: "fedcba654321" };
  const newest = { ...run, id: "face00112233" };
  fakeFetch({ "/api/runs": { body: [{ ...newer, checkpoints: [] }, run] }, [path]: { body: answer } });
  const { client } = renderWithApp(<CheckpointLesson />);
  const prompt = await screen.findByRole("textbox", { name: "Prompt" });
  await userEvent.type(prompt, "keep these words");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  await screen.findByRole("region", { name: "Measured neuron calculation" });
  await act(async () => { client.setQueryData(["runs"], [newest, newer, run]); });
  await screen.findByRole("option", { name: new RegExp(newest.id.slice(0, 6)) });
  expect(screen.getByRole("combobox", { name: "Run" })).toHaveValue(run.id);
  expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("keep these words");
  expect(screen.getByRole("region", { name: "Measured neuron calculation" })).toBeVisible();
  await act(async () => { client.setQueryData(["runs"], [newer]); });
  expect(await screen.findByText(/selected run is no longer available/i)).toBeVisible();
  expect(screen.queryByRole("region", { name: "Measured neuron calculation" })).toBeNull();
  await userEvent.selectOptions(screen.getByRole("combobox", { name: "Run" }), newer.id);
  expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("");
});

it.each([true, false])("reconciles a removed saved step while the request is pending: %s", async pending => {
  let finish!: () => void;
  const delay = new Promise<void>(resolve => { finish = resolve; });
  const posted: number[] = [];
  fakeFetch({
    "/api/runs": { body: [run] },
    [path]: async init => {
      const { step } = JSON.parse(String(init?.body));
      posted.push(step);
      if (pending && step === 8) await delay;
      return { body: { ...answer, step } };
    },
  });
  const { client } = renderWithApp(<CheckpointLesson />);
  await userEvent.type(await screen.findByRole("textbox", { name: "Prompt" }), "keep my text");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  if (pending) await screen.findByText(/Calculating the neuron/);
  else await screen.findByRole("region", { name: "Measured neuron calculation" });
  await act(async () => { client.setQueryData(["runs"], [{ ...run, checkpoints: [4] }]); });
  await waitFor(() => expect(screen.queryByRole("option", { name: "8" })).toBeNull());
  await act(async () => { finish(); await delay; });
  expect(screen.getByRole("combobox", { name: "Saved step" })).toHaveValue("4");
  expect(screen.queryByRole("region", { name: "Measured neuron calculation" })).toBeNull();
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  expect(await screen.findByRole("region", { name: "Measured neuron calculation" })).toHaveTextContent("saved step 4");
  expect(posted).toEqual([8, 4]);
});

it.each(["failed", "stopped", "finished", "interrupted", "running", "queued", "paused"])("gives a next action for a %s run without weights", async status => {
  fakeFetch({ "/api/runs": { body: [{ ...run, checkpoints: [], status }] } });
  renderWithApp(<CheckpointLesson />);
  if (["running", "queued", "paused"].includes(status)) {
    expect(await screen.findByRole("link", { name: /this run/i })).toHaveAttribute("href", `/runs/${run.id}`);
  } else {
    expect(await screen.findByRole("link", { name: "Train another model" })).toHaveAttribute("href", "/train");
    expect(screen.getByText(/no saved weights are available/i)).toBeVisible();
    expect(screen.queryByText(/watch this run/i)).toBeNull();
  }
});

it("preserves a non-default run and its calculation across a failed background refresh and retry", async () => {
  const other = { ...run, id: "fedcba654321" };
  let fail = false;
  fakeFetch({
    "/api/runs": () => fail
      ? { status: 503, body: { error: { code: "unavailable", message: "Could not refresh runs.", hint: "Try again." } } }
      : { body: [other, run] },
    [path]: { body: answer },
  });
  const { client } = renderWithApp(<CheckpointLesson />);
  const picker = await screen.findByRole("combobox", { name: "Run" });
  expect(picker).toHaveValue(other.id);
  await userEvent.selectOptions(picker, run.id);
  await userEvent.type(screen.getByRole("textbox", { name: "Prompt" }), "my comparison");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  const result = await screen.findByRole("region", { name: "Measured neuron calculation" });
  fail = true;
  await act(async () => { await client.invalidateQueries({ queryKey: ["runs"] }); });
  expect(await screen.findByRole("alert")).toHaveTextContent("Could not refresh runs.");
  expect(result).toBeVisible();
  expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("my comparison");

  fail = false;
  await userEvent.click(screen.getByRole("button", { name: "Try again" }));
  await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
  expect(screen.getByRole("combobox", { name: "Run" })).toHaveValue(run.id);
  expect(screen.getByRole("textbox", { name: "Prompt" })).toHaveValue("my comparison");
  expect(result).toBeVisible();
});

it("offers retry without a cached experiment when the first run list fails", async () => {
  fakeFetch({ "/api/runs": { status: 503, body: { error: { code: "unavailable", message: "No run list received." } } } });
  renderWithApp(<CheckpointLesson />);
  expect(await screen.findByRole("alert")).toHaveTextContent("No run list received.");
  expect(screen.getByRole("button", { name: "Try again" })).toBeVisible();
  expect(screen.queryByText(/last run list/)).toBeNull();
  expect(screen.queryByRole("combobox", { name: "Run" })).toBeNull();
});

it("writes out the GELU step with the returned numbers and draws the curve with the neuron's point", async () => {
  fakeFetch({ "/api/runs": { body: [run] }, [path]: { body: answer } });
  renderWithApp(<CheckpointLesson />);
  await userEvent.type(await screen.findByRole("textbox", { name: "Prompt" }), "a b");
  await userEvent.click(screen.getByRole("button", { name: "Calculate" }));
  expect(await screen.findByText("2 × Φ(2) = 2 × 0.97725 = 1.9545")).toBeVisible();
  expect(screen.getByText("1.9545", { selector: "code" })).toBeVisible();
  expect(screen.getByRole("img", { name: /GELU curve.*input 2 and output 1\.9545/ })).toBeVisible();
  expect(screen.getByRole("link", { name: "GELU" })).toHaveAttribute("href", expect.stringContaining("glossary"));
  expect(screen.getByText(/Each input is one of the 2 numbers that stand for "�" .*after attention and layer normalisation/)).toBeVisible();
});
