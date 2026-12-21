import { screen, waitFor, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ModelTree } from "./ModelTree";
import type { Tree } from "./api";
import measured from "./treeFixture.json";

// A real tree, grown on this computer from a Tiny GPT fine-tune (see the guide's measurements).
const tree = measured as unknown as Tree;
const limits = { ranks: [1, 2, 4, 8], default_rank: 4, min_learning_rate: 1e-5, max_learning_rate: 0.01, merge_tolerance: 1e-4 };
const child = {
  id: tree.fine_tune_run, kind: "gpt", status: "finished", step: 200, total_steps: 200, checkpoints: [0, 200], steps_available: [0, 200],
  last_val_loss: 1.6483518302440643, config: { learning_rate: 0.001, native_fine_tuning: { version: 1 }, trained_on: { dataset_private: false } },
};
const summary = { id: tree.id, made_at: tree.made_at, fine_tune_run: tree.fine_tune_run, private: false, dataset: tree.dataset, rank: 4 };
const sources = Object.fromEntries(["lora_layer", "lora_merge", "weight_average", "quantise_affine"]
  .map(name => ["/api/source/" + name, { body: { name, title: name, file: "server/modellab/model/lora.py", start_line: 1, code: "x = 1" } }]));

function mount(routes: Replies = {}, path = "/model-tree") {
  const net = fakeFetch({ ...sources, "/api/model-tree/limits": { body: limits }, "/api/runs?read_only=true": { body: [child] },
    "/api/model-tree/trees": { body: [summary] }, [`/api/model-tree/trees/${tree.id}`]: { body: tree }, ...routes });
  renderWithApp(<Routes><Route path="/model-tree" element={<ModelTree />} /></Routes>, { path });
  return net;
}

it("shows the loading state while the saved trees are read", async () => {
  mount({ "/api/model-tree/trees": () => new Promise(() => undefined) });
  expect(await screen.findByText("Loading saved trees…")).toBeInTheDocument();
});

it("invites the person to fine-tune first when no fine-tune has finished, and says no tree is grown", async () => {
  mount({ "/api/runs?read_only=true": { body: [] }, "/api/model-tree/trees": { body: [] } });
  expect(await screen.findByText("No finished fine-tune yet")).toBeInTheDocument();
  expect(screen.getByRole("link", { name: "Fine-tune a saved GPT" })).toHaveAttribute("href", "/train/fine-tune");
  expect(await screen.findByText("No tree grown yet")).toBeInTheDocument();
});

it("shows the error state with a retry when the trees cannot be read", async () => {
  mount({ "/api/model-tree/trees": { status: 500, body: { error: { code: "broken", message: "The trees are unreadable.", hint: "Try again." } } } });
  expect(await screen.findByText("The trees are unreadable.")).toBeInTheDocument();
  expect(screen.getAllByRole("button", { name: "Try again" }).length).toBeGreaterThan(0);
});

it("draws the measured tree, and choosing a model focuses its evidence", async () => {
  const user = userEvent.setup();
  mount();
  const drawing = await screen.findByRole("list", { name: /The model tree/ });
  const cards = within(drawing).getAllByRole("button");
  expect(cards.map(card => card.querySelector(".tree-node__label")?.textContent)).toEqual(
    ["Base", "Full fine-tune", "Adapter (LoRA, rank 4)", "Adapter merged into base", "8-bit copy", "4-bit copy", "Average of two fine-tunes"]);
  expect(cards[0]).toHaveAttribute("aria-pressed", "true");
  // The adapter: 1,536 numbers learned, a 7,024-byte file beside a 116,320-byte base.
  expect(cards[2]).toHaveTextContent("6.9 KiB file · 1,536 numbers learned");
  const table = screen.getByRole("table");
  expect(within(table).getByRole("rowheader", { name: "Adapter (LoRA, rank 4)" }).closest("tr")).toHaveTextContent("base.safetensors + adapter.safetensors");
  await user.click(cards[3]!);
  const heading = screen.getByRole("heading", { name: "Adapter merged into base: how it was made" });
  expect(heading).toHaveFocus();
  expect(screen.getByText(/Checked: on 5,120 held-back positions/)).toHaveTextContent("within the tolerance of 1e-4");
  await user.click(cards[6]!);
  expect(screen.getByRole("heading", { name: "Average of two fine-tunes: how it was made" })).toHaveFocus();
  expect(screen.getByText(/its held-back loss is 2.474/)).toHaveTextContent("between its two parents");
  await user.click(cards[5]!);
  expect(screen.getByText(/One real row before and after/)).toBeInTheDocument();
  expect(screen.getByText(/This is a teaching quantiser/)).toBeInTheDocument();
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();
});

it("names the change matrix's rows and columns by their index in the saved weight, from 0", async () => {
  const user = userEvent.setup();
  mount();
  const drawing = await screen.findByRole("list", { name: /The model tree/ });
  await user.click(within(drawing).getAllByRole("button")[1]!);
  // The largest change in the fixture's full fine-tune, by size: its row and column as the tensor indexes them.
  let best = { row: 0, col: 0, size: -1 };
  tree.layer.full_change.forEach((line, row) => line.forEach((value, col) => {
    if (Math.abs(value) > best.size) best = { row, col, size: Math.abs(value) };
  }));
  const strongest = document.querySelector(".tree-change .heatmap__strongest")!;
  expect(strongest.textContent).toContain(`Row ${best.row} → Column ${best.col} `);
  expect(strongest.textContent).not.toMatch(/\brow \d/);
});

it("names each fine-tune by what it was trained on with a short id, and writes learning rates as plain decimals (lab-bnc, lab-1tt)", async () => {
  const user = userEvent.setup();
  mount({ "/api/runs?read_only=true": { body: [{ ...child, config: { ...child.config, learning_rate: 0.00005, trained_on: { dataset_private: false, dataset_name: "Hen notes" } } }] },
    "/api/model-tree/trees": { body: [] } });
  const choice = within(await screen.findByRole("combobox", { name: "Fine-tune to grow from" })).getByRole("option");
  expect(choice).toHaveTextContent(`Hen notes · 200 updates · validation loss 1.648 · ${child.id.slice(0, 6)}`);
  expect(choice.textContent).not.toContain(child.id);
  const rate = screen.getByRole("spinbutton", { name: "Adapter learning rate" });
  expect(rate).toHaveAttribute("placeholder", "0.00005 (the fine-tune’s)");
  await user.type(rate, "0.5");
  expect(screen.getByRole("alert")).toHaveTextContent("Choose a learning rate from 0.00001 to 0.01");
});

it("grows a tree with the chosen rank and the fine-tune's learning rate, then opens it", async () => {
  const user = userEvent.setup();
  let posted: unknown;
  mount({
    "/api/model-tree/trees": { body: [] },
    "POST /api/model-tree/grow": init => { posted = JSON.parse(String(init?.body)); return { body: { job_id: "j1" } }; },
    "/api/model-tree/jobs/j1": { body: { state: "completed", stage: "saving", done: 0, total: 0, elapsed_seconds: 0.52, tree_id: tree.id } },
  });
  await user.selectOptions(await screen.findByRole("combobox", { name: "Adapter rank" }), "8");
  await user.click(screen.getByRole("button", { name: "Grow the tree" }));
  expect(posted).toEqual({ run_id: child.id, rank: 8, learning_rate: null, confirm_private: false });
  expect(await screen.findByText("Grown in 0.52 s on this computer.")).toBeInTheDocument();
});

it("refuses an out-of-range learning rate before sending, and needs consent for a private fine-tune", async () => {
  const user = userEvent.setup();
  const net = mount({ "/api/runs?read_only=true": { body: [{ ...child, config: { ...child.config, trained_on: { dataset_private: true } } }] } });
  const grow = await screen.findByRole("button", { name: "Grow the tree" });
  expect(grow).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "Use this fine-tune’s private data" }));
  expect(grow).toBeEnabled();
  await user.type(screen.getByRole("spinbutton", { name: "Adapter learning rate" }), "0.5");
  expect(screen.getByRole("alert")).toHaveTextContent("Choose a learning rate from");
  expect(grow).toBeDisabled();
  await waitFor(() => expect(net.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0));
});

it("asks before opening a private tree", async () => {
  const user = userEvent.setup();
  mount({ "/api/model-tree/trees": { body: [{ ...summary, private: true }] }, [`/api/model-tree/trees/${tree.id}?confirm_private=true`]: { body: { ...tree, private: true } } });
  await user.click(await screen.findByRole("checkbox", { name: "Open this private tree" }));
  expect(await screen.findByRole("list", { name: /The model tree/ })).toBeInTheDocument();
});

it("deletes the chosen tree after its preview, keeps its fine-tune and focuses the line saying what went", async () => {
  const user = userEvent.setup();
  let trees = [summary];
  const name = `Model tree grown from fine-tune ${tree.fine_tune_run} (adapter rank 4)`;
  const net = mount({
    "/api/model-tree/trees": () => ({ body: trees }),
    [`/api/deletions/model-tree/${tree.id}`]: { body: { items: [{ id: tree.id, kind: "model tree", name, path: `model_tree/${tree.id}`, files: 8, bytes: 400_000, used_by: [] }],
      files: 8, bytes: 400_000, used_by: [], working: null, token: "1.t" } },
    [`POST /api/deletions/model-tree/${tree.id}`]: () => { trees = []; return { body: { files: 8, bytes: 400_000, deleted: [] } }; },
  });
  await screen.findByRole("list", { name: /The model tree/ });
  await user.click(screen.getByRole("button", { name: "Delete this tree" }));
  const question = await screen.findByRole("region", { name: "Delete this model tree?" });
  expect(question).toHaveTextContent(name);
  expect(question).toHaveTextContent("The fine-tune it was grown from is kept, with its own saves.");
  expectEveryControlExplained();
  await user.click(within(question).getByRole("button", { name: "Delete what is listed" }));
  const done = await screen.findByText(`Deleted the model tree grown from fine-tune ${tree.fine_tune_run} (adapter rank 4) (400 kB).`);
  await waitFor(() => expect(done).toHaveFocus());
  expect(await screen.findByText("No tree grown yet")).toBeInTheDocument();
  expect(net.mock.calls.some(([url, init]) => String(url) === `/api/deletions/model-tree/${tree.id}` && (init as RequestInit | undefined)?.method === "POST")).toBe(true);
});

it("links the words for the four kinds of model at first use: matrices' rank and 8-bit", async () => {
  mount();
  const flow = await screen.findByRole("figure", { name: "The four branches of the tree" });
  expect(await within(flow).findByRole("link", { name: "8-bit or 4-bit" })).toHaveAttribute("href", "/guides/glossary#affine-quantisation-scale-zero-point-8-bit-4-bit");
  expect(within(flow).getByRole("link", { name: "matrices" })).toHaveAttribute("href", "/guides/glossary#matrix-rank-low-rank-rank-of-an-adapter");
});
