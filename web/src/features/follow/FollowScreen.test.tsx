import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Link, MemoryRouter } from "react-router";
import { beforeEach, expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { FollowScreen } from "./FollowScreen";
import { expectEveryControlExplained } from "../../test/explained";
import { clearLesson, readLesson } from "./session";

const run = { id: "abcdefabcdef", kind: "gpt", status: "stopped", checkpoints: [0], config: { dataset_id: "123456789abc" } };
const manifest = { run_id: run.id, step: 0, revision: "a".repeat(64), kind: "gpt", format: "checkpoint", file_bytes: 2000,
  architecture: { vocab_size: 4, n_layer: 1, n_head: 1, n_embd: 8, block_size: 2, head_size: 8, dropout: 0,
    use_position: true, use_causal_mask: true, use_residual: true, use_layer_norm: true, use_mlp: true,
    tie_weights: true, parameter_count: 1040, parameter_bytes: 4160 },
  settings: { seed: 1, batch_size: 1, steps: 32, learning_rate: 0.003, weight_decay: 0.1, warmup_steps: 0, grad_clip: 1, sampling: "random" },
  tokeniser: { id: "fedcbafedcba", type: "char", sha256: "b".repeat(64) }, capabilities: [] };
const targets = { source: { run_id: run.id, step: 0, revision: manifest.revision, format: "checkpoint" }, mode: "next_batch", split: "train",
  tokeniser: manifest.tokeniser, dataset: { id: "123456789abc", split_text_match: true }, saved_shape: [1, 2], shown_shape: [1, 2],
  stream_tokens: 100, rows: [{ batch_row: 0, stream_start: 5, column: 0, ids: [1, 2, 3], inputs: [1, 2], targets: [2, 3],
    pieces: [1, 2, 3].map((id) => ({ id, text: ["", "c", "a", "t"][id], kind: "piece", bytes_hex: null })), decoded_text: "cat" }],
  mask: { enabled: true, input_positions: 2, positions: [0, 1], visible_counts: [1, 2], cells: [[true, false], [true, true]] }, excerpt: null,
  next_batch: { status: "reproduced", update: 1, sampling: "random", epoch: null, reason: null } };
function setup(empty = false, client = new QueryClient({ defaultOptions: { queries: { retry: false } } })) {
  const fetch = fakeFetch({ "/api/datasets/123456789abc": { body: { id: "123456789abc", private: false, name: "Practice" } }, "/api/runs?read_only=true": { body: empty ? [] : [run] }, "/api/runs": { body: empty ? [] : [run] },
    [`POST /api/runs/${run.id}/model-state`]: { body: manifest }, "POST /api/model-targets/read": { body: targets } });
  render(<QueryClientProvider client={client}>
    <MemoryRouter><FollowScreen /></MemoryRouter></QueryClientProvider>);
  return fetch;
}
beforeEach(clearLesson);
it("explains absence of a model and offers the tiny laboratory", async () => {
  setup(true);
  expect(await screen.findByRole("link", { name: /tiny laboratory/i })).toBeInTheDocument();
  expect(screen.getByText(/No saved model yet/i)).toBeInTheDocument();
});
it("follows one verified example through stages without another calculation on navigation", async () => {
  const fetch = setup(); const user = userEvent.setup();
  await user.selectOptions(await screen.findByLabelText("Training run"), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole("button", { name: "Follow this example" }));
  await screen.findByRole("heading", { name: "Start with writing" });
  const requests = fetch.mock.calls.length;
  await user.click(screen.getByRole("button", { name: "6. Build the initial model" }));
  expect(screen.getByText("1,040")).toBeInTheDocument();
  await user.selectOptions(screen.getByLabelText("Detail"), "technical");
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Next stage" }));
  expect(readLesson()?.targets.rows[0]?.inputs).toEqual([1, 2]);
  expect(readLesson()?.stage).toBe(6);
  expect(fetch).toHaveBeenCalledTimes(requests);
  await user.click(screen.getByRole("button", { name: "Clear lesson" }));
  await waitFor(() => expect(readLesson()).toBeNull());
});

it("locks source controls while its exact saved selection is being opened", async () => {
  const user = userEvent.setup();
  const pending = new Promise<Response>(() => {});
  fakeFetch({ '/api/datasets/123456789abc': { body: { id: '123456789abc', private: false, name: 'Practice' } }, '/api/runs?read_only=true': { body: [run] }, [`POST /api/runs/${run.id}/model-state`]: () => pending });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><FollowScreen /></MemoryRouter></QueryClientProvider>);
  await user.selectOptions(await screen.findByLabelText('Training run'), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole('button', { name: 'Follow this example' }));
  expect(screen.getByLabelText('Training run')).toBeDisabled();
  expect(screen.getByLabelText('Saved step')).toBeDisabled();
  expect(screen.getByLabelText('Example')).toBeDisabled();
});

it("revokes retained source values when the current dataset becomes private", async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  setup(false, client); const user = userEvent.setup();
  await user.selectOptions(await screen.findByLabelText('Training run'), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole('button', { name: 'Follow this example' }));
  await screen.findByRole('heading', { name: 'Start with writing' });
  act(() => client.setQueryData(['datasets', '123456789abc'], { id: '123456789abc', name: 'Practice', private: true }));
  await waitFor(() => expect(readLesson()).toBeNull());
  expect(screen.queryByRole('heading', { name: 'Start with writing' })).not.toBeInTheDocument();
});

it('uses draft head and weight choices only on explicit capture and keeps the draft after refusal', async () => {
  const user = userEvent.setup();
  const fetch = fakeFetch({ '/api/datasets/123456789abc': { body: { id: '123456789abc', private: false, name: 'Practice' } },
    '/api/runs?read_only=true': { body: [run] }, [`POST /api/runs/${run.id}/model-state`]: { body: { ...manifest, architecture: { ...manifest.architecture, n_layer: 2, n_head: 2 } } },
    'POST /api/model-targets/read': { body: targets },
    'POST /api/model-tensors/catalogue': { body: { manifest, tensors: [
      { name: 'tok_emb.weight', shape: [4,8] }, { name: 'blocks.1.attn.c_proj.weight', shape: [8,8] } ] } },
    'POST /api/model-debugger/start': { status: 409, body: { error: { code: 'debugger_busy', message: 'Another capture is running.' } } },
  });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}><MemoryRouter><FollowScreen /></MemoryRouter></QueryClientProvider>);
  await user.selectOptions(await screen.findByLabelText('Training run'), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole('button', { name: 'Follow this example' }));
  await screen.findByRole('heading', { name: 'Start with writing' });
  await user.click(screen.getByRole('button', { name: '7. Look up a token vector' }));
  await user.click(screen.getByText('Choose a layer, attention head and weight to capture'));
  await user.selectOptions(screen.getByLabelText('Transformer layer'), '1');
  await user.selectOptions(screen.getByLabelText('Attention head'), '1');
  await user.click(screen.getByRole('button', { name: 'Read saved weight names' }));
  await user.selectOptions(await screen.findByLabelText('Weight tensor'), 'blocks.1.attn.c_proj.weight');
  expectEveryControlExplained();
  const column = screen.getByLabelText('First weight column'); await user.clear(column); await user.type(column, '3');
  expect(fetch.mock.calls.some(([url]) => url === '/api/model-debugger/start')).toBe(false);
  await user.click(screen.getByRole('button', { name: 'Capture one isolated update' }));
  await screen.findByText('Another capture is running.');
  const call = fetch.mock.calls.find(([url]) => url === '/api/model-debugger/start')!;
  expect(JSON.parse(String(call[1]?.body)).probe).toMatchObject({ name: 'blocks.1.attn.c_proj.weight', layer: 1, head: 1, column: 3, columns: 5 });
  expect(readLesson()?.probeDraft?.head).toBe(1);
  expect(readLesson()?.capture).toBeUndefined();
});

it('keeps final saves readable but does not offer another training update', async () => {
  setup(); const user = userEvent.setup();
  await user.selectOptions(await screen.findByLabelText('Training run'), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole('button', { name: 'Follow this example' }));
  await screen.findByRole('heading', { name: 'Start with writing' });
  const value = readLesson()!;
  value.observation.manifest.settings.steps = 0;
  await user.click(screen.getByRole('button', { name: '7. Look up a token vector' }));
  expect(screen.getByText(/final scheduled step/)).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Capture one isolated update' })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Calculate this prediction' })).toBeInTheDocument();
});

it('returns to an authorised private lesson only after fresh dataset verification', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const user = userEvent.setup();
  const privateRun = { ...run, config: { ...run.config, trained_on: { dataset_private: true, dataset_id: '123456789abc', dataset_name: 'Private notes' } } };
  const routes = { '/api/runs?read_only=true': { body: [privateRun] },
    [`POST /api/runs/${run.id}/model-state`]: { body: manifest }, 'POST /api/model-targets/read': { body: targets } };
  fakeFetch({ ...routes, '/api/datasets/123456789abc': { body: { id: '123456789abc', name: 'Private notes', private: true } } });
  const mount = () => render(<QueryClientProvider client={client}><MemoryRouter><FollowScreen /></MemoryRouter></QueryClientProvider>);
  const first = mount();
  await user.selectOptions(await screen.findByLabelText('Training run'), run.id);
  await user.click(await screen.findByRole('checkbox', { name: 'Use this private model' }));
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole('button', { name: 'Follow this example' }));
  await screen.findByRole('heading', { name: 'Start with writing' });
  await user.click(screen.getByRole('button', { name: '6. Build the initial model' }));
  const saved = readLesson(); first.unmount();
  let finish!: (value: Response) => void;
  fakeFetch({ ...routes, '/api/datasets/123456789abc': () => new Promise<Response>(resolve => { finish = resolve; }) });
  mount();
  await waitFor(() => expect(finish).toBeDefined());
  expect(screen.queryByRole('heading', { name: 'Build the initial model' })).not.toBeInTheDocument();
  expect(readLesson()).toBe(saved);
  await act(async () => finish(new Response(JSON.stringify({ id: '123456789abc', name: 'Private notes', private: true }), { headers: { 'Content-Type': 'application/json' } })));
  await screen.findByRole('heading', { name: 'Build the initial model' });
  expect(readLesson()?.stage).toBe(5);
});

it("keeps the verified occurrence and original deadline through all three reading modes", async () => {
  const fetch = setup(); const user = userEvent.setup();
  await user.selectOptions(await screen.findByLabelText("Training run"), run.id);
  await user.selectOptions(screen.getByLabelText("Example"), "next_batch");
  await user.click(screen.getByRole("button", { name: "Follow this example" }));
  await screen.findByRole("heading", {name: "What follows this token in the training text?"});
  await user.click(screen.getByRole("button", {name:"Position 1, token 2"}));
  const calls = fetch.mock.calls.length, deadline = readLesson()?.expires;
  for (const name of ["Explore","Inspect","Learn"]) await user.click(screen.getByRole("button", {name}));
  expect(readLesson()?.expires).toEqual(deadline);
  expect(readLesson()?.position).toBe(1);
  expect(screen.getByLabelText("Selected token").textContent).toBe("a");
  // The selector counts from 0, like the position buttons above it.
  expect(screen.getByRole("combobox", { name: "Prediction position" })).toHaveDisplayValue('1 · "a" · ID 2');
  expect(fetch.mock.calls.length).toBe(calls);
});

it("cancels an unfinished read when a new link names another run, step and revision", async () => {
  const user = userEvent.setup();
  const other = {...run,id:"aaaaaaaaaaaa",checkpoints:[2]};
  const revision = "c".repeat(64);
  let finishOld!: (reply:Response)=>void;
  const oldResponse = new Promise<Response>(resolve=>{finishOld=resolve;});
  const fetch = fakeFetch({
    "/api/runs?read_only=true":{body:[run,other]},
    "/api/datasets/123456789abc":{body:{id:"123456789abc",private:false}},
    [`POST /api/runs/${run.id}/model-state`]:()=>oldResponse,
    [`POST /api/runs/${other.id}/model-state`]:{body:{...manifest,run_id:other.id,step:2,revision}},
    "POST /api/model-targets/read":{body:{...targets,mode:"stream_window",source:{...targets.source,run_id:other.id,step:2,revision}}},
  });
  render(<QueryClientProvider client={new QueryClient({defaultOptions:{queries:{retry:false}}})}>
    <MemoryRouter initialEntries={[{pathname:"/learn/follow",search:`?run=${run.id}&step=0`,state:{revision:manifest.revision}}]}>
      <Link to={`/learn/follow?run=${other.id}&step=2`} state={{revision}}>Other saved model</Link>
      <FollowScreen/>
    </MemoryRouter></QueryClientProvider>);
  const begin = await screen.findByRole("button",{name:"Follow this example"});
  await waitFor(()=>expect(begin).toBeEnabled());
  await user.click(begin);
  const old = fetch.mock.calls.find(([url])=>String(url).includes(run.id+"/model-state"))!;
  await user.click(screen.getByRole("link",{name:"Other saved model"}));
  expect(old[1]?.signal?.aborted).toBe(true);
  expect(screen.getByLabelText("Training run")).toHaveValue(other.id);
  expect(screen.getByLabelText("Saved step")).toHaveValue("2");
  await act(async ()=>finishOld(Response.json(manifest)));
  const replacement = screen.getByRole("button",{name:"Follow this example"});
  await waitFor(()=>expect(replacement).toBeEnabled());
  await user.click(replacement);
  await screen.findByRole("heading",{name:"What follows this token in the training text?"});
  expect(readLesson()?.observation.selection.revision).toBe(revision);
  const request = fetch.mock.calls.find(([url])=>String(url).includes(other.id+"/model-state"))!;
  expect(JSON.parse(String(request[1]?.body))).toMatchObject({step:2,expected_revision:revision});
  expect(fetch.mock.calls.filter(([url])=>String(url).includes("/model-targets/read"))).toHaveLength(1);
});

it("refuses another file format for a linked training example before reading its text", async () => {
  const user = userEvent.setup();
  const both = { ...run, checkpoints: [0, 2], snapshots: [2], steps_available: [0, 2] };
  const endpoint = `/api/runs/${run.id}/model-state`;
  const fetch = fakeFetch({
    "/api/runs?read_only=true": { body: [both] },
    "/api/datasets/123456789abc": { body: { id: "123456789abc", private: false } },
    [`POST ${endpoint}`]: { body: { ...manifest, step: 2, format: "checkpoint" } },
  });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
    <MemoryRouter initialEntries={[`/learn/follow?run=${run.id}&step=2&format=snapshot`]}><FollowScreen /></MemoryRouter>
  </QueryClientProvider>);
  const begin = await screen.findByRole("button", { name: "Follow this example" });
  await waitFor(() => expect(begin).toBeEnabled());
  await user.click(begin);
  expect(await screen.findByRole("alert")).toHaveTextContent("The server did not verify the selected saved state.");
  expect(fetch.mock.calls.filter(([url]) => url === "/api/model-targets/read")).toHaveLength(0);
  const [, init] = fetch.mock.calls.find(([url]) => url === endpoint)!;
  expect(JSON.parse(String(init?.body))).toMatchObject({ step: 2, format: "snapshot" });
});

it.each(["?format=snapshot", "?run=invalid&step=0&format=checkpoint", `?run=${run.id}&step=0&step=2&format=snapshot`])(
  "refuses an exact format link with malformed save coordinates %s", async search => {
    const fetch = fakeFetch({});
    render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <MemoryRouter initialEntries={[`/learn/follow${search}`]}><FollowScreen /></MemoryRouter>
    </QueryClientProvider>);
    expect(await screen.findByRole("heading", { name: "Requested save unavailable" })).toBeVisible();
    expect(fetch).not.toHaveBeenCalled();
  });

it("explains where a chosen window starts and identifies the reproduced next batch", async () => {
  const fetch = setup();
  const user = userEvent.setup();
  await user.selectOptions(await screen.findByLabelText("Training run"), run.id);
  expect(screen.getByLabelText("Start at token")).toHaveAccessibleDescription(/0 starts at the first token/);
  expectEveryControlExplained();
  const example = screen.getByLabelText("Example");
  await user.selectOptions(example, "next_batch");
  expect(example).toHaveAccessibleDescription(/recreates the next batch from the checkpoint.*No training starts/);
  expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST")).toHaveLength(0);
  await user.click(screen.getByRole("button", { name: "Follow this example" }));
  expect(await screen.findByRole("region", { name: "Training example" })).toHaveTextContent(
    "Reproduced batch for update 1 from saved step 0",
  );
  await user.click(screen.getByRole("button", { name: "7. Look up a token vector" }));
  // Changed on purpose: the flow carries this example's own token going in and says what
  // fills in the row coming out, not a vocabulary box; the stage's reason is a line of its own.
  const flow = screen.getByRole("figure", { name: "Your example at this stage: what goes in and what comes out" });
  expect(flow).not.toHaveTextContent(/Selected token ID|One row of the embedding table/);
  expect(flow).toHaveTextContent(/Goes in\s*ID \d+ \(/);
  expect(flow).toHaveTextContent("Select row");
  expect(flow).toHaveTextContent("Calculate this prediction or capture an update to read it.");
  expect(flow).toHaveTextContent("Next: Add position information (stage 8).");
  expect(screen.getByText("A dictionary number alone offers no useful pattern", { exact: false })).toBeVisible();
  expect(screen.getByRole("button", { name: "Capture one isolated update" })).toHaveAccessibleDescription(/one update on a temporary copy/);
  expect(screen.getByRole("button", { name: "Calculate this prediction" })).toHaveAccessibleDescription(/uses the saved weights in evaluation mode/);
  expectEveryControlExplained();
});

it("names the journey before the form and labels each run with its dataset, tokeniser and saves", async () => {
  fakeFetch({ "/api/runs?read_only=true": { body: [{ ...run, config: { ...run.config, tokeniser_id: "t1" } }] },
    "/api/datasets": { body: [{ id: "123456789abc", name: "Practice" }] },
    "/api/tokenisers": { body: [{ id: "t1", type: "bpe", dataset_id: "123456789abc", vocab_size: 300 }] } });
  render(<QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
    <MemoryRouter><FollowScreen /></MemoryRouter></QueryClientProvider>);
  expect(await screen.findByRole("option", { name: "Practice · byte-pair tokeniser · Stopped · 1 save up to step 0 · abcdef" })).toBeInTheDocument();
  expect(screen.getByText(/follow it through 18 stages: text becomes token IDs/)).toBeVisible();
});
