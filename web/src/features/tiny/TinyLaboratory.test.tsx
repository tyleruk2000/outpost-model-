import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { expectEveryControlExplained } from "../../test/explained";
import { expectGlossaryAtFirstUse } from "../../test/glossaryFirstUse";
import { glossaryAnchor } from "../../content/guideGlossary";
import TinyLaboratory from "./TinyLaboratory";
import { TinyEvidence } from "./TinyEvidence";
import type { Detail } from "./types";

it("opens on a recipe and creates only on an explicit Initialise", async () => {
  const calls: unknown[] = [];
  fakeFetch({ "/api/tiny-laboratory/runs": { body: { runs: [], total_bytes: 0 } },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    "POST /api/tiny-laboratory/runs": init => {
      calls.push(JSON.parse(String(init?.body)));
      return Response.json({ error: { code: "test", message: "Test refusal" } }, { status: 409 });
    } });
  renderWithApp(<TinyLaboratory />);
  const start = await screen.findByRole("button", { name: "Initialise" });
  const jump = screen.getByRole("link", { name: "Set up starting weights" });
  const setup = screen.getByRole("heading", { name: "Start before the first update" });
  const recipe = screen.getByRole("figure", { name: "Same recipe line, different tokens" });
  expect(jump).toHaveAttribute("href", "#" + setup.id);
  expect(setup).toHaveAttribute("tabindex", "-1");
  expect(start.compareDocumentPosition(recipe) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  // The empty screen's three generic boxes are gone; the recipe line itself shows where the answers come from.
  expect(screen.queryByRole("figure", { name: "How text teaches this model" })).not.toBeInTheDocument();
  expect(recipe).toHaveTextContent("The line supplies its own answers. With Character tokens the answer after “the red h” is “e”; with Whole-word tokens the answer after “the red” is a space, then “hen”. Training compares the model’s chances with each answer and adjusts its weights.");
  expect(calls).toHaveLength(0);
  expectEveryControlExplained();
  fireEvent.change(screen.getByLabelText("Planned updates"), { target: { value: "3" } });
  fireEvent.click(start);
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(calls[0]).toMatchObject({ horizon: 3, dataset_id: null, tokeniser_id: null, recipe_tokeniser: "char" });
  expect(await screen.findByText("Test refusal")).toBeInTheDocument();
});

it("compares the same recipe line and uses whole-word only for new recipe runs", async () => {
  const id = "123456789abc";
  const calls: Record<string, unknown>[] = [];
  fakeFetch({
    "/api/tiny-laboratory/runs": { body: { runs: [], total_bytes: 0 } },
    "/api/datasets": { body: [{ id, name: "Own text", status: "ready" }] },
    "/api/tokenisers": { body: [{ id, type: "word", dataset_id: id, status: "ready", vocab_size: 19 }] },
    "POST /api/tiny-laboratory/runs": init => {
      calls.push(JSON.parse(String(init?.body)));
      return Response.json({ error: { code: "test", message: "Test refusal" } }, { status: 409 });
    },
  });
  renderWithApp(<TinyLaboratory />);
  const method = screen.getByLabelText("Recipe tokeniser");
  expect(method).toHaveValue("char");
  expect(within(screen.getByRole("list", { name: "Character tokens" })).getAllByRole("listitem")).toHaveLength(28);
  const words = within(screen.getByRole("list", { name: "Whole-word tokens" })).getAllByRole("listitem");
  expect(words.map(piece => piece.textContent)).toEqual(["the", "␣", "red", "␣", "hen", "␣", "sat", "␣", "on", "␣", "the", "␣", "mat", ".", "↵"]);
  // Each box keeps the shared token styling as well as its alternating colour.
  expect(words.map(piece => piece.querySelector("code")?.className)).toEqual(words.map((_, i) => `token token--${i % 2 ? "b" : "a"}`));
  expect(screen.getByText(/unknown ID 0/)).toBeInTheDocument();

  fireEvent.change(method, { target: { value: "word" } });
  fireEvent.click(screen.getByRole("button", { name: "Initialise" }));
  expect(await screen.findByText("Test refusal")).toBeInTheDocument();
  expect(calls[0]).toMatchObject({ dataset_id: null, tokeniser_id: null, recipe_tokeniser: "word" });

  await screen.findByRole("option", { name: "Own text" });
  fireEvent.change(screen.getByLabelText("Training text"), { target: { value: id } });
  expect(screen.queryByLabelText("Recipe tokeniser")).toBeNull();
  await screen.findByRole("option", { name: /Whole-word · 19 entries/ });
  fireEvent.change(screen.getByLabelText("Matching tokeniser"), { target: { value: id } });
  fireEvent.click(screen.getByRole("button", { name: "Initialise" }));
  await waitFor(() => expect(calls).toHaveLength(2));
  expect(calls[1]).toMatchObject({ dataset_id: id, tokeniser_id: id });
  expect(calls[1]).not.toHaveProperty("recipe_tokeniser");
});

it("selects every saved cell locally, including the last partial page", async () => {
  const after = Array.from({ length: 40 }, (_, i) => i / 100);
  renderWithApp(<TinyEvidence depth="Technical" trace={{
    step: 0, run_id: "a", revision: "b", source_revision: null, weight_bytes: 160, optimiser_bytes: 0,
    activation_bytes: 0, parameters: { "pos_emb.weight": { shape: [5, 8], after } },
  }} />);
  fireEvent.click(screen.getByRole("button", { name: "Inspect" }));
  fireEvent.click(await screen.findByRole("button", { name: "Next cells" }));
  fireEvent.click(screen.getByRole("button", { name: "Select [4, 7]" }));
  expect(screen.getByText(/Selected \[4, 7\]/)).toBeInTheDocument();
});

it.each([true, false])("automatically opens only the receipt from this capture (matching request: %s)", async matching => {
  const id = "123456789abc";
  const path = `/api/tiny-laboratory/runs/${id}`;
  const initial: Detail = { id, dataset: "Read this capture", dataset_id: "dataset", tokeniser_id: "tokeniser",
    horizon: 3, step: 0, status: "stopped", disk_bytes: 32,
    private: false, error: null, checkpoints: [0], revision: "a", operations: [],
    receipts: [{ step: 0, revision: "a", source_revision: null, status: "captured", checkpoint_bytes: 4 }] };
  let run = initial;
  let reads = 0;
  let request = "";
  const fetch = fakeFetch({
    "/api/tiny-laboratory/runs": { body: { runs: [run], total_bytes: 32 } }, "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    [path]: () => {
      if (run.status === "running" && ++reads > 1) {
        run = { ...initial, step: 1, status: "stopped", checkpoints: [0, 1], revision: "b",
          receipts: [...initial.receipts, { step: 1, request: matching ? request : "different", revision: "b", source_revision: "a", status: "captured", checkpoint_bytes: 4 }] };
      }
      return Response.json(run);
    },
    [`POST ${path}/advance`]: init => {
      request = JSON.parse(String(init?.body)).request_id;
      run = { ...initial, status: "running" };
      return Response.json(run);
    },
    [`POST ${path}/steps/1`]: { body: { run_id: id, step: 1, revision: "b", source_revision: "a",
      parameters: { bias: { shape: [1], after: [0] } }, weight_bytes: 4, optimiser_bytes: 0, activation_bytes: 0 } },
  });
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("option", { name: /Read this capture/ });
  fireEvent.change(screen.getByLabelText("Lesson run"), { target: { value: id } });
  fireEvent.click(await screen.findByRole("button", { name: "Run one update and capture" }));
  await screen.findByText(/1 of 3 planned updates/);
  if (matching) {
    await waitFor(() => expect(screen.getByRole("region", { name: "Opened saved lesson" })).toHaveFocus());
  } else {
    expect(screen.getByRole("button", { name: "Open captured lesson" })).toBeVisible();
    expect(screen.queryByRole("region", { name: "Opened saved lesson" })).toBeNull();
  }
  expect(fetch.mock.calls.filter(([, init]) => init?.method === "POST").map(([url]) => url))
    .toEqual(matching ? [`${path}/advance`, `${path}/steps/1`] : [`${path}/advance`]);
});

it("keeps earlier evidence available when the latest operation is uncertain", async () => {
  const id = "123456789abc";
  const run = { id, dataset: "Red hen", horizon: 3, step: 0, status: "failed", disk_bytes: 1234,
    private: false, checkpoints: [0], revision: "a", receipts: [{ step: 0, revision: "a", status: "captured", checkpoint_bytes: 512 }],
    operations: [{ status: "uncertain", target: 1, reason: "The result could not be verified." }] };
  fakeFetch({ "/api/tiny-laboratory/runs": { body: { runs: [run], total_bytes: 1234 } },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] },
    [`/api/tiny-laboratory/runs/${id}`]: { body: run },
    [`POST /api/tiny-laboratory/runs/${id}/steps/0`]: { body: { run_id:id, step: 0, revision: "a", weight_bytes: 4,
      optimiser_bytes: 0, activation_bytes: 0, parameters: { bias: { shape: [1], after: [0] } } } } });
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("option", { name: /Red hen/ });
  fireEvent.change(screen.getByLabelText("Lesson run"), { target: { value: id } });
  expect(await screen.findByText(/The result could not be verified/)).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Continue" })).toBeDisabled();
  expect(screen.getByRole("button", { name: "Run one update and capture" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Inspect starting weights" }));
  expect(await screen.findByRole("heading", { name: "Where the numbers start" })).toBeInTheDocument();
  expect(screen.getByText(/Recorded training-forward arrays/)).toBeInTheDocument();
});


it("explains an older continuation count reduced when an update leaves fewer steps", async () => {
  const id = "987654321abc";
  let run = {id,dataset:"Count lesson",horizon:3,step:0,status:"stopped",disk_bytes:0,private:false,
    checkpoints:[0],revision:"a",receipts:[],operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[run],total_bytes:0}},
    "/api/datasets":{body:[]},"/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:()=>Response.json(run),
    [`POST /api/tiny-laboratory/runs/${id}/advance`]:()=>{run={...run,step:1,revision:"b"};return Response.json(run);}});
  renderWithApp(<TinyLaboratory/>);
  await screen.findByRole("option", {name:/Count lesson/});
  fireEvent.change(screen.getByLabelText("Lesson run"), {target:{value:id}});
  const count=await screen.findByLabelText("Steps to continue");
  fireEvent.change(count,{target:{value:"3"}});
  fireEvent.click(screen.getByRole("button",{name:"Run one update and capture"}));
  expect(await screen.findByText(/earlier count of 3 has been reduced to 2/)).toBeVisible();
  expect(count).toHaveValue(2);
  fireEvent.change(count,{target:{value:"25"}});
  expect(screen.getByText(/Enter a whole number from 1 to 2/)).toBeVisible();
  expect(count).toHaveValue(25);
});

it("refuses a captured trace whose saved revision differs from the opened receipt", async () => {
  const id="123456789abc";
  const r={id,dataset:"Example",horizon:4,step:1,status:"stopped",disk_bytes:32,private:false,checkpoints:[1],
    revision:"a",receipts:[{step:1,revision:"a",source_revision:"s",status:"captured",checkpoint_bytes:4}],operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r],total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}, [`POST /api/tiny-laboratory/runs/${id}/steps/1`]:{body:{
      run_id:id, step:1, revision:"wrong", source_revision:"s", parameters:{}, weight_bytes:0, optimiser_bytes:0, activation_bytes:0}}});
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("option",{name:/Example/});
  fireEvent.change(screen.getByLabelText("Lesson run"),{target:{value:id}});
  fireEvent.click(await screen.findByRole("button",{name:"Replay saved update"}));
  expect(await screen.findByText(/does not match the opened receipt/)).toBeVisible();
  expect(screen.queryByRole("group",{name:"How to read this model"})).toBeNull();
});

it("opens the selected captured lesson without applying another training update", async () => {
  const id="123456789abc";
  const r={id,dataset:"Example",horizon:4,step:1,status:"stopped",disk_bytes:32,private:false,checkpoints:[1],
    revision:"a",receipts:[{step:1,revision:"a",source_revision:"s",status:"captured",checkpoint_bytes:4}],operations:[]};
  const fetch=fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r],total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}, [`POST /api/tiny-laboratory/runs/${id}/steps/1`]:{body:{
      run_id:id, step:1, revision:"a", source_revision:"s", parameters:{"tok_emb.weight":{shape:[2,2],after:[.1,.2,.3,.4]}},
      inputs:[0],targets:[1],vocabulary:["a","b"],decoded_input_and_final_target:"ab",forward:{probabilities:{shape:[1,1,2],values:[.4,.6]}},
      weight_bytes:16, optimiser_bytes:0, activation_bytes:8}}});
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("option",{name:/Example/});
  fireEvent.change(screen.getByLabelText("Lesson run"),{target:{value:id}});
  const open=await screen.findByRole("button",{name:"Open captured lesson"});
  expect(fetch.mock.calls.filter(([,init])=>init?.method==="POST")).toHaveLength(0);
  fireEvent.click(open);
  await screen.findByRole("group",{name:"How to read this model"});
  expect(screen.getByRole("heading",{name:"What follows this token in the training text?"})).toBeVisible();
  expect(screen.getByRole("region",{name:"Opened saved lesson"})).toHaveFocus();
  const posts=fetch.mock.calls.filter(([,init])=>init?.method==="POST");
  expect(posts).toHaveLength(1);
  expect(String(posts[0]![0])).toContain(`/runs/${id}/steps/1`);
  expectEveryControlExplained();
});

it("offers saved models to a returning person and keeps the opened one in the address", async () => {
  const id = "123456789abc";
  const r = {id, dataset:"Red hen", horizon:32, step:8, status:"stopped", disk_bytes:32, private:false, checkpoints:[0, 8],
    revision:"a", receipts:[], operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r], total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}});
  renderWithApp(<TinyLaboratory />);
  const saved = await screen.findByRole("navigation", {name:"Continue a saved tiny model"});
  const link = within(saved).getByRole("link", {name:"Red hen · 8 of 32 planned updates"});
  expect(link).toHaveAttribute("href", `/?run=${id}`);
  fireEvent.click(link);
  await waitFor(() => expect(screen.getByLabelText("Lesson run")).toHaveValue(id));
  expect(screen.queryByRole("navigation", {name:"Continue a saved tiny model"})).toBeNull();
});

it("opens the saved model named in the address", async () => {
  const id = "123456789abc";
  const r = {id, dataset:"Red hen", horizon:32, step:8, status:"stopped", disk_bytes:32, private:false, checkpoints:[0, 8],
    revision:"a", receipts:[], operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r], total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}});
  renderWithApp(<TinyLaboratory />, {path:`/tiny-laboratory?run=${id}`});
  expect(screen.getByLabelText("Lesson run")).toHaveValue(id);
  expect(screen.queryByRole("link", {name:"Set up starting weights"})).toBeNull();
});

it("links the form's training words to the glossary where they first appear", async () => {
  fakeFetch({ "/api/tiny-laboratory/runs": { body: { runs: [], total_bytes: 0 } },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] } });
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("button", { name: "Initialise" });
  for (const [name, anchor] of [["training split", "training-split-training"], ["warm-up", "warm-up-steps-warmup_steps-warm-up"],
    ["learning rate", "learning-rate-learning_rate"], ["float32", "fp32-float32"], ["dropout", "dropout-dropout"]] as const) {
    expect(await screen.findByRole("link", { name })).toHaveAttribute("href", `/guides/glossary#${anchor}`);
  }
  // Linking a word keeps the control's description the same text.
  expect(screen.getByLabelText("Planned updates")).toHaveAccessibleDescription(/^The run's fixed number of training updates/);
  expectEveryControlExplained();
  // The form's own prose links its model words too (lab-1tt): every first use is one action from its entry.
  const form = screen.getByRole("region", { name: "Initialise a tiny model" });
  for (const [name, term] of [["weights", "Parameter"], ["step 0", "Step"], ["layer", "Layers"], ["attention head", "Attention heads"],
    ["token", "Token"], ["input positions", "Context length"], ["CPU", "CPU"], ["dataset", "Dataset"], ["tokeniser", "Tokeniser"]] as const) {
    expect(await within(form).findByRole("link", { name })).toHaveAttribute("href", `/guides/glossary#${glossaryAnchor(term)}`);
  }
  expectGlossaryAtFirstUse(form);
});

it("reads a repeated prediction as a rounded percentage", async () => {
  const id="123456789abc";
  const r={id,dataset:"Example",horizon:4,step:1,status:"stopped",disk_bytes:32,private:false,checkpoints:[1],
    revision:"a",receipts:[{step:1,revision:"a",source_revision:"s",status:"captured",checkpoint_bytes:4}],operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r],total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}, [`POST /api/tiny-laboratory/runs/${id}/steps/1`]:{body:{
      run_id:id, step:1, revision:"a", source_revision:"s", parameters:{"tok_emb.weight":{shape:[2,2],after:[.1,.2,.3,.4]}},
      inputs:[0],targets:[1],vocabulary:["a","b"],decoded_input_and_final_target:"ab",forward:{probabilities:{shape:[1,1,2],values:[.4,.6]}},
      weight_bytes:16, optimiser_bytes:0, activation_bytes:8}},
    [`POST /api/tiny-laboratory/runs/${id}/prediction`]:{body:{step:1, trace_step:1, revision:"a", probabilities:[[0.9258066415786743, 0.07419335842132568]]}}});
  renderWithApp(<TinyLaboratory />, {path:`/tiny-laboratory?run=${id}`});
  fireEvent.click(await screen.findByRole("button",{name:"Open captured lesson"}));
  fireEvent.click(await screen.findByRole("button",{name:"Repeat prediction"}));
  expect(await screen.findByText(/At position 0, step 1 gives the true next token "b" a 7.42% chance\./)).toBeVisible();
});

it("keeps the chosen saved step in the address with the run, so a reload returns to it", async () => {
  const { useLocation } = await import("react-router");
  function Address() { return <output data-testid="address">{useLocation().search}</output>; }
  const id="123456789abc";
  const receipt=(step:number)=>({step,revision:`r${step}`,source_revision:null,status:"checkpoint_only",checkpoint_bytes:4});
  const r={id,dataset:"Example",horizon:4,step:2,status:"stopped",disk_bytes:32,private:false,checkpoints:[0,1,2],
    revision:"a",receipts:[receipt(0),receipt(1),receipt(2)],operations:[]};
  fakeFetch({"/api/tiny-laboratory/runs":{body:{runs:[r],total_bytes:32}}, "/api/datasets":{body:[]}, "/api/tokenisers":{body:[]},
    [`/api/tiny-laboratory/runs/${id}`]:{body:r}});
  // Another step is another example: its reading starts again at Learn and position 0.
  renderWithApp(<><TinyLaboratory /><Address /></>, {path:`/tiny-laboratory?run=${id}&step=1&mode=inspect&position=2`});
  const step = await screen.findByLabelText("Saved step");
  expect(step).toHaveValue("1");
  fireEvent.change(step, {target:{value:"0"}});
  await waitFor(() => expect(screen.getByTestId("address")).toHaveTextContent(`?run=${id}&step=0`));
  fireEvent.click(screen.getByRole("button", {name:"Choose another run"}));
  await waitFor(() => expect(screen.getByTestId("address")).toBeEmptyDOMElement());
});

it("says under Planned updates when a run is so short that the learning rate never decays", async () => {
  fakeFetch({ "/api/tiny-laboratory/runs": { body: { runs: [], total_bytes: 0 } }, "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] } });
  renderWithApp(<TinyLaboratory />);
  const box = await screen.findByLabelText("Planned updates");
  expect(screen.queryByText(/never decays/)).toBeNull();
  fireEvent.change(box, { target: { value: "3" } });
  expect(screen.getByText("With 3 updates the warm-up covers every one: the learning rate is 0.001, 0.002, then 0.003 at the last update, and never decays. Choose 5 or more to see it fall.")).toBeVisible();
  fireEvent.change(box, { target: { value: "1" } });
  expect(screen.getByText("With 1 update the warm-up covers it: the learning rate is 0.003 at that update and never decays. Choose 5 or more to see it fall.")).toBeVisible();
  fireEvent.change(box, { target: { value: "5" } });
  expect(screen.queryByText(/never decays/)).toBeNull();
});

it("says that each Initialise with the recipe makes a new dataset and tokeniser, and where they can be removed", async () => {
  fakeFetch({ "/api/tiny-laboratory/runs": { body: { runs: [], total_bytes: 0 } },
    "/api/datasets": { body: [] }, "/api/tokenisers": { body: [] } });
  renderWithApp(<TinyLaboratory />);
  await screen.findByRole("button", { name: "Initialise" });
  const note = screen.getByText(/Each Initialise with the built-in recipe makes a new copy/);
  expect(note).toHaveTextContent("Each Initialise with the built-in recipe makes a new copy of its dataset and tokeniser, even when an earlier copy is saved.");
  expect(within(note).getByRole("link", { name: "Datasets" })).toHaveAttribute("href", "/datasets");
  expect(within(note).getByRole("link", { name: "Tokenisers" })).toHaveAttribute("href", "/tokenisers");
});

it("names each lesson run by its text, tokeniser and saved steps, with a short id", async () => {
  const id = "123456789abcdef0";
  fakeFetch({
    "/api/tiny-laboratory/runs": { body: { runs: [{ id, dataset: "Own text", dataset_id: "d", tokeniser_id: "t",
      tokeniser_type: "char", horizon: 24, step: 3, status: "stopped", disk_bytes: 32, private: false, error: null, checkpoints: [0, 3] }], total_bytes: 32 } },
    "/api/datasets": { body: [{ id: "d", name: "Own text", status: "ready" }] },
    "/api/tokenisers": { body: [{ id: "abcdef0123456789", type: "char", dataset_id: "d", status: "ready", vocab_size: 19 }] },
  });
  renderWithApp(<TinyLaboratory />);
  expect(await screen.findByRole("option", { name: "Own text · character tokeniser · saved to update 3 of 24 · 123456" })).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText("Training text"), { target: { value: "d" } });
  expect(await screen.findByRole("option", { name: "Character · 19 entries · abcdef" })).toBeInTheDocument();
  expect(screen.queryByText(/123456789abc/)).toBeNull();
});
