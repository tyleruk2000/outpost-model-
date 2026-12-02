import { fireEvent, screen, waitFor } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import TinyLaboratory from "./TinyLaboratory";
import { TinyEvidence } from "./TinyEvidence";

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
  expect(calls).toHaveLength(0);
  fireEvent.change(screen.getByLabelText("Planned updates"), { target: { value: "3" } });
  fireEvent.click(start);
  await waitFor(() => expect(calls).toHaveLength(1));
  expect(calls[0]).toMatchObject({ horizon: 3, dataset_id: null, tokeniser_id: null });
  expect(await screen.findByText("Test refusal")).toBeInTheDocument();
});

it("selects every saved cell locally, including the last partial page", async () => {
  const after = Array.from({ length: 40 }, (_, i) => i / 100);
  renderWithApp(<TinyEvidence depth="Technical" trace={{
    step: 0, run_id: "a", revision: "b", source_revision: null, weight_bytes: 160, optimiser_bytes: 0,
    activation_bytes: 0, parameters: { "pos_emb.weight": { shape: [5, 8], after } },
  }} />);
  fireEvent.click(await screen.findByRole("button", { name: "Next cells" }));
  fireEvent.click(screen.getByRole("button", { name: "Select [4, 7]" }));
  expect(screen.getByText(/Selected \[4, 7\]/)).toBeInTheDocument();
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
  expect(screen.getByRole("heading",{name:"What follows this piece in the training text?"})).toBeVisible();
  expect(screen.getByRole("region",{name:"Opened saved lesson"})).toHaveFocus();
  const posts=fetch.mock.calls.filter(([,init])=>init?.method==="POST");
  expect(posts).toHaveLength(1);
  expect(String(posts[0]![0])).toContain(`/runs/${id}/steps/1`);
});
