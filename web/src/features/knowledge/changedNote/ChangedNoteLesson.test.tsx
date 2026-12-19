import { fireEvent, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../../test/fakes";
import { expectEveryControlExplained } from "../../../test/explained";
import { renderWithApp } from "../../../test/render";
import { ChangedNoteLesson } from "./ChangedNoteLesson";
import { comparison, digest, job, model, preview, search, snapshot } from "../testEvidence";
import { generation, question } from "./evidence";
import { EditionPanel } from "./EditionPanel";
import { Trial } from "./Trial";
import { vi } from "vitest";
import type { Snapshot } from "../types";

const base = "/api/knowledge";
const id = (n: number) => n.toString(16).padStart(32,"0");
const body = (init?: RequestInit) => JSON.parse(String(init?.body));
function fakeLab() {
  const sources = [0,1,2].map(i => {
    const note = ["Falcon has 3 servers.", "Falcon has 5 servers.", "Garden owl."][i]!;
    return { ...snapshot, id:id(i+1), digest:i.toString().repeat(64), dataset:{...snapshot.dataset,id:String(i+1).repeat(12)},
      records:snapshot.records.map(r => ({...r,text:note,digest:note})), chunks:snapshot.chunks.map(c => ({...c,text:note})) };
  });
  const searches = [0,0,1,2].map((edition,i) => ({...search, id:id(i+10),question,top_k:2,
    snapshot_id:sources[edition]!.id,snapshot_digest:sources[edition]!.digest, selected_chunk_ids:i === 3 ? [] : search.selected_chunk_ids}));
  const attempts = searches.map((s,i) => {
    const source = sources.find(item => item.id === s.snapshot_id)!;
    const sample = {...preview.arms[0]!, text:source.chunks[0]!.text,first_window_decoded_input:source.chunks[0]!.text,
      ids:[10,i < 2 ? 3 : 5]};
    const p = {...preview,id:id(i+25),digest:String(i+3).repeat(64),question,search_id:s.id,snapshot_id:source.id,
      snapshot_digest:source.digest,search_digest:s.digest,generation,arms:[
        {...sample,name:"without_passages",text:question,first_window_decoded_input:question,ids:[10]},
        {...sample,name:"with_passages"}]};
    return {...comparison,id:id(i+20),search_id:s.id,snapshot_id:source.id,preview:p,
      arms:[{...comparison.arms[0]!,name:"without_passages",output:"fixed control"},
        {...comparison.arms[0]!,name:"with_passages",output:"actual output "+i}]};
  });
  let imports = 0, queries = 0, prepares = 0;
  const calls = fakeFetch({
    "/api/datasets":{body:[]},
    "POST /api/datasets":() => ({body:{...sources[imports++]!.dataset,status:"ready"}}),
    "/api/runs?read_only=true":{body:[{id:model.run_id,kind:"gpt",config:{name:"Practice"},checkpoints:[0]}]},
    ["POST "+base+"/models/pin"]:{body:{...model,revision:digest,architecture:{block_size:256}}},
    ["POST "+base+"/preview"]:(init) => ({body:sources.find(s => s.dataset.id === body(init).dataset_id)}),
    ["POST "+base+"/prepare"]:(init) => {
      const source = sources.find(s => s.digest === body(init).expected_digest)!;
      return {body: ++prepares === 2 ? {...job("prepare","failed",null),error:{message:"Publication failed"}} : job("prepare","complete",source.id)};
    },
    ["POST "+base+"/search"]:() => ({body:job("search","complete",searches[queries++]!.id)}),
    ["POST "+base+"/prompt-preview"]:(init) => ({body:attempts.find(a => a.search_id === body(init).search_id)!.preview}),
    ["POST "+base+"/compare"]:(init) => ({body:job("compare","complete",attempts.find(a => a.preview.digest === body(init).expected_prompt_digest)!.id)}),
    ...Object.fromEntries(sources.map(s => [base+"/snapshots/"+s.id,{body:s}])),
    ...Object.fromEntries(searches.map(s => [base+"/searches/"+s.id,{body:s}])),
    ...Object.fromEntries(attempts.map(s => [base+"/comparisons/"+s.id,{body:s}])),
  });
  return {calls,sources,attempts};
}
const click = async (name: string) => fireEvent.click(await screen.findByRole("button",{name}));
async function trial(label: string, generate: boolean) {
  const region = within(await screen.findByRole("region",{ name:label }));
  // The box is needed even for these public notes, and the arm says why.
  expect(region.getByText("This is needed even for public notes: the lab marks every saved answer attempt private, because a question and the replies generated from it may contain private information.")).toBeVisible();
  fireEvent.click(region.getByRole("checkbox"));
  fireEvent.click(region.getByRole("button",{name:label === "Stale index" ? "Search the old snapshot" : "Search this snapshot"}));
  if (generate) {
    fireEvent.click(await region.findByRole("button",{name:"Preview the two model inputs"}));
    // The glossary's term (Unknown token), as the shared pieceName says it.
    expect(await region.findByText(/^Compare the decoded first window/)).toHaveTextContent("An unknown token can hide a digit, even if the passage fits.");
    fireEvent.click(await region.findByRole("button",{name:"Generate both replies"}));
  } else {
    expect(await region.findByText(/No matching passages/)).toBeVisible();
    fireEvent.click(region.getByRole("button",{name:"Continue with saved search evidence"}));
  }
}

it("keeps the original publication through a failed refresh and saves distinct stale, refreshed and empty search arms", async () => {
  const {calls,sources} = fakeLab();
  renderWithApp(<ChangedNoteLesson />);
  expect(calls.mock.calls.filter(([,init])=>init?.method === "POST")).toHaveLength(0);
  expect(await screen.findByText("Importing makes a new public dataset from these lesson notes. It stays in Datasets, with the rest of your datasets, until you delete it there.")).toBeVisible();
  await click("Import lesson notes and preview"); await click("Publish original edition");
  await screen.findByRole("option",{name:/Practice/});
  fireEvent.change(await screen.findByLabelText("Answer model run"),{target:{value:model.run_id}});
  await click("Pin answer model");
  await trial("Original index",true);
  expectEveryControlExplained();
  await click("Draft the edited edition"); await click("Import lesson notes and preview");
  expect(await screen.findByRole("button",{name:"Publish edited edition"})).toBeDisabled();
  await trial("Stale index",true);
  await screen.findByText(/Stale index · complete/);
  await click("Publish edited edition");
  expect(await screen.findByRole("alert")).toHaveTextContent("Publication failed");
  expect(screen.getByText(/^Active snapshot/).querySelector("a")).toHaveTextContent(sources[0]!.id);
  await click("Publish edited edition");
  await trial("Refreshed index",true);
  await click("Try removing Falcon from a new draft"); await click("Import lesson notes and preview"); await click("Publish deletion edition");
  await trial("Deletion index",false);
  expect(await screen.findByText(/Deletion index · search only ·/)).toBeInTheDocument();
  const posts = calls.mock.calls.filter(([,init]) => init?.method === "POST");
  const requests = (suffix:string) => posts.filter(([url])=>url === base+suffix).map(([,init])=>body(init));
  expect(requests("/search").map(b=>b.snapshot_id)).toEqual([sources[0]!.id,sources[0]!.id,sources[1]!.id,sources[2]!.id]);
  expect(requests("/compare")).toHaveLength(3);
  expect(requests("/models/pin")).toHaveLength(1);
  expect(requests("/compare").every(b=>b.model.expected_revision === digest && b.generation.max_new_tokens === 8)).toBe(true);
});

it("reopens selected attempts and their associations using only reads", async () => {
  const {calls,attempts} = fakeLab();
  renderWithApp(<ChangedNoteLesson />);
  fireEvent.click(screen.getByText("Reopen two saved answer attempts"));
  fireEvent.change(screen.getByLabelText("Earlier attempt ID"),{target:{value:attempts[0]!.id}});
  fireEvent.change(screen.getByLabelText("Later attempt ID"),{target:{value:attempts[2]!.id}});
  await click("Read both private attempts");
  expect(await screen.findByText(/Selected later attempt · complete/)).toBeInTheDocument();
  expect(calls.mock.calls.every(([,init])=>init?.method === "GET")).toBe(true);
});

it("refuses to promote a completed result from a different draft", async () => {
  const next = vi.fn();
  fakeFetch({"/api/datasets": {body:[snapshot.dataset]},
    ["POST "+base+"/preview"]:{body:snapshot},["POST "+base+"/prepare"]:{body:job("prepare","complete",id(29))},
    [base+"/snapshots/"+id(29)]:{body:{...snapshot,id:id(29)}}});
  renderWithApp(<EditionPanel edition="revised" previous={{ ...snapshot, id:id(28) } as unknown as Snapshot} canPublish onDraft={()=>{}} onPublished={next} />);
  await screen.findByRole("option",{name:"Falcon notes"});
  fireEvent.change(await screen.findByLabelText("Edition source"),{target:{value:snapshot.dataset.id}});
  await click("Preview imported edition"); await click("Publish edited edition");
  expect(await screen.findByRole("alert")).toHaveTextContent("does not match this draft");
  expect(next).not.toHaveBeenCalled();
});

it("keeps private confirmation tied to the chosen edition and rejects the already active snapshot as a refresh", async () => {
  const next = vi.fn();
  fakeFetch({"/api/datasets": {body:[{...snapshot.dataset,private:true}]},
    ["POST "+base+"/preview"]:{body:snapshot}});
  renderWithApp(<EditionPanel edition="revised" previous={snapshot as unknown as Snapshot} canPublish onDraft={()=>{}} onPublished={next} />);
  await screen.findByRole("option",{name:/Falcon notes/});
  const select = screen.getByLabelText("Edition source");
  fireEvent.change(select,{target:{value:snapshot.dataset.id}});
  expect(screen.getByRole("button",{name:"Preview imported edition"})).toBeDisabled();
  fireEvent.click(screen.getByRole("checkbox"));
  fireEvent.change(select,{target:{value:""}});
  fireEvent.change(select,{target:{value:snapshot.dataset.id}});
  expect(screen.getByRole("checkbox")).not.toBeChecked();
  fireEvent.click(screen.getByRole("checkbox")); await click("Preview imported edition");
  expect(await screen.findByRole("alert")).toHaveTextContent("already the active snapshot");
  expect(screen.queryByRole("button",{name:"Publish edited edition"})).toBeNull();
  expect(next).not.toHaveBeenCalled();
});

it("does not credit an interrupted Ollama reply to a fresh preview", async () => {
  const localModel = { kind: "ollama", model: "local:test", digest } as const;
  const receipt = { ...search, question, top_k: 2 };
  const input = {
    ...preview, model: localModel, question, generation,
    arms: [{ ...preview.arms[0]!, messages: [{ role: "user", content: "Original prepared message" }],
      context: { ...preview.arms[0]!.context, input_tokens: null, tokenisation: "provider_internal_unknown" } }],
  };
  const freshInput = { ...input, digest: "1".repeat(64), identity: { version: "changed" },
    arms: [{ ...input.arms[0]!, messages: [{ role: "user", content: "Fresh prepared message" }] }] };
  const partial = { ...comparison, preview: input, state: "cancelled", arms: [{ ...comparison.arms[0]!, state: "cancelled",
    output: "Earlier partial output", identity_verified_after: false, markers: undefined }] };
  let previews = 0;
  fakeFetch({
    ["POST " + base + "/search"]: { body: job("search", "complete", receipt.id) },
    [base + "/searches/" + receipt.id]: { body: receipt },
    ["POST " + base + "/prompt-preview"]: () => ({ body: previews++ === 0 ? input : freshInput }),
    ["POST " + base + "/compare"]: { body: job("compare", "cancelled", partial.id) },
    [base + "/comparisons/" + partial.id]: { body: partial },
  });
  renderWithApp(<Trial label="Original index" snapshot={snapshot as unknown as Snapshot} model={localModel} asked={question} onFinish={vi.fn()} />);
  const consent = screen.getByRole("checkbox");
  fireEvent.click(consent);
  await click("Search this snapshot");
  await click("Preview the two model inputs");
  await click("Generate both replies");
  expect(await screen.findByLabelText("Messages submitted to Ollama")).toHaveTextContent("Original prepared message");
  expect(await screen.findByText("Earlier partial output")).toBeVisible();
  fireEvent.click(consent);
  fireEvent.click(consent);
  await click("Preview the two model inputs");
  expect(await screen.findByLabelText("Messages prepared for Ollama")).toHaveTextContent("Fresh prepared message");
  expect(screen.queryByLabelText("Messages submitted to Ollama")).not.toBeInTheDocument();
  expect(screen.getByText("Earlier partial output")).toBeVisible();
});
