import { screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { fakeEventSource, fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { StorageScreen } from "./StorageScreen";
import { spaceShares } from "./space";

const items = [
  { type: "run", id: "aaaaaaaaaaaa", name: "GPT run", bytes: 6_000_000, archived: true, archived_bytes: 2_000_000 },
  { type: "run", id: "bbbbbbbbbbbb", name: "embedding run", bytes: 3_000_000, archived: false, archived_bytes: 0 },
  { type: "dataset", id: "d1", name: "Hen story", bytes: 600_000, archived: false },
  { type: "dataset", id: "d2", name: "Notes", bytes: 400_000, archived: false },
  { type: "tokeniser", id: "t1", name: "Character tokeniser", bytes: 0, archived: false },
  { type: "run", id: "cccccccccccc", name: "Run", bytes: null, archived: null },
] as const;
const runs = [{ id: "aaaaaaaaaaaa", status: "finished", kind: "gpt", config: { trained_on: { dataset_name: "Hen story" } } }];

describe("where the space goes", () => {
  beforeEach(fakeEventSource);

  it("makes one share per run and one per other kind, largest first, from the recorded sizes", () => {
    const shares = spaceShares([...items], runs as never);
    expect(shares.total).toBe(10_000_000);
    expect(shares.unmeasured).toBe(1);
    expect(shares.parts.map((part) => [part.label, part.bytes, part.archived])).toEqual([
      ["Hen story · aaaaaa", 6_000_000, 2_000_000],
      ["Embedding run bbbbbb", 3_000_000, 0],
      ["Datasets (2)", 1_000_000, 0],
      ["Tokenisers (1)", 0, 0],
    ]);
  });

  it("labels a run as the pickers do, from the dataset and tokeniser lists, keeping the kind of a run it cannot name", () => {
    const listed = [{ id: "aaaaaaaaaaaa", status: "finished", kind: "gpt", config: { dataset_id: "d1", tokeniser_id: "t1" } }];
    const names = { dataset: (id: unknown) => (id === "d1" ? "Hen story" : null), tokeniser: (id: unknown) => (id === "t1" ? { type: "bpe" } as never : undefined) };
    expect(spaceShares([...items], listed as never, [], names).parts.slice(0, 2).map((part) => part.label))
      .toEqual(["Hen story · byte-pair tokeniser · aaaaaa", "Embedding run bbbbbb"]);
  });

  it("draws the shares as one bar with a written list beside it", async () => {
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items, archive: null, transfers: [] } },
      "/api/runs": { body: runs } });
    renderWithApp(<StorageScreen />);
    const figure = await screen.findByRole("figure", { name: /Where the space goes/ });
    const picture = await within(figure).findByRole("img", { name: /Hen story · aaaaaa 6\.0 MB, 60%/ });
    expect(picture.querySelectorAll("rect[data-part]")).toHaveLength(4);
    const list = within(figure).getByRole("list");
    expect(list).toHaveTextContent("Hen story · aaaaaa6.0 MB · 60% · 2.0 MB of it in the archive");
    expect(list).toHaveTextContent("Datasets (2)1.0 MB · 10%");
    expect(figure).toHaveTextContent("Runs hold 90% of the 10 MB the lab has recorded.");
    expect(figure).toHaveTextContent("1 item could not be measured and is left out.");
  });

  it("counts the agents lab's runs, journals and notes as one part, linked to the Workflows tab", async () => {
    const agents = { type: "agents", id: "agents", name: "Agents lab runs, journals and notes", bytes: 2_000_000, archived: false };
    expect(spaceShares([...items, agents] as never, runs as never).parts.find((part) => part.kind === "agents")?.bytes).toBe(2_000_000);
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [agents], archive: null, transfers: [] } } });
    renderWithApp(<StorageScreen />);
    expect(await screen.findByRole("link", { name: "Agents lab runs, journals and notes" })).toHaveAttribute("href", "/agents/workflows");
  });

  it("says the agents part holds the gateway's records, how much of it they take, and where they are deleted", async () => {
    const agents = { type: "agents", id: "agents", name: "Agents lab runs, journals and notes", bytes: 2_000_000, archived: false, gateway_bytes: 58_907 };
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [agents], archive: null, transfers: [] } } });
    renderWithApp(<StorageScreen />);
    const note = await screen.findByText(/the gateway’s request log, kept bytes, cache and experiments/);
    expect(note).toHaveTextContent("of which the gateway’s files take 59 kB");
    expect(within(note).getByRole("link", { name: "A gateway" })).toHaveAttribute("href", "/agents/gateway");
  });

  it("counts every other file in the data folder once, so the total is the whole folder", async () => {
    const rest = [{ type: "other", id: "ngram", name: "Saved N-gram lab models and frozen tokenisers", bytes: 500_000 },
      { type: "other", id: "embedding_corpora", name: "Embedding corpora, copied source text, questions and grades", bytes: 1_500_000 }] as const;
    const shares = spaceShares([...items], runs as never, [...rest]);
    expect(shares.total).toBe(12_000_000);
    expect(shares.parts.find((part) => part.key === "rest:ngram")).toMatchObject({ kind: "other", bytes: 500_000 });
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items, rest, archive: null, transfers: [] } },
      "/api/runs": { body: runs } });
    renderWithApp(<StorageScreen />);
    const figure = await screen.findByRole("figure", { name: /Where the space goes/ });
    expect(within(figure).getByRole("list")).toHaveTextContent("Saved N-gram lab models and frozen tokenisers500 kB · 4%");
    expect(figure).toHaveTextContent("Runs hold 75% of the 12 MB the lab has recorded.");
    expect(figure).toHaveTextContent("Every other file in the lab’s data folder is counted once");
  });

  it("says how much of the chat worker folder is copies of saves, and what clears them", async () => {
    const rest = [{ type: "other", id: "chat-tuning-jobs", bytes: 120_000_000, save_copies_bytes: 115_500_000,
      name: "Chat training worker and device check records, with the workers' own copies of the saves each chat training run and comparison wrote or started from" },
    { type: "other", id: "ngram", name: "Saved N-gram lab models and frozen tokenisers", bytes: 500_000 }] as const;
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [], rest, archive: null, transfers: [] } } });
    renderWithApp(<StorageScreen />);
    const figure = await screen.findByRole("figure", { name: /Where the space goes/ });
    const [chat, ngram] = within(within(figure).getByRole("list")).getAllByRole("listitem");
    expect(chat).toHaveTextContent(
      "116 MB of it are copies of chat training saves: each run keeps its own copy as well. Deleting a run leaves these. Only Delete lab data, in Settings, removes them.");
    expect(ngram).not.toHaveTextContent("copies");
  });

  it("is not drawn while nothing is stored", async () => {
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [], archive: null, transfers: [] } } });
    renderWithApp(<StorageScreen />);
    await screen.findByText("No stored items");
    expect(screen.queryByRole("figure", { name: /Where the space goes/ })).not.toBeInTheDocument();
  });
});

describe("stored run rows", () => {
  beforeEach(fakeEventSource);
  it("say which text each run trained on, so two runs can be told apart", async () => {
    fakeFetch({ "/api/storage": { body: { data_dir: "/lab", total_bytes: 4e9, free_bytes: 2e9, items: [items[0]], archive: null, transfers: [] } },
      "/api/runs": { body: runs } });
    renderWithApp(<StorageScreen />);
    const row = await screen.findByRole("group", { name: "GPT run" });
    expect(await within(row).findByText(/trained on Hen story/)).toBeVisible();
  });
});
