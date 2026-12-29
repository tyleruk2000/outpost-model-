import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeAll, expect, it } from "vitest";
import { fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp, testQueryClient } from "../../test/render";
import { KnowledgeScreen } from "./KnowledgeScreen";
import { catalogue, comparison, datasetId, digest, ids, job, model, preview, search, snapshot } from "./testEvidence";

const base = "/api/knowledge";
const saved = (collection: string, id: string) => base + "/" + collection + "/" + id;
const button = (name: string | RegExp) => screen.getByRole("button", { name });
const requestBody = (init?: RequestInit) => JSON.parse(String(init?.body));
const ollama = { kind: "ollama", model: "qwen:test", digest };

// Saved answers link words to the glossary, which is loaded on demand. Under Vitest its first
// load transforms and evaluates the glossary in this worker, about 200 ms on a busy Mac on
// 20 December 2026, and is charged to whichever test is waiting when it settles: several
// times that on the Mac loaded by several agents on 18 and 19 December, against one-second
// waits. Loading it once here keeps each test's waits for what the screen itself does (as in
// MicroscopeScreen.test.tsx).
beforeAll(async () => {
  await import("../../content/guideGlossary");
});

function Address() {
  const location = useLocation();
  return <output aria-label="Address">{location.pathname + location.search}</output>;
}

function mount(replies: Replies = {}, path = "/knowledge", client = testQueryClient()) {
  const net = fakeFetch({
    [base + "?limit=20"]: { body: catalogue },
    [saved("snapshots", ids.snapshot)]: { body: snapshot },
    [saved("searches", ids.search)]: { body: search },
    [saved("comparisons", ids.comparison)]: { body: comparison },
    "/api/datasets": { body: [{ id: datasetId, name: "Falcon notes", status: "ready", private: false }] },
    "/api/runs?read_only=true": { body: [
      { id: model.run_id, kind: "gpt", step: 2, checkpoints: [0, 2], config: { name: "Tiny" }, status: "finished" },
      { id: "b".repeat(12), kind: "embedding", step: 2, checkpoints: [2], config: {}, status: "finished" },
    ] },
    ...replies,
  });
  renderWithApp(<><Routes><Route path="/knowledge/*" element={<KnowledgeScreen />} /></Routes><Address /></>, { path, client });
  return net;
}

it("points a newcomer with no datasets to the experiment that imports its own two notes", async () => {
  mount({ "/api/datasets": { body: [] } });
  expect(await screen.findByRole("heading", { name: "No ready datasets" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Open the Change a note experiment" })).toHaveAttribute("href", "/knowledge/changed-note");
  expect(screen.getByText(/New here\?/)).toHaveTextContent("New here? The Change a note experiment imports two short notes for you, so you can try every step on a tiny example first.");
});

it("previews and saves a snapshot, retrieves the same question, pins a saved step and runs the exact reviewed input", async () => {
  const user = userEvent.setup();
  const net = mount({
    ["POST " + base + "/preview"]: { body: snapshot },
    ["POST " + base + "/prepare"]: { body: {
      ...job("prepare", "complete", ids.snapshot), finished_at: "2026-12-01T09:00:01.250Z",
    } },
    ["POST " + base + "/search"]: { body: job("search", "complete", ids.search) },
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 512 } } },
    ["POST " + base + "/prompt-preview"]: { body: preview },
    ["POST " + base + "/compare"]: { body: job("compare", "complete", ids.comparison) },
  });
  expect(await screen.findByRole("link", { name: /Import documents/ })).toHaveAttribute("href", "/datasets");
  await user.selectOptions(await screen.findByLabelText("Ready dataset"), datasetId);
  await user.click(button("Preview document snapshot"));
  expect(await screen.findByText(/1 prepared record/)).toBeVisible();
  await user.click(button("Save document snapshot"));
  const snapshotEvidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  expect(await within(snapshotEvidence).findByText("1.25 s")).toBeVisible();
  expectEveryControlExplained();
  await expectGlossaryAtFirstUseSoon();

  await user.click(await screen.findByRole("button", { name: /Find passages stage/ }));
  await user.type(screen.getByLabelText("Question"), search.question);
  await user.click(button("Find passages"));
  const ranked = within(await screen.findByRole("region", { name: "Search only" }));
  expect(ranked.getByText("Falcon 🪶 uses three servers.")).toBeVisible();
  expect(ranked.getByText("The search matched “servers” in this passage.")).toBeVisible();
  expect(ranked.getByText(/^Score = /)).toHaveTextContent("Score = “servers” 0.5 = 0.5, one part per matched word, each rounded to 4 decimal places.");
  expectEveryControlExplained();
  await user.click(button(/Prepare documents stage/));
  expect(within(snapshotEvidence).getByText("Preparation wall time").parentElement).toHaveTextContent("1.25 s");
  await user.click(button(/Build model input stage/));
  const actions = screen.getByRole("list", { name: "Preview and generate" });
  expect(within(actions).getAllByRole("listitem")).toHaveLength(2);
  expect(within(actions).getByText("Pin a saved answer model first.")).toBeVisible();
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.selectOptions(screen.getByLabelText("Answer model saved step"), "0");
  await user.click(button("Pin answer model"));
  expect(within(actions).getByText("Preview this input first.")).toBeVisible();
  expect(within(actions).getByRole("button", { name: "Compare answers" })).toBeDisabled();
  await user.click(screen.getByText("Sampling settings", { exact: true }));
  expect(screen.getByLabelText("Sampling top-k")).toHaveAttribute("placeholder", "All candidates");
  expectEveryControlExplained();
  await user.click(await screen.findByRole("button", { name: "Preview model input" }));
  expect(await screen.findByText(/Model input preview · Model with RAG/)).toBeVisible();
  expect(within(actions).getByText("Input checked. Compare answers when ready.")).toBeVisible();
  expect(net.mock.calls.some(([url]) => url === base + "/compare")).toBe(false);
  await user.click(button("Compare answers"));

  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText("Three servers [1].")).toBeVisible();
  await user.click(within(result).getByRole("button", { name: "Read passage [1]" }));
  expect(within(result).getByLabelText("Source passage 1")).toHaveTextContent("Falcon 🪶 uses three servers.");
  const posts = net.mock.calls.filter(([, init]) => init?.method === "POST");
  expect(posts.map(([url]) => String(url))).toEqual(["/preview", "/prepare", "/search", "/models/pin", "/prompt-preview", "/compare"].map(suffix => base + suffix));
  expect(requestBody(posts[1]?.[1])).toMatchObject({ expected_digest: snapshot.digest });
  expect(requestBody(posts[3]?.[1])).toMatchObject({ kind: "native", step: 0 });
  expect(requestBody(posts[4]?.[1])).toMatchObject({ model: { kind: "native" }, generation: { top_k: null } });
  expect(requestBody(posts[5]?.[1])).toEqual({ ...requestBody(posts[4]?.[1]), expected_prompt_digest: preview.digest });
});

it("offers a measured short-passage preset that fits small models, in characters, before preparing anything", async () => {
  const user = userEvent.setup();
  const net = mount();
  await screen.findByLabelText("Ready dataset");
  const preset = button("Use short passages for small models");
  expect(preset).toHaveAccessibleDescription(/Chunk size to 44 and Overlap to 0.*built-in sample.*480 passages.*512.*64 characters.*64-token/);
  await user.click(preset);
  expect(screen.getByLabelText("Chunk size (characters)")).toHaveValue(44);
  expect(screen.getByLabelText("Overlap (characters)")).toHaveValue(0);
  // KiB is now a glossary link inside the sentence, so the sentence is matched whole.
  expect(screen.getByText((_, element) => element?.tagName === "P" && /512 KiB.*128 records.*512 passages/.test(element.textContent ?? ""))).toBeVisible();
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("draws the first two passages these settings would cut from the chosen dataset, with the shared characters marked, before any preview", async () => {
  const user = userEvent.setup();
  const text = "Falcon uses three servers. Its coordinator is Mira. The handbook is stored in the local archive.";
  const net = mount({ [`/api/datasets/${datasetId}/sample?split=train&chars=4096`]: { body: { dataset_id: datasetId, split: "train", text, truncated: false } } });
  await screen.findByRole("option", { name: "Falcon notes" });
  await user.selectOptions(screen.getByLabelText("Ready dataset"), datasetId);
  let picture = await screen.findByRole("region", { name: "How these settings cut your text" });
  expect(await within(picture).findByText(/shorter than one passage/)).toBeVisible();
  await user.clear(screen.getByLabelText("Chunk size (characters)"));
  await user.type(screen.getByLabelText("Chunk size (characters)"), "44");
  await user.clear(screen.getByLabelText("Overlap (characters)"));
  await user.type(screen.getByLabelText("Overlap (characters)"), "8");
  picture = screen.getByRole("region", { name: "How these settings cut your text" });
  expect(within(picture).getByRole("img")).toHaveAccessibleName("Passage 1 covers characters 0 to 43 and passage 2 covers 35 to 78; 8 characters are in both");
  expect(within(picture).getByText(/^Passage 1: characters/)).toHaveTextContent(
    "Passage 1: characters 0–43, cut at a word break. Passage 2 starts 8 characters before that cut and runs to 78. The 8 marked characters, “dinator ”, are in both.");
  expect(within(picture).getAllByText("dinator")).toHaveLength(2);
  await user.click(button("Use short passages for small models"));
  expect(within(picture).getByText(/^Passage 1: characters/)).toHaveTextContent(
    "Passage 1: characters 0–43, cut at a word break. Passage 2 starts at that cut and runs to 82, so no characters repeat.");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("says why a passage must fit a small answer model's window as soon as the model is pinned", async () => {
  const user = userEvent.setup();
  mount({ ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 64 } } } },
    "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.selectOptions(screen.getByLabelText("Answer model saved step"), "0");
  await user.click(button("Pin answer model"));
  const note = await screen.findByText(/^This model reads 64 tokens at a time/);
  expect(note).toHaveTextContent("This model reads 64 tokens at a time: its context window. The lab counts a passage as supplied only if all of it is inside that window when the model predicts the first reply token, and refuses the comparison if none is.");
  expect(screen.getByText(/^With a character tokeniser/)).toHaveTextContent(
    "With a character tokeniser one token is one character, so the passage, the question and the labels around them must fit in 64 characters. Prepare with “Use short passages for small models”, set Top passages to 1, keep the question to a few words and choose Keep newest tokens when full.");
});

it("lays out Build model input as the saved evidence, then who answers, how, and check and generate (lab-12e item 8)", async () => {
  const user = userEvent.setup();
  mount({}, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  const panel = screen.getByRole("heading", { name: "Build model input", level: 2 }).closest("section")!;
  const evidence = within(panel).getByRole("group", { name: "What this input starts from" });
  expect(evidence).toHaveTextContent(search.question);
  const groups = within(panel).getAllByRole("heading", { level: 3 }).map(heading => heading.textContent);
  expect(groups).toEqual(["1. Who answers", "2. How it answers", "3. Check and generate"]);
  const who = within(panel).getByRole("region", { name: "1. Who answers" });
  expect(within(who).getByLabelText("Answer provider")).toBeInTheDocument();
  expect(within(who).getByLabelText("Answer model run")).toBeInTheDocument();
  const how = within(panel).getByRole("region", { name: "2. How it answers" });
  for (const label of ["Answer experiment", "New token budget", "Context policy", "Temperature", "Sampling top-k", "Seed"])
    expect(within(how).getByLabelText(label)).toBeInTheDocument();
  const check = within(panel).getByRole("region", { name: "3. Check and generate" });
  expect(within(check).getByRole("list", { name: "Preview and generate" })).toBeInTheDocument();
  // The stage summary already says both inputs share the question; the panel does not repeat it.
  expect(screen.getAllByText(/puts the same question/)).toHaveLength(1);
  expect(within(panel).getByText(/Passages are supplied as text/)).toBeVisible();
  expectEveryControlExplained();
});

it("lets a small lab GPT keep the newest tokens when the default policy cannot fit, says so, and sends a chosen policy as chosen", async () => {
  const user = userEvent.setup();
  const used = { ...preview, window_policy: "take_suffix", window_policy_changed_from: "require_fit",
    arms: preview.arms.map(arm => ({ ...arm, context: { ...arm.context, capacity: 64, window_policy: "take_suffix" } })) };
  const net = mount({
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 64 } } },
    ["POST " + base + "/prompt-preview"]: { body: used },
  }, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.selectOptions(screen.getByLabelText("Answer model saved step"), "0");
  await user.click(button("Pin answer model"));
  // Said beside the control, before anything is pressed.
  expect(screen.getByText(/^Left at this default/)).toHaveTextContent(
    "Left at this default, the lab keeps the newest tokens instead if the input cannot fit this model, and says so after Preview.");
  await user.click(button("Preview model input"));
  const reviewed = await screen.findByRole("region", { name: "Reviewed model input" });
  expect(reviewed).toHaveTextContent("Keep input through output could not fit: this model reads 64 tokens, fewer than the instructions, question, labels and reply need. The lab used Keep newest tokens when full instead, so the earliest input tokens drop out of the window, and the saved attempt records that policy. Choose a context policy yourself to have it used as chosen.");
  const previews = () => net.mock.calls.filter(([url, init]) => url === base + "/prompt-preview" && init?.method === "POST");
  expect(requestBody(previews()[0]?.[1])).toMatchObject({ window_policy: "require_fit", allow_policy_fallback: true });
  await user.selectOptions(screen.getByLabelText("Context policy"), "require_fit");
  expect(screen.queryByText(/^Left at this default/)).toBeNull();
  await user.click(button("Preview model input"));
  await waitFor(() => expect(previews()).toHaveLength(2));
  expect(requestBody(previews()[1]?.[1])).not.toHaveProperty("allow_policy_fallback");
});

it("says the passages, not the question, did not fit when the input without passages had room for the reply", async () => {
  const user = userEvent.setup();
  const [rag] = preview.arms;
  const bare = { ...rag!, name: "without_passages", included_chunk_ids: [], passage_windows: [], first_window_chunk_ids: [] };
  const used = { ...preview, window_policy: "take_suffix", window_policy_changed_from: "require_fit",
    arms: [{ ...bare, context: { ...rag!.context, capacity: 64, input_tokens: 40, output_budget: 16, window_policy: "take_suffix" } },
      { ...rag!, context: { ...rag!.context, capacity: 64, input_tokens: 60, output_budget: 16, window_policy: "take_suffix" } }] };
  mount({
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 64 } } },
    ["POST " + base + "/prompt-preview"]: { body: used },
  }, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.selectOptions(screen.getByLabelText("Answer model saved step"), "0");
  await user.click(button("Pin answer model"));
  await user.click(button("Preview model input"));
  const reviewed = await screen.findByRole("region", { name: "Reviewed model input" });
  expect(reviewed).toHaveTextContent("Keep input through output could not fit: this model reads 64 tokens. The instructions, question, labels and reply fit, but no chosen passage fits with them.");
  expect(reviewed).not.toHaveTextContent("fewer than the instructions");
});

it("says on a saved comparison when the lab kept the newest tokens because the default policy could not fit, and not otherwise", async () => {
  const changed = { ...comparison, preview: { ...preview, window_policy: "take_suffix", window_policy_changed_from: "require_fit",
    arms: preview.arms.map(arm => ({ ...arm, context: { ...arm.context, capacity: 64, window_policy: "take_suffix" } })) } };
  mount({ [saved("comparisons", ids.comparison)]: { body: changed } }, "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText(/^Context policy:/)).toHaveTextContent(
    "Context policy: Keep newest tokens when full, for both inputs. Keep input through output, the default, could not fit this model’s 64 tokens, so the lab used it instead.");
});

it("opens with the encoder chosen in Embeddings ready to pin under Find passages, and says what to prepare first", async () => {
  const user = userEvent.setup();
  const encoder = "b".repeat(12);
  mount({}, `/knowledge?encoder=${encoder}&encoder_step=2`);
  expect(await screen.findByText(/^Opened from Embeddings/)).toHaveTextContent(
    "Opened from Embeddings with encoder run bbbbbb at saved step 2 chosen under Find passages. Prepare a document snapshot first, then pin the encoder there.");
  await user.click(button(/Find passages stage/));
  expect(screen.getByRole("combobox", { name: "Search method" })).toHaveValue("scratch_encoder");
  expect(await screen.findByRole("combobox", { name: "Search encoder run" })).toHaveValue(encoder);
  expect(screen.getByRole("combobox", { name: "Search encoder saved step" })).toHaveValue("2");
});

it("keeps a saved snapshot in the address, so a reload or a shared link opens the same documents", async () => {
  const user = userEvent.setup();
  mount({
    ["POST " + base + "/preview"]: { body: snapshot },
    ["POST " + base + "/prepare"]: { body: job("prepare", "complete", ids.snapshot) },
  });
  await screen.findByRole("option", { name: "Falcon notes" });
  await user.selectOptions(screen.getByLabelText("Ready dataset"), datasetId);
  await user.click(button("Preview document snapshot"));
  await user.click(await screen.findByRole("button", { name: "Save document snapshot" }));
  await waitFor(() => expect(screen.getByRole("status", { name: "Address" })).toHaveTextContent(`/knowledge?snapshot=${ids.snapshot}`));
});

it("on a saved search, writes a newly prepared snapshot to the address and reopens it from there", async () => {
  const user = userEvent.setup();
  const other = "9".repeat(32);
  const otherSnapshot = { ...snapshot, id: other, digest: "9".repeat(64), dataset: { ...snapshot.dataset, name: "Second notes" } };
  mount({
    [saved("snapshots", other)]: { body: otherSnapshot },
    ["POST " + base + "/preview"]: { body: otherSnapshot },
    ["POST " + base + "/prepare"]: { body: job("prepare", "complete", other) },
  }, "/knowledge/searches/" + ids.search);
  const address = await screen.findByRole("status", { name: "Address" });
  expect(address).toHaveTextContent(`/knowledge/searches/${ids.search}`);
  expect(address).not.toHaveTextContent("snapshot=");
  await user.click(await screen.findByRole("button", { name: /Prepare documents stage/ }));
  await screen.findByRole("option", { name: "Falcon notes" });
  await user.selectOptions(screen.getByLabelText("Ready dataset"), datasetId);
  await user.click(button("Preview document snapshot"));
  await user.click(await screen.findByRole("button", { name: "Save document snapshot" }));
  await waitFor(() => expect(address).toHaveTextContent(`/knowledge/searches/${ids.search}?snapshot=${other}`));
});

it("opens the snapshot named in the address on a saved route", async () => {
  const other = "9".repeat(32);
  mount({ [saved("snapshots", other)]: { body: { ...snapshot, id: other, dataset: { ...snapshot.dataset, name: "Second notes" } } } },
    `/knowledge/searches/${ids.search}?snapshot=${other}`);
  expect((await screen.findAllByText("Second notes"))[0]).toBeVisible();
});

it("opens the snapshot named in the address", async () => {
  mount({}, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  expect(within(evidence).getByRole("heading", { name: "Saved snapshot" })).toBeVisible();
  expect(screen.getByText("Documents").nextElementSibling).toHaveTextContent(snapshot.dataset.name);
});

it("says why the question cannot be searched yet when the server's limits cannot be read, and offers to try again", async () => {
  mount({ "/api/limits": { status: 500, body: { error: { code: "internal_error", message: "The limits are unavailable.", hint: null } } } },
    `/knowledge?snapshot=${ids.snapshot}`, testQueryClient({ limits: false }));
  await userEvent.click(await screen.findByRole("button", { name: /Find passages stage/ }));
  const alerts = await screen.findAllByRole("alert");
  expect(alerts.some(alert => alert.textContent?.includes("The limits are unavailable."))).toBe(true);
  expect(button("Find passages")).toBeDisabled();
  expect(screen.getAllByRole("button", { name: "Try again" }).length).toBeGreaterThan(0);
});

it("says with the real counts how much of a long RAG input the context window cut, and what to compare the replies with", async () => {
  const cutArm = { ...preview.arms[0], passage_windows: [{ chunk_id: ids.chunk, token_start: 0, token_end: 40, first_window: "partial" }],
    context: { ...preview.arms[0]!.context, capacity: 256, input_tokens: 300, effective_first_tokens: 256, omitted_input_tokens: 44 } };
  mount({ [saved("comparisons", ids.comparison)]: { body: { ...comparison, preview: { ...preview, arms: [cutArm] } } } },
    "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText(/What to notice:/).parentElement).toHaveTextContent(/compare each reply with the passage text under Search only/);
  expect(within(result).getByText(/This model reads at most 256/)).toHaveTextContent(
    "This model reads at most 256 tokens (numbered pieces of text) at once: that is its context window. The RAG input had 300 tokens, so its first prediction saw only the last 256 and the first 44 were cut off. A passage that ends before the cut was not seen at all; one that crosses the cut was only partly seen.");
  expect(await within(result).findByRole("link", { name: "context window" })).toHaveAttribute("href", expect.stringContaining("glossary"));
});

it("does not describe a cut when the whole input fits", async () => {
  mount({ [saved("comparisons", ids.comparison)]: { body: comparison } }, "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).queryByText(/This model reads at most/)).not.toBeInTheDocument();
  // An older or default-fitting comparison has no policy change to report.
  expect(within(result).queryByText(/^Context policy:/)).not.toBeInTheDocument();
});

it("follows original ranks into the saved input and opens the exact arm that produced each answer", async () => {
  const user = userEvent.setup();
  const topId = "1".repeat(32);
  const secondId = "2".repeat(32);
  const leftOut = { ...search.candidates[0], chunk_id: topId, rank: 1 };
  const chosen = { ...search.candidates[0], rank: 3 };
  const outside = { ...search.candidates[0], chunk_id: secondId, rank: 4 };
  const baseline = { ...search, candidates: [leftOut, chosen, outside], selected_chunk_ids: [topId] };
  const withPassages = { ...preview.arms[0], omitted_chunks: [{ chunk_id: secondId, reason: "context_budget" }] };
  const withoutPassages = { ...withPassages, name: "without_passages", text: "How many servers?", decoded_input: "How many servers?",
    ids: [2], pieces: [{ id: 2, text: "How many servers?", byte_start: 0, byte_end: 17, kind: "text" }],
    segments: [{ kind: "question", chunk_id: null, start: 0, end: 17 }], included_chunk_ids: [], omitted_chunks: [], passage_windows: [] };
  const repeated = { ...comparison.arms[0], name: "without_passages", markers: undefined };
  const net = mount({
    [saved("searches", ids.search)]: { body: baseline },
    [saved("comparisons", ids.comparison)]: { body: { ...comparison, arms: [repeated, ...comparison.arms],
      preview: { ...preview, selected_chunk_ids: [ids.chunk, secondId], arms: [withoutPassages, withPassages] } } },
  }, "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  const route = within(result).getByRole("table", { name: "Passages from search to model input" });
  const first = within(within(route).getByRole("row", { name: /^Rank 1/ })).getAllByRole("cell");
  expect(first[0]).toHaveTextContent("Top search result");
  expect(first[1]).toHaveTextContent("Not chosen");
  const third = within(within(route).getByRole("row", { name: /^Rank 3/ })).getAllByRole("cell");
  expect(third[0]).toHaveTextContent("Outside top search results");
  expect(third[1]).toHaveTextContent("Reference [1]");
  expect(third[1]).toHaveTextContent("Fully visible in first input");
  expect(within(route).getByRole("row", { name: /^Rank 4/ })).toHaveTextContent("Left out to fit the context limit");
  expect(within(result).getByText(/Both requests returned exactly the same text/)).toBeVisible();
  expect(within(result).getByLabelText("Original output for Model only")).toHaveTextContent("Three servers [1].");
  const showWithout = within(result).getByRole("button", { name: "Read exact input for Model only" });
  showWithout.focus();
  await user.keyboard("{Enter}");
  expect(within(result).getByText("Reopen the exact saved model input")).toHaveFocus();
  expect(within(result).getByRole("heading", { name: "Exact model input · Model only" })).toBeVisible();
  expect(within(result).getByLabelText("Decoded first input window")).toHaveTextContent("How many servers?");
  await user.click(within(result).getByRole("button", { name: "Read exact input for Model with RAG" }));
  expect(within(result).getByRole("heading", { name: "Exact model input · Model with RAG" })).toBeVisible();
  const reference = within(result).getByRole("button", { name: "Reference [1]" });
  reference.focus();
  await user.keyboard("{Enter}");
  const selected = within(result).getByRole("region", { name: "Selected input segment" });
  expect(selected).toHaveTextContent(/Rank 3 in the saved search/);
  expect(selected).toHaveTextContent(ids.chunk.slice(0, 8));
  await user.click(within(selected).getByRole("button", { name: "Inspect this passage in search" }));
  expect(await screen.findByRole("heading", { name: "Passage at rank 3" })).toHaveFocus();
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("leaves ranks unavailable when the search digest and saved input disagree", async () => {
  const net = mount({ [saved("searches", ids.search)]: { body: { ...search, digest: "1".repeat(64) } } },
    "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText(/Saved ranks could not be verified for this input/)).toBeVisible();
  expect(within(result).queryByRole("table", { name: "Passages from search to model input" })).not.toBeInTheDocument();
  expect(within(result).getByLabelText("Original output for Model with RAG")).toHaveTextContent("Three servers [1].");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("reopens a saved native input plan when generation never recorded either arm", async () => {
  const user = userEvent.setup();
  const net = mount({ [saved("comparisons", ids.comparison)]: { body: { ...comparison, state: "failed", arms: [] } } },
    "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  await user.click(within(result).getByRole("button", { name: "Read input preview for Model with RAG" }));
  expect(within(result).getByRole("heading", { name: "Model input preview · Model with RAG" })).toBeVisible();
  expect(within(result).getByText(/The saved attempt does not confirm that this input reached the model/)).toBeVisible();
  expect(within(result).getByRole("heading", { name: "Prepared first input window" })).toBeVisible();
  expect(within(result).getByLabelText("Decoded first input window")).toHaveTextContent("uses three servers");
  expect(within(result).getByRole("table", { name: "Passages from search to model input" })).toHaveTextContent("Fully visible in prepared first input");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("keeps exact planned Ollama roles without claiming an empty cancelled arm was submitted", async () => {
  const user = userEvent.setup();
  const prompt = { ...preview.arms[0], messages: [{ role: "user", content: "Planned local message" }],
    context: { ...preview.arms[0]!.context, input_tokens: null, effective_first_tokens: undefined,
      tokenisation: "provider_internal_unknown" }, passage_windows: undefined };
  const terminal = { ...comparison, state: "cancelled", preview: { ...preview, model: ollama, arms: [prompt] },
    arms: [{ name: "with_passages", state: "cancelled", output: "", thinking: "", identity_verified_after: false }] };
  const net = mount({ [saved("comparisons", ids.comparison)]: { body: terminal } }, "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  await user.click(within(result).getByRole("button", { name: "Read input preview for Model with RAG" }));
  expect(within(result).getByRole("heading", { name: "Model input preview · Model with RAG" })).toBeVisible();
  expect(within(result).getByLabelText("Messages prepared for Ollama")).toHaveTextContent("Planned local message");
  expect(within(result).queryByLabelText("Messages submitted to Ollama")).not.toBeInTheDocument();
  expect(within(result).getByRole("table", { name: "Passages from search to model input" })).toHaveTextContent("Prepared to send · submission unconfirmed");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("opens history read-only and retains the search after an experimental question changes", async () => {
  const user = userEvent.setup();
  const net = mount({}, "/knowledge/comparisons/" + ids.comparison);
  expect(await screen.findByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
  await user.click(button(/Find passages stage/));
  const question = await screen.findByLabelText("Question");
  expect(question).toHaveValue(search.question);
  await user.type(question, " again");
  expect(await screen.findByText(/This search is from an earlier setup/)).toBeVisible();
  await user.click(button(/Build model input stage/));
  expect(button("Preview model input")).toBeDisabled();
  await user.click(button(/Answer and check stage/));
  expect(screen.getByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it.each(["model", "budget", "passages"])("labels the original answer when %s changes", async change => {
  const user = userEvent.setup();
  mount({ ["POST " + base + "/models/pin"]: { body: { ...model, step: 2, revision: digest, architecture: { block_size: 512 } } } },
    "/knowledge/comparisons/" + ids.comparison);
  await screen.findByRole("region", { name: "Answer comparison" });
  if (change === "passages") {
    await user.click(button(/Find passages stage/));
    await user.click(await screen.findByRole("checkbox", { name: /Include/ }));
  } else {
    await user.click(button(/Build model input stage/));
    if (change === "model") {
      await user.selectOptions(await screen.findByLabelText("Answer model saved step"), "2");
      await user.click(button("Pin answer model"));
      await screen.findByText(/Pinned GPT run.*step 2/);
    } else {
      await user.clear(screen.getByLabelText("New token budget"));
      await user.type(screen.getByLabelText("New token budget"), "4");
    }
  }
  await user.click(button(/Answer and check stage/));
  expect(screen.getByText(/This saved answer keeps its original inputs/)).toBeVisible();
  expect(screen.getByRole("region", { name: "Answer comparison" })).toHaveTextContent("Three servers [1].");
});

it.each([false, true])("a late encoder pin preserves the current question and search method (switch=%s)", async switchMethod => {
  const user = userEvent.setup();
  let finish!: (value: { body: unknown }) => void;
  const pending = new Promise<{ body: unknown }>(resolve => { finish = resolve; });
  mount({ ["POST " + base + "/models/pin"]: () => pending }, "/knowledge/searches/" + ids.search);
  await user.selectOptions(await screen.findByLabelText("Search method"), "scratch_encoder");
  await user.selectOptions(await screen.findByLabelText("Search encoder run"), "b".repeat(12));
  await user.click(button("Pin search encoder"));
  await screen.findByText(/Checking the saved search encoder/);
  await user.type(screen.getByLabelText("Question"), " changed");
  if (switchMethod) await user.selectOptions(screen.getByLabelText("Search method"), "bm25");
  await act(async () => { finish({ body: { run_id: "b".repeat(12), step: 2, revision: digest, context: 64, dimensions: 32, private: false } }); });
  expect(screen.getByLabelText("Question")).toHaveValue(search.question + " changed");
  expect(screen.getByLabelText("Search method")).toHaveValue(switchMethod ? "bm25" : "scratch_encoder");
  if (switchMethod) expect(screen.getByLabelText("Current experiment setup")).toHaveTextContent("Word search (BM25)");
});

it("offers Downloads for an invalid work address without looking up an invalid ID", async () => {
  const net = mount({}, "/knowledge/work/invalid-work");
  expect(await screen.findByRole("heading", { name: "Unknown work" })).toBeVisible();
  expect(screen.getByRole("link", { name: "Open Downloads and tasks" })).toHaveAttribute("href", "/downloads");
  expect(net.mock.calls.some(([path]) => String(path).startsWith(base + "/work/"))).toBe(false);
});

it("stops an active comparison and reopens its saved partial result without polling a terminal job", async () => {
  const user = userEvent.setup();
  const workPath = saved("work", ids.work);
  const net = mount({
    [workPath]: { body: job("compare", "running", null) },
    ["DELETE " + workPath]: { body: job("compare", "cancelled", ids.comparison) },
    [saved("comparisons", ids.comparison)]: { body: { ...comparison, state: "cancelled" } },
  }, "/knowledge/work/" + ids.work);
  // Said before Stop: answer generation keeps what finished.
  expect(await screen.findByText("Stopping keeps the answers already finished, saved as a cancelled attempt that you can open or delete.")).toBeVisible();
  await user.click(await screen.findByRole("button", { name: "Stop" }));
  await user.click(await screen.findByRole("link", { name: "Open saved attempt" }));
  expect(await screen.findByRole("region", { name: "Answer comparison" })).toHaveTextContent("Cancelled");
  await waitFor(() => expect(net.mock.calls.filter(([url]) => url === workPath).map(([, init]) => init?.method)).toEqual(["GET", "DELETE"]));
});

it("uses saved PCA points to select a real negative-ranked passage and reveal its matching cosine evidence", async () => {
  const user = userEvent.setup();
  const other = "1".repeat(32);
  const selected = search.candidates[0]!;
  const encoding = { encoded_prefix: "How", token_ids: [2, 3, 4], unknown_positions: [2], original_count: 7,
    omitted_count: 4, pooled_norm: 1, coordinates: [1, ...Array(31).fill(0)], invalid_reason: null };
  const net = mount({
    [saved("searches", ids.search)]: { body: { ...search,
      retrieval: { kind: "scratch_encoder", run_id: "b".repeat(12), step: 2, revision: digest, context: 64, dimensions: 32, private: false },
      encoded_query: encoding,
      candidates: [selected, { chunk_id: other, rank: 2, score: -0.8, reason: null, bm25: null,
        dense: { encoding: { ...encoding, coordinates: [-0.8, ...Array(31).fill(0)] }, dot_product: -0.8,
          query_norm: 1, chunk_norm: 1, coordinate_products: [-0.8, ...Array(31).fill(0)] } }],
      projection: { method: "pca", dimensions: 2, source_dimensions: 32, fit: "valid_passages", valid_passage_count: 3,
        explained_variance_ratio: [0.85, 0.1], points: [{ chunk_id: ids.chunk, x: 1.2, y: -0.1 }, { chunk_id: other, x: -1.2, y: 0.2 }],
        query: { x: 0.6, y: 0.85 }, unavailable_reason: null, query_unavailable_reason: null },
    } },
    [saved("snapshots", ids.snapshot)]: { body: { ...snapshot, chunks: [
      snapshot.chunks[0], { ...snapshot.chunks[0], id: other, text: "Other passage" },
    ] } },
  }, "/knowledge/searches/" + ids.search);
  const point = await screen.findByRole("button", { name: "Passage at rank 2 on the map" });
  point.focus();
  await user.keyboard("{Enter}");
  expect(point).toHaveAttribute("aria-pressed", "true");
  expect(button("Inspect rank 2")).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText("The search model read 3 of 7 passage characters. 1 character became an unknown token.")).toBeVisible();
  expect(screen.getByLabelText("Exact passage prefix used by the search model")).toHaveTextContent("How");
  await user.click(button("Technical"));
  expect(await screen.findByRole("table", { name: "Saved vector coordinates" })).toBeVisible();
  expect(await screen.findByText(/Dot product -0.8.+cosine -0.8/)).toBeVisible();
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("keeps a no-match search and requires choosing model-only deliberately", async () => {
  const user = userEvent.setup();
  const noMatch = { ...search, no_match_reason: "no_matching_terms", selected_chunk_ids: [],
    candidates: [{ ...search.candidates[0], rank: null, score: 0, reason: "no_matching_terms" }] };
  const net = mount({
    [saved("searches", ids.search)]: { body: noMatch },
    ["POST " + base + "/models/pin"]: { body: { ...model, revision: digest, architecture: { block_size: 512 } } },
    ["POST " + base + "/prompt-preview"]: { body: { ...preview, mode: "model_only", output_lowered_from: 32,
      generation: { ...preview.generation, max_new_tokens: 16 } } },
  }, "/knowledge/searches/" + ids.search);
  expect(await screen.findByText("No ranked passages")).toBeVisible();
  await user.click(button(/Build model input stage/));
  await user.selectOptions(await screen.findByLabelText("Answer model run"), model.run_id);
  await user.click(button("Pin answer model"));
  await screen.findByText(/Pinned GPT run/);
  expect(button("Preview model input")).toBeDisabled();
  await user.selectOptions(screen.getByLabelText("Answer experiment"), "model_only");
  await user.click(button("Preview model input"));
  const reviewed = await screen.findByRole("region", { name: "Reviewed model input" });
  expect(reviewed).toHaveTextContent("The default for this model is 32 new tokens (a quarter of its context, at most 256). At 32 this experiment would pass the lab's limit of 600 million estimated multiply-adds, so the lab lowered it to 16, which fits. Enter a New token budget to choose your own.");
  const call = net.mock.calls.find(([url]) => url === base + "/prompt-preview");
  expect(requestBody(call?.[1])).toMatchObject({ mode: "model_only", selected_chunk_ids: [] });
});

it.each([null, 7])("connects to local Ollama only when asked and submits sampling top-k %s", async topK => {
  const user = userEvent.setup();
  const net = mount({
    ["POST " + base + "/ollama/connect"]: { body: { version: "0.24.0", endpoint: "http://127.0.0.1:11434",
      local_only_attested: true, listing_truncated: false, models: [{ ...ollama, architecture: "qwen", context_length: 2048 }] } },
    ["POST " + base + "/prompt-preview"]: { body: { ...preview, model: ollama } },
  }, "/knowledge/searches/" + ids.search);
  await screen.findByRole("region", { name: "Search only" });
  await user.click(button(/Build model input stage/));
  await user.selectOptions(screen.getByLabelText("Answer provider"), "ollama");
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
  await user.click(screen.getByText("Sampling settings", { exact: true }));
  const sampling = screen.getByLabelText("Sampling top-k");
  expect(sampling).toHaveAttribute("placeholder", "Runtime default");
  await user.click(button("Connect to local Ollama"));
  await user.selectOptions(await screen.findByLabelText("Installed Ollama model"), ollama.model);
  expect(button("Preview model input")).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: "I agree to send the question and selected passages to this local Ollama service when I generate." }));
  if (topK !== null) await user.type(sampling, String(topK));
  await user.click(button("Preview model input"));
  await screen.findByRole("region", { name: "Reviewed model input" });
  expect(button("Compare answers")).toBeEnabled();
  await user.type(screen.getByLabelText("New token budget"), "2");
  expect(button("Compare answers")).toBeDisabled();
  expect(net.mock.calls.filter(([, init]) => init?.method === "POST").map(([url]) => url)).toEqual([
    base + "/ollama/connect", base + "/prompt-preview",
  ]);
  const call = net.mock.calls.find(([url]) => url === base + "/prompt-preview");
  expect(requestBody(call?.[1])).toMatchObject({ model: ollama, generation: { top_k: topK } });
});

it("submits an explicit native sampling limit", async () => {
  const user = userEvent.setup();
  const net = mount({ ["POST " + base + "/prompt-preview"]: { body: preview } }, "/knowledge/comparisons/" + ids.comparison);
  await screen.findByRole("region", { name: "Answer comparison" });
  await user.click(button(/Build model input stage/));
  await user.click(screen.getByText("Sampling settings", { exact: true }));
  await user.type(screen.getByLabelText("Sampling top-k"), "11");
  await user.click(screen.getByRole("checkbox", { name: "I agree to use the private material in this experiment and save its local evidence." }));
  await user.click(button("Preview model input"));
  const call = net.mock.calls.find(([url]) => url === base + "/prompt-preview");
  expect(requestBody(call?.[1])).toMatchObject({ model: { kind: "native" }, generation: { top_k: 11 } });
});

it("shows unavailable preparation time when opening a saved snapshot without its job", async () => {
  mount({}, "/knowledge/snapshots/" + ids.snapshot);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  expect(within(evidence).getByText("Preparation wall time").parentElement).toHaveTextContent("Unavailable");
});

it.each([
  [undefined, "Unavailable"],
  [null, "Unavailable"],
  [0, "0 ms"],
  [37.425, "37.425 ms"],
  [2000, "2 s"],
])("shows saved input preview wall time %s as %s", async (elapsed, formatted) => {
  mount(elapsed === undefined ? {} : {
    [saved("comparisons", ids.comparison)]: { body: { ...comparison, measurements: { input_preview_wall_ms: elapsed } } },
  }, "/knowledge/comparisons/" + ids.comparison);
  const result = await screen.findByRole("region", { name: "Answer comparison" });
  expect(within(result).getByText("Input preview wall time").parentElement).toHaveTextContent(formatted);
  expect(within(result).getByText(/reading the saved search and documents, checking the model and assembling the input/)).toBeVisible();
});

it.each([
  { answerModel: model, defaultLabel: "All candidates" },
  { answerModel: ollama, defaultLabel: "Runtime default" },
])("pages history and compares original sampling settings for $answerModel.kind", async ({ answerModel, defaultLabel }) => {
  const user = userEvent.setup();
  const otherId = "1".repeat(32);
  const summary = { id: ids.comparison, digest, private: true, state: "complete", model_kind: answerModel.kind, bytes: 20 };
  const net = mount({
    [base + "?limit=20"]: { body: { ...catalogue, comparisons: { items: [summary], next: ids.comparison } } },
    [base + "?limit=20&comparison_after=" + ids.comparison]: {
      body: { ...catalogue, comparisons: { items: [{ ...summary, id: otherId }], next: null } },
    },
    [saved("comparisons", ids.comparison)]: { body: { ...comparison, preview: { ...preview, model: answerModel } } },
    [saved("comparisons", otherId)]: { body: { ...comparison, id: otherId,
      preview: { ...preview, model: answerModel.kind === "native" ? { ...model, step: 2 } : { ...ollama, model: "qwen:other" },
        generation: { ...preview.generation, top_k: 7 } }, arms: [{ ...comparison.arms[0], output: "Two servers." }] } },
  });
  await user.click(await screen.findByText("Saved evidence and model comparisons"));
  await user.click(await screen.findByRole("checkbox", { name: /^Compare this attempt .*cccccccc/ }));
  await user.click(button("Next answer attempts"));
  await user.click(await screen.findByRole("checkbox", { name: /^Compare this attempt .*11111111/ }));
  expectEveryControlExplained();
  await user.click(button("Compare two saved attempts"));
  const pair = await screen.findByRole("region", { name: "Comparison of two saved attempts" });
  expect(pair).toHaveTextContent("Three servers [1].");
  expect(pair).toHaveTextContent("Two servers.");
  expect(within(pair).getByRole("row", { name: /Model revision/ })).toHaveTextContent("Changed");
  const topK = within(pair).getByRole("row", { name: /Sampling top-k/ });
  expect(within(topK).getAllByRole("cell").slice(0, 2).map(cell => cell.textContent)).toEqual([defaultLabel, "7"]);
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("shows the exact dependency list before explicitly deleting, by keyboard", async () => {
  const user = userEvent.setup();
  const path = saved("snapshots", ids.snapshot);
  const deletion = "/api/deletions/knowledge-snapshot/" + ids.snapshot;
  const item = (kind: string, collection: string, id: string) => ({ kind, id, name: `${kind[0]!.toUpperCase()}${kind.slice(1)} ${id.slice(0, 8)}`,
    path: `knowledge_bases/${collection}/${id}`, files: 2, bytes: 4096, used_by: [] });
  const items = [item("answer attempt", "comparisons", ids.comparison), item("search receipt", "searches", ids.search), item("document snapshot", "snapshots", ids.snapshot)];
  const net = mount({
    [deletion]: { body: { items, files: 6, bytes: 12288, used_by: [], elsewhere: [], working: null, blocked: false, token: "k".repeat(64) } },
    ["POST " + deletion]: { body: { deleted: items, files: 6, bytes: 12288, finished: [] } },
  }, "/knowledge/snapshots/" + ids.snapshot);
  const opener = await screen.findByRole("button", { name: "Review deletion" });
  await user.click(opener);
  const question = await screen.findByRole("region", { name: `Delete snapshot ${ids.snapshot.slice(0, 8)}?` });
  expect(question).toHaveFocus();
  expect(within(question).getByText(`knowledge_bases/comparisons/${ids.comparison}`)).toBeVisible();
  expect(within(question).getByText(`knowledge_bases/searches/${ids.search}`)).toBeVisible();
  expect(within(question).getByText(/with every dependent copy listed below/)).toBeVisible();
  expect(net.mock.calls.every(([, init]) => init?.method === undefined || init?.method === "GET")).toBe(true);
  await user.keyboard("{Escape}");
  expect(screen.queryByRole("region", { name: `Delete snapshot ${ids.snapshot.slice(0, 8)}?` })).toBeNull();
  expect(opener).toHaveFocus();
  await user.keyboard("{Enter}");
  await screen.findByRole("region", { name: `Delete snapshot ${ids.snapshot.slice(0, 8)}?` });
  // Every line saying what went that is ever drawn: leaving the deleted copy's address must not draw it twice.
  const lines: Element[] = [];
  const collect = (records: MutationRecord[]) => {
    for (const node of records.flatMap(record => [...record.addedNodes])) {
      if (!(node instanceof Element)) continue;
      lines.push(...[node, ...node.querySelectorAll("p")].filter(line => line.matches('p.note[role="status"]') && line.textContent?.startsWith("Deleted ")));
    }
  };
  const watcher = new MutationObserver(collect);
  watcher.observe(document.body, { childList: true, subtree: true });
  await user.click(button("Permanently delete listed copies"));
  const sent = net.mock.calls.find(([url, init]) => url === deletion && init?.method === "POST");
  expect(requestBody(sent?.[1])).toEqual({ token: "k".repeat(64) });
  const went = /^Deleted Answer attempt .*, Search receipt .*, Document snapshot .* \(6 files, 12 kB\)\.$/;
  await waitFor(() => expect(screen.getByRole("status", { name: "Address" })).toHaveTextContent(/^\/knowledge$/));
  await waitFor(() => expect(screen.getByText(went)).toHaveFocus());
  collect(watcher.takeRecords());
  watcher.disconnect();
  expect(lines).toHaveLength(1);
  expect(net.mock.calls.some(([url]) => url === path + "/delete" || url === path + "/delete-preview")).toBe(false);
});

it("says in place why saved evidence cannot be deleted", async () => {
  const user = userEvent.setup();
  const deletion = "/api/deletions/knowledge-snapshot/" + ids.snapshot;
  mount({
    [deletion]: { status: 409, body: { error: { code: "knowledge_recovery_pending", message: "A comparison still has an unfinished recovery record.",
      hint: "Wait for active work, or restart the lab to recover it before deleting evidence." } } },
  }, "/knowledge/snapshots/" + ids.snapshot);
  await user.click(await screen.findByRole("button", { name: "Review deletion" }));
  expect(await screen.findByText("A comparison still has an unfinished recovery record.")).toBeVisible();
  expect(screen.queryByRole("button", { name: "Permanently delete listed copies" })).toBeNull();
});

it("offers optional local MiniLM setup without a model or network action on page entry", async () => {
  const user = userEvent.setup();
  const net = mount({
    [base + "/minilm/setup"]: { body: { runtime_present: false, asset_directory_present: false,
      repository: "sentence-transformers/all-MiniLM-L6-v2", revision: "1110a243", licence: "Apache-2.0",
      total_bytes: 91578415, source_url: "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2",
      default_destination: "<lab data folder>/minilm-assets/example", runtime_directory: "examples/embeddings/minilm" } },
  }, "/knowledge/searches/" + ids.search);
  await user.selectOptions(await screen.findByLabelText("Search method"), "base_minilm");
  expect(net.mock.calls.some(([url]) => url === base + "/minilm/setup")).toBe(false);
  await user.click(button("Check local MiniLM setup"));
  expect(await screen.findByText(/Local environment missing/)).toBeVisible();
  expect(screen.getByText(/Apache-2.0/)).toBeVisible();
  expect(screen.getByRole("link", { name: "Pinned files and model card" })).toHaveAttribute("href", expect.stringContaining("huggingface.co"));
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it.each([false, true])("aligns all three methods only on identical saved inputs (mismatched top-k=%s)", async mismatch => {
  const user = userEvent.setup();
  const scratchId = "1".repeat(32), minilmId = "2".repeat(32), unknownId = "3".repeat(32);
  const contrast = { ...search.candidates[0], chunk_id: unknownId, rank: 2 };
  const rows = [search.candidates[0], contrast];
  const summary = (id: string, kind: string) => ({ id, retrieval_kind: kind, private: false, digest, bytes: 100,
    selected_count: 1, candidate_count: 2 });
  const net = mount({
    [base + "?limit=20"]: { body: { ...catalogue, searches: { items: [
      summary(ids.search, "bm25"), summary(scratchId, "scratch_encoder"), summary(minilmId, "base_minilm"),
    ], next: null } } },
    [saved("snapshots", ids.snapshot)]: { body: { ...snapshot, chunks: [
      snapshot.chunks[0], { ...snapshot.chunks[0], id: unknownId, text: "An owl sleeps." },
    ] } },
    [saved("searches", ids.search)]: { body: { ...search, candidate_count: 2, candidates: rows } },
    [saved("searches", scratchId)]: { body: { ...search, id: scratchId, retrieval: { kind: "scratch_encoder", dimensions: 32,
      run_id: "scratch-practice", step: 24, revision: "d".repeat(64) },
      candidate_count: 2, candidates: rows, selected_chunk_ids: [ids.chunk] } },
    [saved("searches", minilmId)]: { body: { ...search, id: minilmId, retrieval: { kind: "base_minilm", dimensions: 384,
      revision: "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", policy: "fp32-eager-rust-wordpiece-stretches-v1" },
      top_k: mismatch ? 1 : search.top_k, candidate_count: 2,
      candidates: [{ ...contrast, rank: 1, score: -0.25 }, { ...rows[0], rank: 2, score: -0.5 }], selected_chunk_ids: [unknownId] } },
  }, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByText("Saved evidence and model comparisons"));
  for (const id of [ids.search, scratchId, minilmId])
    await user.click(await screen.findByRole("checkbox", { name: new RegExp(`^Compare this search .*${id.slice(0, 8)}`) }));
  await user.click(button("Compare three saved searches"));
  if (mismatch) {
    expect(await screen.findByText(/These searches have different top-k values/)).toBeVisible();
    expect(screen.queryByRole("table", { name: "Ranks by stable passage ID" })).not.toBeInTheDocument();
  } else {
    const area = await screen.findByRole("region", { name: "Compare retrieval methods" });
    const inputs = within(area).getByRole("table", { name: "Saved scoring inputs" });
    expect(within(inputs).getByRole("row", { name: /scratch encoder/i })).toHaveTextContent(/scratch-practice.*24.*dddddddd/);
    expect(within(inputs).getByRole("row", { name: /MiniLM/i })).toHaveTextContent(/1110a243.*fp32-eager-rust-wordpiece-stretches-v1/);
    await user.selectOptions(await within(area).findByRole("combobox", { name: /^Relevance for this passage dddddddd/ }), "2");
    expectEveryControlExplained();
    expect(within(area).queryByRole("table", { name: "Ranks by stable passage ID" })).not.toBeInTheDocument();
    expect(within(area).getByText(/Your grades are not saved anywhere/)).toBeVisible();
    expect(within(area).getByText(/It only renames the results table/)).toBeVisible();
    await user.click(within(area).getByLabelText("Question was held back before choosing search settings"));
    await user.click(within(area).getByRole("button", { name: "Reveal ranks and evaluate" }));
    // Revealing is one-way, so the page asks first, naming the grades that stay unjudged.
    const question = within(area).getByRole("group", { name: "Reveal the ranks?" });
    expect(question).toHaveTextContent("You have graded 1 of 2 passages");
    expectEveryControlExplained();
    await user.click(within(question).getByRole("button", { name: "Keep it" }));
    expect(within(area).queryByRole("table", { name: "Ranks by stable passage ID" })).not.toBeInTheDocument();
    await user.click(within(area).getByRole("button", { name: "Reveal ranks and evaluate" }));
    await user.click(within(area).getByRole("button", { name: "Reveal the ranks" }));
    expect(within(area).getByRole("table", { name: "Ranks by stable passage ID" })).toHaveTextContent("An owl sleeps.");
    expect(within(area).getByRole("table", { name: "Held-back question evaluation" })).toHaveTextContent("Unjudged in top-k");
    expect(within(area).getByText(/1 of 2 passages judged/)).toBeVisible();
  }
  expect(net.mock.calls.every(([, init]) => init?.method === "GET")).toBe(true);
});

it("shows retained third-axis coordinates and preserves keyboard passage selection across views", async () => {
  const user = userEvent.setup();
  mount({
    [saved("searches", ids.search)]: { body: { ...search,
      retrieval: { kind: "base_minilm", dimensions: 384 },
      projection: { method: "pca", dimensions: 2, source_dimensions: 384, fit: "valid_passages", valid_passage_count: 4,
        explained_variance_ratio: [0.6, 0.3], points: [{ chunk_id: ids.chunk, x: 0.13, y: -0.17 }],
        query: { x: -0.09, y: 0.14 }, unavailable_reason: null, query_unavailable_reason: null },
      projection_space: { available_axes: 3, explained_variance_ratio: [0.6, 0.3, 0.1],
        points: [{ chunk_id: ids.chunk, coordinates: [0.13, -0.17, 0.49] }], query: { coordinates: [-0.09, 0.14, 0.38] },
        unavailable_reason: null },
    } },
  }, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: "3D passage map" }));
  const slider = screen.getByRole("slider", { name: "Rotate map horizontally" });
  const point = screen.getByRole("button", { name: "Passage at rank 1 on the 3D map" });
  const before = point.getAttribute("transform");
  slider.focus();
  expect(slider).toHaveFocus();
  fireEvent.change(slider, { target: { value: "35" } });
  expect(point.getAttribute("transform")).not.toBe(before);
  point.focus();
  await user.keyboard("{Enter}");
  expect(screen.getByRole("table", { name: "Three-axis coordinates" })).toHaveTextContent("0.49");
  await user.click(button("2D passage map"));
  expect(screen.getByRole("button", { name: "Passage at rank 1 on the map" })).toHaveAttribute("aria-pressed", "true");
});

it("reads MiniLM masks and multiplies saved coordinates for the chosen passage", async () => {
  const user = userEvent.setup();
  const encoding = (coordinates: number[]) => ({
    pieces: ["[CLS]", "falcon", "[SEP]"], token_ids: [101, 11657, 102], content_count: 1, retained_utf16_units: 6,
    omitted_utf16_units: 0, coordinates, pooled_norm: 2, invalid_reason: null,
    stretches: [{ content_start: 0, content_end: 1, input_ids: [101, 11657, 102, 0], attention_mask: [1, 1, 1, 0],
      mean: coordinates.map(value => value * 2), pooled_norm: 2 }],
  });
  const query = encoding([1, 0, ...Array(382).fill(0)]);
  const passage = encoding([-0.6, 0.8, ...Array(382).fill(0)]);
  mount({
    [saved("searches", ids.search)]: { body: { ...search, retrieval: { kind: "base_minilm", dimensions: 384 },
      minilm_query: query,
      candidates: [{ ...search.candidates[0], score: -0.6, minilm: {
        encoding: passage, dot_product: -0.6, query_norm: 1, chunk_norm: 1,
      } }],
    } },
  }, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: "Technical" }));
  const select = await screen.findByLabelText("MiniLM vector coordinate");
  expect(select).toHaveTextContent("384");
  expect(screen.getByText(/Coordinate 1 multiplies/)).toHaveTextContent("1 × -0.6 = -0.6");
  await user.click(screen.getByText("Passage WordPiece input"));
  const mask = screen.getByRole("table", { name: "Passage stretch tokens and mask" });
  expect(within(mask).getByRole("row", { name: /3 \[PAD\] 0 0/ })).toBeVisible();
  await user.selectOptions(select, within(select).getByRole("option", { name: /^2$/ }));
  expect(screen.getByText(/Coordinate 2 multiplies/)).toHaveTextContent("0 × 0.8 = 0");
});

it("says beside Seed that at temperature 0 the lab GPT ignores it", async () => {
  const user = userEvent.setup();
  mount({}, "/knowledge/searches/" + ids.search);
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  await user.click(await screen.findByText("Sampling settings"));
  const note = "At temperature 0 (or anything below 0.0001) the lab GPT always takes the likeliest token, so the seed changes nothing. Raise the temperature to see different seeds give different answers.";
  expect(screen.getByText(note)).toBeVisible();
  const temperature = screen.getByLabelText("Temperature", { exact: true });
  await user.clear(temperature);
  await user.type(temperature, "0.7");
  expect(screen.queryByText(note)).toBeNull();
});
it.each([
  ["a privacy refusal", 403, "private_training_data", true],
  ["the encoder's privacy refusal", 409, "embedding_private_confirmation", true],
  ["an unrelated failure", 409, "checkpoint_changed", false],
])("after %s the agreement box is offered only for privacy (lab-12e, status %s, %s)", async (_, status, code, offered) => {
  const user = userEvent.setup();
  mount({ ["POST " + base + "/models/pin"]: { status, body: { error: { code, message: "Refused: " + code, hint: null } } } },
    "/knowledge/searches/" + ids.search);
  await user.selectOptions(await screen.findByLabelText("Search method"), "scratch_encoder");
  await user.selectOptions(await screen.findByLabelText("Search encoder run"), "b".repeat(12));
  await user.click(button("Pin search encoder"));
  expect(await screen.findByText("Refused: " + code)).toBeVisible();
  const box = screen.queryByRole("checkbox", { name: "I agree to use this saved model if it contains private training material." });
  expect(box !== null).toBe(offered);
});

it("names answer model runs the way the rest of the lab does, never an id twice", async () => {
  const user = userEvent.setup();
  mount({ "/api/runs?read_only=true": { body: [
    { id: model.run_id, kind: "gpt", step: 2, checkpoints: [0, 2], config: { name: "Tiny" }, status: "finished" },
    { id: "00a91ccc1234", kind: "gpt", step: 2, checkpoints: [2], config: {}, status: "finished" },
    { id: "00b72ddd5678", kind: "gpt", step: 2, checkpoints: [2], config: { dataset_id: datasetId }, status: "finished" },
  ] } }, "/knowledge");
  await user.click(await screen.findByRole("button", { name: /Build model input stage/ }));
  const picker = await screen.findByLabelText("Answer model run");
  await within(picker).findByRole("option", { name: "Run 00a91c" });
  expect(within(picker).getByRole("option", { name: `Tiny · ${model.run_id.slice(0, 6)}` })).toBeInTheDocument();
  expect(await within(picker).findByRole("option", { name: "Falcon notes · 00b72d" })).toBeInTheDocument();
});

const groupedLabel = "lab/stories (default, train)";
const grouped = { ...snapshot, row_groups: { rule: "consecutive_rows", rows_per_record: 16 },
  records: [
    { ...snapshot.records[0]!, origin: "hub_rows", document: groupedLabel, rows: { first: 2001, count: 16 } },
    { ...snapshot.records[0]!, id: "7".repeat(32), split: "val", origin: "hub_rows", document: groupedLabel, rows: { first: 2017, count: 1 } },
  ] };

it("names each record of a row-rule Hub split by its rows, and says how the rows were grouped", async () => {
  mount({ [saved("snapshots", ids.snapshot)]: { body: grouped } }, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  expect(within(evidence).getByText(/each record holds 16 consecutive rows/)).toBeVisible();
  const choice = within(evidence).getByRole("combobox", { name: /Prepared record/ });
  expect(within(choice).getByRole("option", { name: `1 · Training split · ${groupedLabel}, rows 2,001 to 2,016` })).toBeInTheDocument();
  expect(within(choice).getByRole("option", { name: `2 · Validation split · ${groupedLabel}, row 2,017` })).toBeInTheDocument();
  expect(within(evidence).getByText(/Rows 2,001 to 2,016 of a Hugging Face Hub split/)).toBeVisible();
  expect(await within(evidence).findByRole("link", { name: "row group" })).toHaveAttribute("href", expect.stringContaining("glossary"));
});

it("names the rows a found passage came from", async () => {
  mount({ [saved("snapshots", ids.snapshot)]: { body: grouped } }, `/knowledge/searches/${ids.search}?snapshot=${ids.snapshot}`);
  expect((await screen.findAllByText(`${groupedLabel}, rows 2,001 to 2,016`))[0]).toBeVisible();
});

it("says a held-back record starts where the character count falls, so it can begin mid-word", async () => {
  const user = userEvent.setup();
  const held = { ...snapshot, records: [snapshot.records[0]!, { ...snapshot.records[0]!, id: "6".repeat(32), split: "val", document_start: 40 }] };
  mount({ [saved("snapshots", ids.snapshot)]: { body: held } }, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  const note = /where the last tenth of its characters begins, so its first passage can begin in the middle of a word/;
  expect(within(evidence).queryByText(note)).toBeNull();
  await user.selectOptions(within(evidence).getByRole("combobox", { name: /Prepared record/ }), "6".repeat(32));
  expect(within(evidence).getByText(note)).toBeVisible();
});

it("says nothing of a mid-word start for a held-back part made of whole Hub rows", async () => {
  const user = userEvent.setup();
  mount({ [saved("snapshots", ids.snapshot)]: { body: grouped } }, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  await user.selectOptions(within(evidence).getByRole("combobox", { name: /Prepared record/ }), "7".repeat(32));
  expect(within(evidence).getByText(/Row 2,017 of a Hugging Face Hub split/)).toBeVisible();
  expect(within(evidence).queryByText(/in the middle of a word/)).toBeNull();
});

it("says nothing of a mid-word start for a held-back document imported from a Hub split, which may be a whole row", async () => {
  // An import of a row-rule export keeps each row as a document with no row numbers
  // (server/tests/test_hub.py), so its held-back documents can be whole rows.
  const user = userEvent.setup();
  const hub = { kind: "hub", label: groupedLabel, archive_name: null, archive_path: null, portable_import: true };
  const imported = { ...snapshot, dataset: { ...snapshot.dataset, sources: [hub] },
    records: [snapshot.records[0]!, { ...snapshot.records[0]!, id: "8".repeat(32), split: "val", document: groupedLabel }] };
  mount({ [saved("snapshots", ids.snapshot)]: { body: imported } }, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  await user.selectOptions(within(evidence).getByRole("combobox", { name: /Prepared record/ }), "8".repeat(32));
  expect(within(evidence).getByText(/Recorded source/)).toBeVisible();
  expect(within(evidence).queryByText(/in the middle of a word/)).toBeNull();
});

it("says rows are numbered among the rows the dataset kept, and that one row a record needed no grouping", async () => {
  const single = { ...grouped, row_groups: { rule: "consecutive_rows", rows_per_record: 1 },
    records: [{ ...grouped.records[0]!, rows: { first: 1, count: 1 } }, { ...grouped.records[1]!, rows: { first: 2, count: 1 } }] };
  mount({ [saved("snapshots", ids.snapshot)]: { body: single } }, `/knowledge?snapshot=${ids.snapshot}`);
  const evidence = await screen.findByRole("region", { name: "Document snapshot evidence" });
  expect(within(evidence).getByText(/Its rows fit within the 128 records a knowledge source reads, so each record holds one row/)).toBeVisible();
  expect(within(evidence).queryByText(/consecutive rows of the training/)).toBeNull();
  expect(within(evidence).getByText(/numbered from 1 among the rows the dataset kept/)).toBeVisible();
  expect(within(evidence).getByText(/can differ from the row's place in the Hub split/)).toBeVisible();
});
