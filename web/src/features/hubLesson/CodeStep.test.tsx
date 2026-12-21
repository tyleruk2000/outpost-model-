import { act, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { beforeEach, expect, it } from "vitest";
import { fakeEventSource, fakeFetch, type Routes as Replies } from "../../test/fakes";
import { expectGlossaryAtFirstUseSoon } from "../../test/glossaryFirstUse";
import { renderWithApp } from "../../test/render";
import { CodeStep } from "./CodeStep";
import { HubLesson } from "./HubLesson";
import { classesNote } from "./measured";
import { lessonStatus } from "./statusFixture";

beforeEach(() => {
  fakeEventSource();
});

function mount(routes: Replies = {}) {
  const net = fakeFetch({ "/api/hub-lesson": { body: lessonStatus() }, ...routes });
  renderWithApp(<Routes><Route path="/hub-model/*" element={<HubLesson />} /></Routes>, { path: "/hub-model/code" });
  return net;
}

const requested = (net: ReturnType<typeof fakeFetch>) => net.mock.calls.map(([input, init]) =>
  `${(init?.method ?? "GET").toUpperCase()} ${String(input).replace(/^https?:\/\/[^/]+/, "")}`);

it("says what the step is for before any term, then maps SAM 3's card, then explains the example", async () => {
  const net = mount();
  const purpose = await screen.findByText(/^This step explains, a line at a time, the kind of example code a model’s page on the Hugging Face Hub shows/);
  const map = screen.getByRole("region", { name: "SAM 3’s card: which block to read" });
  const example = screen.getByRole("region", { name: "The example, line by line" });
  expect(purpose.compareDocumentPosition(map) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(map.compareDocumentPosition(example) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  expect(within(example).getByRole("listbox", { name: /CLIPSeg’s example/ })).toBeInTheDocument();
  await act(async () => { await new Promise((resolve) => setTimeout(resolve, 20)); });
  expect(requested(net)).toEqual(["GET /api/hub-lesson"]);
  await expectGlossaryAtFirstUseSoon();
});

it("says how the excerpt is shown and where it comes from, with its exact lines", async () => {
  mount();
  const example = await screen.findByRole("region", { name: "The example, line by line" });
  expect(example).toHaveTextContent("Shown as Python: the docstring’s indentation and its >>> and ... prompts (the marks Python shows before each line typed into it) are left out");
  const source = within(example).getByRole("link", { name: "src/transformers/models/clipseg/modeling_clipseg.py, lines 1251 to 1269" });
  expect(source).toHaveAttribute("href", "https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/clipseg/modeling_clipseg.py#L1251-L1269");
  expect(example).toHaveTextContent("transformers v4.57.6");
  expect(example).toHaveTextContent("The lab runs this example with the three changes listed after it, not exactly as written.");
});

it("shows a run's measured shapes beside CLIPSeg's lines and never beside SAM 3's", async () => {
  const user = userEvent.setup();
  fakeFetch({});
  const measured = { "call.logits": { shape: [3, 352, 352], dtype: "float32" } };
  renderWithApp(<CodeStep status={lessonStatus()} measured={measured} measuredAt="14:02" />);
  const example = screen.getByRole("region", { name: "The example, line by line" });
  await user.click(within(example).getByRole("option", { name: /^Line 1267:/ }));
  expect(example).toHaveTextContent("From your run at 14:02");
  await user.click(within(example).getByRole("button", { name: "SAM 3: not run in the lab" }));
  for (const option of within(example).getAllByRole("option")) {
    await user.click(option);
    expect(example).not.toHaveTextContent(/from your run/i);
  }
});

it("says the example stops at the logits, and that the sigmoid and threshold after it are the lab's", async () => {
  mount();
  const after = await screen.findByRole("region", { name: "Use the output: turn it into something useful, not in this example" });
  expect(after).toHaveTextContent("The library’s example stops at the logits");
  expect(after).toHaveTextContent("scores = torch.sigmoid(logits)");
  expect(after).toHaveTextContent("examples/hub_models/clipseg_segment.py");
});

it("lists exactly the three changes the lab's run makes to the example, each with its lines", async () => {
  mount();
  const changes = await screen.findByRole("region", { name: "What the lab’s run changes from the example" });
  const items = within(changes).getAllByRole("listitem");
  expect(items).toHaveLength(3);
  expect(items[0]).toHaveTextContent("Lines 1258 to 1259");
  expect(items[1]).toHaveTextContent("local_files_only=True");
  expect(items[1]).toHaveTextContent("use_safetensors=True");
  expect(items[2]).toHaveTextContent("Line 1267");
  expect(changes).toHaveTextContent("Everything else is the example’s own call");
  expect(changes).toHaveTextContent(classesNote().replaceAll("`", ""));
});

it("switches to SAM 3's example, marked not run in the lab with the manifest's reasons, and back", async () => {
  const user = userEvent.setup();
  mount();
  const example = await screen.findByRole("region", { name: "The example, line by line" });
  const clipseg = within(example).getByRole("button", { name: "CLIPSeg: run in the lab" });
  const sam3 = within(example).getByRole("button", { name: "SAM 3: not run in the lab" });
  expect(clipseg).toHaveAttribute("aria-pressed", "true");
  await user.click(sam3);
  expect(sam3).toHaveAttribute("aria-pressed", "true");
  expect(within(example).queryByRole("listbox", { name: /CLIPSeg’s example/ })).toBeNull();
  const notRun = within(example).getByRole("note", { name: "Not run in the lab" });
  expect(notRun).toHaveTextContent("Meta approves each person’s access by hand");
  expect(notRun).toHaveTextContent("transformers 5.0.0 or later; the lab’s environments use 4.57.6");
  expect(notRun).toHaveTextContent("3.44 GB");
  expect(notRun).toHaveTextContent("shapes are not shown because the lab has not run it");
  expect(within(example).getByRole("link", { name: "docs/source/en/model_doc/sam3.md, lines 45 to 77" }))
    .toHaveAttribute("href", "https://github.com/huggingface/transformers/blob/v5.0.0/docs/source/en/model_doc/sam3.md#L45-L77");
  expect(within(example).getByRole("listbox", { name: /SAM 3’s example/ })).toBeInTheDocument();
  expect(screen.queryByRole("region", { name: "What the lab’s run changes from the example" })).toBeNull();
  await user.click(clipseg);
  expect(within(example).getByRole("listbox", { name: /CLIPSeg’s example/ })).toBeInTheDocument();
});

it("says which locked versions the lab uses instead of installing the newest", async () => {
  mount();
  const versions = await screen.findByRole("region", { name: "Installing the libraries" });
  expect(versions).toHaveTextContent("pip install transformers");
  expect(versions).toHaveTextContent("does not install PyTorch or Pillow");
  expect(versions).toHaveTextContent("transformers 4.57.6");
  expect(versions).toHaveTextContent("torch 2.15.0");
  expect(versions).toHaveTextContent("pillow 13.0.0");
});

it("shows the status's loading state", async () => {
  mount({ "/api/hub-lesson": () => new Promise(() => undefined) });
  expect(await screen.findByText("Reading what the lab recorded about the two models…")).toBeInTheDocument();
  expect(screen.queryByRole("listbox")).toBeNull();
});

it("shows the status's error state, with a retry", async () => {
  mount({ "/api/hub-lesson": { status: 500, body: { error: { code: "broken", message: "The lesson's manifest is unreadable.", hint: null } } } });
  expect(await screen.findByText("The lesson's manifest is unreadable.")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument();
  expect(screen.queryByRole("listbox")).toBeNull();
});
