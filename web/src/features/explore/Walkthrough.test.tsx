import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { InspectRequest, InspectResult, TraceRequest } from "../../api/types";
import { fakeFetch, type Route, type Routes } from "../../test/fakes";
import { expectEveryControlExplained } from "../../test/explained";
import { renderWithApp } from "../../test/render";
import { ATTENTION_THRESHOLD } from "./flow";
import type { PromptInputs } from "./queries";
import { type FakeModel, fakeTrace } from "./traceFixture";
import { Walkthrough } from "./Walkthrough";

const RUN = "aaaaaaaaaaaa";
const tokens = [..."abcd"].map((text, index) => ({ id: index + 1, text }));
const inputs: PromptInputs = { runId: RUN, step: 200, text: "abcd" };

function result(model: FakeModel = {}): InspectResult {
  const layers = model.layers ?? 2;
  const heads = model.heads ?? 2;
  return {
    tokens,
    arch: { kind: "gpt", n_layer: layers, n_head: heads, n_embd: 4, block_size: 8, vocab_size: 10, parameters: 100, abilities: ["walkthrough"], unavailable: {}, has_mlp: model.mlp ?? true },
    truncated: false,
    unknown: [],
    position: 3,
  };
}

/** (L, H, T): head h of layer l puts most of its weight on token h, and a little on the rest. */
function attentionRow(layers: number, heads: number): number[][][] {
  return Array.from({ length: layers }, () => Array.from({ length: heads }, (_, head) => [0.7, 0.01, 0.2, 0.09].map((_, j) => (j === head ? 0.7 : j === 3 ? 0.01 : 0.29 / 2))));
}

const excerpts: Routes = Object.fromEntries(
  ["embeddings", "attention", "block", "mlp", "unembed", "temperature"].map((name) => [
    `/api/source/${name}`,
    { body: { name, file: `server/modellab/model/${name}.py`, start_line: 100, code: Array.from({ length: 400 }, (_, i) => `line_${100 + i} = ${i}`).join("\n") } },
  ]),
);

function routes(traces: TraceRequest[], model: FakeModel = {}, extra: Routes = {}): Routes {
  return {
    ...excerpts,
    "POST /api/inspect/trace": (init) => {
      const body = JSON.parse(String(init?.body)) as TraceRequest;
      traces.push(body);
      return { body: fakeTrace(tokens, body.position ?? 3, body.head ?? 0, model) };
    },
    "POST /api/inspect": (init) => {
      const body = JSON.parse(String(init?.body)) as InspectRequest;
      return { body: { ...result(model), position: body.position, attention_row: attentionRow(model.layers ?? 2, model.heads ?? 2) } };
    },
    ...extra,
  };
}

function renderWalkthrough(model: FakeModel = {}, onSelectPosition: (position: number) => void = () => undefined) {
  return renderWithApp(<Walkthrough inputs={inputs} position={3} result={result(model)} onSelectPosition={onSelectPosition} />);
}

const current = () => screen.getByTestId("walk-current");
const never = () => new Promise<Response>(() => undefined);

describe("Walkthrough", () => {
  it("says it is loading", () => {
    fakeFetch(routes([], {}, { "POST /api/inspect/trace": never }));
    renderWalkthrough();
    expect(screen.getByText("Following the token through the model…")).toBeInTheDocument();
  });

  it("shows the server's error", async () => {
    fakeFetch(routes([], {}, { "POST /api/inspect/trace": { status: 400, body: { error: { code: "bad_position", message: "There is no token 9.", hint: "Choose a token." } } } }));
    renderWalkthrough();
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no token 9.");
  });

  it("says when the model sent no steps", async () => {
    fakeFetch(routes([], {}, { "POST /api/inspect/trace": { body: { tokens, position: 3, steps: [], truncated: false } } }));
    renderWalkthrough();
    expect(await screen.findByText("The model sent no steps for this token.")).toBeInTheDocument();
  });

  it.each([
    { position: true, mlp: true, residual: true, mask: true },
    { position: false, mlp: true, residual: false, mask: true },
    { position: false, mlp: false, residual: false, mask: false },
  ])("describes the drawn links for $position position, $mlp MLP, $residual residual and $mask mask", async (model) => {
    fakeFetch(routes([], model));
    renderWalkthrough(model);
    const flow = await screen.findByRole("region", { name: "The whole forward pass" });
    const key = flow.querySelector(".walk__key");
    expect(key).toHaveTextContent("separate scale");
    expect(key).toHaveTextContent("100% is 8");
    expect(key).toHaveTextContent("dashed by design");
    for (const [present, words] of [
      [model.position, "the position vector"],
      [model.mlp, "the MLP output"],
      [model.mlp, "the MLP reads"],
      [!model.residual, "stream a block replaces"],
    ] as const) {
      if (present) expect(key).toHaveTextContent(words);
      else expect(key).not.toHaveTextContent(words);
    }
    if (!model.position) {
      const note = screen.getByText(/^No position embeddings:/);
      expect(note).toHaveTextContent(model.mask ? "causal mask still limits" : "every position can see the same tokens");
      if (!model.mask) expect(note).not.toHaveTextContent("indirect hints");
    }
  });

  it("keeps focus on Previous and Next at the ends, where they do nothing", async () => {
    fakeFetch(routes([]));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    const previous = screen.getByRole("button", { name: "Previous step" });
    expect(previous).toHaveAttribute("aria-disabled", "true");
    await userEvent.click(previous);
    expect(previous).toHaveFocus();
    expect(current()).toHaveAttribute("data-step", "tok_emb");
    // The arrow keys still work from there.
    await userEvent.keyboard("{ArrowRight}");
    expect(current()).toHaveAttribute("data-step", "pos_emb");
    expect(previous).toHaveAttribute("aria-disabled", "false");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Jump to" }), "Output");
    const next = screen.getByRole("button", { name: "Next step" });
    for (let i = 0; i < 3; i++) await userEvent.click(next);
    expect(current()).toHaveAttribute("data-step", "softmax_out");
    expect(next).toHaveAttribute("aria-disabled", "true");
    expect(next).toHaveFocus();
  });

  it("asks once for the prompt's ids, token and head", async () => {
    const traces: TraceRequest[] = [];
    fakeFetch(routes(traces));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    expect(traces).toEqual([{ run_id: RUN, step: 200, ids: [1, 2, 3, 4], position: 3, head: 0 }]);
    expect(screen.getByRole("link", { name: "Transformer Explainer" })).toBeInTheDocument();
    expectEveryControlExplained();
  });

  it("steps through every step in order and stops at both ends", async () => {
    const traces: TraceRequest[] = [];
    fakeFetch(routes(traces));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    const ids = fakeTrace(tokens, 3, 0).steps.map((step) => step.id);
    const previous = screen.getByRole("button", { name: "Previous step" });
    const next = screen.getByRole("button", { name: "Next step" });
    expect(previous).toHaveAttribute("aria-disabled", "true");
    const seen: string[] = [];
    for (let index = 0; index < ids.length; index++) {
      seen.push(current().getAttribute("data-step") ?? "");
      expect(within(current()).getByText(`Step ${index + 1} of ${ids.length}`)).toBeInTheDocument();
      if (index < ids.length - 1) await userEvent.click(next);
    }
    expect(seen).toEqual(ids);
    expect(next).toHaveAttribute("aria-disabled", "true");
    await userEvent.click(previous);
    expect(current()).toHaveAttribute("data-step", ids[ids.length - 2]);
    // One click and one full render for every step: about 3 s alone on a busy machine,
    // which the default 5 s does not leave room for when the whole suite runs beside it.
  }, 20_000);

  it("moves with the arrow keys, but not while a control is using them", async () => {
    fakeFetch(routes([]));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    const nextButton = screen.getByRole("button", { name: "Next step" });
    nextButton.focus();
    await userEvent.keyboard("{ArrowRight}{ArrowRight}");
    expect(current()).toHaveAttribute("data-step", "add_emb");
    await userEvent.keyboard("{ArrowLeft}");
    expect(current()).toHaveAttribute("data-step", "pos_emb");
    // A select uses the arrow keys itself.
    fireEvent.keyDown(screen.getByRole("combobox", { name: "Head" }), { key: "ArrowRight" });
    expect(current()).toHaveAttribute("data-step", "pos_emb");
  });

  it("jumps to a block, and re-asks with the head chosen", async () => {
    const traces: TraceRequest[] = [];
    fakeFetch(routes(traces));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Jump to" }), "Block 1");
    expect(current()).toHaveAttribute("data-step", "ln1");
    expect(current()).toHaveAttribute("data-layer", "1");
    await userEvent.click(screen.getByRole("button", { name: "Next step" }));
    expect(current()).toHaveAttribute("data-step", "qkv");
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Head" }), "Head 1");
    await waitFor(() => expect(within(current()).getByText("Note for qkv in block 1, head 1.")).toBeInTheDocument());
    expect(traces.map((request) => request.head)).toEqual([0, 1]);
    // The same step, for the new head.
    expect(current()).toHaveAttribute("data-step", "qkv");
    // Back to the first head: already asked, so not asked again.
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Head" }), "Head 0");
    await waitFor(() => expect(within(current()).getByText("Note for qkv in block 1, head 0.")).toBeInTheDocument());
    expect(traces).toHaveLength(2);
  });

  it("keeps focus on the source summary through two arrow steps after folding the code", async () => {
    const user = userEvent.setup();
    fakeFetch(routes([]));
    renderWalkthrough();
    const summary = await screen.findByText(/read the embeddings code/i);
    await user.click(summary);
    expect(summary.closest("details")).not.toHaveAttribute("open");
    expect(summary).toHaveFocus();
    await user.keyboard("{ArrowRight}");
    expect(current()).toHaveAttribute("data-step", "pos_emb");
    expect(summary).toHaveFocus();
    expect(summary.closest("details")).toHaveAttribute("open");
    await user.keyboard("{ArrowRight}");
    expect(current()).toHaveAttribute("data-step", "add_emb");
    expect(summary).toHaveFocus();
    expect(summary.closest("details")?.querySelector("code [aria-current]")).toHaveTextContent("line_405 = 305");
  });

  it("reopens the native disclosure when a step changes before its pending toggle event arrives", async () => {
    fakeFetch(routes([]));
    renderWalkthrough();
    const source = await screen.findByRole("region", { name: /embeddings\.py/ });
    const details = source.closest("details")!;
    const summary = details.querySelector("summary")!;
    summary.focus();
    // A native disclosure changes its open property immediately and queues the
    // toggle event. A fast reader may advance before the browser delivers it.
    fireEvent.click(summary);
    expect(details.open).toBe(false);
    fireEvent.keyDown(summary, { key: "ArrowRight" });
    expect(current()).toHaveAttribute("data-step", "pos_emb");
    expect(details.open).toBe(true);
    expect(summary).toHaveFocus();
    expect(details.querySelector("code [aria-current]")).toHaveTextContent("line_402 = 302");
    await userEvent.keyboard("{ArrowRight}");
    expect(details.open).toBe(true);
    expect(details.querySelector("code [aria-current]")).toHaveTextContent("line_405 = 305");
  });

  it("keeps the source summary focused while another excerpt loads and marks its new line", async () => {
    const user = userEvent.setup();
    let finishBlock!: (route: Route) => void;
    const blockSource = new Promise<Route>(resolve => { finishBlock = resolve; });
    fakeFetch(routes([], {}, { "/api/source/block": () => blockSource }));
    renderWalkthrough();
    await user.click(await screen.findByRole("button", { name: "Embeddings: Add them" }));
    const summary = await screen.findByText(/read the embeddings code/i);
    summary.focus();
    await user.keyboard("{ArrowRight}");
    expect(current()).toHaveAttribute("data-step", "ln1");
    expect(await screen.findByText("Loading the code…")).toBeVisible();
    expect(summary).toHaveTextContent("Read the block code");
    expect(summary).toHaveFocus();
    expect(screen.queryByRole("region", { name: /embeddings\.py/ })).toBeNull();
    finishBlock({ body: { file: "block.py", start_line: 285, code: "x = normalise(x)" } });
    const block = await screen.findByRole("region", { name: /block\.py/ });
    expect(block.querySelector("code [aria-current]")).toHaveTextContent("x = normalise(x)");
    expect(summary).toHaveFocus();
    await user.keyboard("{ArrowLeft}");
    expect(current()).toHaveAttribute("data-step", "add_emb");
    expect(summary).toHaveFocus();
  });

  it("shows the step's excerpt with its line marked", async () => {
    const requested: string[] = [];
    const traced = routes([]);
    const counting: Routes = Object.fromEntries(
      Object.entries(traced).map(([key, route]) => [key, key.startsWith("/api/source/") ? () => (requested.push(key), route as { body: unknown }) : route]),
    );
    fakeFetch(counting);
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    const code = await screen.findByRole("region", { name: /embeddings\.py/ });
    expect(within(code).getByText("398", { selector: ".source-listing__gutter > span" }).closest("[aria-current]")).toHaveAttribute("aria-current", "true");
    await userEvent.click(screen.getByRole("button", { name: /Block 0 · attention.*Scores/ }));
    const attention = await screen.findByRole("region", { name: /attention\.py/ });
    expect(within(attention).getByText("171", { selector: ".source-listing__gutter > span" }).closest("[aria-current]")).toHaveAttribute("aria-current", "true");
    expect(within(attention).getByText("172", { selector: ".source-listing__gutter > span" }).closest(".code-excerpt__row")).not.toHaveAttribute("aria-current");
    expect(requested).toEqual(expect.arrayContaining(["/api/source/embeddings", "/api/source/attention"]));
  });

  it("gives keyboard users each number of a vector exactly", async () => {
    fakeFetch(routes([]));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    const vector = fakeTrace(tokens, 3, 0).steps[0]?.output.values as number[];
    const strip = within(current()).getByRole("group", { name: /token vector, 4 numbers/ });
    strip.focus();
    await userEvent.keyboard("{ArrowRight}");
    expect(within(current()).getByTestId("vector-readout")).toHaveTextContent(`token vector[1] = ${vector[1]}`);
    await userEvent.keyboard("{End}");
    expect(within(current()).getByTestId("vector-readout")).toHaveTextContent(`token vector[3] = ${vector[3]}`);
  });

  it("copies a vector as a list", async () => {
    const user = userEvent.setup();
    fakeFetch(routes([]));
    renderWalkthrough();
    await screen.findByTestId("walk-current");
    await user.click(within(current()).getByRole("button", { name: "Copy token vector as a list" }));
    const vector = fakeTrace(tokens, 3, 0).steps[0]?.output.values as number[];
    expect(await navigator.clipboard.readText()).toBe(`[${vector.join(", ")}]`);
  });

  it("follows a model built without MLPs as it was built, and says what was left out", async () => {
    fakeFetch(routes([], { mlp: false }));
    renderWalkthrough({ mlp: false });
    await screen.findByTestId("walk-current");
    const list = screen.getByRole("navigation", { name: "Steps" });
    expect(within(list).queryByText(/MLP/)).not.toBeInTheDocument();
    expect(within(list).getByText("Block 1 · attention")).toBeInTheDocument();
    expect(screen.getByText("No MLP: each block is attention alone.")).toBeInTheDocument();
  });

  it("names untied weights among the parts left out", async () => {
    fakeFetch(routes([]));
    renderWithApp(<Walkthrough inputs={inputs} position={3} result={result()} onSelectPosition={() => undefined} untied />);
    expect(await screen.findByText(/^No weight tying:/)).toBeInTheDocument();
  });

  describe("the flow view", () => {
    const zoomOf = (container: HTMLElement) => container.querySelector(".flow__svg > g")?.getAttribute("transform");

    it("starts legible on a phone and can fit the overview or pan to a part by keyboard", async () => {
      vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(360);
      fakeFetch(routes([]));
      const { container } = renderWalkthrough();
      await screen.findByTestId("walk-current");
      const scale = () => Number(zoomOf(container)?.match(/scale\(([^)]+)\)/)?.[1]);
      const initial = scale();
      expect(initial).toBeGreaterThanOrEqual(0.8);
      const node = container.querySelector<SVGGElement>('.flow__node[tabindex="0"]')!;
      node.focus();
      await userEvent.keyboard("{End}");
      expect(document.activeElement).toHaveAttribute("data-flow-node", "candidate");
      expect(scale()).toBe(initial);
      await userEvent.click(screen.getByRole("button", { name: "Fit overview" }));
      expect(scale()).toBeLessThan(initial);
    });

    it("keeps the person's zoom through Play again and a change of head", async () => {
      fakeFetch(routes([]));
      const { container } = renderWalkthrough();
      await screen.findByTestId("walk-current");
      await waitFor(() => expect(container.querySelectorAll('[data-flow-link="attention"]').length).toBeGreaterThan(0));
      const fitted = zoomOf(container);
      await userEvent.click(screen.getByRole("button", { name: "Zoom in" }));
      const zoomed = zoomOf(container);
      expect(zoomed).not.toBe(fitted);
      await userEvent.click(screen.getByRole("button", { name: "Play again" }));
      expect(zoomOf(container)).toBe(zoomed);
      await userEvent.click(screen.getByRole("button", { name: /^Block 1, head 1/ }));
      await waitFor(() => expect(within(current()).getByText("Note for softmax in block 1, head 1.")).toBeInTheDocument());
      expect(zoomOf(container)).toBe(zoomed);
      await userEvent.click(screen.getByRole("button", { name: "Fit overview" }));
      expect(zoomOf(container)).toBe(fitted);
    });

    it("does not move when reduced motion is asked for, and offers no replay", async () => {
      vi.stubGlobal("matchMedia", (query: string) => ({ matches: query.includes("reduce"), addEventListener: () => undefined, removeEventListener: () => undefined }));
      fakeFetch(routes([]));
      const { container } = renderWalkthrough();
      await screen.findByTestId("walk-current");
      expect(container.querySelector(".flow__svg")).not.toHaveClass("flow__svg--play");
      expect(screen.queryByRole("button", { name: "Play again" })).not.toBeInTheDocument();
      // Still the whole diagram.
      expect(container.querySelectorAll('[data-flow-node="candidate"]')).toHaveLength(3);
    });

    it("draws a node per token, block, head and candidate, and a link per attention weight above the threshold", async () => {
      fakeFetch(routes([]));
      const { container } = renderWalkthrough();
      await screen.findByTestId("walk-current");
      await waitFor(() => expect(container.querySelectorAll('[data-flow-link="attention"]').length).toBeGreaterThan(0));
      const count = (kind: string) => container.querySelectorAll(`[data-flow-node="${kind}"]`).length;
      expect(count("token")).toBe(4);
      expect(count("block")).toBe(2);
      expect(count("head")).toBe(4);
      expect(count("candidate")).toBe(3);
      const above = attentionRow(2, 2)
        .flat()
        .flatMap((row) => row.slice(0, 4))
        .filter((weight) => weight >= ATTENTION_THRESHOLD).length;
      expect(container.querySelectorAll('[data-flow-link="attention"]')).toHaveLength(above);
    });

    it("opens a part's step below when it is chosen", async () => {
      const traces: TraceRequest[] = [];
      fakeFetch(routes(traces));
      renderWalkthrough();
      await screen.findByTestId("walk-current");
      const head = await screen.findByRole("button", { name: /^Block 1, head 1/ });
      await userEvent.click(head);
      await waitFor(() => expect(current()).toHaveAttribute("data-step", "softmax"));
      expect(current()).toHaveAttribute("data-layer", "1");
      await waitFor(() => expect(within(current()).getByText("Note for softmax in block 1, head 1.")).toBeInTheDocument());
      expect(traces.map((request) => request.head)).toEqual([0, 1]);
      await userEvent.click(screen.getByRole("button", { name: /^Output: "a"/ }));
      expect(current()).toHaveAttribute("data-step", "softmax_out");
    });

    it("chooses another token when its token is chosen", async () => {
      const chosen: number[] = [];
      fakeFetch(routes([]));
      renderWalkthrough({}, (position) => chosen.push(position));
      await screen.findByTestId("walk-current");
      await userEvent.click(screen.getByRole("button", { name: /^Token 1 "b"/ }));
      expect(chosen).toEqual([1]);
    });

    it("moves between parts with the arrow keys, and gives the weights in words", async () => {
      fakeFetch(routes([]));
      renderWalkthrough();
      await screen.findByTestId("walk-current");
      const head = await screen.findByRole("button", { name: /^Block 0, head 0/ });
      act(() => head.focus());
      expect(screen.getByTestId("flow-readout")).toHaveTextContent('Block 0, head 0: from "d", 70% to "a"');
      await userEvent.keyboard("{ArrowDown}");
      expect(screen.getByRole("button", { name: /^Block 0, head 1/ })).toHaveFocus();
      // The flow view's arrows are its own: the step below did not move.
      expect(current()).toHaveAttribute("data-step", "tok_emb");
    });

    it("has a text alternative: the stages in order with their numbers", async () => {
      fakeFetch(routes([]));
      renderWalkthrough();
      await screen.findByTestId("walk-current");
      const list = await screen.findByRole("list", { name: "The forward pass, stage by stage" });
      const items = within(list).getAllByRole("listitem");
      expect(items[0]).toHaveTextContent(/^Tokens: 4/);
      expect(items.some((item) => /Block 1: attention/.test(item.textContent ?? ""))).toBe(true);
      expect(items[items.length - 1]).toHaveTextContent(/"a" 60%/);
    });

    it("leaves out the MLPs of a model built without them", async () => {
      fakeFetch(routes([], { mlp: false }));
      const { container } = renderWalkthrough({ mlp: false });
      await screen.findByTestId("walk-current");
      expect(container.querySelectorAll('[data-flow-node="mlp"]')).toHaveLength(0);
      expect(container.querySelectorAll('[data-flow-node="head"]')).toHaveLength(4);
    });
  });
});
