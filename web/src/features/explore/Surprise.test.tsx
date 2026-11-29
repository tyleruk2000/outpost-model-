import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes, useLocation } from "react-router";
import { beforeEach, describe, expect, it } from "vitest";
import type { InspectRequest, KindInfo, RunInfo, SurpriseRequest, SurpriseToken } from "../../api/types";
import { fakeEventSource, fakeFetch, type Routes as FakeRoutes } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import { ExploreScreen } from "./ExploreScreen";
import { changeShades, chooseSource, directionOf, formatChance, hardest, NOTHING_BEFORE, PAGE_TOKENS, surpriseShades } from "./Surprise";

const NEW = "aaaaaaaaaaaa";
const PREVIEW = "To be, or not";

function run(id: string): RunInfo {
  return {
    id,
    kind: "gpt",
    config: { dataset_id: "dddddddddddd", tokeniser_id: "cccccccccccc", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, sample_prompt: "Hi!" },
    status: "finished",
    step: 200,
    total_steps: 200,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [100, 200],
    last_train_loss: null,
    last_val_loss: null,
  };
}

const kind: KindInfo = { id: "gpt", name: "Text generator (GPT)", capabilities: ["generate"], explore_panels: [], abilities: [], settings: { presets: {}, fields: [] } };

const ARCH = { kind: "gpt", n_layer: 2, n_head: 2, n_embd: 4, block_size: 8, vocab_size: 10, parameters: 1234, abilities: ["surprise"], unavailable: {}, has_mlp: true };
const LN10 = 2.3026;

function inspectRoute(arch: Record<string, unknown> = ARCH) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as InspectRequest;
    const chars = [...(body.text ?? "Hi!")];
    return { body: { tokens: chars.map((char, index) => ({ id: index + 1, text: char })), arch, truncated: false, unknown: [], position: chars.length - 1 } };
  };
}

/** One token per character; token i (from 1) has a surprise of i nats, or `shift` more for the second checkpoint. */
function scored(text: string, shift = 0): SurpriseToken[] {
  return [...text].map((char, index) =>
    index === 0
      ? { token: { id: 1, text: char }, loss: null, prob: null, rank: null, expected: null, context: 0 }
      : {
          token: { id: index + 1, text: char },
          loss: index + shift,
          prob: Math.exp(-(index + shift)),
          rank: index,
          expected: { id: 9, text: "e" },
          context: index,
        },
  );
}

function surpriseRoute(requests: SurpriseRequest[]) {
  return (init: RequestInit | undefined) => {
    const body = JSON.parse(String(init?.body)) as SurpriseRequest;
    requests.push(body);
    const text = body.text ?? "";
    const tokens = scored(text);
    const losses = tokens.flatMap((token) => (token.loss === null ? [] : [token.loss]));
    const mean = losses.length ? losses.reduce((a, b) => a + b, 0) / losses.length : null;
    const comparing = body.step2 !== undefined;
    // The second checkpoint (an earlier one, in these tests) is half a nat more surprised everywhere.
    const second = comparing ? scored(text, 0.5) : null;
    return {
      body: {
        tokens,
        unknown: [],
        mean_loss: mean,
        perplexity: mean === null ? null : Math.exp(mean),
        uniform_loss: LN10,
        // Context 8, stride 4, as the server windows it.
        windows: tokens.length <= 8 ? 1 : Math.ceil((tokens.length - 8) / 4) + 1,
        stride: 4,
        truncated: false,
        second,
        second_mean_loss: comparing && mean !== null ? mean + 0.5 : null,
        second_windows: comparing ? 1 : null,
        second_stride: comparing ? 4 : null,
        second_compared_by: comparing ? "tokeniser" : null,
        same_windows: comparing ? true : null,
        difference_mean: comparing ? 0.5 : null,
      },
    };
  };
}

function routes(requests: SurpriseRequest[], overrides: FakeRoutes = {}): FakeRoutes {
  return {
    "/api/source/loss": { body: { name: "loss", file: "server/modellab/model/gpt.py", start_line: 1, code: "# loss" } },
    "/api/runs": { body: [run(NEW)] },
    "/api/kinds": { body: [kind] },
    "/api/datasets/dddddddddddd": { body: { id: "dddddddddddd", preview: PREVIEW } },
    "POST /api/inspect": inspectRoute(),
    "POST /api/inspect/surprise": surpriseRoute(requests),
    ...overrides,
  };
}

function Address() {
  const location = useLocation();
  return <output data-testid="address">{location.search}</output>;
}

function renderAt(path: string) {
  return renderWithApp(
    <Routes>
      <Route
        path="/explore/*"
        element={
          <>
            <ExploreScreen />
            <Address />
          </>
        }
      />
    </Routes>,
    { path },
  );
}

const address = () => new URLSearchParams(screen.getByTestId("address").textContent ?? "");

async function panel() {
  return screen.findByRole("region", { name: "Surprise" });
}

async function strip(name = "Tokens of the text, shaded by surprise") {
  return within(await panel()).findByRole("listbox", { name });
}

describe("Surprise", () => {
  beforeEach(() => {
    fakeEventSource();
  });

  it("scores the opening of the training text at first, shading each token by its surprise and drawing the first as having nothing to predict it from", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests));
    renderAt(`/explore?run=${NEW}`);
    const tokens = within(await strip()).getAllByRole("option");
    expect(requests[0]).toEqual({ run_id: NEW, step: 200, text: PREVIEW });
    expect(tokens).toHaveLength([...PREVIEW].length);
    // The first token has no shade of its own, and says why.
    expect(tokens[0]).toHaveClass("token--unscored");
    expect(tokens[0]).toHaveAccessibleDescription(new RegExp(NOTHING_BEFORE));
    // The scale runs from 0 to the largest surprise (12 nats): token 12 is the top step.
    expect(tokens[12]).toHaveClass("token--heat-8");
    expect(tokens[12]).toHaveAccessibleDescription(/surprise 12\.00 nats, probability 1 in 162,755, rank 12/);
    const view = await panel();
    expect(view).toHaveTextContent("Mean surprise: this is the loss6.50 nats = 9.38 bits");
    expect(view).toHaveTextContent("Uniform guess, ln Vln 10 = 2.30 nats");
    expect(view).toHaveTextContent("read in 3 windows of 8 tokens starting every 4");
  });

  it("posts text typed into the box and shades its tokens by surprise", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests));
    renderAt(`/explore?run=${NEW}`);
    await strip();
    const box = within(await panel()).getByRole("textbox", { name: "Text to score" });
    await userEvent.clear(box);
    await userEvent.type(box, "Hello");
    await userEvent.click(within(await panel()).getByRole("button", { name: "Score this text" }));
    await waitFor(() => expect(requests.at(-1)).toEqual({ run_id: NEW, step: 200, text: "Hello" }));
    await waitFor(async () => expect(within(await strip()).getAllByRole("option")).toHaveLength(5));
    const tokens = within(await strip()).getAllByRole("option");
    // Losses 1 to 4 on a scale from 0 to the uniform level or the largest, here 4.
    expect(tokens[1]).toHaveClass("token--heat-2");
    expect(tokens[4]).toHaveClass("token--heat-8");
    // The two texts are listed with their means, to set side by side.
    const scoredTexts = await within(await panel()).findByRole("table", { name: /Texts scored here/ });
    expect(scoredTexts).toHaveTextContent("Training text");
    expect(scoredTexts).toHaveTextContent("Your own");
  });

  it("uses the prompt when the dataset is gone", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests, { "/api/datasets/dddddddddddd": { status: 404, body: { error: { code: "dataset_not_found", message: "Gone.", hint: null } } } }));
    renderAt(`/explore?run=${NEW}`);
    await strip();
    expect(requests[0]?.text).toBe("Hi!");
    expect(await panel()).toHaveTextContent("The run's dataset is not in the lab any more");
  });

  it("tells a chosen token's probability, rank and what was expected", async () => {
    fakeFetch(routes([]));
    renderAt(`/explore?run=${NEW}`);
    const tokens = within(await strip()).getAllByRole("option");
    await userEvent.click(tokens[3] as HTMLElement);
    const view = await panel();
    expect(view).toHaveTextContent('Token 4, "b": the model gave it 5.0%, a surprise of 3.00 nats (4.33 bits). It came 3rd among its guesses; it expected "e".');
    // The hardest list chooses too.
    const list = within(view).getByRole("list", { name: "The most surprising tokens, most surprising first, in nats" });
    expect(list).toHaveTextContent(/token 13.*12\.00/);
  });

  it("refreshes the open program for a chosen token and comparison, including the first token", async () => {
    const snippets: Record<string, unknown>[] = [];
    fakeFetch(routes([], {
      "POST /api/snippets/surprise": (init) => {
        snippets.push(JSON.parse(String(init?.body)));
        return { body: { name: "surprise", code: "print(1)", expects: "Prints the selected token." } };
      },
    }));
    renderAt(`/explore?run=${NEW}`);
    const view = within(await panel());
    await strip();
    await userEvent.click(view.getByRole("button", { name: "Reproduce this in Python" }));
    await userEvent.selectOptions(view.getByRole("combobox", { name: "Second run" }), NEW);
    const tokens = within(await strip("Tokens of the text, shaded by the change in surprise")).getAllByRole("option");
    for (const selected of [3, 0]) {
      await userEvent.click(tokens[selected] as HTMLElement);
      await waitFor(() => expect(snippets.at(-1)).toMatchObject({ run_id: NEW, step: 200, run2: NEW, step2: 100, selected }));
    }
  });

  it("compares with a second checkpoint by sending step2 and shading the change on the diverging scale", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests));
    renderAt(`/explore?run=${NEW}`);
    await strip();
    const view = await panel();
    await userEvent.selectOptions(within(view).getByRole("combobox", { name: "Second run" }), NEW);
    // The same run starts from its earliest checkpoint.
    await waitFor(() => expect(requests.at(-1)).toEqual({ run_id: NEW, step: 200, text: PREVIEW, step2: 100 }));
    const changed = await strip("Tokens of the text, shaded by the change in surprise");
    const tokens = within(changed).getAllByRole("option");
    // Counted later less earlier: training made every token half a nat less surprising, the bottom of a scale of ±0.5.
    expect(tokens[2]).toHaveClass("token--div-0");
    expect(tokens[2]).toHaveAccessibleDescription(/change −0\.50 nats \(2\.50 at step 100, 2\.00 at step 200\)/);
    expect(
      within(view).getByRole("img", { name: /Colour scale from −0\.50 to \+0\.50, change in surprise, in nats: step 200's less step 100's; below 0, training made the token less surprising/ }),
    ).toBeInTheDocument();
    expect(view).toHaveTextContent("Change in the mean, step 200 less step 100−0.50 nats");
    // The comparison is in the address.
    expect(address().get("scmp")).toBe(`${NEW}:100`);
    await userEvent.selectOptions(within(view).getByRole("combobox", { name: "Second checkpoint" }), "200");
    await waitFor(() => expect(requests.at(-1)?.step2).toBe(200));
    const legend = within(view).getByRole("list", { name: "Latest values" });
    await waitFor(() => expect(legend).toHaveTextContent("step 200 (comparison)"));
    expect(within(legend).getAllByRole("listitem")).toHaveLength(2);
    await userEvent.click(within(view).getByRole("button", { name: "Stop comparing" }));
    await strip();
    expect(address().get("scmp")).toBeNull();
  });

  it("sends another run as run2", async () => {
    const OTHER = "bbbbbbbbbbbb";
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests, { "/api/runs": { body: [run(NEW), run(OTHER)] } }));
    renderAt(`/explore?run=${NEW}`);
    await strip();
    await userEvent.selectOptions(within(await panel()).getByRole("combobox", { name: "Second run" }), OTHER);
    await waitFor(() => expect(requests.at(-1)).toEqual({ run_id: NEW, step: 200, text: PREVIEW, step2: 200, run2: OTHER }));
  });

  it("scores the prompt as the panels' own token ids when Explore holds them", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests, { "POST /api/inspect": inspectRoute() }));
    renderAt(`/explore?run=${NEW}&ids=4,5,6&text=Hi!`);
    await strip();
    await userEvent.click(within(await panel()).getByRole("button", { name: "Use the prompt" }));
    await waitFor(() => expect(requests.at(-1)).toEqual({ run_id: NEW, step: 200, ids: [4, 5, 6] }));
    expect(address().get("ssrc")).toBe("prompt");
    expect(await panel()).toHaveTextContent("The prompt is scored as the token ids the panels above read.");
  });

  it("keeps a text of one's own in the address, and the scored texts when the checkpoint changes", async () => {
    const requests: SurpriseRequest[] = [];
    fakeFetch(routes(requests));
    renderAt(`/explore?run=${NEW}&ssrc=own&stext=Hello`);
    await waitFor(() => expect(requests[0]).toEqual({ run_id: NEW, step: 200, text: "Hello" }));
    await strip();
    await userEvent.click(within(await panel()).getByRole("button", { name: "Use the training text's opening" }));
    await waitFor(() => expect(requests.at(-1)?.text).toBe(PREVIEW));
    expect(address().get("ssrc")).toBe("training");
    expect(address().get("stext")).toBeNull();
    await userEvent.selectOptions(screen.getByRole("combobox", { name: "Checkpoint" }), "100");
    await waitFor(() => expect(requests.at(-1)).toEqual({ run_id: NEW, step: 100, text: PREVIEW }));
    const scoredTexts = await within(await panel()).findByRole("table", { name: /Texts scored here/ });
    await waitFor(() => expect(within(scoredTexts).getAllByRole("row")).toHaveLength(4));
    expect(scoredTexts).toHaveTextContent("step 100");
    expect(scoredTexts).toHaveTextContent("step 200");
    expect(await panel()).toHaveTextContent("not a measure of memorising on its own");
  });

  it("says how a long text was windowed, and shows it a page at a time", async () => {
    const long = "abcdefghij".repeat(150);
    fakeFetch(routes([]));
    renderAt(`/explore?run=${NEW}&ssrc=own&stext=${long}`);
    const tokens = within(await strip()).getAllByRole("option");
    expect(tokens).toHaveLength(PAGE_TOKENS);
    const view = await panel();
    expect(view).toHaveTextContent("so it was read in 374 windows of 8 tokens starting every 4");
    expect(view).toHaveTextContent("Tokens 1–1,000 of 1,500");
    await userEvent.click(within(view).getByRole("button", { name: "Next tokens" }));
    expect(view).toHaveTextContent("Tokens 1,001–1,500 of 1,500");
    expect(within(await strip()).getAllByRole("option")).toHaveLength(500);
  });

  it("shows the limit when the text is too long", async () => {
    fakeFetch(
      routes([], {
        "POST /api/inspect/surprise": {
          status: 400,
          body: { error: { code: "text_too_long", message: "The text is 25,000 tokens; Surprise reads at most 20,000.", hint: "Paste a shorter passage." } },
        },
      }),
    );
    renderAt(`/explore?run=${NEW}`);
    const alert = await within(await panel()).findByRole("alert");
    expect(alert).toHaveTextContent("Surprise reads at most 20,000.");
    expect(alert).toHaveTextContent("Paste a shorter passage.");
  });

  it("says it is scoring while the server works", async () => {
    fakeFetch(routes([], { "POST /api/inspect/surprise": () => new Promise(() => undefined) }));
    renderAt(`/explore?run=${NEW}`);
    expect(await within(await panel()).findByText(/Scoring every token of the text/)).toBeInTheDocument();
  });

  it("is absent, with the model's reason, for a model that cannot offer it", async () => {
    const arch = { ...ARCH, abilities: [], unavailable: { surprise: "This model was trained without the causal mask." } };
    fakeFetch(routes([], { "POST /api/inspect": inspectRoute(arch) }));
    renderAt(`/explore?run=${NEW}`);
    expect(await screen.findByText("No surprise panel for this model: This model was trained without the causal mask.")).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Surprise" })).not.toBeInTheDocument();
  });
});

describe("Surprise's arithmetic", () => {
  it("shades by surprise and by change, and lists the hardest first", () => {
    const tokens = scored("abcd");
    expect(surpriseShades(tokens, 3).map((shade) => shade.step)).toEqual([null, 3, 6, 8]);
    const second = scored("abcd", 1);
    const later = { sign: 1 as const, from: "step 100", to: "step 200", sameRun: true };
    expect(changeShades(tokens, second, 1, later).map((shade) => shade.step)).toEqual([null, 8, 8, 8]);
    expect(changeShades(tokens, second, 1, { ...later, sign: -1 }).map((shade) => shade.step)).toEqual([null, 0, 0, 0]);
    expect(directionOf("r", 200, { runId: "r", step: 100 }, "x")).toMatchObject({ sign: -1, from: "step 100", to: "step 200" });
    expect(directionOf("r", 100, { runId: "r", step: 200 }, "x")).toMatchObject({ sign: 1, from: "step 100", to: "step 200" });
    expect(chooseSource("own", null, "p")).toBe("training");
    expect(chooseSource("training", null, null)).toBe("prompt");
    expect(hardest(tokens)).toEqual([3, 2, 1]);
    expect(formatChance(0.123)).toBe("12.3%");
    expect(formatChance(0.00001)).toBe("1 in 100,000");
  });
});
