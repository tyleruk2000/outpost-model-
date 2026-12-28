/**
 * The process flow component on small records written here. Each rule of the design
 * (docs/superpowers/specs/2026-12-28-flow-diagrams-design.md, "Rules the component
 * enforces", "Keyboard, screen readers, selection", "States") has a test, including the parts
 * of the data shape the gateway does not use (lanes, arrows between lanes, loops, highlight,
 * tags and marks, a figure on an arrow, the share unit, plan and example modes).
 */
import { act, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import walk from "../../content/sampleWalk.json";
import { flowKey, ProcessFlow } from "./ProcessFlow";
import { STEP_STATES, type FlowEdge, type FlowNode, type FlowRecord } from "./types";
import { STATE_WORDS } from "./words";

const node = (id: string, more: Partial<FlowNode> = {}): FlowNode => ({ id, label: `Step ${id}`, kind: "code", state: "done", ...more });
const edge = (from: string, to: string, more: Partial<FlowEdge> = {}): FlowEdge => ({ from, to, taken: true, ...more });
const recorded = (nodes: FlowNode[], edges: FlowEdge[], more: Partial<FlowRecord> = {}): FlowRecord =>
  ({ mode: "recorded", source: "Request g-1, logged 28 Dec 2026", nodes, edges, ...more });

const boxes = () => within(screen.getByRole("group", { name: /one tab stop/ })).getAllByRole("button");
const table = () => screen.getByRole("table", { name: /as a table/ });
const rowsOf = () => within(table()).getAllByRole("row").slice(1).filter(r => r.hasAttribute("data-step"));

// A branch: a → b → d, a → c (not taken), and a long edge a → e past b and d.
const branch = recorded(
  [node("a", { fanOut: "one" }), node("b"), node("c", { state: "not_reached" }), node("d"), node("e", { kind: "end" })],
  [edge("a", "b", { label: "permit taken" }), edge("a", "c", { taken: false }), edge("b", "d"), edge("d", "e"), edge("a", "e", { taken: false, label: "hit" })]);

describe("states and words", () => {
  it("shows every state as a word and a mark on the box, never by colour alone", () => {
    const nodes = STEP_STATES.map((state, i) => node(`s${i}`, { state }));
    render(<ProcessFlow label="Every state" record={recorded(nodes, nodes.slice(1).map((n, i) => edge(nodes[i]!.id, n.id)))} />);
    for (const [i, state] of STEP_STATES.entries()) {
      const box = screen.getByRole("button", { name: new RegExp(`^Code\\. Step s${i}\\. ${STATE_WORDS[state].word}\\.`) });
      expect(box).toHaveTextContent(STATE_WORDS[state].word);
      expect(box).toHaveTextContent(STATE_WORDS[state].mark);
      expect(box).toHaveClass(`pf-node--${state}`);
    }
    // "Not reached" is not "Skipped".
    expect(STATE_WORDS.not_reached.word).not.toBe(STATE_WORDS.skipped.word);
  });

  it("names each box by its kind, label, state, note and figures, and says 'not recorded' for a null", () => {
    render(<ProcessFlow label="Attempt" record={recorded([node("a", { kind: "model", label: "Attempt 1, qwen3:0.6b", stateNote: "Ollama was also working",
      figures: [{ label: "time", value: 812, unit: "ms", basis: "measured" }, { label: "tokens written, Ollama's count", value: 143, unit: "tokens", basis: "reported" },
        { label: "lookup", value: null, unit: "ms", basis: "measured" }, { label: "a fourth", value: 1, unit: "count", basis: "measured" }] })], [])} />);
    const box = screen.getByRole("button", { name: "Model call. Attempt 1, qwen3:0.6b. Done. Ollama was also working. time: 812 ms; tokens written, Ollama's count: 143 (reported); lookup: not recorded. Show details." });
    // At most three figures on the box; all four in the detail and the table.
    expect(box).not.toHaveTextContent("a fourth");
    expect(table()).toHaveTextContent("a fourth: 1");
  });

  it("says a measured time under 0.05 ms as under 0.1 ms and a share under 0.05% as under 0.1%, never 0", () => {
    render(<ProcessFlow label="Short" record={recorded([node("a", { figures: [
      { label: "time", value: 0.03, unit: "ms", basis: "measured" }, { label: "zero", value: 0, unit: "ms", basis: "measured" },
      { label: "share", value: 0.0002, unit: "share", basis: "worked_out" }] })], [])} />);
    expect(screen.getByRole("button", { name: /Step a/ })).toHaveAccessibleName(/time: under 0\.1 ms; zero: 0 ms; share: under 0\.1% \(worked out\)\./);
  });

  it("says what follows a box with no arrow out in its own words when it has them, else that the run ended there", () => {
    render(<ProcessFlow label="Side" record={recorded([node("a"), node("b", { after: "Then the next step" }), node("c")],
      [edge("a", "b"), edge("a", "c")])} />);
    expect(table()).toHaveTextContent("Then the next step.");
    expect(table()).toHaveTextContent("The run ended here.");
  });

  it("says a score (a logit, a margin) with its sign and two places", () => {
    render(<ProcessFlow label="Scores" record={recorded([node("a", { figures: [
      { label: "logit difference", value: 8.9213, unit: "score", basis: "measured" },
      { label: "corrupted", value: -8.87, unit: "score", basis: "measured" },
      { label: "even", value: 0, unit: "score", basis: "measured" }] })], [])} />);
    expect(screen.getByRole("button", { name: /Step a/ })).toHaveAccessibleName(/logit difference: \+8\.92; corrupted: −8\.87; even: 0\.00\./);
  });

  it("says a worked-out or planned figure is one, a share as a percentage and a shape as its text", () => {
    render(<ProcessFlow label="Figures" record={recorded([node("a", { figures: [
      { label: "left over", value: 0.4, unit: "ms", basis: "worked_out" },
      { label: "probability kept", value: 0.4237, unit: "share", basis: "measured" },
      { label: "calls", value: 336, unit: "count", basis: "planned" }] }), node("b", { figures: [{ label: "shape", value: null, text: "(1, 4, 1, 16)", unit: "count", basis: "measured" }] })],
    [edge("a", "b")])} />);
    expect(boxes()[0]).toHaveTextContent("left over: 0.4 ms (worked out)");
    expect(boxes()[0]).toHaveTextContent("probability kept: 42.4%");
    expect(boxes()[0]).toHaveTextContent("calls: 336 (planned)");
    expect(boxes()[1]).toHaveTextContent("shape: (1, 4, 1, 16)");
  });

  it("shows up to two tags, the marks and the one highlight on the box, and all of them in their own table columns", () => {
    render(<ProcessFlow label="Words" record={recorded([node("a", { tags: ["untrusted", "recomputed", "third"], marks: ["holds planted text"], highlight: "replaced here" }), node("b")], [edge("a", "b")])} />);
    const box = boxes()[0]!;
    expect(box).toHaveTextContent("untrusted");
    expect(box).toHaveTextContent("recomputed");
    expect(box).not.toHaveTextContent("third");
    expect(box).toHaveTextContent("holds planted text");
    expect(box).toHaveTextContent("replaced here");
    expect(box).toHaveAttribute("data-highlight");
    const headers = within(table()).getAllByRole("columnheader").map(h => h.textContent);
    expect(headers).toEqual(["Step", "Kind", "Name", "State", "Figures", "Comes from", "Goes to", "Tags", "Marks", "Highlight"]);
    const cells = within(rowsOf()[0]!).getAllByRole("cell").map(c => c.textContent);
    expect(cells.slice(-3)).toEqual(["untrusted, recomputed, third", "holds planted text", "replaced here"]);
  });

  it("refuses a second highlighted box", () => {
    render(<ProcessFlow label="Two" record={recorded([node("a", { highlight: "x" }), node("b", { highlight: "y" })], [])} />);
    expect(screen.getByRole("alert")).toHaveTextContent(/more than one step is highlighted/);
  });
});

describe("the line under the drawing", () => {
  it("heads totals 'The whole run', but a note alone is said as it is", () => {
    const { unmount } = render(<ProcessFlow label="Totals" record={recorded([node("a")], [], { total: [{ label: "time", value: 12, unit: "ms", basis: "measured" }], note: "Busy machine" })} />);
    expect(screen.getByText(/^The whole run:/).closest("p")).toHaveTextContent("The whole run: time: 12 ms. Busy machine");
    unmount();
    render(<ProcessFlow label="Note" record={recorded([node("a")], [], { mode: "live", note: "A stage’s time is recorded when the next one starts" })} />);
    expect(screen.queryByText(/The whole run/, { selector: "p, strong" })).toBeNull();
    expect(screen.getByText("A stage’s time is recorded when the next one starts", { selector: "p" })).toBeVisible();
  });
});

describe("the rules the component enforces", () => {
  it("draws the error state for a record with no source line", () => {
    render(<ProcessFlow label="No source" record={{ ...recorded([node("a")], []), source: " " }} />);
    expect(screen.getByRole("alert")).toHaveTextContent(/no source line, so it is not drawn/);
    expect(screen.queryByRole("button", { name: /Step a/ })).toBeNull();
  });

  it("always shows the source line", () => {
    render(<ProcessFlow label="Source" record={branch} />);
    expect(screen.getByText("Request g-1, logged 28 Dec 2026")).toBeVisible();
  });

  it("draws a plan with every box not started, every arrow before a run, and 'Nothing has run yet'", () => {
    render(<ProcessFlow label="Plan" record={{ ...branch, mode: "plan", source: "The steps in server/modellab/agents/gateway/core.py; nothing has run yet" }} />);
    expect(screen.getByText("Nothing has run yet.")).toBeVisible();
    for (const box of boxes()) expect(box).toHaveAccessibleName(/\. Not started\./);
    expect(screen.getByRole("button", { name: /Step a/ })).toHaveAccessibleDescription(/One of these is chosen\. Next: Step b, before a run \(permit taken\)/);
  });

  it("draws an example with 'An illustration, not a measurement of your lab': the built-in sample's split, recomputed by server/tests/test_sample_walk.py", () => {
    // The numbers are sampleWalk.json's, which the server's test recomputes with the lab's code;
    // this record is what an adapter would make of them, and its figures are those numbers.
    const { split } = walk;
    const example: FlowRecord = { mode: "example", source: "The built-in sample (web/src/content/sampleWalk.json, recomputed by server/tests/test_sample_walk.py)",
      nodes: [node("text", { kind: "data", label: "Built-in sample", figures: [{ label: "characters", value: split.train_characters + split.val_characters, unit: "count", basis: "measured" }] }),
        node("split", { label: "Split", fanOut: "all", figures: [{ label: "held back", value: split.val_fraction, unit: "share", basis: "measured" }] }),
        node("train", { kind: "data", label: "Practice text", figures: [{ label: "tokens", value: split.train_tokens, unit: "tokens", basis: "measured" }] }),
        node("val", { kind: "data", label: "Held-back text", figures: [{ label: "tokens", value: split.val_tokens, unit: "tokens", basis: "measured" }] })],
      edges: [edge("text", "split"), edge("split", "train"), edge("split", "val")] };
    render(<ProcessFlow label="The sample's way through the split" record={example} />);
    expect(screen.getByText("An illustration, not a measurement of your lab.")).toBeVisible();
    expect(screen.getByRole("button", { name: /Built-in sample/ })).toHaveTextContent(`characters: ${(split.train_characters + split.val_characters).toLocaleString("en-GB")}`);
    expect(screen.getByRole("button", { name: /^Code\. Split/ })).toHaveTextContent("held back: 10%");
    expect(screen.getByRole("button", { name: /Practice text/ })).toHaveTextContent(`tokens: ${split.train_tokens.toLocaleString("en-GB")}`);
    expect(screen.getByRole("button", { name: /^Code\. Split/ })).toHaveAccessibleDescription(/^All of these ran\./);
  });

  it("refuses a cycle not marked as a loop, with the reason in words", () => {
    render(<ProcessFlow label="Cycle" record={recorded([node("a"), node("b")], [edge("a", "b"), edge("b", "a")])} />);
    expect(screen.getByRole("alert")).toHaveTextContent(/goes round in a loop that is not marked as one/);
  });

  it("draws a marked loop with its count and words, and a loop row in the table", () => {
    render(<ProcessFlow label="Loop" record={recorded([node("a", { kind: "model", rounds: 3 }), node("b", { kind: "check", rounds: 3 })],
      [edge("a", "b"), edge("b", "a", { back: true, times: 2, label: "not approved" })])} />);
    expect(screen.getByText("Went back 2 times to Step a: not approved")).toBeInTheDocument();
    expect(boxes()[0]).toHaveTextContent("Ran 3 times");
    expect(screen.getByRole("button", { name: /Step b/ })).toHaveAccessibleDescription(/Went back to: Step a, 2 times \(not approved\)/);
    expect(within(table()).getByRole("rowheader", { name: "From Step b back to Step a" })).toBeInTheDocument();
  });

  it("shows a record of more than 40 steps as the table only, saying why", () => {
    const nodes = Array.from({ length: 41 }, (_, i) => node(`n${i}`));
    render(<ProcessFlow label="Large" record={recorded(nodes, nodes.slice(1).map((n, i) => edge(nodes[i]!.id, n.id)))} />);
    expect(screen.getByText(/Too many steps to draw .*; here they are as a table\./)).toBeVisible();
    expect(screen.queryByRole("group", { name: /one tab stop/ })).toBeNull();
    expect(rowsOf()).toHaveLength(41);
    expect(table()).toBeVisible();
  });

  it("shows no elapsed time for a running step the record gives none", () => {
    render(<ProcessFlow label="Running" record={recorded([node("a", { state: "running" })], [], { mode: "live" })} />);
    expect(boxes()[0]).toHaveAccessibleName("Code. Step a. Running. Show details.");
  });
});

describe("loading, empty and error", () => {
  it("shows each state with the screen's words and retry", async () => {
    const { rerender } = render(<ProcessFlow label="Steps" loading="Loading the steps of this request" />);
    expect(screen.getByText("Loading the steps of this request…")).toBeVisible();
    rerender(<ProcessFlow label="Steps" record={recorded([], [])} empty={{ title: "No requests yet", hint: "Send one above to see its steps." }} />);
    expect(screen.getByText("No requests yet")).toBeVisible();
    expect(screen.getByText("Send one above to see its steps.")).toBeVisible();
    const retry = vi.fn();
    rerender(<ProcessFlow label="Steps" error={new Error("The log could not be read.")} retry={retry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("The log could not be read.");
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalled();
  });
});

describe("reading order, keyboard and selection", () => {
  it("reads by layer then column, the same in the drawing and the table, with the same words", () => {
    render(<ProcessFlow label="Branch" record={branch} />);
    const drawn = boxes().map(b => b.getAttribute("data-flow-key"));
    expect(drawn).toEqual(["a", "b", "c", "d", "e"]);
    expect(rowsOf().map(r => r.getAttribute("data-step"))).toEqual(drawn);
    // Each box's label and state word are its row's, in the same order.
    for (const [i, row] of rowsOf().entries()) {
      const name = within(row).getByRole("rowheader").textContent!;
      const state = within(row).getAllByRole("cell")[2]!.textContent!;
      expect(boxes()[i]).toHaveAccessibleName(new RegExp(`^\\w[\\w ]*\\. ${name}\\. ${state.split(":")[0]}\\.`));
    }
  });

  it("describes where the run went from each box and why, including a long edge and a branch not taken", () => {
    render(<ProcessFlow label="Branch" record={branch} />);
    expect(screen.getByRole("button", { name: /Step a/ })).toHaveAccessibleDescription(
      "This one was chosen: Step b. Next: Step b, taken (permit taken); Step c, not taken; Step e, not taken (hit).");
    expect(screen.getByRole("button", { name: /Step b/ })).toHaveAccessibleDescription("Went on to: Step d.");
    expect(screen.getByRole("button", { name: /Step c/ })).toHaveAccessibleDescription("Not reached.");
    expect(screen.getByRole("button", { name: /Step e/ })).toHaveAccessibleDescription("The run ended here.");
  });

  it("says the run ended at a last box only when it did: not for a step still running or one not yet started", () => {
    const live: FlowRecord = { mode: "live", source: "Run r, read again while it runs", nodes: [
      { id: "a", label: "Step a", kind: "model", state: "done" }, { id: "b", label: "Step b", kind: "model", state: "running" }],
    edges: [{ from: "a", to: "b", taken: true }] };
    const { unmount } = render(<ProcessFlow label="Live" record={live} />);
    expect(screen.getByRole("button", { name: /Step b/ })).toHaveAccessibleDescription("Nothing after it yet.");
    unmount();
    const waiting: FlowRecord = { mode: "recorded", source: "Run w, waiting for a person", nodes: [
      { id: "a", label: "Step a", kind: "person", state: "waiting" }, { id: "b", label: "Step b", kind: "check", state: "not_started" }],
    edges: [{ from: "a", to: "b", taken: null }] };
    render(<ProcessFlow label="Waiting" record={waiting} />);
    expect(screen.getByRole("button", { name: /Step b/ })).toHaveAccessibleDescription("The last step.");
  });

  it("is one tab stop; arrow keys move in reading order, Home and End; Enter selects and shows the detail", async () => {
    const user = userEvent.setup();
    render(<><button type="button">before</button><ProcessFlow label="Branch" record={branch} detail={n => <p>Screen detail of {n.label}</p>} /></>);
    await user.click(screen.getByRole("button", { name: "before" }));
    await user.tab();
    expect(boxes()[0]).toHaveFocus();
    expect(boxes().filter(b => b.tabIndex === 0)).toHaveLength(1);
    await user.keyboard("{ArrowRight}");
    expect(boxes()[1]).toHaveFocus();
    await user.keyboard("{ArrowDown}");
    expect(boxes()[2]).toHaveFocus();
    await user.keyboard("{ArrowUp}{ArrowLeft}");
    expect(boxes()[0]).toHaveFocus();
    await user.keyboard("{End}");
    expect(boxes()[4]).toHaveFocus();
    await user.keyboard("{Home}{ArrowRight}{Enter}");
    expect(boxes()[1]).toHaveAttribute("aria-pressed", "true");
    expect(boxes()[1]).toHaveFocus();
    const region = screen.getByRole("region", { name: "Details of Step b" });
    expect(boxes()[1]).toHaveAttribute("aria-controls", region.id);
    expect(within(region).getByText("Screen detail of Step b")).toBeVisible();
    expect(within(region).getByText("permit taken", { exact: false })).toBeVisible();
    // Tab leaves the drawing in one press.
    await user.tab();
    expect(boxes().some(b => b === document.activeElement)).toBe(false);
    await user.tab({ shift: true });
    expect(boxes()[1]).toHaveFocus();
    await user.keyboard(" ");
    expect(boxes()[1]).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps focus and the selection through a re-render with changed states", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<ProcessFlow label="Branch" record={branch} />);
    await user.click(boxes()[3]!);
    expect(boxes()[3]).toHaveFocus();
    const before = boxes()[3];
    rerender(<ProcessFlow label="Branch" record={{ ...branch, nodes: branch.nodes.map(n => n.id === "d" ? { ...n, state: "failed" } : n) }} />);
    expect(boxes()[3]).toBe(before);
    expect(boxes()[3]).toHaveFocus();
    expect(boxes()[3]).toHaveAttribute("aria-pressed", "true");
  });

  it("takes the selection from the screen when it is controlled", async () => {
    function Controlled() {
      const [selected, setSelected] = useState<string | null>("c");
      return <><ProcessFlow label="Branch" record={branch} selected={selected} onSelect={setSelected} /><p>Chosen: {selected}</p></>;
    }
    render(<Controlled />);
    expect(screen.getByRole("button", { name: /Step c/ })).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByRole("button", { name: /Step c/ })).toHaveAttribute("tabindex", "0");
    await userEvent.click(screen.getByRole("button", { name: /Step e/ }));
    expect(screen.getByText("Chosen: e")).toBeVisible();
  });
});

describe("live", () => {
  it("announces only the states that changed, once per poll, and nothing for a poll that changes nothing", () => {
    const first = recorded([node("1", { label: "Attempt 1", state: "running" }), node("2", { label: "Attempt 2", state: "not_started" })], [edge("1", "2")], { mode: "live" });
    const { rerender } = render(<ProcessFlow label="Live" record={first} />);
    const status = () => screen.getAllByRole("status").find(s => s.classList.contains("visually-hidden"))!;
    expect(status()).toHaveTextContent("");
    const second = { ...first, nodes: [node("1", { label: "Attempt 1", state: "done", figures: [{ label: "time", value: 812, unit: "ms", basis: "measured" }] }), node("2", { label: "Attempt 2", state: "running" })] } as FlowRecord;
    rerender(<ProcessFlow label="Live" record={second} />);
    expect(status()).toHaveTextContent("Attempt 1 done, 812 ms. Attempt 2 running.");
    const spy = vi.fn();
    const observer = new MutationObserver(spy);
    observer.observe(status(), { childList: true, characterData: true, subtree: true });
    rerender(<ProcessFlow label="Live" record={structuredClone(second)} />);
    act(() => { observer.takeRecords().forEach(() => spy()); });
    expect(spy).not.toHaveBeenCalled();
    observer.disconnect();
  });

  it("says a figure that is not a time or a size with its label, so a count is not a bare number", () => {
    const first = recorded([node("1", { label: "lookup_note", state: "running" })], [], { mode: "live" });
    const { rerender } = render(<ProcessFlow label="Live" record={first} />);
    const status = () => screen.getAllByRole("status").find(s => s.classList.contains("visually-hidden"))!;
    rerender(<ProcessFlow label="Live" record={{ ...first, nodes: [node("1", { label: "lookup_note", state: "done",
      figures: [{ label: "characters sent back", value: 26, unit: "count", basis: "measured" }] })] }} />);
    expect(status()).toHaveTextContent("lookup_note done, characters sent back: 26.");
  });


  it("moves no earlier box when a poll adds a round", () => {
    const grow = (rounds: number): FlowRecord => {
      const nodes = [node("task", { kind: "data" })];
      const edges: FlowEdge[] = [];
      for (let r = 1; r <= rounds; r++) {
        nodes.push(node(`call${r}`, { kind: "model" }), node(`tool${r}`, { kind: "tool" }));
        edges.push(edge(r === 1 ? "task" : `tool${r - 1}`, `call${r}`), edge(`call${r}`, `tool${r}`));
      }
      return recorded(nodes, edges, { mode: "live" });
    };
    const { rerender } = render(<ProcessFlow label="Rounds" record={grow(1)} />);
    const at = () => Object.fromEntries(boxes().map(b => [b.dataset.flowKey, `${b.style.gridRow}/${b.style.gridColumn}`]));
    let before = at();
    for (let r = 2; r <= 5; r++) {
      rerender(<ProcessFlow label="Rounds" record={grow(r)} />);
      const now = at();
      for (const [key, place] of Object.entries(before)) expect(now[key]).toBe(place);
      before = now;
    }
  });
});

describe("the narrow form's groups", () => {
  it("heads each layer of several boxes from its parent's fan-out, before and after a run", () => {
    const { rerender } = render(<ProcessFlow label="Branch" record={branch} />);
    expect(screen.getByText("This one was chosen: Step b", { selector: ".pf-layer__head" })).toBeInTheDocument();
    rerender(<ProcessFlow label="Branch" record={{ ...branch, nodes: branch.nodes.map(n => n.id === "a" ? { ...n, fanOut: "all" } : n) }} />);
    expect(screen.getByText("All of these ran", { selector: ".pf-layer__head" })).toBeInTheDocument();
    rerender(<ProcessFlow label="Branch" record={{ ...branch, mode: "plan" }} />);
    expect(screen.getByText("One of these is chosen", { selector: ".pf-layer__head" })).toBeInTheDocument();
  });
});

describe("arrows", () => {
  it("draws taken, untaken and planned arrows apart, a long edge's pass-through cells, and one label per receiving box", () => {
    const { container } = render(<ProcessFlow label="Branch" record={branch} />);
    expect(container.querySelectorAll(".pf-edge--taken").length).toBeGreaterThan(0);
    expect(container.querySelectorAll(".pf-edge--untaken").length).toBeGreaterThan(0);
    expect(container.querySelectorAll(".pf-pass--untaken")).toHaveLength(2);
    expect(screen.getByText("permit taken", { selector: ".pf-channel__label" })).toBeInTheDocument();
    // An arrow not taken says so in words on the drawing, not by its dashes alone.
    expect(screen.getByText("Not taken: hit", { selector: ".pf-channel__label" })).toBeInTheDocument();
    for (const svg of container.querySelectorAll("svg")) expect(svg.closest("[aria-hidden='true']")).not.toBeNull();
  });

  it("shows a figure an arrow carried on the drawing and in the table", () => {
    render(<ProcessFlow label="Pipeline" record={recorded([node("a"), node("b", { kind: "data", label: "37 removed: not valid JSON" })],
      [edge("a", "b", { label: "removed", figure: { label: "examples", value: 37, unit: "count", basis: "measured" } })])} />);
    expect(screen.getByText("removed, examples: 37", { selector: ".pf-channel__label" })).toBeInTheDocument();
    expect(within(rowsOf()[1]!).getAllByRole("cell")[4]).toHaveTextContent("Step a, taken (removed, examples: 37)");
  });
});

describe("lanes", () => {
  const lane = (title: string, extra: FlowNode[] = []): { title: string; record: FlowRecord } => ({
    title, record: recorded([node("prompt", { kind: "data" }), node("attn", { kind: "code" }), ...extra],
      [edge("prompt", "attn"), ...extra.map(n => edge("attn", n.id))], { source: `${title}'s run` }) });

  it("draws each lane with its title and source, in reading order lane by lane, keys by lane, and the arrows between lanes in words", async () => {
    const lanes = [lane("Clean", [node("out")]), lane("Corrupted", [node("out", { highlight: "replaced here" })])];
    const across = [{ fromLane: 0, from: "attn", toLane: 1, to: "out", label: "copied from here" }];
    render(<ProcessFlow label="Three runs" lanes={lanes} across={across} />);
    expect(screen.getByRole("group", { name: "Clean" })).toBeInTheDocument();
    expect(screen.getByText("Corrupted's run")).toBeVisible();
    expect(boxes().map(b => b.dataset.flowKey)).toEqual([flowKey(0, "prompt", true), "0:attn", "0:out", "1:prompt", "1:attn", "1:out"]);
    expect(screen.getAllByRole("button", { name: /Step attn/ })[0]).toHaveAccessibleDescription(/copied from here: to Corrupted, Step out/);
    expect(screen.getAllByRole("button", { name: /Step out/ })[1]).toHaveTextContent("copied from here: from Clean, Step attn");
    // Boxes that share an id share a row.
    const [a, b] = screen.getAllByRole("button", { name: /Step attn/ });
    expect(a!.style.gridRow).toBe(b!.style.gridRow);
    expect(within(table()).getByRole("rowheader", { name: "Corrupted" })).toBeInTheDocument();
    // In the table, an arrow between lanes is in "goes to" on the box it leaves and "comes from" on the box it reaches.
    const cells = (key: string, l: number) => within(within(table()).getAllByRole("row").filter(r => r.dataset.step === key)[l]!).getAllByRole("cell");
    expect(cells("attn", 0)[5]).toHaveTextContent("copied from here: to Corrupted, Step out");
    expect(cells("out", 1)[4]).toHaveTextContent("copied from here: from Clean, Step attn");
    expect(cells("out", 1)[5]).not.toHaveTextContent("copied from here");
    await userEvent.click(b!);
    expect(screen.getByRole("region", { name: "Details of Step attn" })).toBeVisible();
  });

  it("draws an arrow between lanes as a line when its two boxes share a row, from one known column to the other, and in words only when not", () => {
    // Three lanes of the same steps, so they line up; the arrow goes from the first lane's attn to the third's.
    const three = [lane("Clean", [node("out")]), lane("Corrupted", [node("out")]), lane("Patched", [node("out", { highlight: "replaced here" })])];
    const { container, rerender } = render(<ProcessFlow label="Three runs" lanes={three}
      across={[{ fromLane: 0, from: "attn", toLane: 2, to: "attn", label: "one vector of 64 numbers" }]} />);
    const line = container.querySelector<HTMLElement>(".pf-across")!;
    expect(line).toHaveAttribute("aria-hidden", "true");
    // Each lane is one column wide with an empty column between: Clean 0, Corrupted 2, Patched 4, five in all.
    const [attn] = screen.getAllByRole("button", { name: /Step attn/ });
    expect(line.style.gridRow).toBe(String(Number(attn!.style.gridRow) + 1));
    expect(line.style.gridColumn).toBe("1 / span 5");
    const [from, bar, to] = [...line.querySelectorAll<HTMLElement>(".pf-across__stub, .pf-across__bar")];
    expect(from!.style.insetInlineStart).toBe(`${(0.75 / 5) * 100}%`);
    expect(to!.style.insetInlineStart).toBe(`${(4.25 / 5) * 100}%`);
    expect(to).toHaveClass("pf-across__stub--head");
    expect(bar!.style.inlineSize).toBe(`${(3.5 / 5) * 100}%`);
    // Its words sit in the empty column just before the lane it points to.
    expect(within(line).getByText("one vector of 64 numbers").style.gridColumn).toBe("4");
    // Boxes in different rows: words on the boxes only, no line.
    rerender(<ProcessFlow label="Three runs" lanes={three} across={[{ fromLane: 0, from: "prompt", toLane: 2, to: "out", label: "copied" }]} />);
    expect(container.querySelector(".pf-across")).toBeNull();
    expect(screen.getAllByRole("button", { name: /Step out/ })[2]).toHaveTextContent("copied: from Clean, Step prompt");
  });

  it("refuses an arrow between lanes to a box that is not there, and applies the limit per lane", () => {
    const { rerender } = render(<ProcessFlow label="Lanes" lanes={[lane("A"), lane("B")]} across={[{ fromLane: 0, from: "attn", toLane: 1, to: "missing", label: "x" }]} />);
    expect(screen.getByRole("alert")).toHaveTextContent(/names a step that is not in them: lane 2, missing/);
    const many = Array.from({ length: 30 }, (_, i) => node(`n${i}`));
    const big = recorded(many, many.slice(1).map((n, i) => edge(many[i]!.id, n.id)));
    rerender(<ProcessFlow label="Lanes" lanes={[{ title: "A", record: big }, { title: "B", record: big }]} />);
    // 60 boxes in all, 30 a lane: drawn.
    expect(boxes()).toHaveLength(60);
  });
});

describe("drawing time", () => {
  it("draws and redraws 40 boxes (measured in jsdom, recorded in the design's as-built notes)", () => {
    const nodes = Array.from({ length: 40 }, (_, i) => node(`n${i}`, { figures: [{ label: "time", value: i, unit: "ms", basis: "measured" }] }));
    const edges = nodes.slice(1).map((n, i) => edge(nodes[i]!.id, n.id));
    const started = performance.now();
    const { rerender } = render(<ProcessFlow label="Forty" record={recorded(nodes, edges, { mode: "live" })} />);
    const drawn = performance.now();
    rerender(<ProcessFlow label="Forty" record={recorded(nodes.map(n => ({ ...n, state: "failed" as const })), edges, { mode: "live" })} />);
    const redrawn = performance.now();
    expect(boxes()).toHaveLength(40);
    console.info(`process flow, 40 boxes in jsdom: first draw ${(drawn - started).toFixed(0)} ms, redraw ${(redrawn - drawn).toFixed(0)} ms`);
  });
});
