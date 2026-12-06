/**
 * Course 2's live pieces on their own: the model tree drawn as each model's change from
 * the base (so close losses do not draw bars of one length), and the computed gap between
 * ln V and the newest run's latest validation loss.
 */
import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import type { RunInfo, TokeniserInfo } from "../../api/types";
import { fakeFetch } from "../../test/fakes";
import { testQueryClient } from "../../test/render";
import { computeAnswer } from "./compute";
import { Tree } from "./widgets/Tree";

const draw = (node: React.ReactNode) => render(<QueryClientProvider client={testQueryClient()}><MemoryRouter>{node}</MemoryRouter></QueryClientProvider>);
const TREE = "0123456789abcdef0123456789abcdef";
const node = (id: string, loss: number) => ({ id, kind: id, parents: [], label: id, how: "", learned: 0, changed: 0, parameters: 1, file_bytes: 1, held_back_loss: loss, files: [] });

describe("the model tree, before and after", () => {
  it("draws each loss as its change from the base, longest bar for the largest change, with the losses written", async () => {
    fakeFetch({
      "/api/model-tree/trees": { body: [{ id: TREE, made_at: "2026-12-06T10:00:00+00:00", fine_tune_run: "dddddddddddd", private: false, dataset: "A dry summer", rank: 4 }] },
      [`/api/model-tree/trees/${TREE}`]: { body: { nodes: [node("base", 4.145), node("fine_tune", 4.082), node("adapter", 4.143), node("int4", 4.150)] } },
    });
    const { container } = draw(<Tree />);
    const list = await screen.findByRole("list", { name: "Held-back loss of each model in your tree, and its change from the base" });
    const rows = within(list).getAllByRole("listitem").map(item => item.textContent);
    expect(rows).toEqual(["Before: base4.145 (before)", "After: fine-tune4.082 (−0.063)", "Adapter4.143 (−0.002)", "4-bit copy4.150 (+0.005)"]);
    const bars = [...container.querySelectorAll<HTMLElement>(".course-tree__bar")];
    expect(bars[0]!.style.inlineSize).toBe("0%");
    expect(bars[1]!.style.inlineSize).toBe("50%");
    expect(bars[1]!.className).toContain("--lower");
    expect(bars[3]!.className).toContain("--higher");
    expect(screen.getByText(/the longest bar is a change of 0\.063/)).toBeVisible();
  });
});

describe("how far below ln V a run ended", () => {
  it("is ln V minus the latest validation loss, read from the run's own losses", async () => {
    fakeFetch({ "/api/runs/aaaaaaaaaaaa/losses": { body: { steps: [{ step: 1, loss: 5.67 }], tokens_per_step: 256,
      evals: [{ step: 0, train_loss: 5.69, val_loss: 5.695, sample: "" }, { step: 24, train_loss: 4.21, val_loss: 4.2, sample: "" }] } } });
    const run = { id: "aaaaaaaaaaaa", step: 24, total_steps: 24, config: { tokeniser_id: "bbbbbbbbbbbb" } } as unknown as RunInfo;
    const tokeniser = { id: "bbbbbbbbbbbb", vocab_size: 300, type: "bpe", status: "ready" } as unknown as TokeniserInfo;
    const answer = await computeAnswer({ kind: "ln-v-minus-val" }, { run, tokeniser, scratchRun: run });
    expect(answer.value).toBeCloseTo(Math.log(300) - 4.2, 10);
    expect(answer.source).toContain("its validation loss at update 24 was 4.200");
  });
});
