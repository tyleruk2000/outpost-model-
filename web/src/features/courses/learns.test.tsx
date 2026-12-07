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
import { pickLab } from "./labData";
import { Tree } from "./widgets/Tree";
import runChoice from "../../../../server/tests/fixtures/course_run_choice.json";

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

describe("the run course 2 reads", () => {
  const at = (minute: number) => `2026-12-06T10:${String(minute).padStart(2, "0")}:00+00:00`;
  const tok = (id: string, type: string, vocab: number, minute: number) => ({ id, type, vocab_size: vocab, status: "ready", created_at: at(minute) }) as unknown as TokeniserInfo;
  const gpt = (id: string, minute: number, status: string, tokeniser: string, fineTune = false) => ({
    id, kind: "gpt", status, step: 24, total_steps: 24, checkpoints: [0, 12, 24], steps_available: [0, 12], created_at: at(minute),
    config: { tokeniser_id: tokeniser, ...(fineTune ? { native_fine_tuning: { parent: "x" } } : {}) },
  }) as unknown as RunInfo;
  const bpe = tok("bbbbbbbbbbbb", "bpe", 300, 1), char = tok("cccccccccccc", "char", 60, 2);
  // Oldest first: the 24-update run, a newer character run still training, then a fine-tune.
  const runs = [gpt("r1r1r1r1r1r1", 3, "finished", bpe.id), gpt("r2r2r2r2r2r2", 4, "running", char.id), gpt("r3r3r3r3r3r3", 5, "finished", bpe.id, true)];

  it("is the newest finished run trained from scratch, as the run_finished check reads it, with its own tokeniser", () => {
    const lab = pickLab(runs, [bpe, char], { run: "scratch" });
    expect(lab.run?.id).toBe("r1r1r1r1r1r1");
    expect(lab.scratchRun?.id).toBe("r1r1r1r1r1r1");
    expect(lab.tokeniser?.id).toBe(bpe.id);
    expect(lab.scratch).toBe(true);
  });

  it("falls back to the newest run trained from scratch with a saved step while none has finished", () => {
    expect(pickLab(runs.slice(1), [bpe, char], { run: "scratch" }).run?.id).toBe("r2r2r2r2r2r2");
  });

  it("leaves the other courses on the newest run of any kind", () => {
    expect(pickLab(runs, [bpe, char]).run?.id).toBe("r3r3r3r3r3r3");
  });
});

describe("the run course 2 reads and the run the server's check found", () => {
  // The same labs as server/tests/test_courses.py test_check_run_finished_reads_the_run_the_web_reads.
  it("agree: when the check finds a finished run the web reads it, and when it finds none the web reads no finished run", () => {
    for (const lab of runChoice.cases) {
      const runs = lab.runs.map(run => ({
        id: run.id, kind: "gpt", status: run.status, step: 24, total_steps: 24, checkpoints: run.saved, steps_available: run.saved,
        created_at: `2026-12-06T10:${String(run.minute).padStart(2, "0")}:00+00:00`,
        config: { tokeniser_id: "bbbbbbbbbbbb", ...("fine_tune" in run && run.fine_tune ? { native_fine_tuning: { parent: "x" } } : {}) },
      }) as unknown as RunInfo);
      const read = pickLab(runs, [], { run: "scratch" }).run;
      if (lab.finished) expect(read?.id, lab.name).toBe(lab.finished);
      else expect(read?.status, lab.name).not.toBe("finished");
    }
  });
});
