import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import type { GenStep } from "../../api/types";
import { CandidatesPanel } from "./CandidatesPanel";
import { pendingReply } from "./streamReply";

const step: GenStep = { index: 0, token: { id: 1, text: "a" }, candidates: [
  { id: 1, text: "a", logit: 0, prob: 0.2 }, { id: 2, text: "b", logit: -1, prob: 0.1 },
], ms: 1, cache_used: false, computed_positions: 1, reused_positions: 0 };
function panel(value: GenStep) {
  const reply = { ...pendingReply({ run_id: "r", messages: [], seed: 1, max_new_tokens: 1 }), steps: [value] };
  return <CandidatesPanel turns={[{ role: "model", reply }]} selection={{ turn: 0, step: 0 }} onOpen={vi.fn()} />;
}
it("uses a 100-percent scale and retains measured omitted probability rather than rounded subtraction", () => {
  const { container, rerender } = render(panel({ ...step, sampling_evidence: { point: 0.1, lower: 0, upper: 0.2,
    sampled_id: 1, forced: false, logit: 0, base_prob: 0.2, prob: 0.2, omitted_mass: 0.69994 } }));
  expect(container.querySelector('.bar-list__bar')).toHaveStyle({ inlineSize: "20%" });
  expect(screen.getByText(/outside the listed candidates/)).toHaveTextContent("70.0%");
  rerender(panel(step));
  expect(screen.getByText(/Older reply: probability outside/)).toBeInTheDocument();
});
it("identifies a forced choice separately from sampling", () => {
  render(panel({ ...step, sampling_evidence: { point: 0, lower: 0, upper: 0, sampled_id: 1,
    forced: true, logit: 0, base_prob: 0.2, prob: 0.2 } }));
  expect(screen.getByText(/forced token/)).toBeVisible();
});
it("keeps the chosen token's actual chance when it falls outside the displayed rows", () => {
  render(panel({ ...step, token: { id: 3, text: "c" }, sampling_evidence: { point: 0.9, lower: 0.8, upper: 1,
    sampled_id: 3, forced: false, logit: 0, base_prob: 0.2, prob: 0.2, omitted_mass: 0.7 } }));
  expect(screen.getByText(/Chosen ID 3: recorded chance/)).toHaveTextContent("20.0%");
  expect(screen.queryByText(/The marked one is the token taken/)).toBeNull();
});
it("does not infer a single possible choice from a rounded winning probability", () => {
  render(panel({ ...step, candidates: [{...step.candidates[0]!, prob: 1}], sampling_evidence: {
    point: 0.1, lower: 0, upper: 1, sampled_id: 1, forced: false, logit: 20, base_prob: 1, prob: 1, omitted_mass: 2e-9,
  } }));
  expect(screen.queryByText(/offers no alternative|could not choose a different/)).toBeNull();
});
