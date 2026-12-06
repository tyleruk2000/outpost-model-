import { render as renderBare, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { MemoryRouter } from "react-router";
import { describe, expect, it } from "vitest";
import type { Candidate } from "../../api/types";
import { SoftmaxByHand } from "./SoftmaxByHand";

const render = (ui: ReactElement) => renderBare(<MemoryRouter>{ui}</MemoryRouter>);

const c = (id: number, text: string, prob: number, logit: number): Candidate => ({ id, text, prob, logit });
// Real-shaped numbers: softmax of 3.4768 and 2.1173 (gap 1.3595) puts 54.0% and 13.9% on them.
const raw = [c(3, " ", 0.5401, 3.4768), c(7, "d", 0.1387, 2.1173), c(9, "n", 0.048, 1.06)];

describe("SoftmaxByHand", () => {
  it("shows the two likeliest tokens' scores and chances, and the sum that links them", () => {
    render(<SoftmaxByHand raw={raw} adjusted={raw} temperature={1} topK={null} vocabSize={30} />);
    const section = screen.getByRole("region", { name: "Scores to chances, by hand" });
    expect(section).toHaveTextContent("gives each of its 30 tokens a score, called a logit");
    const table = screen.getByRole("table");
    expect(table).toHaveTextContent('" " (a space)3.476854.0%');
    expect(table).toHaveTextContent('"d"2.117313.9%');
    // At temperature 1 with every token kept, no second column of chances.
    expect(screen.queryByRole("columnheader", { name: "After temperature and top-k" })).toBeNull();
    expect(section).toHaveTextContent("Gap: 3.4768 − 2.1173 = 1.3595. e1.3595 = 3.89, and 54.0% ÷ 13.9% = 3.89: the same, up to rounding.");
  });

  it("divides the gap by the temperature, and checks it against the chances after the settings", () => {
    const adjusted = [c(3, " ", 0.9118, 3.4768), c(7, "d", 0.0599, 2.1173)];
    render(<SoftmaxByHand raw={raw} adjusted={adjusted} temperature={0.5} topK={null} vocabSize={30} />);
    expect(screen.getByRole("columnheader", { name: "After temperature and top-k" })).toBeVisible();
    expect(screen.getByRole("region", { name: "Scores to chances, by hand" })).toHaveTextContent(
      "At temperature 0.5 the gap is divided by 0.5 first: e1.3595 ÷ 0.5 = 15.2, and the chances after the settings give 91.2% ÷ 6.0% = 15.2.",
    );
  });

  it("says when temperature 0 or top-k leaves the second token nothing", () => {
    const greedy = [c(3, " ", 1, 3.4768), c(7, "d", 0, 2.1173)];
    const { unmount } = render(<SoftmaxByHand raw={raw} adjusted={greedy} temperature={0} topK={null} vocabSize={30} />);
    expect(screen.getByRole("region", { name: "Scores to chances, by hand" })).toHaveTextContent("At temperature 0 nothing is divided: the top score takes all the probability.");
    unmount();
    const { unmount: unmountTopK } = render(<SoftmaxByHand raw={raw} adjusted={greedy} temperature={1} topK={1} vocabSize={30} />);
    expect(screen.getByRole("region", { name: "Scores to chances, by hand" })).toHaveTextContent('Top-k left "d" out, so after the settings its chance is 0.');
    unmountTopK();
  });

  it("does not blame top-k for a chance that only rounds to 0 at a low temperature", () => {
    const cold = [c(3, " ", 1, 3.4768), c(7, "d", 0, 2.1173)];
    render(<SoftmaxByHand raw={raw} adjusted={cold} temperature={0.1} topK={null} vocabSize={30} />);
    const section = screen.getByRole("region", { name: "Scores to chances, by hand" });
    expect(section).not.toHaveTextContent("Top-k left");
    expect(section).toHaveTextContent("At temperature 0.1 the gap is divided by 0.1 first: e1.3595 ÷ 0.1 =");
  });
});
