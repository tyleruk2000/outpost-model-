import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { GenStep } from "../../api/types";
import { RecordedDraw } from "./RecordedDraw";
import { NoTextNote } from "./Transcript";
import type { Reply } from "./conversation";

const step = (id: number, text: string): GenStep => ({
  index: 0, token: { id, text }, candidates: [], ms: 1, cache_used: true,
  sampling_evidence: { point: 0.4963, lower: 0.4, upper: 0.6, sampled_id: id, forced: false, logit: 1.2, base_prob: 0.2, prob: 0.2 },
} as unknown as GenStep);

describe("RecordedDraw", () => {
  it("names the chosen token by its text and ID, not as a bare number", () => {
    render(<RecordedDraw step={step(1, "\n")} />);
    expect(screen.getByText('Chance of "\\n" (a new line) (ID 1)')).toBeVisible();
    expect(screen.getByText(/landed on the token with ID/)).toHaveTextContent("Point 0.4963 landed on the token with ID 1.");
  });
});

describe("NoTextNote", () => {
  it("explains � only when a reply holds a token whose text cannot be shown", () => {
    const reply = (steps: GenStep[]) => ({ steps } as unknown as Reply);
    const { container, rerender } = render(<NoTextNote reply={reply([step(5, "a")])} />);
    expect(container).toBeEmptyDOMElement();
    rerender(<NoTextNote reply={reply([step(5, "a"), step(0, "�"), step(0, "�")])} />);
    expect(screen.getByText(/marks text the tokeniser cannot show/)).toHaveTextContent(
      "� marks text the tokeniser cannot show (token ID 0): its unknown token, which is ID 0 for a character or word tokeniser, or bytes of a byte-pair token that are only part of a character.",
    );
  });
});
