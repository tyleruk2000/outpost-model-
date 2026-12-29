import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import fixture from "./interventionsFixture.json";
import type { MapResult } from "./interventionsApi";
import { AblationCompare } from "./AblationCompare";
import { headRows } from "./sentences";

const result = fixture.job_ready.result as unknown as MapResult;

it("says in view that each bar is the head's mean ablation's change from the clean margin (lab-5os)", () => {
  render(<AblationCompare result={result} />);
  // What the bars draw (`headRows`: change = the mean-ablated clean margin − the clean margin), said
  // where the bars are seen, not only to a screen reader.
  expect(screen.getByText(/^Each bar is the clean margin with that head mean-ablated, minus the clean margin/)).toBeVisible();
  const [first] = headRows(result);
  expect(first!.change).toBeCloseTo(first!.mean - (result.margins?.clean ?? 0), 12);
});
