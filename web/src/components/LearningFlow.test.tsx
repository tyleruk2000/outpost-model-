import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { learningFlows } from "../content/learningFlows";
import { LearningFlow } from "./LearningFlow";

it("names what each arrow carries on the Train, Runs, Explore and Chat journeys", () => {
  for (const topic of ["train", "runs", "explore", "chat"] as const) {
    const steps = learningFlows[topic];
    expect(steps.slice(0, -1).every(step => step.passes), topic).toBe(true);
    expect(steps.at(-1)?.passes, topic).toBeUndefined();
  }
  render(<LearningFlow label="Explore" steps={learningFlows.explore} />);
  const items = screen.getAllByRole("listitem");
  expect(items[0]).toHaveTextContent("Passes on: The prompt's token IDs");
  expect(items.at(-1)).not.toHaveTextContent("Passes on");
});
