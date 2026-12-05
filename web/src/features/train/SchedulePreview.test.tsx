import { screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { fakeFetch } from "../../test/fakes";
import { renderWithApp } from "../../test/render";
import cases from "./fixtures/schedule-preview.json";
import { scheduleNotes, SchedulePreviewChart } from "./SchedulePreview";
import type { SchedulePreview } from "./queries";

// Each fixture is the server's own answer (server/tests/test_schedule.py checks it).
const find = (warmup: number, steps: number) => {
  const found = cases.find(item => item.settings.warmup_steps === warmup && item.settings.steps === steps);
  if (!found) throw new Error("no fixture");
  return found;
};
const path = ({ learning_rate, warmup_steps, steps }: { learning_rate: number; warmup_steps: number; steps: number }) =>
  `/api/schedule/preview?${new URLSearchParams({ learning_rate: String(learning_rate), warmup_steps: String(warmup_steps), steps: String(steps) })}`;

it("draws the server's schedule with its warm-up, peak and a tenth at the end", async () => {
  const { settings, preview } = find(5, 40);
  fakeFetch({ [path(settings)]: { body: preview } });
  renderWithApp(<SchedulePreviewChart learningRate={settings.learning_rate} warmupSteps={5} steps={40} />);
  expect(await screen.findByRole("img", { name: "Learning rate against training step" })).toBeInTheDocument();
  expect(screen.getByText(/climbs in a straight line to its peak of 0.003 at step 5.*to 3.00e-4, a tenth of it/)).toBeInTheDocument();
  expect(screen.getByText(/Step 1 uses 6.00e-4; the last step, 40, uses 3.00e-4/)).toBeInTheDocument();
});

it("says what each edge case of warm-up and steps does, from the server's points", () => {
  const notes = (warmup: number, steps: number) => {
    const { settings, preview } = find(warmup, steps);
    return scheduleNotes(preview as SchedulePreview, settings.learning_rate, warmup, steps).join(" ");
  };
  expect(notes(0, 20)).toMatch(/No warm-up: decay starts at once/);
  expect(notes(20, 20)).toMatch(/reaches 0.001 only there and never decays/);
  expect(notes(30, 20)).toMatch(/never reaches 0.001: the highest is 6.67e-4 at the last step/);
  expect(notes(10, 1)).toMatch(/single update uses 1.00e-4, 1\/10 of the learning rate/);
});

it("draws one step as a sentence, not a chart", async () => {
  const { settings, preview } = find(10, 1);
  fakeFetch({ [path(settings)]: { body: preview } });
  renderWithApp(<SchedulePreviewChart learningRate={settings.learning_rate} warmupSteps={10} steps={1} />);
  expect(await screen.findByText(/One step: the run makes a single update at a learning rate of 1.00e-4/)).toBeInTheDocument();
});

it("asks for valid settings, shows loading, and shows a refusal", async () => {
  fakeFetch({});
  const { unmount } = renderWithApp(<SchedulePreviewChart learningRate={null} warmupSteps={5} steps={40} />);
  expect(screen.getByRole("heading", { name: "No schedule to draw yet" })).toBeInTheDocument();
  unmount();
  fakeFetch({ "/api/schedule/preview?learning_rate=0.001&warmup_steps=5&steps=40": () => new Promise<Response>(() => undefined) });
  const second = renderWithApp(<SchedulePreviewChart learningRate={0.001} warmupSteps={5} steps={40} />);
  expect(screen.getByRole("status")).toHaveTextContent("Calculating the schedule");
  second.unmount();
  fakeFetch({ "/api/schedule/preview?learning_rate=0.001&warmup_steps=5&steps=40": { status: 422, body: { error: { code: "invalid", message: "Steps must be at least 1.", hint: null } } } });
  renderWithApp(<SchedulePreviewChart learningRate={0.001} warmupSteps={5} steps={40} />);
  expect(await screen.findByRole("alert")).toHaveTextContent("Steps must be at least 1.");
});
