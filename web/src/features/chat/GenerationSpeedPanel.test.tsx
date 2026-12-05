import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it } from "vitest";
import type { ChatMeasurement } from "../../api/types";
import type { RecordedReplyStep } from "./conversation";
import { GenerationSpeedPanel } from "./GenerationSpeedPanel";

const step = (ms: number, computed: number) => ({ ms, computed_positions: computed }) as RecordedReplyStep;

it("shows the measured speed and says what was timed", async () => {
  const user = userEvent.setup();
  render(<GenerationSpeedPanel steps={[step(40, 12), step(10, 1), step(10, 1)]} />);
  await user.click(screen.getByText("Generation speed"));
  const table = screen.getByRole("table", { name: "Times the server recorded while writing this reply" });
  expect(within(table).getByRole("row", { name: /Later tokens per second \(model steps only\) 100 tokens per second/ })).toBeInTheDocument();
  expect(within(table).getByRole("row", { name: /First step .* 40 ms, 12 positions computed/ })).toBeInTheDocument();
  expect(screen.getByText(/recorded only when inference measurements are on/)).toBeInTheDocument();
  expect(within(table).queryByText(/wall clock/)).toBeNull();
});

it("adds the wall-clock time to the first token when measurements were on", async () => {
  const user = userEvent.setup();
  const measurement = { time_to_first_token_ms: 300, later_tokens_wall_ms: 400, reply_work_wall_ms: 800, generated_tokens: 3 } as ChatMeasurement;
  render(<GenerationSpeedPanel steps={[step(40, 12), step(10, 1), step(10, 1)]} measurement={measurement} />);
  await user.click(screen.getByText("Generation speed"));
  expect(screen.getByRole("row", { name: "Time to first token (wall clock) 300 ms" })).toBeInTheDocument();
  expect(screen.getByRole("row", { name: "Later tokens per second (wall clock) 5 tokens per second" })).toBeInTheDocument();
  expect(screen.getByText(/runs from the first token to the end of the reply's work, not to the last token/)).toBeInTheDocument();
  expect(screen.getByText(/gives different numbers\.$/)).toBeInTheDocument();
});

it("says there is no later rate for a one-token reply and draws nothing before a token", async () => {
  const user = userEvent.setup();
  const { container, rerender } = render(<GenerationSpeedPanel steps={[]} />);
  expect(container).toBeEmptyDOMElement();
  rerender(<GenerationSpeedPanel steps={[step(20, 5)]} />);
  await user.click(screen.getByText("Generation speed"));
  expect(screen.getByRole("row", { name: /Later tokens per second \(model steps only\) Only one token was written/ })).toBeInTheDocument();
});
