import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { SavedPlayback } from "./SavedPlayback";
import { expectEveryControlExplained } from "../../../test/explained";

const labels = [{ step: 0, label: "Before training — saved step 0" }, { step: 2, label: "Saved step 2" },
  { step: 7, label: "Finished model — saved step 7" }];

it("moves only to saved indices with readable accessible labels and gaps", async () => {
  const user = userEvent.setup();
  const onStep = vi.fn();
  const toggle = vi.fn();
  render(<SavedPlayback frames={labels} step={2} onStep={onStep} toggle={toggle} playing={false} />);
  const slider = screen.getByRole("slider", { name: "Saved step timeline" });
  expectEveryControlExplained();
  expect(slider).toHaveAttribute("aria-valuetext", "Saved step 2, 2 of 3");
  expect(screen.getByText(/Steps 3–6 have no saved weights here./)).toBeVisible();
  fireEvent.change(slider, { target: { value: "2" } });
  expect(onStep).toHaveBeenLastCalledWith(7);
  await user.tab();
  await user.keyboard("{Enter}");
  expect(onStep).toHaveBeenLastCalledWith(0);
  await user.click(screen.getByRole("button", { name: "Play saved steps" }));
  expect(toggle).toHaveBeenCalledTimes(1);
});

it("keeps Pause available while a frame is being checked", async () => {
  const user = userEvent.setup();
  const toggle = vi.fn();
  render(<SavedPlayback frames={labels} step={0} onStep={vi.fn()} toggle={toggle} playing={true}
    notice="Checking the next saved step." />);
  expect(screen.getByRole("status")).toHaveTextContent("Checking the next saved step.");
  await user.click(screen.getByRole("button", { name: "Pause playback" }));
  expect(toggle).toHaveBeenCalledTimes(1);
});
