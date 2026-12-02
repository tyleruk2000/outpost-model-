import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { VisualReading } from "./VisualReading";

it("keeps meaning visible and exposes the matching source without running work", async () => {
  const fetch = vi.spyOn(globalThis, "fetch");
  const user = userEvent.setup();
  const { rerender } = render(<VisualReading what="Next-piece chances" how="Full width is 100%." why="Compare possible continuations." notice="Selected piece: 20%." source="Saved reply 1, choice 2." limits="No accuracy score." />);
  const reading = screen.getByRole("region", { name: "Reading this visual" });
  expect(within(reading).getByText("Compare possible continuations.")).toBeVisible();
  expect(within(reading).getByText("Selected piece: 20%.")).toBeVisible();
  const detail = reading.querySelector("details")!;
  expect(detail).not.toHaveAttribute("open");
  await user.click(detail.querySelector("summary")!);
  expect(detail).toHaveAttribute("open");
  expect(within(reading).getByText("Saved reply 1, choice 2.")).toBeVisible();
  rerender(<VisualReading what="Next-piece chances" how="Full width is 100%." why="Compare possible continuations." source="Saved reply 1, choice 3." limits="No captured probability." />);
  expect(screen.queryByText("Selected piece: 20%.")).not.toBeInTheDocument();
  expect(screen.queryByText("Saved reply 1, choice 2.")).not.toBeInTheDocument();
  expect(screen.getByText("Saved reply 1, choice 3.")).toBeVisible();
  expect(fetch).not.toHaveBeenCalled();
  fetch.mockRestore();
});
