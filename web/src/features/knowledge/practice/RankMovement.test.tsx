import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { test, expect } from "vitest";
import { RankMovement } from "./RankMovement";

const inventory = [
  { id: "relay", title: "Relay instruction", text: "Wait ten minutes after amber.", start: 0, end: 29 },
  { id: "board", title: "Training board", text: "This board is a practice display.", start: 0, end: 33 },
  { id: "timer", title: "Amber timer", text: "Timer starts at amber.", start: 0, end: 22 },
];
const fused = [{ id: "relay", rank: 1 }, { id: "board", rank: 2 }, { id: "timer", rank: 3 }];
const reranked = [{ id: "board", rank: 1 }, { id: "timer", rank: 2 }, { id: "relay", rank: 3 }];

test("shows the supporting path by default and opens another exact path with the keyboard", async () => {
  const user = userEvent.setup();
  render(<RankMovement inventory={inventory} fused={fused} reranked={reranked} supportingIds={["relay"]}
    context={{ kind: "supplied", ids: ["board", "timer"] }} />);
  const picture = screen.getByRole("figure", { name: "Passage movement from fusion to answer" });
  const detail = within(picture).getByRole("region", { name: "Selected passage" });
  expect(within(picture).getByRole("button", { name: "Fused rank 1: Relay instruction" })).toHaveAttribute("aria-pressed", "true");
  expect(within(detail).getByText("Fused rank 1 → reordered rank 3")).toBeVisible();
  expect(within(detail).getByText("Wait ten minutes after amber.")).toBeVisible();
  expect(within(detail).getByText(/left out at reordered rank 3/i)).toBeVisible();
  const other = within(picture).getByRole("button", { name: "Reordered rank 1: Training board" });
  other.focus();
  await user.keyboard("{Enter}");
  expect(other).toHaveAttribute("aria-pressed", "true");
  expect(within(detail).getByText("This board is a practice display.")).toBeVisible();
  expect(within(detail).getByText(/supplied as passage 1/i)).toBeVisible();
  expect(picture.querySelectorAll('path[data-selected="true"]')).toHaveLength(2);
});

test("marks alternate answer input as hypothetical and starts at the first available path", () => {
  render(<RankMovement inventory={inventory} fused={fused} reranked={reranked} supportingIds={["elsewhere"]}
    context={{ kind: "preview", ids: ["board", "timer"] }} />);
  expect(screen.getByText("Would supply (not generated)")).toBeVisible();
  expect(screen.getByRole("button", { name: "Fused rank 1: Relay instruction" })).toHaveAttribute("aria-pressed", "true");
  expect(screen.getByText(/would be left out/i)).toBeVisible();
  expect(screen.queryByText("Supplied to Qwen")).not.toBeInTheDocument();
});

test("refuses to draw measured ranks when a branch is unavailable or the passage IDs differ", () => {
  const props = { inventory, fused, supportingIds: ["relay"], context: { kind: "prepared" as const, ids: [] } };
  const view = render(<RankMovement {...props} reranked={null} />);
  expect(screen.getByText(/requires both saved rankings/i)).toBeVisible();
  view.rerender(<RankMovement {...props} reranked={[{ id: "other", rank: 1 }]} />);
  expect(screen.getByText(/different shortlist/i)).toBeVisible();
  expect(screen.queryByRole("figure")).not.toBeInTheDocument();
});
