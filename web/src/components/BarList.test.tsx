import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { BarList } from "./BarList";

const items = [
  { key: 1, label: "the", value: 0.5, compare: 0.3 },
  { key: 2, label: "a", value: 0.25, compare: 0.2 },
  { key: 3, label: "of", value: 0, compare: 0.1 },
];

const percent = (value: number) => `${Math.round(value * 100)}%`;

describe("BarList", () => {
  it("draws one bar per item, longest for the largest value, with its value written beside it", () => {
    render(<BarList items={items} label="Next tokens" format={percent} />);
    const list = screen.getByRole("list", { name: "Next tokens" });
    const rows = within(list).getAllByRole("listitem");
    expect(rows).toHaveLength(3);
    expect(rows[0]).toHaveTextContent("the");
    expect(rows[0]).toHaveTextContent("50%");
    const bars = list.querySelectorAll<HTMLElement>(".bar-list__bar--value");
    expect(bars[0]?.style.inlineSize).toBe("100%");
    expect(bars[1]?.style.inlineSize).toBe("50%");
    expect(bars[2]?.style.inlineSize).toBe("0%");
  });

  it("shows a second value to compare against, named in a legend", () => {
    render(<BarList items={items} label="Next tokens" format={percent} valueName="Adjusted" compareName="Raw" />);
    const rows = screen.getAllByRole("listitem");
    expect(rows[2]).toHaveTextContent("0%");
    expect(rows[2]).toHaveTextContent("10%");
    expect(screen.getByText("Adjusted", { selector: ".bar-list__key" })).toBeInTheDocument();
    expect(screen.getByText("Raw", { selector: ".bar-list__key" })).toBeInTheDocument();
    // The compared bar is scaled against the same largest value.
    const compared = document.querySelectorAll<HTMLElement>(".bar-list__bar--compare");
    expect(compared[0]?.style.inlineSize).toBe("60%");
  });

  it("writes the second value in its own format when given one, and in the first's otherwise", () => {
    const tenths = (value: number) => `${(value * 100).toFixed(1)}%`;
    const { unmount } = render(<BarList items={items} label="Draws" format={tenths} compareFormat={percent} valueName="Chance" compareName="Share" />);
    let rows = screen.getAllByRole("listitem");
    expect(rows[0]!.querySelector(".bar-list__value:not(.bar-list__value--compare)")).toHaveTextContent("Chance 50.0%");
    expect(rows[0]!.querySelector(".bar-list__value--compare")).toHaveTextContent("Share 30%");
    unmount();
    render(<BarList items={items} label="Draws" format={tenths} valueName="Chance" compareName="Share" />);
    rows = screen.getAllByRole("listitem");
    expect(rows[0]!.querySelector(".bar-list__value--compare")).toHaveTextContent("Share 30.0%");
  });

  it("can scale against a fixed largest value", () => {
    render(<BarList items={items} label="Similarity" max={1} />);
    expect(document.querySelector<HTMLElement>(".bar-list__bar--value")?.style.inlineSize).toBe("50%");
  });

  it("makes each row a button when it can be chosen, by click or keyboard", async () => {
    const onSelect = vi.fn();
    render(<BarList items={items} label="Next tokens" format={percent} action="explore.step.branch" onSelect={onSelect} />);
    const buttons = within(screen.getByRole("list", { name: "Next tokens" })).getAllByRole("button");
    expect(buttons).toHaveLength(3);
    expect(buttons[1]).toHaveAccessibleName(expect.stringContaining("a"));
    await userEvent.click(buttons[1] as HTMLElement);
    expect(onSelect).toHaveBeenCalledWith(1);
    await userEvent.tab();
    await userEvent.keyboard("{Enter}");
    expect(onSelect).toHaveBeenLastCalledWith(2);
  });

  it("has no buttons when nothing can be chosen", () => {
    render(<BarList items={items} label="Next tokens" />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });

  it("says when there is nothing to list", () => {
    render(<BarList items={[]} label="Next tokens" empty="No candidates." />);
    expect(screen.getByText("No candidates.")).toBeInTheDocument();
  });
});

describe("BarList with values not known", () => {
  it("draws no bar for them and writes what is known about them instead", () => {
    render(<BarList items={[{ key: 1, label: "a", value: 0.5, compare: null, compareMissing: "≤ 1.0%" }, { key: 2, label: "b", value: null, missing: "≤ 2.0%", compare: 0.25 }]} label="Odds" valueName="After" compareName="Before" format={(value) => `${value * 100}%`} />);
    const rows = screen.getAllByRole("listitem");
    expect(rows[0]).toHaveTextContent("After 50%");
    expect(rows[0]).toHaveTextContent("≤ 1.0%");
    expect(rows[1]).toHaveTextContent("After ≤ 2.0%");
    expect(rows[1]).toHaveTextContent("Before 25%");
  });
});
