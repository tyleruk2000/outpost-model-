import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { TokenStrip, visibleText } from "./TokenStrip";

const tokens = [
  { id: 5, text: "Hi" },
  { id: 1, text: "\n" },
  { id: 0, text: "\ufffd" },
  { id: 7, text: " there" },
];

/** The focusable box of each token, in order. */
function tokenBoxes(): HTMLElement[] {
  return screen.getAllByRole("listitem").map((item) => item.querySelector(".token") as HTMLElement);
}

describe("visibleText", () => {
  it("makes spaces, newlines and tabs visible", () => {
    expect(visibleText(" a\tb\n")).toBe("␣a⇥b↵");
  });
});

describe("TokenStrip", () => {
  it("shows a newline token as ↵", () => {
    render(<TokenStrip tokens={tokens} />);
    const items = screen.getAllByRole("listitem");
    expect(items[1]).toHaveTextContent("↵");
    expect(items[3]).toHaveTextContent("␣there");
  });

  it("shows each token's id, and describes each token by its id and exact text", () => {
    render(<TokenStrip tokens={[...tokens, { id: 9, text: "a\u00a0b" }]} marks={{ 2: "unknown" }} />);
    const first = screen.getAllByRole("listitem")[0] as HTMLElement;
    expect(within(first).getByText("5")).toBeInTheDocument();
    const boxes = tokenBoxes();
    expect(boxes[1]).toHaveAccessibleDescription('id 1: "\\n"');
    expect(boxes[2]).toHaveAccessibleDescription('id 0: "\ufffd" · unknown token');
    // Invisible characters are escaped, so the exact text can be read.
    expect(boxes[4]).toHaveAccessibleDescription('id 9: "a\\u00a0b"');
  });

  it("puts the whole strip at one Tab stop, and moves between tokens with the arrow keys", async () => {
    render(
      <>
        <TokenStrip tokens={tokens} />
        <button type="button">after</button>
      </>,
    );
    const boxes = tokenBoxes();
    await userEvent.tab();
    expect(boxes[0]).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(boxes[1]).toHaveFocus();
    await userEvent.keyboard("{End}");
    expect(boxes[3]).toHaveFocus();
    await userEvent.keyboard("{ArrowRight}");
    expect(boxes[3]).toHaveFocus();
    await userEvent.keyboard("{ArrowLeft}");
    expect(boxes[2]).toHaveFocus();
    await userEvent.keyboard("{Home}");
    expect(boxes[0]).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("button", { name: "after" })).toHaveFocus();
    // Back into the strip lands on the token last focused.
    await userEvent.keyboard("{ArrowRight}");
    await userEvent.tab({ shift: true });
    expect(boxes[0]).toHaveFocus();
  });

  it("can leave the ids out", () => {
    render(<TokenStrip tokens={tokens} showIds={false} />);
    expect(screen.queryByText("5")).not.toBeInTheDocument();
  });

  it("marks unknown positions", () => {
    render(<TokenStrip tokens={tokens} marks={{ 2: "unknown" }} />);
    const items = screen.getAllByRole("listitem");
    expect(items[2]).toHaveTextContent("unknown token");
    expect(items[2]?.querySelector(".token")).toHaveClass("token--unknown");
    expect(items[0]).not.toHaveTextContent("unknown token");
  });

  it("shows a byte that is not text on its own apart from the rest", () => {
    render(<TokenStrip tokens={[{ id: 195, text: "\ufffd" }]} />);
    expect(screen.getByRole("listitem").querySelector(".token")).toHaveClass("token--partial");
    expect(screen.getByRole("listitem")).toHaveTextContent("part of a character");
  });

  it("makes tokens buttons that report the one chosen, starting the Tab stop on it", async () => {
    const onSelect = vi.fn();
    render(<TokenStrip tokens={tokens} selected={3} onSelect={onSelect} />);
    const buttons = screen.getAllByRole("button");
    expect(buttons).toHaveLength(4);
    expect(buttons[3]).toHaveAttribute("aria-pressed", "true");
    expect(buttons.map((button) => button.tabIndex)).toEqual([-1, -1, -1, 0]);
    await userEvent.click(buttons[0] as HTMLElement);
    expect(onSelect).toHaveBeenCalledWith(0);
    buttons[1]?.focus();
    await userEvent.keyboard("{Enter}");
    expect(onSelect).toHaveBeenCalledWith(1);
  });

  it("has no buttons when nothing can be chosen, yet each token can still be reached", () => {
    render(<TokenStrip tokens={tokens} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(tokenBoxes().map((box) => box.tabIndex)).toEqual([0, -1, -1, -1]);
  });
});
