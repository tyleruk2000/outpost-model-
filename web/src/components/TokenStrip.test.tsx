import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { TokenStrip, visibleText } from "./TokenStrip";

const tokens = [
  { id: 5, text: "Hi" },
  { id: 1, text: "\n" },
  { id: 0, text: "�" },
  { id: 7, text: " there" },
];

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

  it("shows each token's id and gives its exact text in the title", () => {
    render(<TokenStrip tokens={tokens} />);
    const first = screen.getAllByRole("listitem")[0] as HTMLElement;
    expect(within(first).getByText("5")).toBeInTheDocument();
    expect(screen.getByTitle('id 1: "\\n"')).toBeInTheDocument();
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
    render(<TokenStrip tokens={[{ id: 195, text: "�" }]} />);
    expect(screen.getByRole("listitem").querySelector(".token")).toHaveClass("token--partial");
    expect(screen.getByRole("listitem")).toHaveTextContent("part of a character");
  });

  it("makes tokens buttons that report the one chosen", async () => {
    const onSelect = vi.fn();
    render(<TokenStrip tokens={tokens} selected={3} onSelect={onSelect} />);
    const buttons = screen.getAllByRole("button");
    expect(buttons).toHaveLength(4);
    expect(buttons[3]).toHaveAttribute("aria-pressed", "true");
    await userEvent.click(buttons[0] as HTMLElement);
    expect(onSelect).toHaveBeenCalledWith(0);
  });

  it("has no buttons when nothing can be chosen", () => {
    render(<TokenStrip tokens={tokens} />);
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
  });
});
