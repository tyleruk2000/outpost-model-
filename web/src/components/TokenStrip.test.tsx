import { act, fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { spokenText, TokenStrip, visibleText } from "./TokenStrip";

const tokens = [
  { id: 5, text: "Hi" },
  { id: 1, text: "\n" },
  { id: 0, text: "\ufffd" },
  { id: 7, text: " there" },
];

/** The focusable box of each token, in order (a list's items hold them; a listbox's options are them). */
function tokenBoxes(): HTMLElement[] {
  const options = screen.queryAllByRole("option");
  if (options.length > 0) return options;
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
    // Invisible characters are escaped, so the exact text can be read.
    expect(boxes[4]).toHaveAccessibleDescription('id 9: "a\\u00a0b"');
  });

  it("announces a token's note once, in its name and not again in its description", () => {
    render(<TokenStrip tokens={tokens} marks={{ 2: "unknown" }} explain="explore.prompt.token" onSelect={() => undefined} />);
    const box = tokenBoxes()[2] as HTMLElement;
    expect(box).toHaveAccessibleName(expect.stringContaining("unknown token"));
    expect(box).toHaveAccessibleDescription('id 0: "\ufffd"');
    // The tooltip still shows the note to the eye.
    expect(box.querySelector(".token__tip")).toHaveTextContent("unknown token");
  });

  it("is a list when nothing can be chosen, and a listbox of options when tokens can be", () => {
    const { rerender } = render(<TokenStrip tokens={tokens} label="Plain" />);
    expect(screen.getByRole("list", { name: "Plain" })).toBeInTheDocument();
    expect(screen.queryByRole("listbox")).not.toBeInTheDocument();
    rerender(<TokenStrip tokens={tokens} label="Choosable" selected={1} explain="explore.prompt.token" onSelect={() => undefined} />);
    const listbox = screen.getByRole("listbox", { name: "Choosable" });
    expect(within(listbox).getAllByRole("option")).toHaveLength(4);
    expect(within(listbox).getAllByRole("option")[1]).toHaveAttribute("aria-selected", "true");
    expect(within(listbox).getAllByRole("option")[0]).toHaveAttribute("aria-selected", "false");
    expect(within(listbox).queryByRole("button")).not.toBeInTheDocument();
    // What choosing does is explained after the strip, by the caller's entry.
    expect(listbox).toHaveAccessibleDescription(/Chooses the token the panels read/);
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
  });

  it("brings Tab back into the strip on the token last focused, not the first or the chosen one", async () => {
    render(
      <>
        <TokenStrip tokens={tokens} selected={3} explain="explore.prompt.token" onSelect={() => undefined} />
        <button type="button">after</button>
      </>,
    );
    const boxes = tokenBoxes();
    await userEvent.tab();
    expect(boxes[3]).toHaveFocus();
    await userEvent.keyboard("{ArrowLeft}{ArrowLeft}");
    expect(boxes[1]).toHaveFocus();
    // The strip's help comes next in the Tab order, then what follows it.
    await userEvent.tab();
    expect(screen.getByRole("button", { name: "Help with Tokens of the prompt" })).toHaveFocus();
    await userEvent.tab();
    expect(screen.getByRole("button", { name: "after" })).toHaveFocus();
    expect(boxes.map((box) => box.tabIndex)).toEqual([-1, 0, -1, -1]);
    await userEvent.tab({ shift: true });
    await userEvent.tab({ shift: true });
    expect(boxes[1]).toHaveFocus();
  });

  it("moves focus to the new last token when the tokens shrink under the focused one", () => {
    const { rerender } = render(<TokenStrip tokens={tokens} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />);
    act(() => tokenBoxes()[3]?.focus());
    rerender(<TokenStrip tokens={tokens.slice(0, 2)} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />);
    const boxes = tokenBoxes();
    expect(boxes).toHaveLength(2);
    expect(boxes[1]).toHaveFocus();
    expect(boxes.map((box) => box.tabIndex)).toEqual([-1, 0]);
  });

  it("does not take focus back after a shrink once the person has moved it elsewhere", async () => {
    const { rerender } = render(
      <>
        <TokenStrip tokens={tokens} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />
        <button type="button">after</button>
      </>,
    );
    act(() => tokenBoxes()[3]?.focus());
    await userEvent.tab();
    await userEvent.tab();
    const after = screen.getByRole("button", { name: "after" });
    expect(after).toHaveFocus();
    rerender(
      <>
        <TokenStrip tokens={tokens.slice(0, 2)} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />
        <button type="button">after</button>
      </>,
    );
    expect(after).toHaveFocus();
  });

  it("does not take focus from the page after a shrink once the person has clicked away", () => {
    const { rerender } = render(<TokenStrip tokens={tokens} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />);
    act(() => tokenBoxes()[3]?.focus());
    act(() => (document.activeElement as HTMLElement).blur());
    rerender(<TokenStrip tokens={tokens.slice(0, 2)} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />);
    expect(document.body).toHaveFocus();
  });

  it("forgets the last focused token when the tokens are replaced, starting again from the chosen one", () => {
    const { rerender } = render(<TokenStrip tokens={tokens} selected={0} explain="explore.prompt.token" onSelect={() => undefined} />);
    act(() => tokenBoxes()[2]?.focus());
    act(() => (document.activeElement as HTMLElement).blur());
    const other = [
      { id: 8, text: "a" },
      { id: 9, text: "b" },
      { id: 10, text: "c" },
      { id: 11, text: "d" },
    ];
    rerender(<TokenStrip tokens={other} selected={3} explain="explore.prompt.token" onSelect={() => undefined} />);
    expect(tokenBoxes().map((box) => box.tabIndex)).toEqual([-1, -1, -1, 0]);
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

  it("keeps a chosen token's mark, so a forced token still shows it was forced", () => {
    render(<TokenStrip tokens={tokens} marks={{ 1: "forced" }} selected={1} explain="explore.prompt.token" onSelect={() => undefined} />);
    const box = tokenBoxes()[1] as HTMLElement;
    expect(box).toHaveClass("token--selected");
    expect(box).toHaveClass("token--forced");
  });

  it("shows a byte that is not text on its own apart from the rest", () => {
    render(<TokenStrip tokens={[{ id: 195, text: "\ufffd" }]} />);
    expect(screen.getByRole("listitem").querySelector(".token")).toHaveClass("token--partial");
    expect(screen.getByRole("listitem")).toHaveTextContent("starts or ends inside a Unicode code point");
  });

  it("describes a mixed piece as incomplete and keeps a literal replacement character distinct", () => {
    render(<TokenStrip tokens={[{ id: 256, text: "a�" }, { id: 257, text: "�" }]}
      isPartial={token => token.id === 256} explain="explore.prompt.token" onSelect={() => undefined} />);
    const [mixed, literal] = screen.getAllByRole("option");
    expect(mixed).toHaveAccessibleName(/a�\s*256.*starts or ends inside a Unicode code point.*decode completely/i);
    expect(literal).toHaveAccessibleName(/^�\s*257$/);
  });

  it("distinguishes a model's generated unknown token from incomplete byte pieces", () => {
    render(<TokenStrip tokens={[{ id: 0, text: "\ufffd" }, { id: 195, text: "\ufffd" }]} marks={{ 0: "generated", 1: "generated" }} />);
    const [unknown, byte] = screen.getAllByRole("listitem");
    expect(unknown).toHaveTextContent("the unknown token, written by the model: id 0 gets a score like every other id");
    expect(unknown).not.toHaveTextContent("starts or ends inside a Unicode code point");
    expect(unknown?.querySelector(".token")).not.toHaveClass("token--partial");
    expect(byte).toHaveTextContent("starts or ends inside a Unicode code point");
  });

  it("makes tokens options that report the one chosen, starting the Tab stop on it", async () => {
    const onSelect = vi.fn();
    render(<TokenStrip tokens={tokens} selected={3} explain="explore.prompt.token" onSelect={onSelect} />);
    const options = screen.getAllByRole("option");
    expect(options).toHaveLength(4);
    expect(options[3]).toHaveAttribute("aria-selected", "true");
    expect(options.map((option) => option.tabIndex)).toEqual([-1, -1, -1, 0]);
    await userEvent.click(options[0] as HTMLElement);
    expect(onSelect).toHaveBeenCalledWith(0);
    act(() => options[1]?.focus());
    await userEvent.keyboard("{Enter}");
    expect(onSelect).toHaveBeenCalledWith(1);
    await userEvent.keyboard("{ArrowRight}");
    await userEvent.keyboard(" ");
    expect(onSelect).toHaveBeenLastCalledWith(2);
  });

  it("has no options when nothing can be chosen, yet each token can still be reached", () => {
    render(<TokenStrip tokens={tokens} />);
    expect(screen.queryByRole("option")).not.toBeInTheDocument();
    expect(tokenBoxes().map((box) => box.tabIndex)).toEqual([0, -1, -1, -1]);
  });

  it("opens a token's tooltip leftwards near the right edge of the window, so it stays on screen", () => {
    render(<TokenStrip tokens={tokens} />);
    const boxes = tokenBoxes();
    const at = (box: HTMLElement, left: number) =>
      vi.spyOn(box, "getBoundingClientRect").mockReturnValue({ left, right: left + 20, top: 0, bottom: 20, width: 20, height: 20, x: left, y: 0, toJSON: () => ({}) });
    at(boxes[0] as HTMLElement, 10);
    at(boxes[3] as HTMLElement, window.innerWidth - 30);
    fireEvent.pointerEnter(boxes[0] as HTMLElement);
    fireEvent.pointerEnter(boxes[3] as HTMLElement);
    expect(boxes[0]).not.toHaveAttribute("data-tip", "end");
    expect(boxes[3]).toHaveAttribute("data-tip", "end");
  });
});

describe("spokenText", () => {
  it("names in words a token a newcomer cannot read from its quotes, and leaves others as exactText", () => {
    expect(spokenText(" ")).toBe('" " (a space)');
    expect(spokenText("\n")).toBe('"\\n" (a new line)');
    expect(spokenText("�")).toBe('"�" (text it cannot show: the unknown token or part of a character)');
    expect(spokenText(" the")).toBe('" the"');
  });
});
