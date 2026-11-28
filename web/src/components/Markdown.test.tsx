import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Markdown } from "./Markdown";

describe("Markdown", () => {
  it("renders paragraphs, lists, code, bold and emphasis", () => {
    const { container } = render(
      <Markdown text={"First *one*.\n\nSecond with `x @ W` and **bold**.\n\n- a\n- b\n\n1. c\n2. d"} />,
    );
    expect(container.querySelectorAll("p")).toHaveLength(2);
    expect(screen.getByText("x @ W").tagName).toBe("CODE");
    expect(screen.getByText("bold").tagName).toBe("STRONG");
    expect(screen.getByText("one").tagName).toBe("EM");
    expect(container.querySelectorAll("ul > li")).toHaveLength(2);
    expect(container.querySelectorAll("ol > li")).toHaveLength(2);
  });

  it("shows markup inside code as written", () => {
    render(<Markdown text={"`**not bold**`"} />);
    expect(screen.getByText("**not bold**").tagName).toBe("CODE");
  });

  it("never renders HTML from the text", () => {
    const { container } = render(<Markdown text={"<img src=x onerror=alert(1)>"} />);
    expect(container.querySelector("img")).toBeNull();
  });
});
