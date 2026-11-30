import { QueryClientProvider } from "@tanstack/react-query";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { CodeExcerpt } from "./CodeExcerpt";

describe("CodeExcerpt", () => {
  it("numbers each line from the excerpt's start line", async () => {
    fakeFetch({ "/api/source/sample": { body: { name: "sample", file: "server/modellab/model/sampling.py", start_line: 40, code: "a = 1\nb = 2" } } });
    renderWithApp(<CodeExcerpt name="sample" />);
    const code = await screen.findByRole("region", { name: /sampling\.py/ });
    expect(within(code).getByText("This is part of Model lab’s source.")).toBeVisible();
    expect(screen.getByText("server/modellab/model/sampling.py")).toBeVisible();
    expect(within(code).getByText("40")).toBeInTheDocument();
    expect(within(code).getByText("41")).toBeInTheDocument();
    expect(code.querySelectorAll(".code-excerpt__text")[1]?.textContent).toBe("b = 2");
  });

  it("marks the highlighted line, and says so in the header", async () => {
    fakeFetch({ "/api/source/sample": { body: { name: "sample", file: "server/modellab/model/sampling.py", start_line: 40, code: "a = 1\nb = 2\nc = 3" } } });
    const { rerender, client } = renderWithApp(<CodeExcerpt name="sample" highlightLine={41} />);
    const code = await screen.findByRole("region", { name: /sampling\.py/ });
    const row = within(code).getByText("41").closest(".code-excerpt__row");
    expect(row).toHaveAttribute("aria-current", "true");
    expect(within(code).getByText("40").closest(".code-excerpt__row")).not.toHaveAttribute("aria-current");
    expect(within(code).getByText("line 41 marked", { exact: false })).toBeInTheDocument();
    rerender(
      <QueryClientProvider client={client}>
        <CodeExcerpt name="sample" />
      </QueryClientProvider>,
    );
    expect(within(code).queryByText(/marked/)).not.toBeInTheDocument();
  });

  it("keeps exact source and treats markup and hashes in a multiline string as text", async () => {
    const source = ['def read():', '    text = """<img onerror=go()>', '  # inside', 'end"""  # outside', '', '    return 42  '].join("\n");
    fakeFetch({ "/api/source/sample": { body: { file: "sample.py", start_line: 3, code: source } } });
    renderWithApp(<CodeExcerpt name="sample" />);
    const region = await screen.findByRole("region", { name: /sample.py/ });
    expect(region.querySelector("code")?.textContent).toBe(source);
    expect(region.querySelector("img")).toBeNull();
    expect(within(region).getByText("# inside")).toHaveClass("source-string");
    expect(within(region).getByText("# outside")).toHaveClass("source-comment");
    expect(within(region).getByText("return")).toHaveClass("source-keyword");
    expect(within(region).getByText("42")).toHaveClass("source-number");
  });

  it("centres the newly selected source line inside its own pane", async () => {
    const source = "a\nb\nc";
    fakeFetch({
      "/api/source/sample": { body: { file: "first.py", start_line: 40, code: source } },
      "/api/source/loss": { body: { file: "second.py", start_line: 41, code: source } },
    });
    const rect = (top: number, height: number) => ({ top, height } as DOMRect);
    const bounds = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      return this.matches("[aria-current]") ? rect(300, 20) : rect(100, 100);
    });
    try {
      const { rerender, client } = renderWithApp(<CodeExcerpt name="sample" highlightLine={41} />);
      const first = await screen.findByRole("region", { name: /first.py/ });
      expect(first.querySelector("pre")?.scrollTop).toBe(160);
      rerender(<QueryClientProvider client={client}><CodeExcerpt name="loss" highlightLine={42} /></QueryClientProvider>);
      const second = await screen.findByRole("region", { name: /second.py/ });
      expect(second.querySelector("code [aria-current]")).toHaveTextContent("b");
      expect(second.querySelector("pre")?.scrollTop).toBe(160);
    } finally {
      bounds.mockRestore();
    }
  });

  it("lets the reader fold a standalone excerpt and reopens it when the walkthrough selects another line", async () => {
    fakeFetch({ "/api/source/sample": { body: { name: "sample", file: "sample.py", start_line: 2, code: "first\nsecond" } } });
    const { client, rerender } = renderWithApp(<CodeExcerpt name="sample" />);
    const summary = await screen.findByText(/read the sample code/i);
    expect(summary.closest("details")).toHaveAttribute("open");
    await userEvent.click(summary);
    expect(summary.closest("details")).not.toHaveAttribute("open");
    rerender(<QueryClientProvider client={client}><CodeExcerpt name="sample" highlightLine={3} /></QueryClientProvider>);
    const code = await screen.findByRole("region", { name: /sample.py/ });
    expect(code.querySelector("code [aria-current]")).toBeVisible();
    expect(code.querySelector("code [aria-current]")).toHaveTextContent("second");
  });

  it("uses the actual file lines when the server has omitted an internal excerpt boundary", async () => {
    fakeFetch({ "/api/source/bpe_encode": { body: {
      name: "bpe_encode", file: "bpe.py", start_line: 10, line_numbers: [10, 12], code: "before\nafter",
    } } });
    renderWithApp(<CodeExcerpt name="bpe_encode" highlightLine={12} />);
    const region = await screen.findByRole("region", { name: /bpe.py/ });
    expect(within(region).getByText(/line 12 marked/)).toBeVisible();
    expect(within(region).queryByText("11")).toBeNull();
    expect(region.querySelector("code [aria-current]")).toHaveTextContent("after");
    expect(region.querySelector("code")?.textContent).toBe("before\nafter");
  });

  it("shows the server's error when the excerpt is missing", async () => {
    fakeFetch({
      "/api/source/sample": { status: 404, body: { error: { code: "excerpt_not_found", message: "There is no excerpt called 'sample'.", hint: "Check the name." } } },
    });
    renderWithApp(<CodeExcerpt name="sample" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no excerpt called 'sample'.");
    expect(screen.queryByText("This is part of Model lab’s source.")).not.toBeInTheDocument();
  });
});

it("colours escaped quotes and continued Python strings across line endings without changing the source", async () => {
  const { SourceListing } = await import("./SourceCode");
  const source = ["text = 'start\\", "  # still a string'  # real comment", '', 'value = """a\\"""b', 'return # inside"""'].join("\r\n") + "\r\n";
  const { container } = renderWithApp(<SourceListing language="python" source={source} />);
  const code = container.querySelector("code")!;
  expect(code.textContent).toBe(source);
  expect([...code.querySelectorAll(".source-comment")].map(part => part.textContent?.trimEnd())).toEqual(["# real comment"]);
  expect(within(code).getByText(/return # inside/)).toHaveClass("source-string");
});
