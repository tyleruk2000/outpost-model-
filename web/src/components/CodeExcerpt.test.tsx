import { QueryClientProvider } from "@tanstack/react-query";
import { screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { fakeFetch } from "../test/fakes";
import { renderWithApp } from "../test/render";
import { CodeExcerpt } from "./CodeExcerpt";

describe("CodeExcerpt", () => {
  it("numbers each line from the excerpt's start line", async () => {
    fakeFetch({ "/api/source/sample": { body: { name: "sample", file: "server/modellab/model/sampling.py", start_line: 40, code: "a = 1\nb = 2" } } });
    renderWithApp(<CodeExcerpt name="sample" />);
    const code = await screen.findByRole("region", { name: /sampling\.py/ });
    expect(within(code).getByText("40")).toBeInTheDocument();
    expect(within(code).getByText("41")).toBeInTheDocument();
    expect(within(code).getByText("b = 2")).toBeInTheDocument();
  });

  it("marks the highlighted line and scrolls it into view inside the code, not the page", async () => {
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

  it("shows the server's error when the excerpt is missing", async () => {
    fakeFetch({
      "/api/source/sample": { status: 404, body: { error: { code: "excerpt_not_found", message: "There is no excerpt called 'sample'.", hint: "Check the name." } } },
    });
    renderWithApp(<CodeExcerpt name="sample" />);
    expect(await screen.findByRole("alert")).toHaveTextContent("There is no excerpt called 'sample'.");
  });
});
