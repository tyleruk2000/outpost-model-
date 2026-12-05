import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router";
import { expect, it } from "vitest";
import { GuideMarkdown } from "./GuideMarkdown";
import { expectEveryControlExplained } from "../../test/explained";

function show(text: string, sourcePath = "docs/concepts/tokens.md") {
  return render(<MemoryRouter><GuideMarkdown text={text} sourcePath={sourcePath} /></MemoryRouter>);
}

it("uses stable GitHub anchors for repeated and formatted headings", () => {
  show("## A *step*\n\n## A step\n\n## A step-1\n\n\nSetext heading\n--------------");
  for (const [name, id] of [
    ["A step", "a-step"], ["A step", "a-step-1"], ["A step-1", "a-step-1-1"], ["Setext heading", "setext-heading"],
  ]) {
    expect(screen.getAllByRole("heading", { name }).some(el => el.id === id)).toBe(true);
  }
});

it("renders GitHub-flavoured tables, task lists, footnotes and nested lists", () => {
  show("| A | B |\n|---|---|\n| ~first~ | second |\n\n- [x] Done\n  - Child\n\nText[^n].\n\n[^n]: Footnote.");
  expect(within(screen.getByRole("table")).getByText("first").tagName).toBe("DEL");
  expect(screen.getByRole("checkbox")).toBeChecked();
  expect(screen.getByText("Child").closest("li")?.parentElement?.parentElement?.tagName).toBe("LI");
  expect(screen.getByRole("link", { name: "1" })).toHaveAttribute("href", "#user-content-fn-n");
});

it("links to guide sections, known source lines, and lab screens", () => {
  show("[Context](context.md#see-it) [Source](../../server/modellab/model/gpt.py#L10-L12) [Here](#see-it) [Train](http://127.0.0.1:8321/train?mode=learn)");
  expect(screen.getByRole("link", { name: "Context" })).toHaveAttribute("href", "/guides/concepts-context#see-it");
  expect(screen.getByRole("link", { name: "Source" })).toHaveAttribute("href", "/guides/source/server/modellab/model/gpt.py#L10-L12");
  expect(screen.getByRole("link", { name: "Here" })).toHaveAttribute("href", "/guides/concepts-tokens#see-it");
  expect(screen.getByRole("link", { name: "Train" })).toHaveAttribute("href", "/train?mode=learn");
});

it("uses SPA navigation for nested screens and keeps their query and fragment", () => {
  function Location() {
    const { pathname, search, hash } = useLocation();
    return <output>{pathname}{search}{hash}</output>;
  }
  render(<MemoryRouter initialEntries={["/guides/readme"]}>
    <GuideMarkdown sourcePath="README.md" text={
      "[Compare](http://127.0.0.1:8321/runs/compare?run=one#numbers) [Experiment](/train/experiments) " +
      "[One step](/runs/abcdef012345/one-step) [Unknown](/runs/abcdef012345/unknown)"
    } />
    <Location />
  </MemoryRouter>);
  expect(screen.getByRole("link", { name: "Experiment" })).toHaveAttribute("href", "/train/experiments");
  expect(screen.getByRole("link", { name: "One step" })).toHaveAttribute("href", "/runs/abcdef012345/one-step");
  expect(screen.queryByRole("link", { name: "Unknown" })).toBeNull();
  fireEvent.click(screen.getByRole("link", { name: "Compare" }));
  expect(screen.getByRole("status")).toHaveTextContent("/runs/compare?run=one#numbers");
});

it("opens readable API addresses on the current origin by ordinary link navigation", () => {
  show("[System](/api/system?show=all#details) [Models](http://127.0.0.1:8321/v1/models) " +
    "[Completion](/v1/chat/completions) [Unknown](/api/unlisted) [Traversal](/api/%2e%2e/v1/models)");
  const system = screen.getByRole("link", { name: "System" });
  expect(system).toHaveAttribute("href", "/api/system?show=all#details");
  expect(screen.getByRole("link", { name: "Models" })).toHaveAttribute("href", "/v1/models");
  expect(screen.queryByRole("link", { name: "Completion" })).toBeNull();
  expect(screen.getByText(/use a POST command/i)).toBeVisible();
  expect(screen.queryByRole("link", { name: "Unknown" })).toBeNull();
  expect(screen.queryByRole("link", { name: "Traversal" })).toBeNull();
  const willNavigate = (event: Event) => {
    expect(event.defaultPrevented).toBe(false);
    event.preventDefault();
  };
  document.addEventListener("click", willNavigate, { once: true });
  fireEvent.click(system);
});

it.each([
  "/api/settings/chat/models",
  "/api/datasets/abcdef012345/sample?split=train",
  "/api/runs/abcdef012345/neurons/layer",
])("links to the readable endpoint %s", path => {
  show(`[Read it](${path})`);
  expect(screen.getByRole("link", { name: "Read it" })).toHaveAttribute("href", path);
});

it("only loads known local images and explains missing assets", () => {
  show("![Known](../screenshots/train.png) ![Away](https://example.test/image.png) ![Missing](missing.png)");
  expect(screen.getByRole("img", { name: "Known" })).toHaveAttribute("src", expect.stringContaining("train"));
  expect(screen.queryByRole("img", { name: "Away" })).toBeNull();
  expect(screen.getByText(/Image unavailable.*Away/)).toBeVisible();
  expect(screen.getByText(/Image unavailable.*Missing/)).toBeVisible();
});

it("filters HTML, unsafe URLs and encoded path traversal", () => {
  const { container } = show([
    "<img src=\"https://example.test/no.png\" onerror=\"alert(1)\">",
    "",
    "[Unsafe](javascript:alert%281%29) [Encoded](%2e%2e/glossary.md) [Double encoded](%252e%252e/glossary.md)",
    "[Outside](../../../../LICENSE) [Protocol relative](//example.test/a) [Unknown](../../server/modellab/config.py)",
    "[External](https://example.test/page)",
  ].join("\n"));
  expect(container.querySelector("img, script")).toBeNull();
  expect(screen.getAllByRole("link").map(link => link.getAttribute("href"))).toEqual(["https://example.test/page"]);
  expect(screen.getByText("Unsafe")).toBeVisible();
});

it("links the first prose occurrence of a glossary entry while preserving author links and code", () => {
  show("## Attention\n\n`attention` and [attention](https://example.test/page) stay as written.\n\n**Attention** is compared with attention later.");
  const links = screen.getAllByRole("link", { name: /attention/i });
  expect(links.map(link => link.getAttribute("href"))).toEqual([
    "https://example.test/page",
    "/guides/glossary#attention",
  ]);
  expect(screen.getByRole("heading", { name: "Attention" }).querySelector("a")).toBeNull();
});

it("copies the contents of a fence and preserves the indentation", async () => {
  const user = userEvent.setup();
  show("```python\nif ready:\n    print('yes')\n```");
  expectEveryControlExplained();
  await user.click(screen.getByRole("button", { name: "Copy code" }));
  expect(await navigator.clipboard.readText()).toBe("if ready:\n    print('yes')");
  expect(screen.getByRole("status")).toHaveTextContent("Copied");
});

it("explains that a diagram containing an external asset cannot be displayed", () => {
  show("```mermaid\nflowchart LR\nA@{ img: \"https://example.test/image.png\" }\n```");
  expect(screen.getByText("Diagram unavailable")).toBeVisible();
  expect(screen.getByText("Diagram source")).toBeVisible();
  expect(document.querySelector("img, svg, iframe")).toBeNull();
});

it("keeps a short command visible and lets the reader open a longer highlighted example", async () => {
  const user = userEvent.setup();
  const source = Array.from({ length: 14 }, (_, i) => `value = ${i}`).join("\n");
  const fence = "```";
  const { container } = show(`${fence}sh\ngit status\n${fence}\n\n${fence}python\n${source}\n${fence}`);
  expect(screen.getByText("git")).toBeVisible();
  const summary = screen.getByText(/Python code · 14 lines/i);
  expect(summary.closest("details")).not.toHaveAttribute("open");
  await user.click(summary);
  expect(summary.closest("details")).toHaveAttribute("open");
  expect(container.querySelector("details pre code")?.textContent).toBe(source);
  expect(container.querySelector("details .source-number")).toBeVisible();
  await user.click(within(summary.closest("details")!).getByRole("button", { name: "Copy code" }));
  expect(await navigator.clipboard.readText()).toBe(source);
});
