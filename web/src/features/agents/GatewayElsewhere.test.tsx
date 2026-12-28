import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import { GatewayElsewhere, IDEAS } from "./GatewayElsewhere";
import { PRODUCTS, READ, SOURCES } from "./gatewaySources";

const draw = (sources = SOURCES) => render(<MemoryRouter><GatewayElsewhere sources={sources} /></MemoryRouter>);

it("every source is verified, dated, on its product's own documentation, and belongs to a row", () => {
  const ids = new Set<string>();
  for (const s of SOURCES) {
    expect(ids.has(s.id)).toBe(false);
    ids.add(s.id);
    expect(s.verified).toBe(true);
    expect(s.read).toBe(READ);
    expect(s.href).toMatch(s.product === "cloudflare" ? /^https:\/\/developers\.cloudflare\.com\/ai-gateway\// : /^https:\/\/docs\.litellm\.ai\/docs\//);
    expect(IDEAS.map(i => i.id)).toContain(s.idea);
    expect(s.quote.trim()).toBe(s.quote);
  }
});

it("shows each verified quotation with its page and date, and says so where a product's pages are silent", () => {
  draw();
  const table = screen.getByRole("table", { name: /^One row per idea/ });
  expect(within(table).getAllByRole("columnheader").map(h => h.textContent)).toEqual(
    ["Idea", "This lab (what the code does)", `${PRODUCTS.cloudflare}, quoted`, `${PRODUCTS.litellm}, quoted`]);
  for (const s of SOURCES) {
    const quoted = within(table).getByText(`“${s.quote}”`, { exact: false });
    expect(within(quoted).getByRole("link", { name: s.label })).toHaveAttribute("href", s.href);
    expect(quoted).toHaveTextContent(`read ${READ}`);
  }
  // LiteLLM's pages read say nothing quoted about its request log.
  const log = within(table).getByRole("rowheader", { name: "Request log" }).closest("tr")!;
  expect(within(log).getAllByRole("cell")[2]).toHaveTextContent("Not stated in the pages read.");
});

it("never shows a quotation that has not been checked word for word", () => {
  draw(SOURCES.map(s => ({ ...s, verified: false })));
  for (const s of SOURCES) expect(screen.queryByText(s.quote, { exact: false })).toBeNull();
  expect(screen.queryByRole("link")).toBeNull();
  expect(screen.getByText(/No product’s page has been checked word for word yet/)).toBeVisible();
  expect(screen.getAllByRole("columnheader")).toHaveLength(2);
});
