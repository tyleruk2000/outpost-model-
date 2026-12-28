/**
 * The same idea elsewhere: the quotations in safetySources.ts, each read from its public page
 * on 28 December 2026 and found there word for word. This test reads no page; it checks each
 * quotation is kept with its address and date, belongs to a row, and is shown only once verified.
 */
import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { expect, it } from "vitest";
import { IDEAS, SafetyElsewhere } from "./SafetyElsewhere";
import { READ, SOURCES } from "./safetySources";

const draw = (sources = SOURCES) => render(<MemoryRouter><SafetyElsewhere sources={sources} /></MemoryRouter>);

it("every source is verified, dated, on an https address, trimmed, and belongs to a row", () => {
  const ids = new Set<string>();
  for (const s of SOURCES) {
    expect(ids.has(s.id)).toBe(false);
    ids.add(s.id);
    expect(s.verified).toBe(true);
    expect(s.read).toBe(READ);
    expect(READ).toBe("28 December 2026");
    expect(s.href).toMatch(/^https:\/\/[a-z0-9.-]+\.[a-z]+\//);
    expect(IDEAS.map(i => i.id)).toContain(s.idea);
    expect(s.quote.trim()).toBe(s.quote);
    expect(s.quote.length).toBeGreaterThan(20);
  }
  // Every row has at least one quotation.
  for (const idea of IDEAS) expect(SOURCES.some(s => s.idea === idea.id), idea.id).toBe(true);
});

it("shows each verified quotation with its page and date", () => {
  draw();
  const table = screen.getByRole("list", { name: /^One entry per idea/ });
  expect(within(table).getAllByRole("listitem")).toHaveLength(IDEAS.length);
  for (const s of SOURCES) {
    const quoted = within(table).getByText(`“${s.quote}”`, { exact: false });
    expect(within(quoted).getByRole("link", { name: s.label })).toHaveAttribute("href", s.href);
    expect(quoted).toHaveTextContent(`read ${READ}`);
  }
});

it("never shows a quotation that has not been checked word for word", () => {
  draw(SOURCES.map(s => ({ ...s, verified: false })));
  for (const s of SOURCES) expect(screen.queryByText(s.quote, { exact: false })).toBeNull();
  expect(screen.queryByRole("list")).toBeNull();
  expect(screen.getByText(/No page has been checked word for word yet/)).toBeVisible();
});
