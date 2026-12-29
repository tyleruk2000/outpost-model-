/**
 * The outside work section 9 cites (`outsideSources.json`, read on 29 December 2026). This test
 * reads no page: it checks every source keeps its title, year, where, the part read and the
 * date, supports a listed claim, and that every claim has a source.
 */
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { OutsideSources } from "./OutsideSources";
import { citation, citedFor, CLAIMS, READ, SOURCES } from "./sourceList";

describe("outside work (section 9)", () => {
  it("every source has authors, a title, a year, where, the part read and the date, and supports a claim", () => {
    expect(READ).toBe("29 December 2026");
    const ids = new Set<string>();
    for (const s of SOURCES) {
      expect(ids.has(s.id), s.id).toBe(false);
      ids.add(s.id);
      for (const field of [s.authors, s.title, s.where, s.part, s.says]) {
        expect(field.trim(), s.id).toBe(field);
        expect(field.length, s.id).toBeGreaterThan(3);
      }
      expect(Number.isInteger(s.year) && s.year >= 1990 && s.year <= 2026, s.id).toBe(true);
      expect(s.read, s.id).toBe(READ);
      expect(s.address, s.id).toMatch(/^https:\/\/arxiv\.org\/abs\/\d{4}\.\d{5}$/);
      expect(s.where, s.id).toContain(s.address.split("/").pop()!);
      expect(s.claims.length, s.id).toBeGreaterThan(0);
      for (const claim of s.claims) expect(CLAIMS.map(c => c.id), s.id).toContain(claim);
      // At most short phrases are quoted.
      for (const quoted of s.says.match(/“[^”]*”/g) ?? []) expect(quoted.split(" ").length, s.id).toBeLessThanOrEqual(6);
    }
    for (const claim of CLAIMS) expect(SOURCES.some(s => s.claims.includes(claim.id)), claim.id).toBe(true);
  });

  it("shows each source with its link, citation, what it says and what it is cited for", () => {
    render(<OutsideSources />);
    const list = screen.getByRole("list", { name: "Outside work this lesson cites" });
    const items = within(list).getAllByRole("listitem");
    expect(items).toHaveLength(SOURCES.length);
    SOURCES.forEach((s, i) => {
      const link = within(items[i]!).getByRole("link", { name: s.title });
      expect(link).toHaveAttribute("href", s.address);
      expect(link).toHaveAttribute("target", "_blank");
      expect(link).toHaveAttribute("rel", "noopener noreferrer");
      expect(link).toHaveAccessibleDescription("Opens the paper’s page on arXiv in a new tab, outside the lab.");
      expect(items[i]).toHaveTextContent(citation(s));
      expect(items[i]).toHaveTextContent(s.says);
      expect(items[i]).toHaveTextContent(citedFor(s));
    });
    expect(citedFor(SOURCES.find(s => s.id === "meng2022")!)).toBe(
      "Cited here for what activation patching is, and where the method comes from; a clean run, a corrupted run and a run of the corrupted prompt with one vector restored, on prompts of the same length.");
  });

  it("says in words that each title opens arXiv in a new tab and that the lab opens none itself", () => {
    render(<OutsideSources />);
    expect(screen.getByText(/Each title opens the paper’s page on arXiv in a new tab; the lab opens none of these addresses itself\./)).toBeVisible();
  });

  it("names no mechanism of the lab's models outside a cited title", () => {
    const { container } = render(<OutsideSources />);
    let text = container.textContent ?? "";
    for (const s of SOURCES) text = text.replaceAll(s.title, "");
    expect(text).not.toMatch(/circuit|induction|previous-token|the model (knows|thinks)/i);
  });

  it("says so when no source has been read", () => {
    render(<OutsideSources sources={[]} />);
    expect(screen.queryByRole("list")).toBeNull();
    expect(screen.getByText(/No outside source has been read for this lesson yet/)).toBeVisible();
  });
});
