import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { formatSigned, SignedBars } from "./SignedBars";

describe("SignedBars", () => {
  const items = [
    { key: "e", label: "Embeddings", value: 1.5, group: "Embeddings" },
    { key: "h", label: "Head 1", value: -0.75, group: "Layer 1", selectable: true, action: "Switch off layer 1, head 1" },
    { key: "m", label: "MLP", value: 3, group: "Layer 1", selectable: true, pressed: true, tag: "off", action: "Switch off layer 1 MLP" },
  ];

  it("writes every value with its sign, grouped, with a legend and the axis's ends", () => {
    render(<SignedBars items={items} label="Pushes" negativeName="Lowers" positiveName="Raises" />);
    expect(screen.getByRole("group", { name: "Pushes" })).toHaveTextContent("Lowers (below 0, to the left)");
    expect(screen.getByRole("list", { name: "Layer 1" })).toHaveTextContent("Head 1−0.75");
    expect(screen.getByRole("list", { name: "Embeddings" })).toHaveTextContent("+1.5");
    expect(screen.getByText("−3")).toBeInTheDocument();
  });

  it("makes selectable rows toggle buttons", async () => {
    const onSelect = vi.fn();
    render(<SignedBars items={items} label="Pushes" negativeName="Lowers" positiveName="Raises" action="explore.attribution.switch_off" onSelect={onSelect} />);
    expect(screen.getAllByRole("button", { name: /^Switch off/ })).toHaveLength(2);
    expect(screen.getByRole("button", { name: /^Switch off layer 1 MLP/ })).toHaveAccessibleDescription(/Marks the head or MLP of the bar you press/);
    const mlp = screen.getByRole("button", { name: /Switch off layer 1 MLP/ });
    expect(mlp).toHaveAttribute("aria-pressed", "true");
    expect(mlp).toHaveTextContent("off");
    await userEvent.click(screen.getByRole("button", { name: /Switch off layer 1, head 1/ }));
    expect(onSelect).toHaveBeenCalledWith(1);
  });

  it("formats signs with a true minus", () => {
    expect(formatSigned(0.5)).toBe("+0.5");
    expect(formatSigned(-2)).toBe("−2");
    expect(formatSigned(0)).toBe("0");
  });

  it("sizes the axis's columns in the rows' own font, so its ticks stand over the bars' track", () => {
    // The columns are in ch, which is the width of the element's own "0": an axis row in smaller
    // type had narrower columns than the rows under it, and its ticks missed the track.
    const css = readFileSync("src/components/SignedBars.css", "utf8");
    const block = (selector: string) => css.match(new RegExp(`\\n${selector.replaceAll(".", "\\.")} \\{([^}]*)\\}`))?.[1] ?? "";
    expect(block(".signed-bars__axis")).not.toMatch(/font-(size|family)/);
    expect(block(".signed-bars__ticks")).toMatch(/font-size: var\(--text-xs\)/);
    // A screen's own cap on its list items' width (`.intervene :where(p, li)`) would leave the rows
    // narrower than the axis above them.
    expect(block(".signed-bars .signed-bars__item")).toMatch(/max-inline-size: none;/);
    // The track is at least wide enough for the ticks' two ends and the 0 between them, so at a
    // large text size they do not run together ("−0.3190+0.319").
    expect(block(".signed-bars__row")).toMatch(/grid-template-columns: minmax\(8ch, 16ch\) minmax\(max\(5rem, 18ch\), 1fr\) 8ch;/);
    expect(block(".signed-bars__ticks")).toMatch(/column-gap: var\(--space-2\);/);
  });
});
