import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TableScroll } from "./TableScroll";

/** jsdom lays nothing out: give every element these widths. */
function widths(scrollWidth: number, clientWidth: number) {
  vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockReturnValue(scrollWidth);
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(clientWidth);
}

const table = (
  <table>
    <caption>Training runs</caption>
    <tbody>
      <tr>
        <td>a</td>
      </tr>
    </tbody>
  </table>
);

describe("TableScroll", () => {
  afterEach(() => vi.restoreAllMocks());

  it("is a region named by its label", () => {
    render(<TableScroll label="Training runs">{table}</TableScroll>);
    expect(screen.getByRole("region", { name: "Training runs" })).toContainElement(screen.getByRole("table"));
  });

  it("can be focused to scroll it while the table is wider than the box", () => {
    widths(900, 390);
    render(<TableScroll label="Training runs">{table}</TableScroll>);
    const region = screen.getByRole("region", { name: "Training runs" });
    expect(region).toHaveAttribute("tabindex", "0");
    region.focus();
    expect(region).toHaveFocus();
  });

  it("is not a tab stop while the table fits", () => {
    widths(390, 390);
    render(<TableScroll label="Training runs">{table}</TableScroll>);
    expect(screen.getByRole("region", { name: "Training runs" })).not.toHaveAttribute("tabindex");
  });
});
