import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { catalogueFixture } from "./architectureFixtures";
import { ArchitectureMap } from "./ArchitectureMap";
import { buildArchitecture } from "./architectureModel";

// jsdom has no layout: give the map's content and its frame the widths a browser would.
function layout(content: number, frame: number) {
  vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockImplementation(function (this: HTMLElement) {
    return this.classList.contains("architecture-map__flow") ? content : 0;
  });
  vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(200);
  // Nor scrolling, which "Fit map" also does.
  Object.defineProperty(HTMLElement.prototype, "scrollTo", { configurable: true, value: () => {} });
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockImplementation(function (this: HTMLElement) {
    return this.classList.contains("architecture-map__viewport") ? frame : 0;
  });
}

afterEach(() => {
  vi.restoreAllMocks();
  Reflect.deleteProperty(HTMLElement.prototype, "scrollTo");
});

function renderMap() {
  render(<ArchitectureMap model={buildArchitecture(catalogueFixture())} onSelect={() => {}} />);
  return screen.getByLabelText("Map zoom");
}

it("fits a map a little wider than its frame, as when the system font is wider", () => {
  layout(1184, 1140);
  expect(renderMap()).toHaveTextContent("96%");
});

it("keeps a map that would need much more shrinking at 100%, to scroll in its frame", () => {
  layout(1184, 340);
  expect(renderMap()).toHaveTextContent("100%");
});

it("zooms from the fitted size once the person zooms", async () => {
  const user = userEvent.setup();
  layout(1184, 1140);
  const zoom = renderMap();
  await user.click(screen.getByRole("button", { name: "Zoom in" }));
  expect(zoom).toHaveTextContent("120%");
  await user.click(screen.getByRole("button", { name: "Fit map" }));
  expect(zoom).toHaveTextContent("96%");
});
