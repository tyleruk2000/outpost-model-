import { beforeEach, describe, expect, it } from "vitest";
import { applyTheme, storedTheme } from "./theme";

describe("theme", () => {
  beforeEach(() => {
    localStorage.clear();
    document.documentElement.removeAttribute("data-theme");
  });

  it("follows the system until one is chosen", () => {
    expect(storedTheme()).toBe("system");
    applyTheme("system");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
  });

  it("remembers a chosen theme and marks the page with it", () => {
    applyTheme("dark");
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(storedTheme()).toBe("dark");
    applyTheme("system");
    expect(document.documentElement.hasAttribute("data-theme")).toBe(false);
    expect(storedTheme()).toBe("system");
  });

  it("ignores a stored value it does not know", () => {
    localStorage.setItem("modellab.theme", "sepia");
    expect(storedTheme()).toBe("system");
  });
});
