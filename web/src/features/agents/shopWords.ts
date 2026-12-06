/** The simulated shop's state in words, for the Browser agent tab and the courses. */
import type { Overview } from "./api";

export const pounds = (pence: number) => `${(pence / 100).toFixed(2)} pounds`;

export const itemsWords = (items: Record<string, number>, names: Record<string, string>) =>
  Object.entries(items).map(([p, n]) => `${n} × ${names[p] ?? p}`).join(", ") || "nothing";

/** Product names as the shop's pages show them, read from the authored site map. */
export function productNames(overview: Overview): Record<string, string> {
  const names: Record<string, string> = {};
  for (const page of overview.browser.site) {
    const m = /^\/product\/([a-z-]+)$/.exec(page.address);
    if (m && m[1] !== "tomato-old") names[m[1]!] = page.title.split(" · ")[0]!;
  }
  return names;
}
