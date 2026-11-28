/**
 * Light or dark. The page follows the system setting until the person picks one;
 * their pick is remembered in this browser and marked on <html> as `data-theme`,
 * which `tokens.css` reads.
 */

export type ThemeChoice = "system" | "light" | "dark";

export const THEME_CHOICES: ThemeChoice[] = ["system", "light", "dark"];

const STORAGE_KEY = "modellab.theme";

/** The remembered choice, or "system" if there is none (or storage is unavailable). */
export function storedTheme(): ThemeChoice {
  try {
    const value = localStorage.getItem(STORAGE_KEY);
    return value === "light" || value === "dark" ? value : "system";
  } catch {
    return "system";
  }
}

/** Show the page in `choice` and remember it. */
export function applyTheme(choice: ThemeChoice): void {
  const root = document.documentElement;
  if (choice === "system") root.removeAttribute("data-theme");
  else root.dataset.theme = choice;
  try {
    if (choice === "system") localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, choice);
  } catch {
    // Storage can be blocked; the choice then lasts until the page is reloaded.
  }
}
