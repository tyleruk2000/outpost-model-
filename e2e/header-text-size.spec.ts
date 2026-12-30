import { expect, type Page, test } from "@playwright/test";
import { noPageOverflow } from "./helpers/layout";
import { WIDER } from "./widen-text";

// The reader's text at twice its size (the root font size doubled), alone and with the
// suite's wider text (e2e/widen-text.ts): at 390 px the shell's header keeps within the
// window on every page, in both themes, with the theme's help shut and open, and the theme
// switch still works by keyboard. With wider text at twice the size the theme's "?" was
// squeezed past the right edge on every page, and the opened help became a column a few
// characters wide beside it, reaching past the edge even without the wider text (lab-clq).

const pages = ["/", "/datasets", "/runs", "/guides", "/agents"];
const sizes = {
  "twice the text size": "html { font-size: 200% !important; }",
  "wider text at twice the size": `${WIDER}\nhtml { font-size: 200% !important; }`,
};

/**
 * Everything drawn in the header lies within the window. Only the header: in the whole suite
 * this runs after specs that leave records behind, and how those records' lists fit at this
 * size is their screens' business. The whole page is checked once, on the guides (whose
 * content is the same in every run).
 */
async function headerWithinWindow(page: Page, label: string) {
  await expect.poll(() => page.getByRole("banner").evaluate(header => [...header.querySelectorAll("*")]
    .filter(element => element.getClientRects().length > 0)
    .map(element => ({ element, box: element.getBoundingClientRect() }))
    .filter(({ box }) => box.width > 0 && (box.left < -0.5 || box.right > 390.5))
    .map(({ element, box }) => `${element.tagName.toLowerCase()}.${String(element.className).trim().split(/\s+/).join(".")} [${Math.round(box.left)}..${Math.round(box.right)}]`)),
  { message: `${label}: the header's parts reaching past the window` }).toEqual([]);
}

// A read still in flight when a test ends is released whether the test passed or failed.
test.afterEach(async ({ page }) => { await page.unrouteAll({ behavior: "ignoreErrors" }); });

test("the header keeps within 390 px at twice the text size, on every page and in both themes", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const theme of ["light", "dark"] as const) {
    await page.goto("/");
    await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
    for (const path of pages) {
      for (const [size, css] of Object.entries(sizes)) {
        await page.goto(path);
        await expect(page.getByRole("main")).toBeVisible();
        await page.addStyleTag({ content: css });
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        await headerWithinWindow(page, `${path}, ${theme}, ${size}`);
        if (path === "/guides") await noPageOverflow(page, 390, `${path}, ${theme}, ${size}`);
      }
    }
  }
});

test("the theme switch and its help work by keyboard at twice the text size at 390 px", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.evaluate(() => localStorage.setItem("modellab.theme", "light"));
  for (const [size, css] of Object.entries(sizes)) {
    await page.goto("/guides");
    await page.addStyleTag({ content: css });
    const theme = page.getByRole("group", { name: "Theme" });
    const dark = theme.getByRole("button", { name: "Dark", exact: true });
    await dark.focus();
    await page.keyboard.press("Enter");
    await expect(dark).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
    await page.keyboard.press("Shift+Tab");
    const light = theme.getByRole("button", { name: "Light", exact: true });
    await expect(light).toBeFocused();
    await page.keyboard.press("Space");
    await expect(light).toHaveAttribute("aria-pressed", "true");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
    // The theme's "?" is the next stop after the switch; Enter opens its help, which fits.
    await dark.focus();
    await page.keyboard.press("Tab");
    const help = page.getByRole("banner").locator(".theme-control .context-help__button");
    await expect(help).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(help).toHaveAttribute("aria-expanded", "true");
    // The panel itself (the short line is always in the page, hidden from sight).
    await expect(page.getByRole("banner").getByRole("region", { name: "About Theme" })).toBeVisible();
    await headerWithinWindow(page, `the theme's help open, ${size}`);
    await noPageOverflow(page, 390, `the theme's help open, ${size}`);
    await page.keyboard.press("Enter");
    await expect(help).toHaveAttribute("aria-expanded", "false");
  }
});

// The computer's name is the host's own (`socket.gethostname()`), so its length depends on
// the machine. A long one, with spaces and with none, at 390 px and twice the text size: the
// opened Device fold keeps it within the window, wrapped onto more lines rather than cut short
// (a cut name could be read whole only by hovering over its title, which a keyboard or touch
// cannot do). With wider text at twice the size the name reached 411 px: its limit, 16rem, is
// 512 px at that size (lab-2qa).
const longNames = {
  "with spaces": "The long computer in the back room by the window",
  "with no spaces": `modellab-${"w".repeat(54)}`,
};

test("the Device fold keeps a long computer name within 390 px at twice the text size, shown whole", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [kind, machine] of Object.entries(longNames)) {
    await page.unrouteAll({ behavior: "ignoreErrors" });
    await page.route("**/api/system", async route => {
      const real = await (await route.fetch()).json();
      await route.fulfill({ json: { ...real, machine } });
    });
    for (const theme of ["light", "dark"] as const) {
      await page.goto("/");
      await page.evaluate(choice => localStorage.setItem("modellab.theme", choice), theme);
      for (const [size, css] of Object.entries(sizes)) {
        await page.goto("/guides");
        await expect(page.getByRole("main")).toBeVisible();
        await page.addStyleTag({ content: css });
        await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
        const label = `a name ${kind}, ${theme}, ${size}`;
        // The fold opens by keyboard, as before, and shuts again.
        const device = page.getByRole("button", { name: "Computer and device", exact: true });
        await device.focus();
        await page.keyboard.press("Enter");
        await expect(device).toHaveAttribute("aria-expanded", "true");
        const name = page.getByRole("banner").locator(".machine-name");
        await expect(name).toBeVisible();
        await expect(name).toHaveText(machine);
        await expect(name).toHaveAttribute("title", machine);
        // Shown whole: none of it is hidden by the name's overflow.
        await expect.poll(() => name.evaluate(element => element.scrollWidth - element.clientWidth),
          { message: `${label}: the name cut short` }).toBeLessThanOrEqual(0);
        await headerWithinWindow(page, label);
        await noPageOverflow(page, 390, label);
        await page.keyboard.press("Enter");
        await expect(device).toHaveAttribute("aria-expanded", "false");
        await expect(device).toBeFocused();
      }
    }
  }
});
