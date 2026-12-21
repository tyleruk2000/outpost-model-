import { expect, test } from "@playwright/test";

/*
 * Use a model from the Hub, step 2 (`/hub-model/code`): the card map and the example a line
 * at a time, in a real browser. The step is authored text over pinned excerpts, so it needs
 * no model files: opening it reads only `GET /api/hub-lesson`, and nothing leaves the lab.
 */
for (const theme of ["light", "dark"] as const) {
  test(`reads the Hub lesson's code a line at a time by keyboard at 390 and 1440 px in ${theme} theme`, async ({ context, page, baseURL }, info) => {
    const lessonReads: string[] = [];
    const errors: string[] = [];
    const origin = new URL(baseURL!).origin;
    await context.route("**/*", route => {
      const url = new URL(route.request().url());
      if (url.origin === origin) {
        if (url.pathname.startsWith("/api/hub-lesson")) lessonReads.push(`${route.request().method()} ${url.pathname}`);
        return route.fallback();
      }
      errors.push(`Request outside the lab: ${url.href}`);
      return route.abort("blockedbyclient");
    });
    await context.routeWebSocket(url => url.origin !== origin, socket => {
      errors.push(`Socket outside the lab: ${socket.url()}`);
      return socket.close();
    });
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.addInitScript(choice => localStorage.setItem("modellab.theme", choice), theme);

    await page.goto("/hub-model/code");
    const main = page.getByRole("main");
    await expect(main.getByRole("heading", { name: "Read the code", level: 2 })).toBeVisible();
    const map = main.getByRole("region", { name: "SAM 3’s card: which block to read" });
    await expect(map).toContainText("a record of the page on that date, not the live page");
    await expect(map.getByRole("listitem", { name: "Text-Only Prompts" })).toContainText("Read this one");
    const example = main.getByRole("region", { name: "The example, line by line" });
    const clipseg = example.getByRole("button", { name: "CLIPSeg: run in the lab" });
    await expect(clipseg).toHaveAttribute("aria-pressed", "true");

    // Tab from the switch reaches the code; its focus ring shows.
    await clipseg.focus();
    const code = example.getByRole("listbox", { name: /CLIPSeg’s example/ });
    for (let press = 0; press < 6 && !(await code.evaluate(node => node === document.activeElement)); press++) {
      await page.keyboard.press("Tab");
    }
    await expect(code).toBeFocused();
    expect(await code.evaluate(node => node.matches(":focus-visible"))).toBe(true);

    // The arrow keys choose a line; the explanation follows and the focus stays on the code.
    const panel = example.getByRole("region", { name: /^Explanation of line/ });
    await expect(panel).toHaveAccessibleName("Explanation of line 1251");
    await page.keyboard.press("ArrowDown");
    await page.keyboard.press("ArrowDown");
    await expect(code.getByRole("option", { name: /^Line 1253:/ })).toHaveAttribute("aria-selected", "true");
    await expect(panel).toHaveAccessibleName("Explanation of line 1253");
    await expect(example.getByRole("status")).toContainText("Line 1253. Why it is there:");
    await expect(code).toBeFocused();
    await page.keyboard.press("End");
    await expect(panel).toHaveAccessibleName("Explanation of line 1269");
    await expect(panel).toContainText("What this shows");
    await page.keyboard.press("Home");
    await expect(panel).toHaveAccessibleName("Explanation of line 1251");

    // At 390 px the explanation sits below the code, and long lines scroll inside the code's
    // own box, by keyboard too, never the page.
    const codeBox = (await code.boundingBox())!;
    const panelBox = (await panel.boundingBox())!;
    expect(panelBox.y).toBeGreaterThanOrEqual(codeBox.y + codeBox.height);
    expect(await code.evaluate(node => node.scrollWidth > node.clientWidth)).toBe(true);
    await page.keyboard.press("ArrowRight");
    await page.keyboard.press("ArrowRight");
    await expect.poll(() => code.evaluate(node => node.scrollLeft)).toBeGreaterThan(0);
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.screenshot({ path: info.outputPath(`hub-code-390-${theme}.png`), fullPage: true });

    // The switch to SAM 3's example: marked not run, with its reasons, and no shapes.
    const sam3 = example.getByRole("button", { name: "SAM 3: not run in the lab" });
    await sam3.focus();
    await page.keyboard.press("Enter");
    await expect(sam3).toHaveAttribute("aria-pressed", "true");
    await expect(clipseg).toHaveAttribute("aria-pressed", "false");
    await expect(sam3).toBeFocused();
    const notRun = example.getByRole("note", { name: "Not run in the lab" });
    await expect(notRun).toContainText("Meta approves each person’s access by hand");
    await expect(notRun).toContainText("transformers 5.0.0 or later");
    await expect(notRun).toContainText("3.44 GB");
    const samCode = example.getByRole("listbox", { name: /SAM 3’s example.*not run in the lab/ });
    await samCode.focus();
    await page.keyboard.press("End");
    await expect(panel).toHaveAccessibleName("Explanation of lines 74 to 77");
    await expect(panel).toContainText("Not run in the lab: shapes are not shown because the lab has not run it.");
    await expect(panel).not.toContainText(/from your run/i);
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
    await page.screenshot({ path: info.outputPath(`hub-code-390-${theme}-sam3.png`), fullPage: true });

    // At 1440 px the explanation sits beside the code.
    await page.setViewportSize({ width: 1440, height: 1000 });
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1440);
    const wideCode = (await samCode.boundingBox())!;
    const widePanel = (await panel.boundingBox())!;
    expect(widePanel.x).toBeGreaterThanOrEqual(wideCode.x + wideCode.width);
    await page.screenshot({ path: info.outputPath(`hub-code-1440-${theme}-sam3.png`), fullPage: true });
    await clipseg.click();
    await expect(example.getByRole("region", { name: "What the lab’s run changes from the example" })).toBeVisible();
    await page.screenshot({ path: info.outputPath(`hub-code-1440-${theme}.png`), fullPage: true });

    expect(lessonReads).toEqual(["GET /api/hub-lesson"]);
    expect(errors).toEqual([]);
  });
}
