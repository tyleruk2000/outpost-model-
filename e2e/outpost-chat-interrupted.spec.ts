import { expect, test, type Locator } from "@playwright/test";
import { seedLeftRunning } from "./outpost-chat-fixture";
import { noPageOverflow } from "./helpers/layout";

/**
 * A comparison saved as "running" with no run behind it, as a closed or killed lab leaves it
 * (lab-xyv), on the real server: it reads as interrupted, keeps the reply that was saved, stops
 * asking for progress and can be deleted, by keyboard. No Ollama process is started. (The
 * start-up sweep that saves such a record as interrupted runs before this server serves; the
 * record here is written while it runs, so this is the reading of it.)
 */
const layouts = [[1440, "light", "1".repeat(32), "2".repeat(32)], [390, "dark", "3".repeat(32), "4".repeat(32)]] as const;
for (const [width, theme, setId, runId] of layouts) {
  test(`a comparison left running reads as interrupted at ${width}px in ${theme}`, async ({ page, context, baseURL }) => {
    seedLeftRunning(setId, runId);
    const origin = new URL(baseURL!).origin;
    const problems: string[] = [];
    page.on("pageerror", error => problems.push(error.message));
    page.on("console", message => { if (message.type() === "error") problems.push(message.text()); });
    await context.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
    let asked = 0;
    page.on("request", request => { if (new URL(request.url()).pathname === `/api/outpost-chat/runs/${runId}`) asked += 1; });
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
    const main = page.getByRole("main");
    const press = async (locator: Locator, key = "Enter") => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press(key); };
    const fit = () => noPageOverflow(page, width);

    await page.goto(`/recorder?view=compare&set=${setId}&run=${runId}`);
    await expect(main.getByText(/State: interrupted\./)).toBeVisible();
    await expect(main.getByText("The lab stopped while this comparison was running. Replies saved before that are kept. "
      + "To replay every case, start a new comparison from the case set.")).toBeVisible();
    await expect(main.getByLabel("Reply of qwen3:0.6b to c1", { exact: true })).toHaveText("The return desk opens at 16:30 on Fridays.");
    await expect(main.getByRole("table", { name: "Replies by case and model" }).getByText("Not run", { exact: true })).toHaveCount(1);
    await expect(main.getByRole("button", { name: /· interrupted$/ })).toBeVisible();
    await expect(main.getByRole("button", { name: "Stop comparison", exact: true })).toHaveCount(0);
    await fit();
    // Not running, so the screen stops asking: a running comparison is asked for every second.
    const before = asked;
    await page.waitForTimeout(2500);
    expect(asked - before).toBe(0);

    await press(main.getByRole("button", { name: "Preview deleting this comparison", exact: true }));
    const question = main.getByRole("region", { name: "Delete this comparison?" });
    await expect(question).toBeFocused();
    await fit();
    await press(question.getByRole("button", { name: "Delete comparison", exact: true }));
    await expect(main.getByText(/^Deleted Comparison of qwen3:0\.6b/)).toBeFocused();
    await press(main.getByRole("button", { name: "Preview deleting this case set", exact: true }));
    await press(main.getByRole("region", { name: "Delete “Left running”?" }).getByRole("button", { name: "Delete case set", exact: true }));
    await expect(main.getByText(/^Deleted Case set “Left running”/)).toBeFocused();
    await fit();
    expect(problems).toEqual([]);
  });
}
