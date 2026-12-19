import { expect, test, type Locator } from "@playwright/test";
import { models, seedCaptures } from "./outpost-chat-fixture";

/**
 * Outpost chat through the lab, on the real server and real capture files: the context view and
 * freezing turns into a case set. No Outpost, Docker or Ollama process is started: the model
 * list and the comparison are answered in the browser from an authored record, and the context
 * view is checked in whichever state this machine's Ollama model folder gives it.
 */
for (const [width, theme] of [[1440, "light"], [390, "dark"]] as const) {
  test(`context view and case sets from real capture files at ${width}px in ${theme}`, async ({ page, context, baseURL }) => {
    seedCaptures();
    const origin = new URL(baseURL!).origin;
    const problems: string[] = [];
    page.on("pageerror", error => problems.push(error.message));
    page.on("console", message => { if (message.type() === "error") problems.push(message.text()); });
    await context.route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
    await context.route(url => url.pathname === "/api/outpost-chat/models", route => route.fulfill({ json: models }));
    let started: unknown = null;
    await context.route(url => /\/api\/outpost-chat\/sets\/[0-9a-f]+\/runs$/.test(url.pathname), route => {
      started = route.request().postDataJSON();
      return route.fulfill({ status: 403, json: { error: { code: "ollama_local_only", message: "Ollama generation requires local-only configuration.",
        hint: "Disable cloud features in your daemon and set MODELLAB_OLLAMA_LOCAL_ONLY=1 before starting the lab." } } });
    });
    await page.setViewportSize({ width, height: 900 });
    await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
    const main = page.getByRole("main");
    const press = async (locator: Locator, key = "Enter") => { await expect(locator).toBeEnabled(); await locator.focus(); await locator.press(key); };
    const fit = async () => expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    await page.goto("/recorder?view=captures&session=outpost-chat-e2e&turn=desk");
    await press(main.getByRole("button", { name: "6. What was in the context", exact: true }));
    const view = main.getByRole("region", { name: "What was in the context" });
    await expect(view.getByText(/Reported by Ollama|Ollama’s own total/).first()).toBeVisible();
    await expect(view.getByRole("table", { name: "Parts of the context, in the order they appear in the request" })).toBeVisible();
    const passage = view.getByRole("button", { name: "Passage [1] · Morrow tool library, Return desk", exact: true });
    await press(passage);
    const heading = view.getByRole("heading", { name: "Passage [1] · Morrow tool library, Return desk", exact: true });
    await expect(heading).toBeFocused();
    await expect(view.getByLabel("Exact text of Passage [1] · Morrow tool library, Return desk", { exact: true })).toContainText("16:30 on Fridays");
    await fit();

    await press(main.getByRole("navigation", { name: "Recorder views" }).getByRole("link", { name: "Compare models", exact: true }));
    await expect(main.getByRole("heading", { name: "Compare models on Outpost’s questions" })).toBeVisible();
    await main.getByRole("combobox", { name: "Recorded session", exact: true }).selectOption("outpost-chat-e2e");
    const turn = main.getByRole("checkbox", { name: "Freeze turn Turn 1 · When does the return desk open on Fridays? · complete", exact: true });
    await press(turn, "Space");
    await expect(turn).toBeChecked();
    await press(main.getByRole("button", { name: "Freeze into a case set", exact: true }));
    await expect(main.getByRole("heading", { name: "Case sets", exact: true })).toBeFocused();
    await expect(main.getByRole("table", { name: /^Cases in “Recorded Outpost questions”$/ })).toBeVisible();
    await press(main.getByRole("button", { name: "Find installed models", exact: true }));
    await press(main.getByRole("checkbox", { name: "Compare model qwen3:0.6b", exact: true }), "Space");
    await press(main.getByRole("checkbox", { name: "Compare model qwen3:1.7b", exact: true }), "Space");
    await press(main.getByRole("button", { name: "Run comparison", exact: true }));
    await expect(main.getByText("Ollama generation requires local-only configuration.")).toBeVisible();
    expect(started).toEqual({ models: ["qwen3:0.6b", "qwen3:1.7b"] });
    await fit();

    // The case set is deleted through the shared preview, by keyboard (server: kind `outpost-chat-set`).
    const opener = main.getByRole("button", { name: "Preview deleting this case set", exact: true });
    await press(opener);
    const question = main.getByRole("region", { name: "Delete “Recorded Outpost questions”?" });
    await expect(question).toBeFocused();
    await expect(question.getByText(/^outpost_chat\/sets\/[0-9a-f]{32}\.json$/)).toBeVisible();
    await expect(question.getByText("It has no comparisons.", { exact: false })).toBeVisible();
    await fit();
    await page.keyboard.press("Escape");
    await expect(question).toHaveCount(0);
    await expect(opener).toBeFocused();
    await press(opener);
    await press(main.getByRole("region", { name: "Delete “Recorded Outpost questions”?" }).getByRole("button", { name: "Delete case set", exact: true }));
    await expect(main.getByText(/^Deleted Case set “Recorded Outpost questions” \(1 case\)/)).toBeFocused();
    await fit();
    expect(problems.filter(text => !text.includes("403"))).toEqual([]);
  });
}
