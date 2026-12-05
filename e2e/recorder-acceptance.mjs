/** Opt-in live recorder browser driver, invoked by scripts/recorder_acceptance. */
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { chromium, expect } from "@playwright/test";

const [mode, root, base] = process.argv.slice(2);
assert.match(base, /^http:\/\/127\.0\.0\.1:\d+$/);
assert.notEqual(new URL(base).port, "8321");
const input = JSON.parse(await readFile(join(root, mode + "-input.json"), "utf8"));
const browser = await chromium.launch({args:["--no-proxy-server", "--disable-background-networking"]});
const results = [];
async function tabTo(page, control) {
  await control.waitFor();
  for (let index = 0; index < 180; index++) {
    if (await control.evaluate(n => n === document.activeElement)) return;
    await page.keyboard.press("Tab");
  }
  throw new Error("Keyboard traversal did not reach " + control);
}

async function width(page) {
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth
    && document.querySelector("main").scrollWidth <= innerWidth), "Horizontal page overflow");
}

async function download(page, locator) {
  const result = page.waitForEvent("download");
  await locator.press("Enter");
  return await result;
}

try {
  const profiles = mode === "ask" ? [["light", 390]] :
    [["light", 390], ["dark", 390], ["light", 1440], ["dark", 1440]];
  for (const [theme, widthPx] of profiles) {
    const context = await browser.newContext({viewport:{width:widthPx, height:844}, colorScheme:theme,
      serviceWorkers:"block", acceptDownloads:true});
    try {
      const errors = [];
      await context.route("**/*", route => {
        if (new URL(route.request().url()).origin === base) return route.continue();
        errors.push("Off-machine browser request");
        return route.abort();
      });
      const page = await context.newPage();
      page.on("pageerror", error => errors.push(error.message));
      await page.addInitScript(t => localStorage.setItem("modellab.theme", t), theme);
      const main = page.getByRole("main");
      if (mode === "ask") {
        await page.goto(base + "/recorder?view=ask");
        const field = main.getByLabel("Question", {exact:true});
        await tabTo(page, field);
        await page.keyboard.insertText(input.question);
        const submit = main.getByRole("button", {name:"Ask Outpost", exact:true});
        await tabTo(page, submit);
        await width(page);
        const response = page.waitForResponse(r => r.url() === base + "/api/recorder/sessions/" + input.sid + "/turns"
          && r.request().method() === "POST");
        await page.keyboard.press("Enter");
        const admitted = await response;
        assert.equal(admitted.status(), 202);
        const {operation} = await admitted.json();
        await writeFile(join(root, "ask-operation.json"), JSON.stringify(operation));
      } else {
        assert.equal(mode, "replay");
        const params = new URLSearchParams({session:input.sid, turn:input.tid, stage:"answer"});
        await page.goto(base + "/recorder?" + params);
        await expect(main.getByText("Capture outcome · " + input.outcome, {exact:true})).toBeVisible();
        const answer = input.text ? main.getByLabel("Saved answer text", {exact:true}) : main.getByText("Empty text", {exact:true}).first();
        await answer.waitFor();
        if (input.text) assert.equal(await answer.textContent(), input.text.slice(0, 8000));
        for (const [key, value] of [["Conversation ID", input.cid], ["Assistant reply ID", input.aid]]) {
          await expect(main.locator("dt", {hasText:new RegExp("^"+key+"$")}).last().locator("+ dd")).toHaveText(value);
        }
        await width(page);
        await page.screenshot({path:join(root, "replay-" + theme + "-" + widthPx + ".png")});
        const passages = main.getByRole("button", {name:"2. Supplied passages"});
        await tabTo(page, passages);
        await page.keyboard.press("Enter");
        await main.getByRole("heading", {name:"Supplied passage pack in the model request", exact:true}).first().waitFor();
        await width(page);
        const rounds = main.getByRole("button", {name:"4. Ollama exchanges"});
        await tabTo(page, rounds);
        await page.keyboard.press("Enter");
        await expect(main.getByText("Recorder clock", {exact:true})).toBeVisible();
        await expect(main.getByText("Durations reported by Ollama", {exact:true})).toBeVisible();
        for (const [label, value, unit] of input.timing) {
          const cell = main.locator("dt").filter({hasText:new RegExp("^"+label+"$")}).locator("+ dd");
          await expect(cell).toHaveText(value == null ? "Unavailable" : value.toLocaleString("en-GB", {maximumFractionDigits:6}) + " " + unit);
        }
        await expect(main.getByText(/Per-message token counts, hidden reasoning/)).toBeVisible();
        await width(page);
        for (const kind of ["request", "response"]) {
          const summary = main.locator("summary").filter({hasText:new RegExp("^Raw " + kind + " body")});
          await summary.press("Enter");
          const file = await download(page, main.getByRole("link", {name:"Download exact " + kind + " bytes"}));
          const bytes = await readFile(await file.path());
          assert.equal(createHash("sha256").update(bytes).digest("hex"), input[kind]);
        }
        const archive = await download(page, main.getByRole("button", {name:"Export exact capture", exact:true}));
        assert.equal(archive.suggestedFilename(), "recorder-" + input.sid + ".zip");
        await archive.saveAs(join(root, "replay-" + theme + "-" + widthPx + ".zip"));
      }
      assert.deepEqual(errors, []);
      results.push({theme, width:widthPx});
    } finally {
      await context.close();
    }
  }
  await writeFile(join(root, mode + "-browser.json"), JSON.stringify(results, null, 2));
} finally {
  await browser.close();
}
