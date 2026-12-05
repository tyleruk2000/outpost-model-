import { expect, test } from "@playwright/test";

for (const theme of ["light", "dark"]) {
  test(`recorder model download, cancel and retry by keyboard at 390px in ${theme}`, async ({ page }, info) => {
    const root = "/api/recorder";
    const writes: string[] = [];
    const errors: string[] = [];
    const checked = "2026-11-30T12:00:00Z";
    let state = "idle";
    let attempts = 0;
    const job = () => ({ id: String(attempts), kind:"model_assets", state, session_id:null, turn_id:null,
      cancel_requested:false, started_at:checked, finished_at:null, error:state === "failed" ? "Fixture registry unavailable" : null,
      progress:{label:"Downloading model file",digest:"sha256:"+"c".repeat(64),completed:16,total:100} });
    page.on("pageerror", error => errors.push(error.message));
    page.on("console", msg => { if (msg.type() === "error") errors.push(msg.text()); });
    await page.route("**/api/tasks", route => route.fulfill({json:{tasks:[{id:"fixture-download", kind:"recorder",
      title:"Download Qwen3 and Ollama",state:"running",stage:"model_assets",subject:{},label:"Downloading",
      done:null,total:null,unit:null,rate_per_second:null,eta_seconds:null}]}}));
    await page.route("**/api/recorder**", async route => {
      const path = new URL(route.request().url()).pathname;
      if (route.request().method() === "GET" && path === root) {
        return route.fulfill({json:{setup:{source_revision:"fixture", capture_root:"/fixture", prepared:{},missing_prepared_assets:["helper"],
          model_assets:{model:"qwen3:0.6b",image:"ollama/ollama:latest",model_root:"/fixture/ollama/models",
            local_manifest:state === "succeeded" ? "matching" : "missing", verified:state === "succeeded" ? {checked_at:checked,image_id:"fixture",model_digest:"fixture"} : null}},
          history:[],operation:state === "idle" ? null : job(),runtime:{state:"stopped",session_id:null,isolation:null,error:null}}});
      }
      writes.push(path);
      if (path === root + "/model-assets") {
        attempts++;
        state = attempts === 2 ? "failed" : attempts === 3 && theme === "light" ? "succeeded" : "running";
      } else if (path === root + "/model-assets/1/cancel") state = "cancelled";
      else throw new Error("Unexpected recorder request " + path);
      return route.fulfill({status:202,json:{operation:job()}});
    });
    await page.setViewportSize({width:390,height:844});
    await page.addInitScript(value => localStorage.setItem("modellab.theme",value),theme);
    await page.goto("/recorder");
    await expect(page).toHaveTitle("Outpost recorder · Model lab");
    const action = (name: string) => page.getByRole("button",{name,exact:true});
    const download = action("Download Qwen3 0.6B and Ollama");
    await expect(download).toBeVisible();
    expect(writes).toEqual([]);
    for (let i=0; i<60 && !await download.evaluate(el => el === document.activeElement); i++) await page.keyboard.press("Tab");
    await expect(download).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.getByText(/16 of 100 bytes/)).toBeVisible();
    const bar = page.getByRole("progressbar", {name:"Current model file"});
    await expect(bar).toHaveAttribute("value","16");
    await expect(bar).toHaveAttribute("max","100");
    await bar.scrollIntoViewIfNeeded();
    await page.screenshot({path:info.outputPath("model-progress-"+theme+".png")});
    const cancel = action("Cancel model download");
    await cancel.focus();
    await cancel.press("Space");
    const retry = action("Retry model download");
    await expect(retry).toBeVisible();
    await retry.press("Enter");
    await expect(page.getByRole("alert")).toHaveText("Fixture registry unavailable");
    const selected = theme === "dark" ? "my-installed:manual" : "qwen3:0.6b";
    if (theme === "dark") await page.getByLabel("Installed Ollama model tag", { exact: true }).fill(selected);
    await retry.press("Space");
    if (theme === "dark") {
      await expect(page.getByRole("button",{name:"Cancel model download",exact:true})).toBeVisible();
      await page.getByRole("region",{name:"Get a local model"}).getByRole("link",{name:"Downloads and tasks"}).click();
      await expect(page).toHaveURL(/\/downloads$/);
      const back = page.getByRole("link",{name:"Download Qwen3 and Ollama"});
      await expect(back).toBeVisible();
      state = "succeeded";
      await back.click();
      await expect(page).toHaveURL(/\/recorder$/);
    }
    await expect(page.getByLabel("Installed Ollama model tag", { exact: true })).toHaveValue(selected, {timeout:2500});
    await expect(action("Check or restore Qwen3 and Ollama")).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-theme",theme);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    expect(writes).toEqual([root+"/model-assets",root+"/model-assets/1/cancel",root+"/model-assets",root+"/model-assets"]);
    expect(errors).toEqual([]);
    await page.screenshot({path:info.outputPath("model-download-"+theme+".png")});
  });
}
