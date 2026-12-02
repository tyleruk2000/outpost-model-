import { expect, test } from "@playwright/test";

test("tiny model saves, captures, replays and resumes from its ordinary checkpoints", async ({ page }) => {
  const failures: string[] = [];
  page.on("pageerror", e => failures.push(e.message));
  await page.setViewportSize({width: 1440, height: 900});
  await page.goto("/tiny-laboratory");
  await page.getByLabel("Planned updates").fill("3");
  await page.getByRole("button", {name: "Initialise", exact: true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 0 of 3/)).toBeVisible();
  await page.getByRole("button", {name: "Inspect starting weights"}).click();
  await expect(page.getByRole("heading", {name:"Where the numbers start"})).toBeVisible();
  await page.getByRole("button", {name: "Run one update and capture"}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 1 of 3/)).toBeVisible();
  await page.getByRole("button", {name: "Replay saved update"}).click();
  await expect(page.getByRole("region", {name: "Network diagram"})).toBeVisible();
  await page.getByRole("button", {name: "Predictions", exact:true}).click();
  await expect(page.getByText(/Mean loss on this window/)).toBeVisible();
  await page.getByRole("button", {name:"Position 16,", exact:false}).click();
  await expect(page.getByRole("list", {name: "Prediction candidates at position 16"})).toBeVisible();
  await page.getByText(/Exact predictions ·/).click();
  await expect(page.getByRole("table", {name:"Prediction at position 16 on the same input"})).toBeVisible();
  await page.getByRole("button", {name: "Weights", exact:true}).click();
  await page.getByRole("button", {name:"Position 1,", exact:false}).click();
  await page.getByRole("combobox", {name:"Parameter", exact:true}).selectOption("pos_emb.weight");
  await page.getByLabel("Explanation depth").selectOption("Technical");
  await page.getByRole("button", {name:"Next cells"}).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", {name:"Selected [4, 0]", exact:true})).toBeVisible();
  await page.getByLabel("Prediction checkpoint").selectOption("1");
  await page.getByRole("button", {name:"Repeat prediction", exact:true}).click();
  await expect(page.getByText(/At position 1, step 1 assigns/)).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.getByLabel("Explanation depth").selectOption("Beginner");
    await page.locator(".tiny-workspace").screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-laboratory-light.png` });
    await page.getByRole('button', { name: 'Dark', exact: true }).click();
    await page.locator(".tiny-workspace").screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-laboratory-dark.png` });
  }
  await page.getByLabel("Steps to continue").fill("2");
  await page.getByRole("button", {name:"Continue", exact:true}).click();
  await expect(page.getByText(/Experiment complete · 3 of 3/)).toBeVisible();
  const run = await page.getByRole("combobox", {name:"Lesson run", exact:true}).inputValue();
  await page.reload();
  await page.getByRole("combobox", {name:"Lesson run", exact:true}).selectOption(run);
  await page.getByRole("combobox", {name:"Saved step", exact:true}).selectOption("1");
  await page.getByRole("button", {name:"Replay saved update"}).click();
  await page.getByRole("button", {name: "Attention", exact:true}).click();
  const attention = page.getByRole("group", {name: /Causal attention map/});
  await attention.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", {name:"Selected attention cell"})).toContainText("Blocked by the causal mask");
  await page.getByRole("button", {name:"Predictions", exact:true}).click();
  await expect(page.getByRole("list", {name:"Prediction candidates at position 1"})).toBeVisible();
  await page.setViewportSize({width:390,height:844});
  await page.emulateMedia({colorScheme:"dark",reducedMotion:"reduce"});
  for (const theme of ["Light", "Dark"]) {
    await page.getByRole("button", {name:theme, exact:true}).click();
    for (const view of ["Weights", "Gradients", "Attention", "Activations", "Predictions"]) {
      await page.getByRole("button", {name:view, exact:true}).click();
      expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
    }
  }
  expect(failures).toEqual([]);
});
