import { expect, test } from "@playwright/test";

test("whole-word Tiny teaches initial, captured and checkpoint-only states", async ({page})=>{
  const errors:string[]=[];page.on("pageerror",error=>errors.push(error.message));
  await page.setViewportSize({width:1440,height:900});
  await page.goto("/tiny-laboratory");
  await page.getByLabel("Recipe tokeniser").selectOption("word");
  await expect(page.getByRole("list",{name:"Whole-word pieces",exact:true})).toContainText("hen");
  await page.getByLabel("Planned updates").fill("2");
  await page.getByRole("button",{name:"Initialise",exact:true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 0 of 2/)).toBeVisible();
  await page.getByRole("button",{name:"Begin with starting weights"}).click();
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toBeVisible();
  await expect(page.getByRole("button",{name:"Learn",exact:true})).toHaveAttribute("aria-pressed","true");
  for(const width of [1440,390]) {
    await page.setViewportSize({width,height:900});
    await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  }
  if(process.env.MODELLAB_SCREENSHOTS_DIR){
    await page.setViewportSize({width:1440,height:900});
    await page.addStyleTag({content:".tiny-relations{max-width:700px}"});
    await page.getByRole("region",{name:"Feed-forward network connections"}).screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-starting-network.png`,style:".shell__header{visibility:hidden!important}"});
  }
  await page.getByRole("button",{name:"Run one update and capture"}).click();
  await expect(page.getByRole("heading",{name:"Follow the saved update"})).toBeVisible();
  await expect(page.getByRole("region",{name:"Training example",exact:true})).toBeVisible();
  await expect(page.getByLabel("Decoded training window")).toContainText(/the|red|hen|cat|sat|mat/);
  await page.getByRole("button",{name:"View network connections",exact:true}).press("Enter");
  await expect(page.getByRole("region",{name:"Current Tiny lesson"})).toBeFocused();
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toContainText("8 → 32 → 8");
  await page.getByLabel("Steps to continue").fill("1");
  await page.getByRole("button",{name:"Continue",exact:true}).click();
  await expect(page.getByText(/Experiment complete · 2 of 2/)).toBeVisible();
  await page.getByRole("button",{name:"Open these saved numbers"}).click();
  await expect(page.getByRole("button",{name:"Learn",exact:true})).toHaveAttribute("aria-pressed","true");
  await page.getByRole("combobox",{name:"Lesson",exact:true}).selectOption("9");
  await expect(page.getByRole("heading",{name:"Feed-forward networks",exact:true})).toBeVisible();
  await expect(page.getByText(/No sentence is flowing through this diagram/)).toBeVisible();
  const runId=await page.getByRole("combobox",{name:"Lesson run",exact:true}).inputValue();
  const runInfo=await (await page.request.get(`/api/tiny-laboratory/runs/${runId}`)).json();
  expect(runInfo.tokeniser_type).toBe("word");
  await page.goto(`/tokenisers/${runInfo.tokeniser_id}`);
  await page.getByLabel("Text to tokenise").fill("the spacecraft");
  await expect(page.getByRole("listbox",{name:"Tokens of the text"})).toContainText("the");
  await expect(page.locator(".counts")).toContainText("3 tokens");
  await expect(page.locator(".counts")).toContainText("1 unknown");
  expect(errors).toEqual([]);
});

test("tiny model saves, captures, replays and resumes from its ordinary checkpoints", async ({ page }) => {
  const failures: string[] = [];
  page.on("pageerror", e => failures.push(e.message));
  await page.setViewportSize({width: 1440, height: 900});
  await page.goto("/tiny-laboratory");
  await page.getByLabel("Planned updates").fill("3");
  await page.getByRole("button", {name: "Initialise", exact: true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 0 of 3/)).toBeVisible();
  await page.getByRole("button", {name: "Begin with starting weights"}).press("Enter");
  await expect(page.getByRole("heading", {name:"Where the numbers start"})).toBeVisible();
  await expect(page.getByRole("button",{name:"Learn",exact:true})).toHaveAttribute("aria-pressed","true");
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toContainText("8 → 32 → 8");
  await expect(page.getByText(/No sentence is flowing through this diagram/)).toBeVisible();
  await page.getByRole("combobox",{name:"Lesson",exact:true}).selectOption("9");
  await expect(page.getByRole("heading",{name:"Feed-forward networks",exact:true})).toBeVisible();
  await page.getByRole("button", {name: "Run one update and capture"}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 1 of 3/)).toBeVisible();
  await expect(page.getByRole("region",{name:"Opened saved lesson"})).toBeFocused();
  await expect.poll(async () => {
    const lesson = await page.getByRole("heading", {name:"Follow the saved update"}).boundingBox();
    const header = await page.locator(".shell__header").boundingBox();
    return !!lesson && !!header && lesson.y >= header.y + header.height;
  }).toBe(true);
  await expect(page.getByRole("heading", {name:"What follows this piece in the training text?"})).toBeVisible();
  await page.getByRole("button",{name:"View network connections",exact:true}).press("Enter");
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toBeVisible();
  await expect(page.getByRole("region",{name:"Current Tiny lesson"})).toBeFocused();
  await page.getByRole("combobox",{name:"Lesson",exact:true}).selectOption("0");
  await page.getByRole("button", {name:"Reveal the answer"}).click();
  await expect(page.getByLabel("Expected next piece")).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.addStyleTag({ content: ".machine-name, .shell__data-dir { visibility: hidden !important; }" });
    await page.getByRole('button', {name:'Light', exact:true}).click();
    await page.getByRole('region', {name:'Opened saved lesson'}).evaluate(element => element.scrollIntoView({block:'start'}));
    await page.screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-learn.png`});
  }
  await page.getByRole("button", {name:"Explore", exact:true}).press("Enter");
  await expect(page.getByRole("region", {name:"Network diagram"})).toBeVisible();
  await page.getByRole("button", {name:"Learn", exact:true}).press("Enter");
  await expect(page.getByLabel("Expected next piece")).toBeVisible();
  await page.getByRole("button", {name:"Inspect", exact:true}).click();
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
  await page.getByRole("button", {name:"Activations", exact:true}).click();
  await page.getByLabel("Forward array").selectOption("queries_keys_values");
  await expect(page.getByRole("region", {name:"What this array does"})).toContainText("Query: columns 0–7; Key: 8–15; Value: 16–23");
  await page.getByText("How this selected number was made", {exact:true}).click();
  await expect(page.getByRole("table", {name:"Selected projection calculation"})).toBeVisible();
  await page.getByLabel("Forward array").selectOption("mlp_output");
  await expect(page.getByRole("region", {name:"Feed-forward network connections"})).toContainText("8 → 32 → 8");
  await page.getByRole("button", {name:/After GELU column 3:/}).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", {name:"Feed-forward network connections"})).toContainText("After GELU · column 3");
  await page.getByLabel("Steps to continue").fill("25");
  await expect(page.getByText("Enter a whole number from 1 to 2", {exact:false})).toBeVisible();
  await expect(page.getByRole("button", {name:"Continue", exact:true})).toBeDisabled();
  await page.getByLabel("Steps to continue").fill("2");
  await page.getByRole("button", {name:"Continue", exact:true}).click();
  await expect(page.getByText(/Experiment complete · 3 of 3/)).toBeVisible();
  const run = await page.getByRole("combobox", {name:"Lesson run", exact:true}).inputValue();
  await page.reload();
  await page.getByRole("combobox", {name:"Lesson run", exact:true}).selectOption(run);
  await page.getByRole("combobox", {name:"Saved step", exact:true}).selectOption("1");
  await page.getByRole("button", {name:"Replay saved update"}).click();
  await page.getByRole("button", {name:"Inspect", exact:true}).click();
  await page.getByRole("button", {name: "Attention", exact:true}).click();
  await page.getByText("Compact attention heatmap", {exact:true}).click();
  const attention = page.getByRole("group", {name: /Causal attention map/});
  await attention.focus();
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", {name:"Selected attention cell"})).toContainText("Blocked by the causal mask");
  await page.getByRole("button", {name:"Predictions", exact:true}).click();
  await expect(page.getByRole("list", {name:"Prediction candidates at position 1"})).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.getByRole("button", {name:"Position 6,", exact:false}).click();
    await page.getByRole("button", {name:"Attention", exact:true}).click();
    await page.addStyleTag({content:".shell__header { position: static !important; }"});
    await page.getByRole("button", {name:"Expand the visual workspace"}).click();
    await page.locator(".tiny-relations").screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-attention.png`});
    await page.getByRole("button", {name:"Activations", exact:true}).click();
    await page.getByLabel("Forward array").selectOption("mlp_output");
    await page.addStyleTag({content:".tiny-relations { max-width: 700px; }"});
    await page.locator(".tiny-relations").screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-feed-forward.png`});
  }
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
