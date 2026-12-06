import { expect, test } from "@playwright/test";
import type { Trace } from "../web/src/features/tiny/types";
import { rounded, roundedPair } from "../web/src/features/tiny/format";
import { writeFileSync } from "node:fs";

test("whole-word Tiny leads with each step's evidence and keeps the model diagram in its lesson and Explore", async ({page,baseURL},info)=>{
  const errors:string[]=[];page.on("pageerror",error=>errors.push(error.message));
  const writes:string[]=[];
  const origin=new URL(baseURL!).origin;
  await page.route("**/*",route=>{
    if(new URL(route.request().url()).origin===origin)return route.continue();
    errors.push("Unexpected request outside the lab");return route.abort();
  });
  page.on("request",request=>{if(request.method()==="POST")writes.push(new URL(request.url()).pathname);});
  await page.setViewportSize({width:1440,height:900});
  await page.goto("/tiny-laboratory");
  const opened=page.getByRole("region",{name:"Opened saved lesson"});
  const graph=opened.getByRole("region",{name:"Feed-forward network connections"});
  const shape=()=>graph.locator("svg line").evaluateAll(lines=>lines.map(line=>["x1","y1","x2","y2"].map(name=>line.getAttribute(name))));
  const firstCoefficient=()=>graph.getByRole("table",{name:"Saved coefficients for the selected feature"}).locator("tbody tr").first().locator("td").last().innerText();
  const expandedCase=opened.getByRole("combobox",{name:"Lesson",exact:true});
  const saved=opened.getByRole("region",{name:"Saved weight evidence"});
  const mode=(name:string)=>opened.getByRole("button",{name,exact:true});
  async function exploreGelu(){
    await mode("Explore").press("Enter");
    await opened.getByRole("region",{name:"Network diagram"}).getByRole("button",{name:/^GELU/}).press("Enter");
    await expect(graph).toBeVisible();
  }
  async function observeStep(path:string, action:()=>Promise<void>){
    const result=page.waitForResponse(response=>new URL(response.url()).pathname.endsWith(path) && response.request().method()==="POST");
    await action();
    const response=await result;
    expect(response.ok(),await response.text()).toBe(true);
    return await response.json() as Trace;
  }
  async function capture(name:string,width:number,theme:string){
    if(process.env.MODELLAB_TINY_PRIORITY_SCREENSHOTS){
      await opened.screenshot({path:info.outputPath(`${name}-${width}-${theme.toLowerCase()}.png`),
        style:".shell__header{visibility:hidden!important}"});
    }
  }
  await page.getByRole("combobox",{name:"Recipe tokeniser",exact:true}).selectOption("word");
  await expect(page.getByRole("list",{name:"Whole-word pieces",exact:true})).toContainText("hen");
  await page.getByLabel("Planned updates",{exact:true}).fill("2");
  await page.getByRole("button",{name:"Initialise",exact:true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 0 of 2/)).toBeVisible();
  const initial=await observeStep("/steps/0",()=>page.getByRole("button",{name:"Begin with starting weights",exact:true}).press("Enter"));
  await expect(saved).toContainText(String(initial.parameters["tok_emb.weight"]!.after[0]));
  await expect(graph).toHaveCount(0);
  await expect(mode("Learn")).toHaveAttribute("aria-pressed","true");
  for(const width of [1440,390]) for(const theme of ["Light","Dark"]) {
    await page.setViewportSize({width,height:900});
    await page.getByRole("button",{name:theme,exact:true}).press("Enter");
    await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await capture("tiny-starting-weights",width,theme);
  }
  await expandedCase.selectOption("9");
  await expect(graph).toContainText("8 → 32 → 8");
  const topology=await shape();
  const initialCoefficient=+(await firstCoefficient());
  expect(initialCoefficient).toBe(initial.parameters["blocks.0.mlp.fc.weight"]!.after[0]);
  await exploreGelu();
  expect(await shape()).toEqual(topology);
  if(process.env.MODELLAB_SCREENSHOTS_DIR){
    await page.setViewportSize({width:1440,height:900});
    await page.addStyleTag({content:".tiny-relations{max-width:700px}"});
    await graph.screenshot({path:`${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-starting-network.png`,style:".shell__header{visibility:hidden!important}"});
  }
  const update=await observeStep("/steps/1",()=>page.getByRole("button",{name:"Run one update and capture",exact:true}).press("Enter"));
  await expect(page.getByRole("heading",{name:"Follow the saved update"})).toBeVisible();
  await expect(page.getByRole("region",{name:"Training example",exact:true})).toBeVisible();
  await expect(page.getByLabel("Decoded training window")).toContainText(/the|red|hen|cat|sat|mat/);
  const story=opened.getByRole("region",{name:"What happened in this learning step"});
  const format=new Intl.NumberFormat("en-GB",{style:"percent",maximumFractionDigits:2});
  const target=update.targets![0]!;
  const before=update.forward!.probabilities!.values[target]!;
  const after=update.after_probabilities!.values[target]!;
  await expect(story.getByRole("listitem").nth(2)).toContainText(format.format(before));
  await expect(story.getByRole("listitem").nth(3)).toContainText(`Position 1 loss ${rounded(update.position_loss![0]!)} nats`);
  await expect(story.getByRole("listitem").nth(3)).toContainText(`Batch mean ${rounded(update.loss!)} nats over all ${update.targets!.length} input positions`);
  await expect(story.getByRole("listitem").nth(5)).toContainText(format.format(after));
  const token=update.inputs![0]!;
  const table=update.parameters["tok_emb.weight"]!;
  const stride=table.shape[1]!;
  const changed=table.before!.findIndex((value,cell)=>Math.floor(cell/stride)===token && value!==table.after[cell]);
  expect(changed).toBeGreaterThanOrEqual(0);
  await expect(story.getByRole("listitem").nth(4)).toContainText(roundedPair(table.before![changed]!, table.after[changed]!).join(" → "));
  const secondPosition=opened.getByRole("button",{name:/^Position 2,/});
  await secondPosition.press("Enter");
  await expect(secondPosition).toBeFocused();
  await expect(story).toContainText("We follow position 2.");
  await opened.getByRole("button",{name:/^Position 1,/}).press("Enter");
  await expect(graph).toHaveCount(0);
  const beforeReading=writes.length;
  for(const width of [1440,390]) for(const theme of ["Light","Dark"]){
    await page.setViewportSize({width,height:900});
    await page.getByRole("button",{name:theme,exact:true}).press("Enter");
    await expect.poll(()=>page.evaluate(()=>document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await capture("tiny-captured-update",width,theme);
  }
  await expandedCase.selectOption("9");
  await expect(graph).toContainText("forward pass before update 1");
  expect(await shape()).toEqual(topology);
  await exploreGelu();
  await mode("Inspect").press("Enter");
  await expect(opened.getByRole("combobox",{name:"Forward array",exact:true})).toHaveValue("mlp_activation");
  await expect(graph.getByRole("button",{name:`After GELU column 0: ${update.forward!.mlp_activation!.values[0]}`,exact:true})).toBeVisible();
  expect(writes.length).toBe(beforeReading);
  await page.getByLabel("Steps to continue",{exact:true}).fill("1");
  await page.getByRole("button",{name:"Continue",exact:true}).click();
  await expect(page.getByText(/Experiment complete · 2 of 2/)).toBeVisible();
  const checkpoint=await observeStep("/steps/2/weights",()=>page.getByRole("button",{name:"Open these saved numbers",exact:true}).press("Enter"));
  await expect(mode("Learn")).toHaveAttribute("aria-pressed","true");
  await expect(saved).toContainText("without a recorded training example");
  await expect(story).toHaveCount(0);
  await expect(graph).toHaveCount(0);
  expect(checkpoint.inputs).toBeUndefined();
  expect(checkpoint.forward).toBeUndefined();
  await capture("tiny-checkpoint-only",390,"Dark");
  await saved.getByRole("button",{name:"Read the saved weight table"}).press("Enter");
  const inspector=opened.getByRole("region",{name:"Inspect complete arrays"});
  await expect(inspector).toBeFocused();
  await expect.poll(async()=>{
    const panel=await inspector.boundingBox();
    const header=await page.locator(".shell__header").boundingBox();
    return !!panel && !!header && panel.y>=header.y+header.height;
  }).toBe(true);
  await expect(opened.getByRole("group",{name:/Saved weight heatmap/})).toBeVisible();
  await mode("Learn").press("Enter");
  await expandedCase.selectOption("9");
  await expect(page.getByRole("heading",{name:"Feed-forward networks",exact:true})).toBeVisible();
  await expect(page.getByText(/No sentence is flowing through this diagram/)).toBeVisible();
  await exploreGelu();
  expect(await shape()).toEqual(topology);
  const finalCoefficient=+(await firstCoefficient());
  expect(finalCoefficient).toBe(checkpoint.parameters["blocks.0.mlp.fc.weight"]!.after[0]);
  expect(finalCoefficient).not.toBe(initialCoefficient);
  const runId=await page.getByRole("combobox",{name:"Lesson run",exact:true}).inputValue();
  if(process.env.MODELLAB_TINY_PRIORITY_SCREENSHOTS){
    writeFileSync(info.outputPath("native-evidence.json"),JSON.stringify({
      runId, steps:[initial.step,update.step,checkpoint.step], unchangedConnections:topology.length,
      initialCoefficient, finalCoefficient, target, before, after,
      changedWeight:[table.before![changed],table.after[changed]],
      activation:update.forward!.mlp_activation!.values[0],
    },null,2));
  }
  const runInfo=await (await page.request.get(`/api/tiny-laboratory/runs/${runId}`)).json();
  expect(runInfo.tokeniser_type).toBe("word");
  await page.goto(`/tokenisers/${runInfo.tokeniser_id}`);
  await page.getByRole("textbox", { name: "Text to tokenise", exact: true }).fill("the spacecraft");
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
  await page.getByLabel("Planned updates",{exact:true}).fill("3");
  await page.getByRole("button", {name: "Initialise", exact: true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 0 of 3/)).toBeVisible();
  await page.getByRole("button", {name: "Begin with starting weights", exact: true}).press("Enter");
  await expect(page.getByRole("heading", {name:"Where the numbers start"})).toBeVisible();
  await expect(page.getByRole("button",{name:"Learn",exact:true})).toHaveAttribute("aria-pressed","true");
  await page.getByRole("combobox",{name:"Lesson",exact:true}).selectOption("9");
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toContainText("8 → 32 → 8");
  await expect(page.getByText(/No sentence is flowing through this diagram/)).toBeVisible();
  await expect(page.getByRole("heading",{name:"Feed-forward networks",exact:true})).toBeVisible();
  await page.getByRole("button", {name: "Run one update and capture", exact: true}).click();
  await expect(page.getByText(/Stopped at a saved boundary · 1 of 3/)).toBeVisible();
  await expect(page.getByRole("region",{name:"Opened saved lesson"})).toBeFocused();
  await expect.poll(async () => {
    const lesson = await page.getByRole("heading", {name:"Follow the saved update"}).boundingBox();
    const header = await page.locator(".shell__header").boundingBox();
    return !!lesson && !!header && lesson.y >= header.y + header.height;
  }).toBe(true);
  await expect(page.getByRole("heading", {name:"What follows this piece in the training text?"})).toBeVisible();
  await page.getByRole("combobox",{name:"Lesson",exact:true}).selectOption("9");
  await expect(page.getByRole("region",{name:"Feed-forward network connections"})).toBeVisible();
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
  await page.getByRole("combobox",{name:"Explanation depth",exact:true}).selectOption("Technical");
  await page.getByRole("button", {name:"Next cells"}).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", {name:"Selected [4, 0]", exact:true})).toBeVisible();
  await page.getByRole("combobox",{name:"Prediction checkpoint",exact:true}).selectOption("1");
  await page.getByRole("button", {name:"Repeat prediction", exact:true}).click();
  await expect(page.getByText(/At position 1, step 1 gives the true next token .* chance\./)).toBeVisible();
  if (process.env.MODELLAB_SCREENSHOTS_DIR) {
    await page.getByRole("combobox",{name:"Explanation depth",exact:true}).selectOption("Beginner");
    await page.locator(".tiny-workspace").screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-laboratory-light.png` });
    await page.getByRole('button', { name: 'Dark', exact: true }).click();
    await page.locator(".tiny-workspace").screenshot({ path: `${process.env.MODELLAB_SCREENSHOTS_DIR}/tiny-laboratory-dark.png` });
  }
  await page.getByRole("button", {name:"Activations", exact:true}).click();
  await page.getByRole("combobox",{name:"Forward array",exact:true}).selectOption("queries_keys_values");
  await expect(page.getByRole("region", {name:"What this array does"})).toContainText("Query: columns 0–7; Key: 8–15; Value: 16–23");
  await page.getByText("How this selected number was made", {exact:true}).click();
  await expect(page.getByRole("table", {name:"Selected projection calculation"})).toBeVisible();
  await page.getByRole("combobox",{name:"Forward array",exact:true}).selectOption("mlp_output");
  await expect(page.getByRole("region", {name:"Feed-forward network connections"})).toContainText("8 → 32 → 8");
  await page.getByRole("button", {name:/After GELU column 3:/}).focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("region", {name:"Feed-forward network connections"})).toContainText("After GELU · column 3");
  await page.getByLabel("Steps to continue",{exact:true}).fill("25");
  await expect(page.getByText("Enter a whole number from 1 to 2", {exact:false})).toBeVisible();
  await expect(page.getByRole("button", {name:"Continue", exact:true})).toBeDisabled();
  await page.getByLabel("Steps to continue",{exact:true}).fill("2");
  await page.getByRole("button", {name:"Continue", exact:true}).click();
  await expect(page.getByText(/Experiment complete · 3 of 3/)).toBeVisible();
  const run = await page.getByRole("combobox", {name:"Lesson run", exact:true}).inputValue();
  await page.reload();
  await page.getByRole("combobox", {name:"Lesson run", exact:true}).selectOption(run);
  await page.getByRole("combobox", {name:"Saved step", exact:true}).selectOption("1");
  await page.getByRole("button", {name:"Replay saved update", exact:true}).click();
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
    await page.getByRole("combobox",{name:"Forward array",exact:true}).selectOption("mlp_output");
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
