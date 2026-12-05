import { expect, test } from "@playwright/test";

test.use({actionTimeout:15_000});

test("edits a real note and compares old, refreshed and deletion snapshots with one pinned model", async ({ page, request, baseURL }, info) => {
  test.setTimeout(120_000);
  const errors: string[] = [], external: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === new URL(baseURL!).origin) return route.continue();
    external.push(route.request().url());
    return route.abort();
  });
  const post = async (url: string, data: unknown) => {
    const response = await request.post(url, { data });
    expect(response.ok(), await response.text()).toBeTruthy();
    return response.json();
  };
  const training = await post("/api/datasets", { name:"Changed-note practice alphabet", private:false,
    sources:[{type:"text",title:"Alphabet",text:"abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789.:?[]\n".repeat(40)}] });
  const status = async (url: string) => (await (await request.get(url)).json()).status;
  await expect.poll(() => status("/api/datasets/"+training.id)).toBe("ready");
  const tokeniser = await post("/api/tokenisers",{dataset_id:training.id,type:"char"});
  await expect.poll(() => status("/api/tokenisers/"+tokeniser.id)).toBe("ready");
  const run = await post("/api/runs",{kind:"gpt",config:{dataset_id:training.id,tokeniser_id:tokeniser.id,
    device:"cpu",n_layer:1,n_head:2,n_embd:16,block_size:256,batch_size:2,steps:3,dropout:0,
    learning_rate:0.003,warmup_steps:0,weight_decay:0.1,grad_clip:1,seed:91,sampling:"random",sample_prompt:"F",
    eval_interval:3,eval_iters:1,checkpoint_interval:3,snapshot_interval:2,save_initial:true}});
  await expect.poll(() => status("/api/runs/"+run.id)).toBe("finished");

  const posted: {path:string; body:Record<string,unknown>}[] = [];
  page.on("request", req => {
    const path = new URL(req.url()).pathname;
    if (req.method() === "POST" && path.startsWith("/api/knowledge/")) posted.push({path,body:req.postDataJSON()});
  });
  const press = async (name:string) => {
    const control = page.getByRole("button",{name,exact:true});
    await expect(control).toBeEnabled();
    await control.press("Enter");
  };
  const capture = async (stage:string,width:number,theme:string) => {
    await page.setViewportSize({width,height:1000});
    await page.getByRole("group",{name:"Theme"}).getByRole("button",{name:theme,exact:true}).click();
    expect(await page.evaluate(() => Math.max(document.body.scrollWidth,document.documentElement.scrollWidth))).toBeLessThanOrEqual(width);
    await page.screenshot({path:info.outputPath(`changed-note-${stage}-${width}-${theme.toLowerCase()}.png`),fullPage:true, style:".shell__header { position: static !important; }"});
  };
  const trial = async (label:string,fact:string|null) => {
    const region = page.getByRole("region",{name:label,exact:true});
    await region.getByLabel("My prediction (optional)", { exact: true }).fill(fact ?? "An empty search");
    await region.getByRole("checkbox").check();
    await press(label === "Stale index" ? "Search the old snapshot" : "Search this snapshot");
    if (fact) {
      await expect(region.getByRole("table",{name:"Passages returned by this search"})).toContainText(fact);
      await press("Preview the two model inputs");
      await expect(region.getByText(/is represented by token ID/)).toBeVisible();
      await press("Generate both replies");
      await expect(page.getByText(label+" · complete ·",{exact:false})).toBeVisible();
    } else {
      await expect(region.getByText(/No matching passages/)).toBeVisible();
      await press("Continue with saved search evidence");
    }
  };
  await page.emulateMedia({reducedMotion:"reduce"});
  await page.goto("/knowledge/changed-note");
  expect(posted).toHaveLength(0);
  await press("Import lesson notes and preview");
  await press("Publish original edition");
  await page.getByRole("combobox",{name:"Answer model run",exact:true}).selectOption(run.id);
  await page.getByRole("combobox",{name:"Answer model saved step",exact:true}).selectOption("3");
  await press("Pin answer model");
  await trial("Original index","Falcon has 3 servers.");
  await press("Draft the edited edition"); await press("Import lesson notes and preview");
  await expect(page.getByRole("button",{name:"Publish edited edition",exact:true})).toBeDisabled();
  await trial("Stale index","Falcon has 3 servers.");
  await press("Publish edited edition");
  await trial("Refreshed index","Falcon has 5 servers.");
  await capture("replies",1440,"Light"); await capture("replies",390,"Dark");
  await press("Try removing Falcon from a new draft"); await press("Import lesson notes and preview"); await press("Publish deletion edition");
  await trial("Deletion index",null);
  const searchIds = posted.filter(req => req.path.endsWith("/search")).map(req => req.body.snapshot_id);
  expect(searchIds).toHaveLength(4);
  expect(searchIds[0]).toBe(searchIds[1]);
  expect(new Set(searchIds).size).toBe(3);
  expect(posted.filter(req => req.path.endsWith("/pin"))).toHaveLength(1);
  const generations = posted.filter(req => req.path.endsWith("/compare"));
  expect(generations).toHaveLength(3);
  expect(new Set(generations.map(req => JSON.stringify(req.body.model))).size).toBe(1);
  await page.reload();
  expect(posted.filter(req=>req.path.endsWith("/compare"))).toHaveLength(3);
  expect(errors).toEqual([]); expect(external).toEqual([]);
});
