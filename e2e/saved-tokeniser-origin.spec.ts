import { expect, test, type Locator, type TestInfo } from "@playwright/test";

async function capture(target: Locator, info: TestInfo, name: string) {
  if (!process.env.MODELLAB_LEARNING_SCREENSHOTS) return;
  await target.evaluate(element => element.scrollIntoView({ block: "start", behavior: "instant" }));
  await target.screenshot({
    path: info.outputPath(`${name}.png`), animations: "disabled",
    style: ".shell__header { position: static !important; }",
  });
}

test("follows a saved ID from an uploaded training excerpt to a saved rule and new text", async ({ page, request, baseURL }, info) => {
  const errors: string[] = [];
  const origin = new URL(baseURL!).origin;
  await page.route("**/*", route => {
    if (new URL(route.request().url()).origin === origin) return route.fallback();
    errors.push(`Request outside the lab: ${route.request().url()}`);
    return route.abort("blockedbyclient");
  });
  page.on("pageerror", error => errors.push(error.message));
  page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });

  await page.setViewportSize({ width: 1440, height: 1080 });
  await page.goto("/datasets");
  await page.getByRole("button", { name: "New dataset" }).first().click();
  await page.getByRole("textbox", { name: "Name", exact: true }).fill("Two field notes");
  for (const text of ["Field labels: ab ab ab ab ab ab ab ab.\nThe first note uses a short repeated label. Z",
    "ab ab ab ab. " + "x\n".repeat(320) + "y".repeat(80) + "Z"]) {
    await page.getByRole("combobox", { name: "Source type", exact: true }).selectOption("upload");
    await page.getByLabel("Choose files", { exact: true }).setInputFiles({ name: "field-notes.txt", mimeType: "text/plain", buffer: Buffer.from(text) });
    await expect(page.getByText("Uploaded", { exact: true }).last()).toBeVisible();
    await page.getByRole("button", { name: "Add source", exact: true }).click();
  }
  await page.getByRole("button", { name: "Make dataset", exact: true }).click();
  await page.getByRole("link", { name: "Two field notes", exact: true }).click();
  await expect(page.getByRole("navigation", { name: "Dataset views" })).toBeVisible();
  const datasetId = new URL(page.url()).pathname.split("/").at(-1)!;
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Tokenisers" }).click();
  await page.getByRole("button", { name: "New tokeniser" }).first().click();
  await page.getByRole("combobox", { name: "Dataset" }).selectOption(datasetId);
  await page.getByRole("spinbutton", { name: "Vocabulary size" }).fill("272");
  await page.getByRole("button", { name: "Make tokeniser", exact: true }).click();
  const row = page.getByRole("row").filter({ has: page.getByRole("link", { name: "Byte-pair · Two field notes", exact: true }) });
  await expect(row.getByRole("cell", { name: "Ready" })).toBeVisible();
  const fittingRequests: unknown[] = [];
  page.on("request", request => {
    if (request.url().endsWith("/fitting-input/verify")) fittingRequests.push(request.postDataJSON());
  });
  await row.getByRole("link").click();
  await expect(page).toHaveTitle("Byte-pair tokeniser · Model lab");
  await page.getByRole("button", { name: "Light", exact: true }).click();

  const tokeniserPath = new URL(page.url()).pathname;
  const snapshot = await (await request.get(`/api${tokeniserPath}/merges?with_revision=true`)).json();
  const dataset = await (await request.get(`/api/datasets/${datasetId}`)).json();
  // The fitting check is one action away, after Try it.
  await page.getByText("Check the training text has not changed since fitting", { exact: true }).click();
  const fit = page.getByRole("region", { name: "Saved fitting input", exact: true });
  const verify = fit.getByRole("button", { name: "Verify fitting text", exact: true });
  await expect(verify).toBeEnabled();
  expect(fittingRequests).toEqual([]);
  const verified = page.waitForResponse(response => response.url().endsWith("/fitting-input/verify"));
  await verify.press("Enter");
  const evidence = await (await verified).json();
  expect(evidence).toMatchObject({
    status: "verified", scope: { coverage: "full_split", code_points: dataset.train_chars },
    origins: { status: "verified", source_count: 2, document_count: 2 },
  });
  expect(fittingRequests).toEqual([{ expected_revision: snapshot.revision, confirm_private: false }]);
  for (const width of [1440, 390]) for (const theme of ["Light", "Dark"]) {
    await page.setViewportSize({ width, height: 900 });
    await page.getByRole("group", { name: "Theme" }).getByRole("button", { name: theme, exact: true }).press("Enter");
    await expect(fit.getByText(/matches the recorded fitting input/)).toBeVisible();
    await expect(fit.getByText(/2 documents from 2 sources/)).toBeVisible();
    await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await capture(fit, info, `fitting-input-${width}-${theme.toLowerCase()}`);
  }
  await page.setViewportSize({ width: 1440, height: 1080 });
  await page.getByRole("button", { name: "Light", exact: true }).click();
  await page.reload();
  await page.getByText("Check the training text has not changed since fitting", { exact: true }).click();
  await expect(verify).toBeEnabled();
  await expect(fit.getByText(/matches the recorded fitting input/)).toHaveCount(0);
  expect(fittingRequests).toHaveLength(1);
  const rule = snapshot.merges.find((merge: { new: { text: string } }) => merge.new.text === " ab");
  expect(rule).toBeDefined();
  const viewer = page.getByRole("region", { name: "Saved dataset text" });
  const inspector = page.getByRole("region", { name: "Inspect a piece" });
  const open = page.getByRole("button", { name: "View dataset as tokens" });
  const sourceRequests: string[] = [];
  page.on("request", request => { if (request.url().includes(`/datasets/${datasetId}/data?`)) sourceRequests.push(request.url()); });
  await expect(viewer).toHaveCount(0);
  expect(sourceRequests).toEqual([]);
  await open.press("Enter");
  await expect(viewer.getByText("Current saved training text", { exact: true })).toBeVisible();
  expect(sourceRequests[0]).toContain("split=train&with_origin=true");
  const segment = viewer.getByRole("combobox", { name: "Excerpt from this page", exact: true });
  const firstDocument = await segment.getByRole("option", { name: /field-notes\.txt.*Source 1.*Document 1/ }).getAttribute("value");
  await segment.selectOption(firstDocument!);
  const stored = viewer.getByLabel("Saved text in this excerpt");
  const excerpt = await stored.textContent();
  await expect(stored).toContainText("ab ab ab");

  const encoded = page.waitForResponse(response => response.url().includes("/encode?with_revision=true")
    && response.request().postDataJSON().text === excerpt);
  await viewer.getByRole("button", { name: "Tokenise this excerpt", exact: true }).press("Enter");
  expect((await (await encoded).json()).revision).toBe(snapshot.revision);
  const pieces = viewer.getByRole("listbox", { name: "Token pieces on this excerpt" });
  await pieces.getByRole("option", { name: new RegExp(`^␣ab ${rule.new.id}$`) }).first().press("Enter");
  await expect(stored.locator("mark")).toHaveJSProperty("textContent", " ab");
  await expect(inspector.getByRole("heading", { name: `Saved ID ${rule.new.id}` })).toBeVisible();
  await expect(inspector).toContainText(`${rule.count} neighbouring pairs counted`);
  await capture(page.getByRole("region", { name: "Where its pieces come from" }), info, "saved-tokeniser-origin-desktop-light");
  for (const side of ["left", "right"] as const) {
    await inspector.getByRole("button", { name: `Follow ${side} piece, ID ${rule[side].id}` }).press("Enter");
    await expect(inspector.getByRole("heading", { name: `Saved ID ${rule[side].id}` })).toBeFocused();
    await inspector.getByRole("button", { name: `Back to parent ID ${rule.new.id}` }).press("Enter");
  }

  const exactRequest = page.waitForRequest(request => request.url().endsWith(`/datasets/${datasetId}/search`));
  await inspector.getByRole("button", { name: "Find this text in the current training split", exact: true }).press("Enter");
  expect((await exactRequest).postDataJSON()).toEqual({ query: " ab", split: "train", match_case: true });
  await expect(inspector.getByText(/field-notes\.txt.*Source 1.*Document 1/).last()).toBeVisible();
  await expect(inspector.getByText(/field-notes\.txt.*Source 2.*Document 2/).first()).toBeVisible();
  await expect(inspector.getByText("Current saved training text", { exact: true })).toBeVisible();
  await expect(inspector.locator(".piece-origin__matches mark").first()).toHaveText("␣ab");

  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole("button", { name: "Dark", exact: true }).click();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
  await inspector.getByRole("button", { name: "Close search" }).click();
  await capture(inspector, info, "saved-tokeniser-origin-phone-dark");

  const next = viewer.getByRole("button", { name: "Next page" });
  await next.press("Enter");
  await expect(viewer.getByText(/Characters 513–/)).toBeVisible();
  await expect(next).toBeFocused();
  await expect(inspector.getByRole("heading", { name: /^Saved ID/ })).toHaveCount(0);
  await viewer.getByLabel("Dataset split", { exact: true }).selectOption("val");
  await expect(viewer.getByText("Held-back validation text", { exact: true })).toBeVisible();
  await expect(viewer.getByLabel("Saved text on this page")).toContainText("Z");
  await viewer.getByRole("button", { name: "Tokenise this page", exact: true }).press("Enter");
  await expect(viewer.getByLabel("Token ids on this page")).toBeVisible();

  const tryIt = page.getByRole("region", { name: "Try it" });
  const input = tryIt.getByRole("textbox", { name: "Text to tokenise" });
  await viewer.getByRole("button", { name: "Use this page in Try it", exact: true }).press("Enter");
  await expect(input).toBeFocused();
  await expect(input).toHaveValue((await viewer.getByLabel("Saved text on this page").textContent())!);

  const newResult = page.waitForResponse(response => response.url().includes("/encode?with_revision=true")
    && response.request().postDataJSON().text === "AB ab");
  await input.fill("AB ab");
  expect((await (await newResult).json()).revision).toBe(snapshot.revision);
  const newPieces = tryIt.getByRole("listbox", { name: "Tokens of the text" });
  await newPieces.getByRole("option", { name: new RegExp(`^␣ab ${rule.new.id}$`) }).press("Enter");
  await expect(inspector.getByText("Selected in new text", { exact: true })).toBeVisible();
  await expect(inspector.getByRole("heading", { name: `Saved ID ${rule.new.id}` })).toBeVisible();

  await input.fill("Z");
  await newPieces.getByRole("option", { name: "Z 90", exact: true }).press("Enter");
  await inspector.getByRole("button", { name: "Find this text in the current training split", exact: true }).press("Enter");
  await expect(inspector.getByText(/No exact matches in this part/)).toBeVisible();

  await input.fill("é");
  await newPieces.getByRole("option", { name: /195.*starts or ends inside a Unicode code point/ }).press("Enter");
  await expect(inspector.getByText("Partial UTF-8", { exact: true })).toBeVisible();
  await expect(inspector.getByLabel("Enclosing input characters", { exact: true }).locator("mark")).toHaveText("é");
  await expect(inspector.getByText(/Selected UTF-8 bytes 1–1/)).toBeVisible();
  await expect(inspector.getByLabel("Bytes in the enclosing input characters").locator("mark")).toHaveText("c3");
  await expect(inspector.getByRole("button", { name: "Find this text in the current training split", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Light", exact: true }).click();
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);

  const character = await request.post("/api/tokenisers", { data: { type: "char", dataset_id: datasetId } });
  expect(character.ok()).toBe(true);
  await page.goto(`/tokenisers/${(await character.json()).id}`);
  await input.fill("🌙");
  await newPieces.getByRole("option", { name: /0.*unknown token/ }).press("Enter");
  await expect(inspector.getByRole("heading", { name: "Saved ID 0" })).toBeVisible();
  await expect(inspector.getByLabel("Matching input characters").locator("mark")).toHaveText("🌙");
  await expect(inspector.getByRole("button", { name: "Find this text in the current training split", exact: true })).toHaveCount(0);
  expect(errors).toEqual([]);
});
