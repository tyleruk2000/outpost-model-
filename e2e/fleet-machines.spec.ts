import { createServer, type Server, type Socket } from "node:net";
import { expect, type Page, test } from "@playwright/test";
import { forgetMachinesAt, startMachineLab } from "./fleet-processes.mjs";
import { ADD_ANSWER_MS, CHECK_ANSWER_MS } from "./helpers/fleet";
import { noPageOverflow } from "./helpers/layout";

// The Machines screen on the suite's own lab, as the control lab: the empty state at
// 1440 and 390 px in both themes; the adds a person can get wrong on their own (an
// address that is not one, a refused address, nothing listening, something that is not a
// lab), by keyboard; and a real second lab started here as a machine (fleet-processes.mjs),
// added with the key read from its file, checked, stopped, started again and removed.
// The lab connects out only to the loopback ports opened here.

const KEY = "0123456789abcdef".repeat(4);

async function listen(answer: (socket: Socket) => void): Promise<{ server: Server; port: number; connections: () => number }> {
  let count = 0;
  const server = createServer(socket => { count++; answer(socket); });
  await new Promise<void>(resolve => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("no port");
  return { server, port: address.port, connections: () => count };
}

async function close(server: Server) {
  await new Promise<void>(resolve => server.close(() => resolve()));
}

/** The page's own requests all go to the lab that served it. */
function watchRequests(page: Page): string[] {
  const elsewhere: string[] = [];
  const own = new URL(test.info().project.use.baseURL!).host;
  page.on("request", request => {
    const url = new URL(request.url());
    if (url.protocol.startsWith("http") && url.host !== own) elsewhere.push(request.url());
  });
  return elsewhere;
}

async function noPageScroll(page: Page, width: number) {
  await noPageOverflow(page, width);
}

async function openForm(page: Page) {
  const opener = page.getByRole("button", { name: "Add a machine", exact: true });
  await opener.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("textbox", { name: "Name", exact: true })).toBeFocused();
}

/** Fill the form by keyboard and press Enter in the key field. */
async function add(page: Page, name: string, address: string) {
  const nameField = page.getByRole("textbox", { name: "Name", exact: true });
  await nameField.fill("");
  await nameField.focus();
  await page.keyboard.type(name);
  const addressField = page.getByRole("textbox", { name: "Address", exact: true });
  await addressField.fill("");
  await addressField.focus();
  await page.keyboard.type(address);
  await page.getByLabel("Fleet key", { exact: true }).focus();
  await page.keyboard.type(KEY);
  await page.keyboard.press("Enter");
}

test("the empty Machines screen teaches what a fleet is and fits at 1440 and 390 px in both themes", async ({ page }) => {
  const elsewhere = watchRequests(page);
  for (const theme of ["light", "dark"] as const) {
    for (const width of [1440, 390]) {
      await page.setViewportSize({ width, height: 900 });
      await page.goto("/machines");
      await page.evaluate(theme => localStorage.setItem("modellab.theme", theme), theme);
      await page.reload();
      await expect(page.getByRole("heading", { level: 1, name: "Machines", exact: true })).toBeVisible();
      await expect(page.getByRole("heading", { name: "What a fleet is for" })).toBeVisible();
      await expect(page.getByRole("figure", { name: "What a check sends and what comes back" })).toBeVisible();
      await expect(page.getByText('MODELLAB_NETWORK=1 MODELLAB_ROOTS="$HOME/lab-texts" MODELLAB_FLEET_PEER=1 scripts/start.sh', { exact: true })).toBeVisible();
      await expect(page.getByRole("heading", { name: "No machines yet" })).toBeVisible();
      await openForm(page);
      await expect(page.getByText("Signed, not encrypted.")).toBeVisible();
      // A long name and an IPv6 address do not widen the page.
      await page.getByRole("textbox", { name: "Name", exact: true }).fill("A machine with a very long name ".repeat(3).slice(0, 80));
      await page.getByRole("textbox", { name: "Address", exact: true }).fill("http://[fd12:3456:789a:bcde:f012:3456:789a:bcde]:65535");
      await noPageScroll(page, width);
      await page.screenshot({ path: test.info().outputPath(`machines-empty-${theme}-${width}.png`), fullPage: true });
    }
  }
  expect(elsewhere).toEqual([]);
});

test("adds a person can get wrong are refused in plain words, and the lab connects only where it was asked", async ({ page }) => {
  const elsewhere = watchRequests(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/machines");
  await openForm(page);

  // Not an address: refused before any connection; focus goes to the address.
  await add(page, "Desk", "http://desk");
  await expect(page.getByRole("alert")).toContainText("The address has no port");
  await expect(page.getByRole("textbox", { name: "Address", exact: true })).toBeFocused();
  await expect(page.getByLabel("Fleet key", { exact: true })).toHaveValue("");

  // A refused address: link-local, where cloud metadata services live.
  await add(page, "Desk", "http://169.254.169.254:80");
  await expect(page.getByRole("alert")).toContainText("link-local address");

  // Nothing listening: a port opened here and closed again.
  const closed = await listen(socket => socket.destroy());
  await close(closed.server);
  await add(page, "Desk", `http://127.0.0.1:${closed.port}`);
  await expect(page.getByRole("alert")).toContainText("Nothing at that address accepted the connection", { timeout: ADD_ANSWER_MS });

  // Something that is not a lab: one connection, made only after the press.
  const other = await listen(socket => {
    socket.once("data", () => socket.end("HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: 13\r\nConnection: close\r\n\r\n<p>hello</p>\n"));
  });
  try {
    await page.waitForTimeout(500);
    expect(other.connections()).toBe(0);
    await add(page, "Desk", `http://127.0.0.1:${other.port}`);
    await expect(page.getByRole("alert")).toContainText("but not as a Model lab does", { timeout: ADD_ANSWER_MS });
    expect(other.connections()).toBe(1);
    await expect(page.getByLabel("Fleet key", { exact: true })).toHaveValue("");
    await noPageScroll(page, 390);
  } finally {
    await close(other.server);
  }

  // Nothing was stored, and the page asked nobody but its own lab.
  expect(await (await page.request.get("/api/fleet/machines")).json()).toEqual([]);
  expect(elsewhere).toEqual([]);
  // Escape closes the form and gives focus back to its opener.
  await page.getByRole("textbox", { name: "Name", exact: true }).focus();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Add a machine", exact: true })).toBeFocused();
});

test("a real machine lab is added by keyboard with the key from its file, checked, stopped, started again and removed", async ({ page }) => {
  test.setTimeout(180_000);
  const machine = await startMachineLab();
  try {
    const elsewhere = watchRequests(page);
    const keyBodies: string[] = [];
    const keyed: string[] = [];
    const key = machine.keyFile().trim();
    page.on("request", request => {
      if (request.url().includes(key)) keyed.push(request.url());
      if ((request.postData() ?? "").includes(key)) keyBodies.push(`${request.method()} ${new URL(request.url()).pathname}`);
    });
    // The start-up lines the screen sends the person to.
    const lines = machine.lines();
    expect(lines).toContain(`Read it with: cat ${machine.dataDir}/fleet-key`);
    const shortId = /Fleet key short id: ([0-9a-f]{12})/.exec(lines)?.[1];
    expect(shortId).toBeTruthy();
    expect(lines).not.toContain(key);

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/machines");
    await openForm(page);
    await page.keyboard.type("Second lab");
    await page.getByRole("textbox", { name: "Address", exact: true }).focus();
    await page.keyboard.type(machine.address);
    await page.getByLabel("Fleet key", { exact: true }).focus();
    // As `cat` prints it: with its newline, after a stray space.
    await page.keyboard.insertText(` ${machine.keyFile()}`);
    await page.keyboard.press("Enter");

    const heading = page.getByRole("heading", { level: 3, name: "Second lab" });
    await expect(heading).toBeFocused({ timeout: ADD_ANSWER_MS });
    const card = page.getByRole("article", { name: "Second lab" });
    await expect(card.getByText(shortId!, { exact: true })).toBeVisible();
    await expect(card.getByText("Reachable", { exact: true })).toBeVisible({ timeout: ADD_ANSWER_MS });
    await expect(page.getByText(/checks each machine when you open this screen, then every 10 seconds/)).toBeVisible();

    const check = card.getByRole("button", { name: "Check Second lab" });
    await check.focus();
    // A press during a timed check is ignored (one check at a time): wait for it to end.
    await expect(check).not.toHaveAttribute("aria-disabled", "true", { timeout: CHECK_ANSWER_MS });
    await page.keyboard.press("Enter");
    await expect(card.getByText("Checked Second lab: reachable.")).toBeAttached({ timeout: CHECK_ANSWER_MS });
    await expect(check).toBeFocused();

    await machine.stop();
    // A press during a timed check is ignored (one check at a time): wait for it to end.
    await expect(check).not.toHaveAttribute("aria-disabled", "true", { timeout: CHECK_ANSWER_MS });
    await page.keyboard.press("Enter");
    await expect(card.getByText("Nothing at that address accepted the connection.")).toBeVisible({ timeout: CHECK_ANSWER_MS });
    await expect(card.getByText(/^Last known, from /)).toBeVisible();
    await noPageScroll(page, 390);

    await machine.start();
    // A press during a timed check is ignored (one check at a time): wait for it to end.
    await expect(check).not.toHaveAttribute("aria-disabled", "true", { timeout: CHECK_ANSWER_MS });
    await page.keyboard.press("Enter");
    await expect(card.getByText("Checked Second lab: reachable.")).toBeAttached({ timeout: CHECK_ANSWER_MS });
    await expect(card.getByText("Reachable", { exact: true })).toBeVisible();

    const remove = card.getByRole("button", { name: "Remove Second lab" });
    await expect(remove).not.toHaveAttribute("aria-disabled", "true", { timeout: CHECK_ANSWER_MS });
    await remove.focus();
    await page.keyboard.press("Enter");
    const question = page.getByRole("region", { name: "Remove this machine?" });
    await expect(question).toContainText("Nothing on the machine changes");
    const confirm = page.getByRole("button", { name: "Remove the machine", exact: true });
    await expect(confirm).toBeVisible();
    await confirm.focus();
    await page.keyboard.press("Enter");
    await expect(page.getByText("Removed Second lab. Nothing on the machine changed.")).toBeFocused();
    await expect(page.getByRole("heading", { name: "No machines yet" })).toBeVisible();
    expect(await (await page.request.get("/api/fleet/machines")).json()).toEqual([]);

    // The key went once, in the add's JSON body, to this lab; never in an address.
    expect(keyBodies).toEqual(["POST /api/fleet/machines"]);
    expect(keyed).toEqual([]);
    expect(elsewhere).toEqual([]);
  } finally {
    await machine.remove();
    await forgetMachinesAt(test.info().project.use.baseURL!, machine.address);
  }
});
