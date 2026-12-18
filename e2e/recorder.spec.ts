import { expect, test, type Locator } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { readFile } from "node:fs/promises";

/** HTTP protocol fixtures exercise the browser. No model, Outpost or Docker process is started. */
for (const theme of ["light", "dark"] as const) {
  for (const width of [390, 1280]) {
    test(`recorder lifecycle and replay with labelled protocol fixtures at ${width}px in ${theme}`,
      async ({ page, context, baseURL }, info) => {
        const errors: string[] = [];
        const writes: string[] = [];
        const origin = new URL(baseURL!).origin;
        const date = "2026-11-30T12:00:00Z";
        const sid = "fixture-session";
        const tag = "synthetic-protocol-fixture:local";
        const root = "/api/recorder";
        const prefix = root + "/sessions/" + sid;
        const source = "Synthetic fixture revision";
        const capture = { id: sid, created_at: date, state: "idle", active_turn_id: null as string | null,
          metadata: { model: tag, source_revision: source, model_bytes: 48, images: { ollama: "synthetic fixture image" } } };
        const docs: Record<string, unknown>[] = [];
        const turns: { id: string; question: string; state: string; outpost_result: null }[] = [];
        const exchanges: Record<string, unknown>[] = [];
        const bindings: Record<string, unknown> = {};
        const results: Record<string, Record<string, unknown>> = {};
        const wire = { request: JSON.stringify({ model: tag, messages: [{ role: "system", content: "Synthetic fixture instructions." },
          { role: "user", content: "Synthetic fixture: café <script>test</script>." }], fixture_extra: true }),
          response: '{"message":{"content":"Synthetic fixture reply [1] [9]."},"done":true,"eval_count":5}\n' };
        let prepared = false, running = false, saved = false, checked = false;
        let sequence = 0;
        let exported: Buffer | null = null;
        type Op = { id: string; kind: string; state: string; turn_id: string | null; session_id: string | null; cancel_requested: boolean; error: null };
        let operation: Op | null = null;
        const observation = { checked_at: date, model: tag, version: "fixture", digest: "fixture", outpost: { interfaces: ["lo"], http_blocked: true, dns_blocked: true, raw_ollama_blocked: true }, ollama: { interfaces: ["lo"], http_blocked: true, dns_blocked: true } };
        page.on("pageerror", error => errors.push(error.message));
        page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
        await context.route("**/*", route => {
          const url = new URL(route.request().url());
          if (url.origin === origin && !url.pathname.startsWith(root)) return route.fallback();
          errors.push("Non-local request: " + route.request().url());
          return route.abort();
        });
        await context.routeWebSocket(url => url.origin !== origin, socket => {
          errors.push("Non-local socket: " + socket.url()); return socket.close();
        });
        // The shared deletion's preview and confirmation of the fixture capture (server: kind `recorder-session`).
        const deletion = "/api/deletions/recorder-session/" + sid;
        const listed = { kind: "saved capture", id: sid, name: `Saved capture ${sid} with ${tag}, 2026-11-30 12:00`, path: "captures/" + sid, files: 4, bytes: 2048, used_by: [] };
        await context.route(url => url.origin === origin && url.pathname === deletion, async route => {
          if (route.request().method() === "GET") return route.fulfill({ json: { kind: "recorder-session", id: sid, noun: "saved capture", items: [listed],
            files: 4, bytes: 2048, elsewhere: [], used_by: [], working: null, blocked: false, token: "1.fixture", expires_in: 600 } });
          writes.push("POST " + deletion);
          expect(route.request().postDataJSON()).toEqual({ token: "1.fixture" });
          saved = false;
          return route.fulfill({ json: { deleted: [listed], files: 4, bytes: 2048, elsewhere: [], finished: [], cleanup_pending: false } });
        });
        await context.route(url => url.origin === origin && (url.pathname === root || url.pathname.startsWith(root + "/")), async route => {
          const req = route.request();
          const url = new URL(req.url());
          const path = url.pathname;
          const send = (value: unknown, status = 200) => route.fulfill({ status, json: value });
          if (req.method() === "GET") {
            if (path === root) return send({ setup: { capture_root: "/synthetic-fixture/captures", source_revision: source,
              prepared: prepared ? { helper: "fixture-helper", outpost: "fixture-outpost" } : {}, missing_prepared_assets: prepared ? [] : ["helper", "outpost"] },
              runtime: { state: running ? "running" : "stopped", session_id: running ? sid : null,
                isolation: checked && running ? observation : null, error: null }, operation,
              history: saved ? [{ ...capture, turn_count: turns.length, exchange_count: exchanges.length }] : [] });
            if (path === prefix) return send({ capture: { ...capture, turns, exchanges }, session: { session_id: sid, documents: docs,
              turns: bindings, confirmed_turn_ids: Object.keys(results), last_isolation: checked ? observation : null } });
            if (path.endsWith("/result")) return send(results[path.split("/").at(-2)!]);
            if (path.includes("/exchanges/")) {
              const body = Buffer.from(wire[path.split("/").at(-1)! as keyof typeof wire]);
              return send({ total_bytes: body.length, shown_bytes: body.length, truncated: false, base64: body.toString("base64") });
            }
            if (path.endsWith("/export")) {
              const files: Record<string, string> = { "manifest.json": JSON.stringify({ ...capture, turns, exchanges }),
                "session.json": JSON.stringify({ session_id: sid, documents: docs, turns: bindings }) };
              for (const exchange of exchanges) for (const [kind, bytes] of Object.entries(wire)) files[`${exchange.id}.${kind}`] = bytes;
              for (const [id, result] of Object.entries(results)) files[id + ".outpost.json"] = JSON.stringify(result);
              exported = execFileSync("python3", ["-c", [
                "import io,json,sys,zipfile", "b=io.BytesIO()", "with zipfile.ZipFile(b,'w') as z:",
                " for name,body in json.load(sys.stdin).items(): z.writestr(name,body)", "sys.stdout.buffer.write(b.getvalue())",
              ].join("\n")], { input: JSON.stringify(files) });
              return route.fulfill({ headers: { "Content-Type": "application/zip", "Content-Disposition": 'attachment; filename="fixture.zip"' }, body: exported });
            }
          }
          writes.push(req.method() + " " + path);
          const body = req.postDataJSON();
          const action = path.split("/").at(-1)!;
          const kind = ({ documents: "import", turns: "turn", cancel: "turn" } as Record<string, string>)[action] ?? action;
          let tid: string | null = null;
          if (action === "prepare") prepared = true;
          else if (action === "start") { expect(body.model).toBe(tag); running = saved = true; }
          else if (action === "check") { expect(body.session_id).toBe(sid); checked = true; }
          else if (action === "stop") { expect(body.session_id).toBe(sid); running = false; }
          else if (action === "documents") docs.push({ id: "fixture-doc", name: body.name, bytes: Buffer.byteLength(body.text), state: "ready",
            document_id: "outpost-fixture", extraction: "done", text_chars: body.text.length });
          else if (action === "turns") {
            expect(body.use_library).toBe(true);
            tid = "fixture-turn-" + (turns.length + 1);
            const state = docs.length ? "complete" : "nothing-found";
            const message = { state, text: docs.length ? "Synthetic fixture reply [1] [9]." : "", used: docs.length ? [1] : [],
              unsupported: docs.length ? [9] : [], repointed: [], omitted: 0, sources: docs.length ? [{ marker: 1, quote: "Synthetic fixture passage." }] : [],
              blocks: docs.length ? [{ t: "paragraph", c: [{ t: "text", v: "Synthetic fixture reply [1]." }] }] : [] };
            bindings[tid] = { conversation_id: "fixture-conversation", assistant_id: tid, use_library: true };
            results[tid] = { message, state, conversation_id: "fixture-conversation", assistant_id: tid, session_id: sid, turn_id: tid, source: "read", observed_at: date };
            turns.push({ id: tid, question: body.text, state: "complete", outpost_result: null });
            if (turns.length === 3) {
              capture.active_turn_id = tid;
              capture.state = "recording";
              turns.at(-1)!.state = "recording";
              delete results[tid];
            }
            if (docs.length) exchanges.push({ id: "fixture-exchange-" + tid, phase: "turn", turn_id: tid, method: "POST", path: "/api/chat", protocol: "native",
              created_at: date, state: "complete", status: 200, request_bytes: Buffer.byteLength(wire.request), response_bytes: Buffer.byteLength(wire.response),
              first_byte_ms: 12, elapsed_ms: 31, usage: { eval_count: 5 }, backend_timings_ns: {}, terminal_observed: true, stop_reason: null, error: null });
          } else if (action === "cancel") {
            tid = capture.active_turn_id;
            expect(path).toBe(prefix + "/turns/" + tid + "/cancel");
            capture.active_turn_id = null;
            capture.state = "idle";
            turns.at(-1)!.state = "cancelled";
            exchanges.at(-1)!.state = "cancelled";
            results[tid!] = { state: "stopped", source: "stop", observed_at: date, session_id: sid, turn_id: tid,
              assistant_id: tid, conversation_id: "fixture-conversation", message: { state: "stopped", text: "Synthetic partial reply", blocks: [] } };
          } else { errors.push("Unexpected fixture route " + path); return send({}, 404); }
          operation = { id: action === "cancel" ? operation!.id : String(++sequence), kind, state: capture.active_turn_id ? "running" : "succeeded", error: null, session_id: action === "prepare" ? null : sid, turn_id: tid, cancel_requested: action === "cancel" };
          return send({ operation: { ...operation, state: "running" } }, 202);
        });
        await page.setViewportSize({ width, height: 844 });
        await page.addInitScript(selected => localStorage.setItem("modellab.theme", selected), theme);
        await page.goto("/recorder");
        const main = page.getByRole("main");
        const press = async (locator: Locator) => { await expect(locator).toBeEnabled(); await locator.focus(); await expect(locator).toBeFocused(); await locator.press("Enter"); };
        const button = (name: string) => main.getByRole("button", { name, exact: true });
        const nav = main.getByRole("navigation", { name: "Recorder views" });
        const fit = async () => {
          expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
          expect(await main.evaluate(m => m.scrollWidth)).toBeLessThanOrEqual(width);
        };
        await expect(page).toHaveTitle("Outpost recorder · Model lab");
        await expect(main.getByRole("img", { name: "Inside the offline recorder" })).toBeVisible();
        expect(writes).toEqual([]);
        await fit();
        if (process.env.MODELLAB_LEARNING_SCREENSHOTS) await page.screenshot({ path: info.outputPath("recorder-setup.png") });
        await press(button("Prepare"));
        await expect(main.getByText("Preparing images · succeeded")).toBeVisible();
        const model = main.getByLabel("Installed Ollama model tag", { exact: true });
        await model.fill(tag);
        await press(button("Start"));
        await expect(button("Check")).toBeEnabled();
        await press(button("Check"));
        await expect(main.getByText("Blocked", { exact: true })).toHaveCount(5);
        await press(nav.getByRole("link", { name: "Ask Outpost" }));
        const question = main.getByLabel("Question", { exact: true });
        await question.fill("Synthetic fixture: an absent subject?");
        await expect(button("Ask Outpost")).toBeDisabled();
        await press(button("Test an empty library"));
        await press(main.getByRole("link", { name: "Inspect this turn" }));
        await press(button("5. Outpost answer"));
        await expect(main.getByText(/zero model calls/)).toBeVisible();
        await press(nav.getByRole("link", { name: "Ask Outpost" }));
        await main.getByLabel("Filename", { exact: true }).fill("fixture.md");
        await main.getByLabel("Document text", { exact: true }).fill("Synthetic fixture passage.");
        await press(button("Import document"));
        await expect(main.getByText("fixture.md", { exact: true })).toBeVisible();
        await question.fill("Synthetic fixture: what was supplied?");
        await press(button("Ask Outpost"));
        await press(main.getByRole("link", { name: "Inspect this turn" }));
        await press(button("3. Messages and tools"));
        await press(main.locator("summary").filter({ hasText: /^Message 2 · user$/ }));
        await expect(main.getByLabel("Message 2 content")).toContainText("<script>test</script>");
        await press(button("4. Ollama exchanges"));
        await expect(main.getByText("Durations reported by Ollama")).toBeVisible();
        await fit();
        await press(nav.getByRole("link", { name: "Ask Outpost" }));
        await question.fill("Synthetic fixture: stop this reply");
        await press(button("Ask Outpost"));
        await press(button("Stop reply"));
        await press(main.getByRole("link", { name: "Inspect this turn" }));
        await press(button("5. Outpost answer"));
        await expect(main.getByText("Synthetic partial reply", { exact: true })).toBeVisible();
        await press(nav.getByRole("link", { name: "Set up" }));
        await press(button("Stop setup"));
        await press(nav.getByRole("link", { name: "Inspect captures" }));
        await main.getByRole("combobox", { name: "Recorded turn", exact: true }).selectOption("fixture-turn-2");
        await press(button("5. Outpost answer"));
        await page.reload();
        await expect(main.getByLabel("Saved answer text", { exact: true })).toHaveText("Synthetic fixture reply [1] [9].");
        const final = main.getByRole("heading", { name: "Final Outpost answer" });
        await final.scrollIntoViewIfNeeded();
        await fit();
        if (process.env.MODELLAB_LEARNING_SCREENSHOTS) await page.screenshot({ path: info.outputPath("recorder-replay.png") });
        // The export is a real link (lab-12e item 7): it downloads by keyboard and by mouse.
        const exportLink = main.getByRole("link", { name: "Export exact capture" });
        for (const how of ["keyboard", "mouse"] as const) {
          const download = page.waitForEvent("download");
          if (how === "keyboard") await press(exportLink);
          else await exportLink.click();
          const file = await download;
          expect(file.suggestedFilename(), how).toBe("fixture.zip");
          expect(await readFile((await file.path())!), how).toEqual(exported);
        }
        await press(button("Delete capture"));
        // The shared deletion question: focused, listing the capture folder the fixture's preview names.
        const deleting = main.getByRole("region", { name: "Delete this saved capture?" });
        await expect(deleting).toBeFocused();
        await expect(deleting.getByText(`captures/${sid}`, { exact: true })).toBeVisible();
        await fit();
        await page.keyboard.press("Escape");
        await expect(button("Delete capture")).toBeFocused();
        await press(button("Delete capture"));
        await press(button("Confirm deletion"));
        await expect(main.getByRole("heading", { name: "Saved captures", exact: true })).toBeFocused();
        await expect(main.getByRole("heading", { name: "No saved captures yet" })).toBeVisible();
        expect(writes.filter(path => path.endsWith("/turns"))).toHaveLength(3);
        await press(main.getByRole("link", { name: "Recorder guide" }));
        await expect(main.getByRole("heading", { name: "Record and inspect an Outpost chat", exact: true })).toBeVisible();
        await expect(main.locator(".guide-diagram img")).toHaveCount(5);
        await expect(main.getByRole("link", { name: "Runtime requirements and defaults" })).toHaveAttribute("href", "/guides/runtime-recorder");
        await fit();
        expect(errors).toEqual([]);
      });
  }
}
