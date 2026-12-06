import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

/**
 * The Agents lab's Workflows tab fakes for the end-to-end suite. The overview comes from
 * the real server; saved workflow runs are served from evidence recorded from real runs on
 * the owner's Mac (web/src/features/agents/workflowEvidence.json), and the durable steps
 * runs from runs made by the server's own code against the tests' scripted fake Ollama
 * (durableEvidence.json). Connect is faked as "Ollama not running", and the approval is
 * answered here, so no model is contacted and nothing is written.
 */
export const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/workflowEvidence.json", import.meta.url), "utf-8"));
export const durable = JSON.parse(readFileSync(new URL("../web/src/features/agents/durableEvidence.json", import.meta.url), "utf-8"));
export const root = "/api/agents";

/** Only the lab's own origin; the agents routes faked as above. Returns the requests that were not GETs. */
export async function guard(page: Page, baseURL: string, saved = false) {
  const origin = new URL(baseURL).origin;
  const sent: string[] = [];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") sent.push(`${req.method()} ${path}`);
    if (path === `${root}/connect`) return route.fulfill({ status: 502, json: { error: { code: "ollama_connection",
      message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } });
    if (!saved) return route.fallback();
    if (path === root) return route.fulfill({ json: evidence.overview });
    for (const name of ["chain", "routing", "votes", "evaluator", "sections", "approval"]) {
      const record = evidence[name];
      if (path === `${root}/runs/${record.id}`) return route.fulfill({ json: record });
    }
    if (path.endsWith("/approval")) {
      const a = evidence.approval;
      return route.fulfill({ json: { ...a, state: "complete", ended: "approved", approval: { ...a.approval, state: "approved" },
        check: { passed: false, reasons: [], rule: "Passes when the answer contains the number 42." } } });
    }
    if (path.endsWith("/note")) return route.fulfill({ json: { text: `${evidence.approval.approval.arguments.line}\n` } });
    if (path.endsWith("/context")) return route.fulfill({ json: evidence.context });
    return route.fallback();
  });
  return sent;
}

/** The durable steps run, interrupted after its write; Resume answers with the resumed run. Returns the Resume bodies. */
/** The durable runs, served from the recorded evidence. With `leftRunning`, the interrupted run is served as
 * a stopped lab leaves it: saved as running, which the server marks `left_running` in the run and the list. */
export async function serveDurable(page: Page, baseURL: string, { leftRunning = false } = {}) {
  const origin = new URL(baseURL).origin;
  const posted: string[] = [];
  let resumed = false;
  const interrupted = leftRunning ? { ...durable.interrupted, state: "running", ended: null, ended_detail: null, left_running: true } : durable.interrupted;
  const runs = leftRunning ? durable.runs.map(r => r.id === durable.interrupted.id ? { ...r, state: "running", ended: null, left_running: true } : r) : durable.runs;
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    const id = durable.interrupted.id;
    if (path === root) return route.fulfill({ json: { ...evidence.overview, runs, limits: durable.limits,
      workflows: durable.workflows, workflow_tasks: durable.workflow_tasks, active: null } });
    if (path === `${root}/runs/${id}/resume`) { posted.push(req.postData() ?? ""); resumed = true;
      return route.fulfill({ status: 202, json: { group: "g", kind: "workflow", task_id: "water-needed", pattern: "durable", model: "qwen3:0.6b",
        state: "complete", done: 1, total: 1, run_ids: [id], error: null, current: null } }); }
    if (path === `${root}/runs/${id}`) return route.fulfill({ json: resumed ? durable.resumed : interrupted });
    if (path === `${root}/runs/${id}/notes`) return route.fulfill({ json: durable.notes });
    return route.fallback();
  });
  return posted;
}
