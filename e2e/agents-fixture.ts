import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

/**
 * The Agents lab's fake for the end-to-end suite. The page's own overview comes from the
 * real server; a saved run, its context and the team run are served from evidence recorded
 * from a real run on the owner's Mac (web/src/features/agents/testEvidence.json). Connect is
 * faked as "Ollama not running", so no model is contacted.
 */
export const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/testEvidence.json", import.meta.url), "utf-8"));
const root = "/api/agents";

export async function guard(page: Page, baseURL: string, saved = false) {
  const origin = new URL(baseURL).origin;
  const posts: string[] = [];
  await page.context().route("**/*", route => new URL(route.request().url()).origin === origin ? route.fallback() : route.abort());
  await page.route(url => url.pathname.startsWith(root), async route => {
    const req = route.request();
    const path = new URL(req.url()).pathname;
    if (req.method() !== "GET") posts.push(`${req.method()} ${path}`);
    if (path === `${root}/connect`) return route.fulfill({ status: 502, json: { error: { code: "ollama_connection",
      message: "Ollama is not answering at http://127.0.0.1:11434.", hint: "Start Ollama on this computer, then try again." } } });
    if (!saved) return route.fallback();
    const record = evidence.record, team = evidence.team;
    const summary = (r: typeof record, passed: boolean) => ({ id: r.id, group: r.group, repeat: r.repeat, of: r.of, kind: r.kind, pattern: r.pattern,
      created_at: r.created_at, state: r.state, ended: r.ended, settings: r.settings, totals: r.totals, task_id: r.task.id, model: r.model.name, passed });
    if (path === root) return route.fulfill({ json: { ...evidence.overview, runs: [summary(record, true), summary(team, false)], runs_total: 2 } });
    if (path === `${root}/runs/${record.id}`) return route.fulfill({ json: record });
    if (path === `${root}/runs/${team.id}`) return route.fulfill({ json: team });
    if (path.endsWith("/context")) return route.fulfill({ json: evidence.context });
    return route.fallback();
  });
  return posts;
}
