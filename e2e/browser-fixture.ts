import { readFileSync } from "node:fs";
import type { Page } from "@playwright/test";

/**
 * The Agents lab's Browser agent tab for the end-to-end suite. Fixed-script runs are real:
 * the server runs them on its authored shop, with no model. Saved model runs are served from
 * evidence recorded from real qwen3 runs on the owner's Mac
 * (web/src/features/agents/browserEvidence.json). Connect is faked as "Ollama not running",
 * so no model is contacted, and every other origin is refused.
 */
export const evidence = JSON.parse(readFileSync(new URL("../web/src/features/agents/browserEvidence.json", import.meta.url), "utf-8"));
export const root = "/api/agents";

/** Only the lab's own origin; Connect answers "not running"; with `saved`, the evidence runs are served. Returns the non-GET requests. */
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
    for (const name of ["failed", "injection", "noaction", "wrong", "waiting", "approved", "script"]) {
      if (path === `${root}/runs/${evidence[name].id}`) return route.fulfill({ json: evidence[name] });
    }
    if (path.endsWith("/calls/1/context")) return route.fulfill({ json: evidence.context });
    return route.fallback();
  });
  return sent;
}
