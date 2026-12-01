export const stageIds = ["text", "tokeniser", "ids", "embeddings", "layers", "predictions", "loss", "gradients", "update"] as const;
export type StageId = typeof stageIds[number];

type RequestedStep = number | "invalid";
export interface MicroscopeRoute {
  runId?: string;
  step?: RequestedStep;
  compare?: RequestedStep;
  panel?: StageId;
  view?: "tensors";
}

function readStep(search: URLSearchParams, field: "step" | "compare"): RequestedStep | undefined {
  const values = search.getAll(field);
  if (!values.length) return undefined;
  const value = values[0] ?? "";
  return values.length === 1 && /^(0|[1-9][0-9]*)$/.test(value) && Number.isSafeInteger(Number(value))
    ? Number(value) : "invalid";
}

export function readMicroscopeRoute(search: URLSearchParams): MicroscopeRoute {
  const runs = search.getAll("run");
  const panel = stageIds.find(id => id === search.get("panel"));
  const runId = runs.length === 0 ? undefined : runs.length === 1 && /^[a-f0-9]{12}$/.test(runs[0] ?? "") ? runs[0] : "invalid";
  const views = search.getAll("view");
  const view = views.length === 1 && views[0] === "tensors" ? "tensors" : undefined;
  return { runId, step: readStep(search, "step"), compare: readStep(search, "compare"), panel, view };
}

/** Only a run, saved step numbers and known workspace views can travel in the address. */
export function microscopeSearch({ runId, step, compare, panel, view }: MicroscopeRoute): URLSearchParams {
  const search = new URLSearchParams();
  if (runId) search.set("run", /^[a-f0-9]{12}$/.test(runId) ? runId : "invalid");
  for (const [key, value] of [["step", step], ["compare", compare]] as const) {
    if (value !== undefined) search.set(key, typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? String(value) : "invalid");
  }
  if (panel) search.set("panel", panel);
  if (view === "tensors") search.set("view", view);
  return search;
}

export function microscopePath(runId?: string, step?: number): string {
  const search = microscopeSearch({ runId, step });
  return search.size > 0 ? `/microscope?${search}` : "/microscope";
}
