import type { SavedModelFormat } from "../../api/types";

export const stageIds = ["text", "tokeniser", "ids", "embeddings", "layers", "predictions", "loss", "gradients", "update"] as const;
export type StageId = typeof stageIds[number];
export const microscopeViews = ["architecture", "tensors", "targets", "token-frequencies", "embeddings", "debugger", "prompt", "metrics"] as const;
type MicroscopeView = typeof microscopeViews[number];
/** The three ways to read a save (`ReadingModes`), as the address spells them. */
export const readingModes = ["learn", "explore", "inspect"] as const;
export type AddressMode = typeof readingModes[number];
/** The mode a reading opens in when the address names none: the stages in Learn, a view in Inspect. */
export const defaultMode = (view: MicroscopeView | undefined): AddressMode => view ? "inspect" : "learn";
const tensorName = /^[a-z][a-z0-9_.]{0,79}$/;

type RequestedStep = number | "invalid";
export interface MicroscopeRoute {
  runId?: string;
  step?: RequestedStep;
  format?: SavedModelFormat | "invalid";
  compare?: RequestedStep;
  panel?: StageId;
  view?: MicroscopeView;
  tensor?: string;
  /** How the save is read. The address leaves out the view's own default (`defaultMode`). */
  mode?: AddressMode;
}

function readStep(search: URLSearchParams, field: "step" | "compare"): RequestedStep | undefined {
  const values = search.getAll(field);
  if (!values.length) return undefined;
  const value = values[0] ?? "";
  return values.length === 1 && /^(0|[1-9][0-9]*)$/.test(value) && Number.isSafeInteger(Number(value))
    ? Number(value) : "invalid";
}

export function readSavedModelFormat(search: URLSearchParams, field = "format"): MicroscopeRoute["format"] {
  const formats = search.getAll(field);
  if (!formats.length) return undefined;
  const [format] = formats;
  return formats.length === 1 && (format === "checkpoint" || format === "snapshot") ? format : "invalid";
}

export function readMicroscopeRoute(search: URLSearchParams): MicroscopeRoute {
  const runs = search.getAll("run");
  const panel = stageIds.find(id => id === search.get("panel"));
  const runId = runs.length === 0 ? undefined : runs.length === 1 && /^[a-f0-9]{12}$/.test(runs[0] ?? "") ? runs[0] : "invalid";
  const views = search.getAll("view");
  const view = views.length === 1 ? microscopeViews.find(value => value === views[0]) : undefined;
  const tensors = search.getAll("tensor");
  const tensor = view === "tensors" && tensors.length === 1 && tensorName.test(tensors[0] ?? "") ? tensors[0] : undefined;
  const modes = search.getAll("mode");
  const mode = modes.length === 1 ? readingModes.find(value => value === modes[0]) : undefined;
  return { runId, step: readStep(search, "step"), format: readSavedModelFormat(search), compare: readStep(search, "compare"), panel, view, tensor,
    mode: mode === defaultMode(view) ? undefined : mode };
}

/** A recorded reply uses an opaque key for A. Ordinary selection uses saved-step choices. */
export function microscopeSearch({ runId, step, format, compare, panel, view, tensor, mode, reply }: MicroscopeRoute & {
  reply?: string | null;
}): URLSearchParams {
  const search = new URLSearchParams();
  if (reply) search.set("reply", reply);
  else if (runId) search.set("run", /^[a-f0-9]{12}$/.test(runId) ? runId : "invalid");
  for (const [key, value] of [["step", reply ? undefined : step], ["compare", compare]] as const) {
    if (value !== undefined) search.set(key, typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? String(value) : "invalid");
  }
  if (!reply && format !== undefined) search.set("format", format);
  if (panel) search.set("panel", panel);
  if (view) search.set("view", view);
  if (view === "tensors" && tensor && tensorName.test(tensor)) search.set("tensor", tensor);
  if (!reply && mode && readingModes.includes(mode) && mode !== defaultMode(view)) search.set("mode", mode);
  return search;
}

/** Every parameter a microscope address may hold; `microscopeSearch` writes no others. */
const addressKeys = new Set(["reply", "run", "step", "compare", "format", "panel", "view", "tensor", "mode"]);

/**
 * The address without anything else (an old link's prompt, token IDs or consent), or
 * null when there is nothing to remove. The route's loader applies it before the
 * screen renders, so such text is never committed to the address or its history.
 */
export function withoutUnknownParameters(search: URLSearchParams): URLSearchParams | null {
  const kept = new URLSearchParams([...search].filter(([key]) => addressKeys.has(key)));
  return kept.size === search.size ? null : kept;
}

export function microscopePath(runId?: string, step?: number): string {
  const search = microscopeSearch({ runId, step });
  return search.size > 0 ? `/microscope?${search}` : "/microscope";
}
