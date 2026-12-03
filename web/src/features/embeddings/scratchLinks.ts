import type { Split } from "./api";

export interface RankInspection {
  run: string;
  bundle: string;
  step: number;
  revision: string;
  split: Split;
  question: string;
  passage: string;
}

function encoderPath(view: "inspect" | "evaluate", runId: string | null | undefined, step?: number | string | null): string {
  const params = new URLSearchParams();
  if (runId != null) params.set("run", runId);
  if (step != null) params.set("step", String(step));
  return `/embeddings/${view}${params.size ? `?${params}` : ""}`;
}

/** Pass on an explicit step as written so the inspector can validate it. */
export function inspectEncoderPath(runId: string | null | undefined, step?: number | string | null): string {
  return encoderPath("inspect", runId, step);
}

/** Keep explicit input so evaluation can say why a requested step is unavailable. */
export function evaluateEncoderPath(runId: string | null | undefined, step?: number | string | null): string {
  return encoderPath("evaluate", runId, step);
}
