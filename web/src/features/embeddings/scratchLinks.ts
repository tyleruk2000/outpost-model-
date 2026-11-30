function encoderPath(view: "inspect" | "evaluate", runId: string, step?: number | string | null): string {
  const params = new URLSearchParams({ run: runId });
  if (step != null) params.set("step", String(step));
  return `/embeddings/${view}?${params}`;
}

/** Pass on an explicit step as written so the inspector can validate it. */
export function inspectEncoderPath(runId: string, step?: number | string | null): string {
  return encoderPath("inspect", runId, step);
}

/** Open retrieval evaluation with this encoder and, when given, its exact step. */
export function evaluateEncoderPath(runId: string, step?: number | null): string {
  return encoderPath("evaluate", runId, step);
}
