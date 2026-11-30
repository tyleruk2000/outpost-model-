import type { Fields } from "./types";

export function object(value: unknown): Fields | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Fields : undefined;
}
export function shown(value: unknown) {
  if (value == null) return "Unavailable";
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}
export const stateLabel = (state: string) => ({
  recording: "Recording", complete: "Complete", failed: "Failed", partial: "Partial", interrupted: "Interrupted",
  stopped: "Stopped", cancelled: "Cancelled", running: "Running", succeeded: "Succeeded", cleanup_required: "Cleanup required",
}[state] ?? state);

export function DataText({ value, label = "Recorded text" }: { value: unknown; label?: string }) {
  const full = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  if (full === undefined || value === null) return <p>Unavailable</p>;
  if (full === "") return <p>Empty text</p>;
  // Keep large replies and arrays from turning into megabytes of DOM text.
  const limit = 8000;
  return <div><pre tabIndex={0} aria-label={label}>{full.slice(0, limit)}</pre>
    {full.length > limit && <p>Preview shortened. The exact saved value is in the capture export.</p>}</div>;
}
export function Facts({ rows }: { rows: [string, unknown][] }) {
  return <dl className="rec-facts">{rows.map(([name, value]) =>
    <div key={name}><dt>{name}</dt><dd>{shown(value)}</dd></div>)}</dl>;
}
