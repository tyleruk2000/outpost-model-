/**
 * Small pieces the narrow-model screen's sections share, after the distillation screen's: a
 * refusal in the server's own words (its message, hint and code), a status line that takes focus
 * after an action, and the time and load beside a record.
 */
import { forwardRef, type ReactNode, useEffect, useRef } from "react";
import { ApiError } from "../../api/client";
import { formatDate } from "../../components/format";
import type { LabError, Load } from "./narrowApi";

/** The server's refusal, as it words it: message, hint and code. Focused when it appears, so a keyboard user hears it. */
export const Refusal = forwardRef<HTMLDivElement, { error: unknown }>(function Refusal({ error }, ref) {
  const info: LabError = error instanceof ApiError ? { code: error.code, message: error.message, hint: error.hint }
    : { code: "unknown", message: error instanceof Error ? error.message : "Something went wrong.", hint: null };
  return <div className="nm-refusal" role="alert" tabIndex={-1} ref={ref}>
    <p>{info.message}</p>
    {info.hint && <p>{info.hint}</p>}
    <p><code>{info.code}</code></p>
  </div>;
});

/** A record's own error (a run that failed or stopped with a reason), in the server's words. */
export function RecordError({ error }: { error: LabError }) {
  return <div className="nm-refusal">
    <p>{error.message}</p>
    {error.hint && <p>{error.hint}</p>}
    <p><code>{error.code}</code></p>
  </div>;
}

/** Focus `ref` whenever `key` changes to something (after a press: its result or its refusal), once it is drawn. */
export function useFocusOn(key: unknown) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (key) ref.current?.focus();
  }, [key]);
  return ref;
}

/** A live status line, focusable so focus can move to it after a press. */
export const Status = forwardRef<HTMLDivElement, { children: ReactNode }>(function Status({ children }, ref) {
  return <div className="nm-status" role="status" aria-live="polite" tabIndex={-1} ref={ref}>{children}</div>;
});

export const loadWords = (load: Load | null | undefined) => load?.load_1m == null ? "load average not recorded"
  : `load average ${load.load_1m.toFixed(1)}${load.cores ? ` on ${load.cores} cores` : ""}`;

export const when = (iso: string | null | undefined) => iso ? formatDate(iso) : "not recorded";

export const seconds = (value: number) => `${Math.round(value).toLocaleString("en-GB")} s`;
