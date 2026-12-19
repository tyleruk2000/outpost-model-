import { useEffect, useRef, useState } from "react";
import { ApiError } from "../../../api/client";
import { observeStep } from "../modelState";
import { canReadSavedEvidence, type MicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import {
  cancelProjection, ProjectionError, projectionStatus, startProjection, type Progress, type Receipt, type Ready, verifyProjection,
} from "./embeddingsApi";

type Pin = (step: number, signal: AbortSignal) => Promise<MicroscopeSelection>;
type Session = {
  controller: AbortController; ticket?: string; ready?: Ready; claiming?: boolean;
  starting?: Promise<string>; cancellation?: AbortController;
};
// `kept`: the last map read from public saves, kept in the page after the lab's copy expired.
type Status = { phase: "idle"; notice?: string; kept?: Receipt } | { phase: "pinning"; notice?: string } | { phase: "working"; working: Progress } |
  { phase: "ready"; receipt: Receipt; expiresAt: number } | { phase: "error"; error: unknown } |
  { phase: "cancelling"; notice?: string; error?: unknown };

// These responses from start are issued before a job is accepted.
const startRefusals = new Map<string, number>([
  ["projection_busy", 409], ["projection_unavailable", 404], ["projection_worker_failed", 503],
  ["invalid_request", 422], ["model_state_request_too_large", 413], ["model_state_cancelled", 400],
  ["reset_busy", 409], ["reset_failed", 503], ["access_required", 401],
]);

function startOutcome(error: unknown): ApiError {
  if (error instanceof ProjectionError && startRefusals.get(error.code) === error.status) return error;
  return new ApiError({
    status: error instanceof ApiError ? error.status : 0,
    code: "projection_start_unconfirmed",
    message: "The lab did not confirm whether the analysis started.",
    hint: "Try another analysis. The lab will check whether it can start another.",
  });
}

function wait(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    signal.throwIfAborted();
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    function abort() {
      window.clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener("abort", abort, { once: true });
  });
}

export function useProjectionSession(pair: MicroscopeSelectionPair, onPrivateRefusal?: (value: boolean) => void, pinStep?: Pin) {
  const { primary, comparison } = pair;
  const session = useRef<Session | null>(null);
  const pins = useRef(new Map<number, string>());
  const [status, setStatus] = useState<Status>({ phase: "idle" });
  const [claiming, setClaiming] = useState(false);

  function canRead(signal?: AbortSignal) {
    return canReadSavedEvidence(pair.authorise, signal);
  }

  function dispose(current: Session) {
    current.controller.abort();
    current.cancellation?.abort();
    if (current.ticket) void cancelProjection(current.ticket).catch(() => {});
  }

  useEffect(() => () => {
    const current = session.current;
    session.current = null;
    if (current) dispose(current);
  }, []);

  function finish(current: Session, next: Status) {
    if (session.current !== current) return;
    session.current = null;
    setClaiming(false);
    setStatus(next);
  }

  async function clear(notice?: string, kept?: Receipt) {
    const current = session.current;
    if (!current || current.cancellation) return;
    const cancellation = new AbortController();
    current.cancellation = cancellation;
    current.controller.abort();
    setClaiming(false);
    setStatus({ phase: "cancelling", notice });
    try {
      // Admission can finish after Cancel was clicked. Retire that exact ticket too.
      const ticket = current.ticket ?? await current.starting;
      if (ticket) {
        current.ticket = ticket;
        while (await cancelProjection(ticket, cancellation.signal) === "cancelling") {
          await wait(250, cancellation.signal);
        }
      }
      finish(current, { phase: "idle", notice, kept });
    } catch (error) {
      if (session.current === current && !cancellation.signal.aborted) {
        if (current.ticket) {
          current.cancellation = undefined;
          setStatus({ phase: "cancelling", notice, error });
        } else {
          // There is no ticket to retry. Any fresh request still goes through admission.
          fail(current, startOutcome(error));
        }
      }
    }
  }

  function fail(current: Session, error: unknown) {
    if (session.current !== current) return;
    finish(current, { phase: "error", error });
    dispose(current);
    if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
  }

  useEffect(() => {
    if (status.phase !== "ready") return;
    const active = session.current;
    const { receipt } = status;
    const timer = window.setTimeout(() => {
      if (session.current !== active || !active) return;
      // A private model's values are shown only while the lab can check consent for them.
      const keep = !primary.confirmPrivate && canRead();
      void clear("The analysis expired. The lab keeps a finished analysis for two minutes after it finishes. " + (keep
        ? "The map below is the last one read, kept in this page only: tokens, raw coordinates and the download need the lab's copy. Analyse saved embeddings again to calculate it afresh from the same saved steps."
        : "It was read from a private model, so it is not kept. Analyse saved embeddings again to calculate it afresh from the same saved steps."),
      keep ? receipt : undefined);
    }, Math.max(0, status.expiresAt - Date.now()));
    return () => window.clearTimeout(timer);
  }, [status]);

  async function start(reference: number, steps: readonly number[]) {
    if (session.current || !canRead()) return;
    const current: Session = { controller: new AbortController() };
    session.current = current;
    const signal = current.controller.signal;
    setStatus({ phase: "pinning" });
    try {
      const sources: MicroscopeSelection[] = [];
      for (const step of steps) {
        if (!canRead(signal)) return;
        const currentSelection = [primary, comparison].find(source => source?.step === step);
        let selected: MicroscopeSelection;
        try {
          selected = currentSelection ?? (pinStep
            ? await pinStep(step, signal)
            : (await observeStep(primary.runId, step, primary.confirmPrivate, pins.current.get(step), signal)).selection);
        } catch (error) {
          if (error instanceof ApiError) {
            throw new ProjectionError({ code: error.code, message: error.message, hint: error.hint, step }, error.status);
          }
          throw error;
        }
        if (!canRead(signal)) return;
        if (selected.runId !== primary.runId || selected.step !== step || selected.confirmPrivate !== primary.confirmPrivate) {
          throw new ProjectionError({ code: "model_state_identity_mismatch", message: "The saved step did not match this run.", step });
        }
        pins.current.set(step, selected.revision);
        sources.push(selected);
      }
      if (!canRead(signal)) return;
      // Keep the start response alive long enough to cancel a ticket obtained after leaving the view.
      current.starting = startProjection(sources, reference);
      const ticket = await current.starting;
      current.ticket = ticket;
      if (!canRead(signal)) {
        if (session.current !== current || !current.cancellation) {
          if (session.current === current) session.current = null;
          dispose(current);
        }
        return;
      }
      for (;;) {
        if (!canRead(signal)) return;
        const reply = await projectionStatus(ticket, sources, reference, primary.confirmPrivate,
          AbortSignal.any([signal, AbortSignal.timeout(8000)]));
        if (!canRead(signal)) return;
        if (reply.phase === "ready") {
          current.ready = reply;
          setStatus({ phase: "ready", receipt: reply.receipt, expiresAt: Date.now() + reply.expires_in_ms });
          return;
        }
        if (reply.phase === "cancelled") {
          finish(current, { phase: "idle", notice: "The analysis was cancelled." });
          return;
        }
        setStatus({ phase: "working", working: reply });
        await wait(300, signal);
      }
    } catch (error) {
      if (canRead(signal)) fail(current, error);
    }
  }

  async function claim<T>(perform: (ticket: string, receipt: Receipt, signal: AbortSignal) => Promise<T>): Promise<T | undefined> {
    const active = session.current;
    if (!active?.ticket || !active.ready || active.claiming || !canRead(active.controller.signal)) return;
    const signal = AbortSignal.any([active.controller.signal, AbortSignal.timeout(8000)]);
    active.claiming = true;
    setClaiming(true);
    try {
      const evidence = await perform(active.ticket, active.ready.receipt, signal);
      signal.throwIfAborted();
      if (session.current === active && canRead()) return evidence;
    } catch (error) {
      if (canRead(active.controller.signal)) fail(active, error);
    } finally {
      active.claiming = false;
      if (session.current === active) setClaiming(false);
    }
  }

  async function verify() {
    const expiresAt = await claim(async (ticket, receipt, signal) =>
      Date.now() + await verifyProjection(ticket, receipt, primary.confirmPrivate, signal));
    if (expiresAt !== undefined && canRead()) {
      setStatus(current => current.phase === "ready" ? { ...current, expiresAt } : current);
      return true;
    }
    return false;
  }

  function reopen(step: number) {
    pins.current.delete(step);
    setStatus({ phase: "idle", notice: `Ready to verify saved step ${step} again. Start the analysis to continue.` });
  }

  return { status, claiming, start, clear, claim, verify, reopen, canRead };
}
