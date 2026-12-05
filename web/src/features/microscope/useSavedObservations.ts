import type { SavedModelFormat } from "../../api/types";
import { useEffect, useState } from "react";
import { ApiError } from "../../api/client";
import { observeStep, type SavedObservation } from "./modelState";
import { canReadSavedEvidence } from "./selection";
import type { FramePins } from "./timeline/savedFrames";
import type { PlaybackFrame } from "./timeline/useSavedPlayback";

/** Pauses before each automatic retry of a selection the server called busy. */
export const BUSY_RETRY_DELAYS_MS: readonly number[] = [250, 500, 1_000, 2_000, 4_000];

type Result = { observation: SavedObservation } | { error: unknown };
type Progress = { request: string; primary: Result; comparison?: Result };

function stepKey(runId: string, step: number): string {
  return `${runId}:${step}`;
}

function isPrivateRefusal(error: unknown): boolean {
  return error instanceof ApiError && error.code === "private_training_data";
}

function isBusy(error: unknown): boolean {
  return error instanceof ApiError && error.code === "model_state_busy";
}

/** Resolves after `ms`, or at once if the selection is left first. */
function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>(resolve => {
    if (signal.aborted) return resolve();
    const timer = window.setTimeout(done, ms);
    signal.addEventListener("abort", done, { once: true });
    function done() {
      window.clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    }
  });
}

export function useSavedObservations({
  runId, step, compare, confirmPrivate, pins, onPrivateRefusal, entry, frame, catalogueFormats, primaryRevision, primaryFormat, authorise,
}: {
  runId: string;
  step: number;
  compare?: number;
  confirmPrivate: boolean;
  pins: FramePins;
  onPrivateRefusal: (value: boolean) => void;
  entry: string;
  frame?: PlaybackFrame;
  catalogueFormats: string;
  primaryRevision?: string;
  primaryFormat?: SavedModelFormat;
  authorise?: () => boolean;
}) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<Progress>();
  // The server reads one saved model at a time. While an earlier read (say from a step
  // the person has already left) still holds it, this selection waits and tries again.
  const [waiting, setWaiting] = useState<{ request: string; read: "primary" | "comparison" }>();
  const request = JSON.stringify([entry, runId, step, compare, confirmPrivate, attempt, frame?.stamp, frame?.revision, catalogueFormats, primaryRevision, primaryFormat]);
  const progress = result?.request === request ? result : undefined;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function verify(read: "primary" | "comparison", selectedStep: number, expected?: PlaybackFrame,
                          revision?: string, format?: SavedModelFormat): Promise<Result | undefined> {
      for (const delay of BUSY_RETRY_DELAYS_MS) {
        const result = await verifyOnce(selectedStep, expected, revision, format);
        if (!result || !("error" in result) || !isBusy(result.error)) return result;
        setWaiting({ request, read });
        await pause(delay, signal);
      }
      return verifyOnce(selectedStep, expected, revision, format);
    }

    async function verifyOnce(selectedStep: number, expected?: PlaybackFrame, revision?: string,
                              format?: SavedModelFormat): Promise<Result | undefined> {
      if (!canReadSavedEvidence(authorise, signal)) return;
      const key = stepKey(runId, selectedStep);
      try {
        const observation = await observeStep(runId, selectedStep, confirmPrivate,
          revision ?? expected?.revision ?? pins.get(key), signal, expected, format);
        if (!canReadSavedEvidence(authorise, signal)) return;
        if (!revision) pins.set(key, observation.selection.revision);
        return { observation };
      } catch (error) {
        if (!canReadSavedEvidence(authorise, signal)) return;
        if ((!confirmPrivate || primaryRevision !== undefined) && isPrivateRefusal(error)) onPrivateRefusal(true);
        return { error };
      }
    }

    async function readSelection() {
      const primary = await verify("primary", step, frame, primaryRevision, primaryFormat);
      if (!primary || !canReadSavedEvidence(authorise, signal)) return;
      setResult({ request, primary });
      // The server has one observation slot. It releases it before responding.
      if (compare === undefined || "error" in primary) return;
      const comparison = await verify("comparison", compare);
      if (comparison && canReadSavedEvidence(authorise, signal)) setResult({ request, primary, comparison });
    }

    void Promise.resolve().then(() => {
      if (!signal.aborted) return readSelection();
    });
    return () => controller.abort();
  }, [request, compare, confirmPrivate, onPrivateRefusal, pins, runId, step, frame, primaryRevision, primaryFormat, authorise]);

  return {
    progress,
    /** Which read is waiting for an earlier one to free the server, if any. */
    waitingFor: waiting?.request === request ? waiting.read : undefined,
    verifyAgain: () => setAttempt(current => current + 1),
  };
}
