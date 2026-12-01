import { useEffect, useState } from "react";
import { ApiError } from "../../api/client";
import { observeStep, type SavedObservation } from "./modelState";

type Result = { observation: SavedObservation } | { error: unknown };
type Progress = { attempt: number; primary: Result; comparison?: Result };

/** A run and step keep their revision through consent changes. Manifests live only in the active observation. */
export type RevisionPins = Map<string, string>;

function stepKey(runId: string, step: number): string {
  return `${runId}:${step}`;
}

function isPrivateRefusal(error: unknown): boolean {
  return error instanceof ApiError && error.code === "private_training_data";
}

export function useSavedObservations({
  runId, step, compare, confirmPrivate, pins, onPrivateRefusal,
}: {
  runId: string;
  step: number;
  compare?: number;
  confirmPrivate: boolean;
  pins: RevisionPins;
  onPrivateRefusal: (value: boolean) => void;
}) {
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<Progress>();
  const progress = result?.attempt === attempt ? result : undefined;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function verify(selectedStep: number): Promise<Result> {
      const key = stepKey(runId, selectedStep);
      try {
        const observation = await observeStep(runId, selectedStep, confirmPrivate, pins.get(key), signal);
        signal.throwIfAborted();
        pins.set(key, observation.selection.revision);
        return { observation };
      } catch (error) {
        if (!signal.aborted && !confirmPrivate && isPrivateRefusal(error)) onPrivateRefusal(true);
        return { error };
      }
    }

    async function readSelection() {
      const primary = await verify(step);
      if (signal.aborted) return;
      setResult({ attempt, primary });
      // The server has one observation slot. It releases it before responding.
      if (compare === undefined || "error" in primary) return;
      const comparison = await verify(compare);
      if (!signal.aborted) setResult({ attempt, primary, comparison });
    }

    void readSelection();
    return () => controller.abort();
  }, [attempt, compare, confirmPrivate, onPrivateRefusal, pins, runId, step]);

  function verifyAgain() {
    setAttempt(current => current + 1);
  }

  function reopen(selectedStep: number) {
    pins.delete(stepKey(runId, selectedStep));
    if (selectedStep === step || selectedStep === compare) verifyAgain();
  }

  return { progress, verifyAgain, reopen };
}
