import type { SavedModelFormat } from "../../api/types";
import { useEffect, useState } from "react";
import { ApiError } from "../../api/client";
import { observeStep, type SavedObservation } from "./modelState";
import { canReadSavedEvidence } from "./selection";
import type { FramePins } from "./timeline/savedFrames";
import type { PlaybackFrame } from "./timeline/useSavedPlayback";

type Result = { observation: SavedObservation } | { error: unknown };
type Progress = { request: string; primary: Result; comparison?: Result };

function stepKey(runId: string, step: number): string {
  return `${runId}:${step}`;
}

function isPrivateRefusal(error: unknown): boolean {
  return error instanceof ApiError && error.code === "private_training_data";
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
  const request = JSON.stringify([entry, runId, step, compare, confirmPrivate, attempt, frame?.stamp, frame?.revision, catalogueFormats, primaryRevision, primaryFormat]);
  const progress = result?.request === request ? result : undefined;

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function verify(selectedStep: number, expected?: PlaybackFrame, revision?: string,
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
      const primary = await verify(step, frame, primaryRevision, primaryFormat);
      if (!primary || !canReadSavedEvidence(authorise, signal)) return;
      setResult({ request, primary });
      // The server has one observation slot. It releases it before responding.
      if (compare === undefined || "error" in primary) return;
      const comparison = await verify(compare);
      if (comparison && canReadSavedEvidence(authorise, signal)) setResult({ request, primary, comparison });
    }

    void Promise.resolve().then(() => {
      if (!signal.aborted) return readSelection();
    });
    return () => controller.abort();
  }, [request, compare, confirmPrivate, onPrivateRefusal, pins, runId, step, frame, primaryRevision, primaryFormat, authorise]);

  return { progress, verifyAgain: () => setAttempt(current => current + 1) };
}
