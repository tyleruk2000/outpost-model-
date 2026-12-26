import { api, ApiError } from "../../../api/client";
import { runPath } from "../../../api/runQueries";
import type { PlaybackFrame } from "./useSavedPlayback";

const stampPattern = /^[a-f0-9]{64}$/;

export async function readPlaybackFrames(
  runId: string, steps: readonly number[], confirmPrivate: boolean, signal: AbortSignal,
): Promise<readonly PlaybackFrame[]> {
  const raw = await api.postJsonText(`${runPath(runId)}/model-frames`, {
    steps, confirm_private: confirmPrivate,
  }, { signal, cache: "no-store" });
  signal.throwIfAborted();
  const response = JSON.parse(raw) as { run_id: string; frames: PlaybackFrame[] };
  if (response.run_id !== runId || !Array.isArray(response.frames) || response.frames.length !== steps.length ||
      !response.frames.every((frame, index) => frame?.step === steps[index] && typeof frame.stamp === "string" &&
        stampPattern.test(frame.stamp) && (frame.format === "checkpoint" || frame.format === "snapshot"))) {
    throw new ApiError({ status: 409, code: "model_state_identity_mismatch",
      message: "The server did not verify the requested playback saves.", hint: "Refresh the saved steps and start playback again." });
  }
  return response.frames;
}
