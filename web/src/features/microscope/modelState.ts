import { api, ApiError } from "../../api/client";
import type { SavedModelFormat, TokeniserType } from "../../api/types";
import { runPath } from "../../api/runQueries";
import type { MicroscopeSelection } from "./selection";
import type { PlaybackFrame } from "./timeline/useSavedPlayback";

export interface SavedArchitecture {
  vocab_size: number;
  n_layer: number;
  n_head: number;
  n_embd: number;
  block_size: number;
  head_size: number;
  dropout: number;
  use_position: boolean;
  use_causal_mask: boolean;
  use_residual: boolean;
  use_layer_norm: boolean;
  use_mlp: boolean;
  tie_weights: boolean;
  parameter_count: number;
  parameter_bytes: number;
}

export interface ModelManifest {
  run_id: string;
  step: number;
  revision: string;
  kind: "gpt";
  format: SavedModelFormat;
  file_bytes: number;
  architecture: SavedArchitecture;
  // The saved seed can exceed Number.MAX_SAFE_INTEGER. Its exact value is in the raw response.
  settings: { seed: number; batch_size: number; steps: number; learning_rate: number; weight_decay: number;
    warmup_steps: number; grad_clip: number; sampling: "random" | "epochs" };
  tokeniser: { id: string; type: TokeniserType; sha256: string };
  capabilities: string[];
}

export interface SavedObservation {
  selection: MicroscopeSelection;
  manifest: ModelManifest;
  raw: string;
}

export async function observeStep(
  runId: string, step: number, confirmPrivate: boolean, revision: string | undefined, signal: AbortSignal,
  frame?: PlaybackFrame, format?: SavedModelFormat,
): Promise<SavedObservation> {
  signal.throwIfAborted();
  const pinnedFormat = format ?? frame?.format;
  const raw = await api.postJsonText(`${runPath(runId)}/model-state`, {
    step, format: pinnedFormat, confirm_private: confirmPrivate, expected_revision: revision, expected_frame: frame?.stamp,
  }, { signal, cache: "no-store" });
  signal.throwIfAborted();

  const manifest = JSON.parse(raw) as ModelManifest;
  if (manifest.run_id !== runId || manifest.step !== step || manifest.kind !== "gpt" ||
      !/^[a-f0-9]{64}$/.test(manifest.revision) || (revision !== undefined && manifest.revision !== revision) ||
      (pinnedFormat !== undefined && pinnedFormat !== manifest.format) || (frame !== undefined && frame.step !== manifest.step)) {
    throw new ApiError({ status: 409, code: "model_state_identity_mismatch",
      message: "The server did not verify the selected saved state.", hint: "Choose the saved step again." });
  }
  return { manifest, raw, selection: Object.freeze({ runId, step, revision: manifest.revision, confirmPrivate,
    ...(pinnedFormat !== undefined ? { format: pinnedFormat } : {}) }) };
}
