import type { DownloadState } from "../../api/types";
import { formatBytes } from "../../components/format";

const states: Record<DownloadState, string> = {
  queued: "Queued", running: "Downloading", verifying: "Checking the file", paused: "Paused",
  needs_attention: "Needs attention", completed: "Completed", cancelled: "Cancelled",
};

export function stateLabel(state: DownloadState) {
  return states[state];
}

export function speedLabel(bytes: number) {
  return `${formatBytes(bytes)}/s`;
}

export function timeLeft(seconds: number) {
  if (seconds < 60) return `${Math.round(seconds)} s`;
  if (seconds < 3600) return `${Math.round(seconds / 60)} min`;
  return `${(seconds / 3600).toLocaleString("en-GB", { maximumFractionDigits: 1 })} h`;
}
