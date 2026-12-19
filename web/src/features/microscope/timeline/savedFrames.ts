import { formatCount } from "../../../components/format";

export const MAX_PLAYBACK_SAVES = 120;

export function playbackSteps(steps: readonly number[], selected: number): number[] {
  const at = steps.indexOf(selected);
  if (at < 0) return [];
  const start = at === steps.length - 1 ? 0 : at;
  return steps.slice(start, start + MAX_PLAYBACK_SAVES);
}

/** Says which steps after `selected` have no saved weights, and which of those the run
 * recorded saving (`removed`: saves whose file has since gone), so a gap left by a
 * deleted or retired save is not passed off as one that was never saved. */
export function frameGap(steps: readonly number[], selected: number, removed: readonly number[] = []): string | undefined {
  const at = steps.indexOf(selected);
  const next = at < 0 ? undefined : steps[at + 1];
  if (next === undefined || next <= selected + 1) return undefined;
  const first = formatCount(selected + 1);
  const gap = next === selected + 2
    ? `Step ${first} has no saved weights here.`
    : `Steps ${first}–${formatCount(next - 1)} have no saved weights here.`;
  const gone = removed.filter(step => step > selected && step < next);
  return gone.length ? `${gap} ${removedSentence(gone)}` : gap;
}

/** One sentence naming saves the run recorded whose files are no longer there. */
export function removedSentence(steps: readonly number[]): string {
  const names = steps.map(formatCount);
  const list = names.length === 1 ? names[0] : `${names.slice(0, -1).join(", ")} and ${names.at(-1)}`;
  return steps.length === 1
    ? `Step ${list} was saved during training; its file is no longer among the run's saves.`
    : `Steps ${list} were saved during training; their files are no longer among the run's saves.`;
}

/** The steps the run recorded saving (`GET /api/runs/{id}/metrics`, `saved`) that are not
 * among its saves now: deleted, or removed by checkpoint retention. */
export function removedSaves(saved: { checkpoints: number[]; snapshots: number[] } | undefined,
  available: readonly number[]): number[] {
  if (!saved) return [];
  const present = new Set(available);
  return [...new Set([...saved.checkpoints, ...saved.snapshots])].filter(step => !present.has(step)).sort((a, b) => a - b);
}

type SavedStepAddress = Readonly<{ runId: string; step: number }>;
export type FramePins = Map<string, string>;

function address(runId: string, step: number) {
  return `${runId}:${step}`;
}

export class FrameHistory {
  private readonly entries = new Map<string, FramePins>();
  private readonly extras: FramePins = new Map();

  find(entry: string): FramePins | undefined {
    return this.entries.get(entry);
  }

  open(entry: string, from?: FramePins, reopen?: SavedStepAddress): FramePins {
    const existing = this.entries.get(entry);
    if (existing) return existing;
    const pins = new Map(from);
    if (reopen) pins.delete(address(reopen.runId, reopen.step));
    this.entries.set(entry, pins);
    if (this.entries.size > 512) this.entries.delete(this.entries.keys().next().value!);
    return pins;
  }

  revision(pins: FramePins, runId: string, step: number): string | undefined {
    return pins.get(address(runId, step));
  }

  pin(pins: FramePins, runId: string, step: number, revision: string) {
    pins.set(address(runId, step), revision);
  }

  extra(runId: string, step: number): string | undefined {
    return this.extras.get(address(runId, step));
  }

  pinExtra(runId: string, step: number, revision: string) {
    this.extras.set(address(runId, step), revision);
  }

  reopenExtra(runId: string, step: number) {
    this.extras.delete(address(runId, step));
  }
}

export const frameHistory = new FrameHistory();
