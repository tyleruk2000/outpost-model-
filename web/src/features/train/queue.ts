/**
 * Where a new run would go: straight to training when nothing trains, or to the back of
 * the queue (`training/worker.py`: one run trains at a time; the rest wait, first in
 * first out, by `queue_position`).
 */

import type { RunInfo } from "../../api/types";
import { shortId as shortIdOf } from "../../components/recordNames";

export interface QueuePlace {
  /** The run training now (or paused part-way), if any. */
  training: RunInfo | undefined;
  /** The runs waiting, first in line first. */
  waiting: RunInfo[];
  /** The run a new one would wait behind: the last one waiting, else the one training; undefined when a new run would start at once. */
  ahead: RunInfo | undefined;
}

export function queuePlace(runs: RunInfo[] | undefined): QueuePlace {
  const all = runs ?? [];
  const training = all.find((run) => run.status === "running" || run.status === "paused");
  const waiting = all.filter((run) => run.status === "queued").sort((a, b) => (a.queue_position ?? 0) - (b.queue_position ?? 0));
  return { training, waiting, ahead: waiting[waiting.length - 1] ?? training };
}

const ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh"];

/** "third" for 3: a place in the queue in words. */
export function ordinal(place: number): string {
  return ORDINALS[place - 1] ?? `number ${place}`;
}

/** A run's id as the screens shorten it: its first six characters. */
export function shortId(run: RunInfo): string {
  return shortIdOf(run.id, "run");
}
