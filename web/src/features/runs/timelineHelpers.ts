/**
 * The timeline's data: a run's saved steps read a few at a time and put together.
 *
 * The server answers a timeline request for at most `CHUNK` steps (each means opening
 * a checkpoint or snapshot), so one query here asks again and again until every step
 * of the timeline has been read. The first request asks for no steps in particular
 * and learns the timeline's steps (`all_steps`); each later one asks for the next
 * `CHUNK` not yet read. What has arrived is written to the query's cache after every
 * answer, so the screen shows frames as they come and the scrubber can move through
 * them while the rest load.
 *
 * - The steps read are the FIRST answer's list, kept until the person asks for a newer
 *   one. A run still training saves new steps between requests, and past 60 saved
 *   steps the server's even thinning moves most of the list on every save: adopting
 *   each answer's list would never finish, and would drop frames already read. Each
 *   answer's list is kept aside (`latest`) so the screen can say how far it has moved,
 *   and "read the new steps" (`adopt`) takes it on.
 * - A step whose file is gone, or would not load, comes back in `missing` (and in
 *   `unreadable` when the file was there); a request in which no step at all could be
 *   opened is refused, and its steps are counted as missing too. If that happens to
 *   the very first request, the list is worked out here as the server thins it
 *   (`thin`), from the steps the run lists, and reading carries on.
 * - The cache keeps what has arrived even if the screen is left part-way, marked
 *   incomplete; the query then carries on from there (`useTimeline`), rather than
 *   reading the same steps again. Retrying after an error does the same.
 * - Live events must not re-read a whole timeline (each snapshot of a training run
 *   refreshes every `["runs"]` query), so the query is `staleTime: "static"`: it is
 *   read again only when the person asks.
 */

import { type QueryClient, type QueryKey, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { ApiError, api } from "../../api/client";
import type {
  TimelineAttention,
  TimelineAttentionRequest,
  TimelineSteps,
  TimelineSurprise,
  TimelineSurpriseRequest,
  TimelineVocabMap,
  Token,
} from "../../api/types";
import { runPath } from "./queries";

/** The most steps the server reads in one request (`inspect/timeline.py` `STEPS_PER_REQUEST`). */
export const CHUNK = 12;
/** The most steps one timeline covers (`inspect/timeline.py` `MAX_STEPS`). */
export const MAX_STEPS = 60;

/** A timeline put together from its answers so far: `F` is one step's frame, `M` what every answer shares. */
export interface Assembled<F, M> {
  /** The steps this timeline reads: the first answer's list, until a newer one is adopted. */
  covered: number[];
  /** The list the latest answer gave, which moves on while a run trains. */
  latest: number[];
  /** Each step read so far, by step. */
  frames: Record<number, F>;
  /** Steps that could not be opened (gone or unreadable), in order. */
  missing: number[];
  /** Of those, the ones whose file was there but could not be read. */
  unreadable: number[];
  /** The server's own words for a request in which no step could be opened, once each. */
  notes: string[];
  /** The first answer's (null only while no step at all has been read). */
  meta: M | null;
  /** Whether every covered step has been read or found missing. */
  complete: boolean;
  /** Set by `adoptLatest`: the next read takes on the run's newest list first. */
  adopt?: boolean;
}

/** One answer cut into what it shares with every other answer and a frame per step. */
interface Split<F, M> {
  meta: M;
  frames: [number, F][];
}

/** How one view asks for its steps and reads the answer. */
export interface TimelineSource<R extends TimelineSteps, F, M> {
  /** Ask for `steps` (null: the timeline's first `CHUNK`); `meta` is the first answer's, once there is one. */
  fetch: (steps: number[] | null, meta: M | null, signal: AbortSignal) => Promise<R>;
  split: (answer: R) => Split<F, M>;
}

/**
 * At most `limit` of `steps` (in order), as the server thins them (`timeline.thin`):
 * all if they fit, else the first, the last and the rest spread evenly by index,
 * rounded the same way in integers.
 */
export function thin(steps: number[], limit = MAX_STEPS): number[] {
  if (steps.length <= limit) return [...steps];
  const last = steps.length - 1;
  const gaps = limit - 1;
  return Array.from({ length: limit }, (_, i) => steps[Math.floor((i * last + Math.floor(gaps / 2)) / gaps)] as number);
}

/** The steps of `covered` still to read: not read and not found missing. */
export function remaining<F, M>(assembled: Pick<Assembled<F, M>, "covered" | "frames" | "missing">): number[] {
  const missing = new Set(assembled.missing);
  return assembled.covered.filter((step) => !(step in assembled.frames) && !missing.has(step));
}

function sortedUnion(a: number[], b: number[]): number[] {
  return [...new Set([...a, ...b])].sort((x, y) => x - y);
}

function empty<F, M>(covered: number[]): Assembled<F, M> {
  return { covered, latest: covered, frames: {}, missing: [], unreadable: [], notes: [], meta: null, complete: covered.length === 0 };
}

/**
 * `assembled` with one more answer merged in. The steps covered stay as they were
 * (the first answer sets them), unless `adopt`: then the answer's list replaces them.
 */
export function merge<R extends TimelineSteps, F, M>(assembled: Assembled<F, M> | null, answer: R, split: Split<F, M>, adopt = false): Assembled<F, M> {
  const frames = { ...(assembled?.frames ?? {}) };
  for (const [step, frame] of split.frames) frames[step] = frame;
  const next: Assembled<F, M> = {
    covered: assembled === null || adopt ? answer.all_steps : assembled.covered,
    latest: answer.all_steps,
    frames,
    missing: sortedUnion(assembled?.missing ?? [], answer.missing),
    unreadable: sortedUnion(assembled?.unreadable ?? [], answer.unreadable),
    notes: assembled?.notes ?? [],
    // The first answer's: later ones are asked with its tokens and reference, so they agree.
    meta: assembled?.meta ?? split.meta,
    complete: false,
  };
  next.complete = remaining(next).length === 0;
  return next;
}

/** `assembled` with `steps` counted as missing, because a request for them was refused with `note`. */
export function markMissing<F, M>(assembled: Assembled<F, M>, steps: number[], note: string): Assembled<F, M> {
  const next = { ...assembled, missing: sortedUnion(assembled.missing, steps), notes: assembled.notes.includes(note) ? assembled.notes : [...assembled.notes, note] };
  next.complete = remaining(next).length === 0;
  return next;
}

/** How many steps the newest list would read that the timeline does not: the change "read the new steps" makes. */
export function newSteps<F, M>(assembled: Pick<Assembled<F, M>, "covered" | "latest">): number {
  const covered = new Set(assembled.covered);
  return assembled.latest.filter((step) => !covered.has(step)).length;
}

/** Whether `error` says none of the steps asked for could be opened: their files are gone or broken, not the request. */
function nothingOpened(error: unknown): error is ApiError {
  return error instanceof ApiError && error.code === "checkpoint_not_found";
}

/**
 * Read the rest of a timeline, starting from `start` (what the cache holds already,
 * or null), writing each step of progress through `write`. `listed` is every step
 * the run lists, for working out the timeline's steps if the first request can open
 * none of them. With `start.adopt`, the run's newest list is fetched and taken on
 * first (asking for the last step read, which tells it; or the first steps afresh
 * if that one is gone).
 */
export async function assemble<R extends TimelineSteps, F, M>(
  source: TimelineSource<R, F, M>,
  start: Assembled<F, M> | null,
  write: (assembled: Assembled<F, M>) => void,
  signal: AbortSignal,
  listed: number[] = [],
): Promise<Assembled<F, M>> {
  let assembled = start;
  if (assembled === null) {
    try {
      const first = await source.fetch(null, null, signal);
      assembled = merge(null, first, source.split(first));
    } catch (error) {
      if (!nothingOpened(error)) throw error;
      // None of the first steps opened: carry on through the rest of the list.
      const covered = thin(listed);
      assembled = markMissing(empty<F, M>(covered), covered.slice(0, CHUNK), error.message);
    }
    write(assembled);
  } else if (assembled.adopt) {
    const last = Object.keys(assembled.frames).map(Number).sort((a, b) => a - b).at(-1);
    let answer: R | null = null;
    for (const steps of last === undefined ? [null] : [[last], null]) {
      try {
        answer = await source.fetch(steps, assembled.meta, signal);
        break;
      } catch (error) {
        if (!nothingOpened(error)) throw error;
        if (steps !== null) assembled = markMissing(assembled, steps, error.message);
      }
    }
    assembled = answer ? merge(assembled, answer, source.split(answer), true) : { ...assembled, adopt: false, covered: thin(listed), latest: thin(listed) };
    assembled.complete = remaining(assembled).length === 0;
    write(assembled);
  }
  for (let next = remaining(assembled); next.length > 0; next = remaining(assembled)) {
    const steps = next.slice(0, CHUNK);
    try {
      const answer = await source.fetch(steps, assembled.meta, signal);
      assembled = merge(assembled, answer, source.split(answer));
    } catch (error) {
      if (!nothingOpened(error)) throw error;
      assembled = markMissing(assembled, steps, error.message);
    }
    write(assembled);
  }
  return assembled;
}

/** The frames read so far, for the steps the timeline now covers, in order. */
export function framesInOrder<F, M>(assembled: Assembled<F, M>): { step: number; frame: F }[] {
  return assembled.covered.filter((step) => step in assembled.frames).map((step) => ({ step, frame: assembled.frames[step] as F }));
}

/**
 * One view's timeline as a query: the data grows as steps arrive. A cached timeline
 * left part-way (the screen was closed while it loaded) carries on when shown again.
 * `listed` is every step the run lists (`steps_available`).
 */
export function useTimeline<R extends TimelineSteps, F, M>(queryKey: QueryKey, source: TimelineSource<R, F, M>, listed: number[], enabled = true) {
  const client = useQueryClient();
  const query = useQuery({
    queryKey,
    queryFn: ({ signal }) => assemble(source, cached<F, M>(client, queryKey), (data) => client.setQueryData(queryKey, data), signal, listed),
    staleTime: "static",
    enabled,
  });
  const incomplete = query.data !== undefined && !query.data.complete;
  const { isFetching, isError, refetch } = query;
  useEffect(() => {
    if (enabled && incomplete && !isFetching && !isError) void refetch();
  }, [enabled, incomplete, isFetching, isError, refetch]);
  return query;
}

/** Mark the cached timeline under `queryKey` to take on the run's newest list when it is next read. */
export function adoptLatest(client: QueryClient, queryKey: QueryKey): void {
  client.setQueryData<Assembled<unknown, unknown>>(queryKey, (data) => (data ? { ...data, adopt: true } : data));
}

function cached<F, M>(client: QueryClient, queryKey: QueryKey): Assembled<F, M> | null {
  return client.getQueryData<Assembled<F, M>>(queryKey) ?? null;
}

// ---------------------------------------------------------------- the three views

function timelinePath(runId: string, view: string): string {
  return `${runPath(runId)}/timeline/${view}`;
}

/** The prompt or passage as the person gave it: text, or the token ids of one already read. */
export type TimelineText = { text: string } | { ids: number[] };

function textKey(prompt: TimelineText): string {
  return "ids" in prompt ? `ids:${prompt.ids.join(",")}` : `text:${prompt.text}`;
}

/** Later requests send the first answer's token ids, so every step reads the very same tokens. */
function asIds(tokens: Token[]): { ids: number[] } {
  return { ids: tokens.map((token) => token.id) };
}

export interface AttentionFrame {
  /** (T,): how much the chosen token looks at each token. */
  row: number[];
  /** The row's entropy, in nats. */
  entropy: number;
}

export type AttentionMeta = Pick<TimelineAttention, "tokens" | "position" | "truncated" | "unknown" | "layer" | "head" | "uniform_entropy" | "visible_positions">;

export interface AttentionAsk {
  prompt: TimelineText;
  /** null: the last token. */
  position: number | null;
  layer: number;
  head: number;
}

export function attentionKey(runId: string, ask: AttentionAsk): QueryKey {
  return ["runs", runId, "timeline", "attention", textKey(ask.prompt), ask.position, ask.layer, ask.head];
}

export function attentionSource(runId: string, ask: AttentionAsk): TimelineSource<TimelineAttention, AttentionFrame, AttentionMeta> {
  return {
    fetch: (steps, meta, signal) => {
      const body: TimelineAttentionRequest = {
        ...(meta ? asIds(meta.tokens) : ask.prompt),
        position: meta ? meta.position : ask.position,
        layer: ask.layer,
        head: ask.head,
        steps,
      };
      return api.post<TimelineAttention>(timelinePath(runId, "attention"), body, { signal });
    },
    split: ({ tokens, position, truncated, unknown, layer, head, uniform_entropy, visible_positions, steps, rows, entropy }) => ({
      meta: { tokens, position, truncated, unknown, layer, head, uniform_entropy, visible_positions },
      frames: steps.map((step, k) => [step, { row: rows[k] ?? [], entropy: entropy[k] ?? 0 }]),
    }),
  };
}

export interface MapFrame {
  /** One point per token of `meta.tokens`, by index (which is the token's id). */
  points: { x: number; y: number }[];
  explained: number;
  fit: number | null;
}

export type MapMeta = Pick<TimelineVocabMap, "tokens" | "shown" | "of" | "chosen_by" | "reference_step"> & {
  /** The timeline's last step when the map was first read: the reference, unless its file could not be read. */
  final: number;
};

export function mapKey(runId: string): QueryKey {
  return ["runs", runId, "timeline", "vocab-map"];
}

export function mapSource(runId: string): TimelineSource<TimelineVocabMap, MapFrame, MapMeta> {
  return {
    fetch: (steps, meta, signal) => {
      const params = new URLSearchParams();
      for (const step of steps ?? []) params.append("steps", String(step));
      // Every frame turned to match the first answer's reference, even once the run has saved a later step.
      if (meta) params.set("reference_step", String(meta.reference_step));
      const query = params.toString();
      return api.get<TimelineVocabMap>(`${timelinePath(runId, "vocab-map")}${query ? `?${query}` : ""}`, { signal });
    },
    split: ({ tokens, shown, of, chosen_by, reference_step, steps, frames, explained, fit, all_steps }) => ({
      meta: { tokens, shown, of, chosen_by, reference_step, final: all_steps.at(-1) ?? reference_step },
      frames: steps.map((step, k) => [
        step,
        { points: (frames[k] ?? []).map(({ x, y }) => ({ x, y })), explained: explained[k] ?? 0, fit: fit[k] ?? null },
      ]),
    }),
  };
}

export interface SurpriseFrame {
  losses: (number | null)[];
  mean: number | null;
}

export type SurpriseMeta = Pick<TimelineSurprise, "tokens" | "unknown" | "uniform_loss">;

export function surpriseKey(runId: string, passage: TimelineText): QueryKey {
  return ["runs", runId, "timeline", "surprise", textKey(passage)];
}

export function surpriseSource(runId: string, passage: TimelineText): TimelineSource<TimelineSurprise, SurpriseFrame, SurpriseMeta> {
  return {
    fetch: (steps, meta, signal) => {
      const body: TimelineSurpriseRequest = { ...(meta ? asIds(meta.tokens) : passage), steps };
      return api.post<TimelineSurprise>(timelinePath(runId, "surprise"), body, { signal });
    },
    split: ({ tokens, unknown, uniform_loss, steps, losses, mean_loss }) => ({
      meta: { tokens, unknown, uniform_loss },
      frames: steps.map((step, k) => [step, { losses: losses[k] ?? [], mean: mean_loss[k] ?? null }]),
    }),
  };
}

/** The steps' figures for a list: "step 120", "steps 120 and 140", "steps 100, 120 and 140". */
export function listSteps(steps: number[], format: (step: number) => string = String): string {
  const written = steps.map(format);
  if (written.length <= 1) return `step ${written[0] ?? ""}`.trim();
  return `steps ${written.slice(0, -1).join(", ")} and ${written.at(-1)}`;
}

/** The index in `steps` (sorted) of the one nearest `step`, the earlier on a tie; -1 for none. */
export function nearestStep(steps: number[], step: number): number {
  let best = -1;
  for (let index = 0; index < steps.length; index++) {
    if (best === -1 || Math.abs((steps[index] as number) - step) < Math.abs((steps[best] as number) - step)) best = index;
  }
  return best;
}
