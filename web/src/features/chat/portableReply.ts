import type { Limit } from "../../api/limits";
import type { ChatHandoff } from "./chatHandoff";
import type { TokenRef, Turn } from "./conversation";

export const MAX_PORTABLE_REPLY_BYTES = 2 * 1024 * 1024;
const format = "model-lab-chat-reply";
const runId = /^[0-9a-f]{12}$/;
const revision = /^[0-9a-f]{64}$/;

export interface PortableReply {
  runId: string;
  step: number;
  selected: TokenRef;
  turns: Turn[];
}

const record = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
function shape(value: unknown, fields: string): value is Record<string, unknown> {
  const allowed = fields.split(" ");
  return record(value) && Object.keys(value).every(key => allowed.includes(key));
}
const number = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const nonnegative = (value: unknown): value is number => number(value) && value >= 0;
const integer = (value: unknown): value is number => nonnegative(value) && Number.isSafeInteger(value);
const boolean = (value: unknown) => typeof value === "boolean";
const text = (value: unknown) => typeof value === "string" && value.length <= 131_072;
const chance = (value: unknown) => nonnegative(value) && value <= 1;
const choice = (value: unknown, ...options: string[]) => typeof value === "string" && options.includes(value);
const compatible = (value: unknown, pattern: RegExp) => typeof value === "string" && pattern.test(value);
const optional = (value: unknown, check: (value: unknown) => boolean) => value === undefined || check(value);
const nullable = (value: unknown, check: (value: unknown) => boolean) => value === null || check(value);
const list = (value: unknown, maximum: number, check: (item: unknown, index: number) => boolean): value is unknown[] =>
  Array.isArray(value) && value.length <= maximum && value.every(check);
const ids = (value: unknown) => list(value, 16_384, integer);

function sampling(value: unknown): boolean {
  return shape(value, "point lower upper sampled_id forced logit base_prob prob base_omitted_mass omitted_mass")
    && nonnegative(value.point) && nonnegative(value.lower) && nonnegative(value.upper)
    && integer(value.sampled_id) && boolean(value.forced) && number(value.logit)
    && chance(value.base_prob) && chance(value.prob)
    && optional(value.base_omitted_mass, chance) && optional(value.omitted_mass, chance);
}

function event(value: unknown, index: number): boolean {
  return shape(value, "index token candidates ms cache_used computed_positions reused_positions sampling_evidence reply_prefix")
    && value.index === index && shape(value.token, "id text") && integer(value.token.id) && text(value.token.text)
    && list(value.candidates, 20, item => shape(item, "id text logit prob") && integer(item.id)
      && text(item.text) && number(item.logit) && chance(item.prob))
    && nonnegative(value.ms) && boolean(value.cache_used) && integer(value.computed_positions)
    && integer(value.reused_positions) && optional(value.sampling_evidence, sampling) && optional(value.reply_prefix, text);
}

function context(value: unknown): boolean {
  return shape(value, "window total dropped segments") && integer(value.window) && value.window > 0
    && integer(value.total) && integer(value.dropped) && value.dropped === Math.max(0, value.total - value.window)
    && list(value.segments, 256, item => shape(item, "kind turn tokens start") && choice(item.kind, "you", "model", "system", "cue")
      && integer(item.turn) && integer(item.tokens) && integer(item.start));
}

/** The most new tokens a reply may hold: the server's GPT limit (`GET /api/limits`). */
const withinReply = (value: unknown, limit: Limit): value is number => integer(value) && value >= Number(limit.minimum)
  && (limit.maximum === null || value <= Number(limit.maximum));

function generation(value: unknown, limit: Limit): boolean {
  return shape(value, "run_id step revision temperature top_k seed use_cache max_new_tokens forced native_gpt format")
    && compatible(value.run_id, runId) && nullable(value.step, integer) && nullable(value.revision, item => compatible(item, revision))
    && optional(value.native_gpt, boolean) && optional(value.format, item => choice(item, "checkpoint", "snapshot"))
    && nonnegative(value.temperature) && nullable(value.top_k, integer) && integer(value.seed) && boolean(value.use_cache)
    && withinReply(value.max_new_tokens, limit) && record(value.forced)
    && Object.entries(value.forced).every(([at, token]) => /^(0|[1-9]\d{0,2})$/.test(at)
      && Number(at) < (value.max_new_tokens as number) && integer(token));
}

function measurement(value: unknown, limit: Limit): boolean {
  return shape(value, "version scope device complete model_load model_load_ms token_preparation_ms first_token_wall_ms time_to_first_token_ms later_tokens_wall_ms reply_work_wall_ms process_cpu_ms prompt_tokens generated_tokens baseline_rss_bytes peak_sampled_rss_bytes rss_samples_taken minimum_sample_interval_ms overlap samples overflow")
    && value.version === 1 && value.scope === "lab_server_process" && value.device === "cpu"
    && boolean(value.complete) && nullable(value.model_load, item => choice(item, "loaded", "cached"))
    && [value.model_load_ms, value.token_preparation_ms, value.first_token_wall_ms, value.time_to_first_token_ms,
      value.later_tokens_wall_ms].every(item => nullable(item, nonnegative))
    && nonnegative(value.reply_work_wall_ms) && nonnegative(value.process_cpu_ms)
    && integer(value.prompt_tokens) && integer(value.generated_tokens)
    && (limit.maximum === null || value.generated_tokens <= Number(limit.maximum))
    && nullable(value.baseline_rss_bytes, integer) && nullable(value.peak_sampled_rss_bytes, integer)
    && integer(value.rss_samples_taken) && value.minimum_sample_interval_ms === 100
    && shape(value.overlap, "native_chat training knowledge") && boolean(value.overlap.native_chat)
    && boolean(value.overlap.training) && boolean(value.overlap.knowledge)
    && optional(value.samples, samples => list(samples, 600, item => shape(item, "elapsed_ms rss_bytes")
      && integer(item.elapsed_ms) && integer(item.rss_bytes)))
    && nullable(value.overflow, item => shape(item, "count from_ms through_ms min_rss_bytes max_rss_bytes")
      && integer(item.count) && integer(item.from_ms) && integer(item.through_ms)
      && integer(item.min_rss_bytes) && integer(item.max_rss_bytes));
}

function reply(value: unknown, limit: Limit): boolean {
  return shape(value, "status generation stopReason prompt promptIds context steps text ids seed maxNewTokens loweredFrom error canonicalPrefix measureRequested measurement")
    && choice(value.status, "done", "stopped", "failed") && optional(value.generation, item => generation(item, limit))
    && optional(value.stopReason, item => choice(item, "newline", "token_limit"))
    && nullable(value.prompt, text) && nullable(value.promptIds, ids) && nullable(value.context, context)
    && nullable(value.text, text) && nullable(value.ids, ids)
    && optional(value.canonicalPrefix, boolean) && (!value.canonicalPrefix || typeof value.text === "string")
    && optional(value.measureRequested, boolean) && optional(value.measurement, item => measurement(item, limit))
    && integer(value.seed) && withinReply(value.maxNewTokens, limit)
    && optional(value.loweredFrom, item => withinReply(item, limit) && (item as number) > (value.maxNewTokens as number))
    && list(value.steps, value.maxNewTokens, event) && value.error === null;
}

function turn(value: unknown, limit: Limit): boolean {
  return record(value) && (value.role === "you" ? shape(value, "role text") && text(value.text)
    : value.role === "model" && shape(value, "role reply") && reply(value.reply, limit));
}

function checkSize(serial: string) {
  if (serial.length > MAX_PORTABLE_REPLY_BYTES || new TextEncoder().encode(serial).byteLength > MAX_PORTABLE_REPLY_BYTES) {
    throw new Error("The reply file exceeds the 2 MiB limit.");
  }
}

/** No file paths, session consent, tab key or authentication data belong in a portable reply. */
export function encodePortableReply(receipt: ChatHandoff): string {
  const serial = JSON.stringify({
    format, version: 1, runId: receipt.point.runId, step: receipt.point.step, selected: receipt.selected, turns: receipt.turns,
  });
  checkSize(serial);
  return serial;
}

/**
 * Parse only local JSON. The result can never authorise a model read by itself.
 * `replyLimit` is the server's GPT `max_new_tokens` limit, from `GET /api/limits`.
 */
export function readPortableReply(serial: string, replyLimit: Limit): PortableReply {
  checkSize(serial);
  let value: unknown;
  try {
    value = JSON.parse(serial);
  } catch {
    throw new Error("This file is not valid reply JSON.");
  }
  const invalid = () => new Error("This file does not match the supported Chat reply schema (version 1).");
  if (!shape(value, "format version runId step selected turns") || value.format !== format || value.version !== 1
      || typeof value.runId !== "string" || !compatible(value.runId, runId) || !integer(value.step)
      || !shape(value.selected, "turn step") || !integer(value.selected.turn) || !integer(value.selected.step)
      || !list(value.turns, 32, item => turn(item, replyLimit))) throw invalid();
  const selected = { turn: value.selected.turn, step: value.selected.step };
  const turns = value.turns as Turn[];
  const chosen = turns[selected.turn];
  if (chosen?.role !== "model" || !chosen.reply.steps[selected.step]) throw invalid();
  return { runId: value.runId, step: value.step, turns, selected };
}
