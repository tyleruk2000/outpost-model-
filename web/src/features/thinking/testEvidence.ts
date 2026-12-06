/** Labelled fixtures for the thinking lesson's tests: synthetic, not a real model's output. */
import type { Connection, Job, Overview, RunRecord } from "./api";

export const digest = "d".repeat(64);
export const question = {
  id: "multiply", kind: "arithmetic", text: "What is 17 multiplied by 24? Reply with the number only.", expected: "408",
  check: { type: "number", rule: "Right when the last number in the answer is 408." }, why: "Two-digit multiplication.",
};
export const overview: Overview = {
  questions: [question, { ...question, id: "capital", kind: "lookup", text: "What is the capital of France?", expected: "Paris",
    check: { type: "word", rule: "Right when the answer contains Paris." }, why: "A fact." }],
  settings: { max_new_tokens: 2048, num_ctx: 4096, seed: 1 },
  runs: [], runs_total: 0, active: null,
  marks: { is_think_set: "Set when think was sent.", think_value: "The value of think.", think_switch: "Added when on.",
    no_think: "Added when off.", think_tag: "Opens thinking.", think_end: "Closes thinking.", earlier_thinking: "Earlier thinking." },
};
export const connection: Connection = {
  version: "fixture", endpoint: "http://127.0.0.1:11434", local_only_attested: true, listing_truncated: false,
  models: [{ model: "fixture:thinking", digest, architecture: "qwen3", capabilities: ["completion", "thinking"], context_length: 40960,
    template: "{{ if $.Think }} /think{{ end }}", template_sha256: "e".repeat(64), details: {}, thinking: true, renders: false,
    template_lines: [{ number: 1, text: "<|im_start|>user", marks: [] }, { number: 2, text: "{{- \" \"}}/no_think", marks: ["no_think"] }] }],
};
const pieces = (kind: "thinking" | "answer", texts: string[], from: number): [number, "thinking" | "answer", string][] =>
  texts.map((text, index) => [from + index * 10, kind, text]);

export function record(think: boolean, id: string): RunRecord {
  const thinking = think ? ["Fixture", " thinking", " text."] : [];
  const answer = think ? ["408"] : ["418"];
  const all = [...pieces("thinking", thinking, 50), ...pieces("answer", answer, think ? 400 : 20)];
  return {
    version: 1, id, created_at: "2026-12-06T10:00:00Z", state: "complete", error: null, question, think,
    settings: overview.settings,
    model: { model: "fixture:thinking", digest, version: "fixture", architecture: "qwen3", context_length: 40960, template_sha256: "e".repeat(64), capabilities: ["completion", "thinking"] },
    request: { model: "fixture:thinking", think, messages: [{ role: "user", content: question.text }] },
    messages: [{ role: "user", content: question.text }],
    rendered_prompt: think ? "<|im_start|>user\nFixture /think<|im_end|>\n<|im_start|>assistant\n" : null,
    reply: { thinking: thinking.join(""), content: answer.join(""), done_reason: "stop",
      metrics: { prompt_eval_count: think ? 27 : 33, eval_count: think ? 9 : 2, total_duration: 500_000_000, load_duration: 1_000_000,
        prompt_eval_duration: 4_000_000, eval_duration: 400_000_000 } },
    pieces: all,
    timing: { wall_ms: think ? 420 : 30, first_piece_ms: all[0]![0], first_thinking_ms: think ? 50 : null,
      first_answer_ms: think ? 400 : 20, last_piece_ms: all.at(-1)![0], thinking_pieces: thinking.length, answer_pieces: answer.length },
    check: { verdict: think ? "right" : "wrong", right: think, found: answer.join(""), how: "the only value there, in the whole answer",
      reason: null, rule: question.check.rule },
    digest: "f".repeat(64),
  };
}

export function job(think: boolean, state: Job["state"], runId: string | null = null): Job {
  return { id: (think ? "1" : "2").repeat(32), state, question_id: "multiply", model: "fixture:thinking", digest, think,
    started_at: "2026-12-06T10:00:00Z", run_id: runId, error: null, thinking: state === "running" ? "Fixture thinking so far" : "",
    content: "", pieces: 1, elapsed_ms: state === "running" ? 120 : null };
}
