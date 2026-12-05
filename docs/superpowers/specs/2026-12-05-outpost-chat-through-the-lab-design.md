# Outpost's chat through the lab: context, comparison, then tuning

Short design for `lab-5rj.5` with `lab-5rj.1`. Not approved. Nothing here is built.

## What the person will see and do

1. **Recorder → a saved turn → Context.** The existing capture gains a context bar:
   one coloured segment each for Outpost's instructions, earlier turns, retrieved
   passages, tool definitions and tool results, sized by tokens, against the
   model's window. Selecting a segment opens its exact bytes and its token IDs.
   Each count is labelled **counted by the lab** or **reported by Ollama**.
2. **Make a case set.** The person ticks saved turns and freezes them into a case set:
   question, exact request body, model tag and digest, Outpost revision, settings.
   A second source is Outpost's own 46 answer questions and 17 tool questions,
   read from the Outpost checkout (see below).
3. **Compare.** The person picks two or more installed Ollama models and presses
   **Run comparison**. Two kinds of run, labelled differently: *replay* sends the
   same captured request with only `model` changed; *fresh* asks a disposable
   Outpost again, so retrieval and tool rounds may differ. A table shows, for each
   case and model: the answer, right/wrong/declined by Outpost's own rules,
   citations, reported prompt and output tokens, time to first byte and in total,
   and memory Ollama held (`/api/ps`).
4. **Tune, only if a gap shows.** A **Take this gap to tuning** link opens the
   Qwen adapter lesson with the failing cases attached as held-back checks.

## What they will learn

Prompt assembly and context engineering; chat templates and special tokens;
the context window and truncation; retrieval-augmented generation; evaluation
sets, rule-based grading and paired comparison; latency (time to first token,
throughput); and why you fix retrieval and prompts before fine-tuning.

## What is real and measured

- Request and reply bytes, recorder timings and Ollama's reported
  `prompt_eval_count`, `eval_count` and durations come from saved exchanges
  (`server/modellab/recorder/protocol.py`).
- Per-segment token counts: Ollama does not return them. The lab can count them
  only with the model's own tokeniser and a re-rendering of its template. For
  `qwen3:0.6b` the original `tokenizer.json` is in the approved Qwen bundle
  (`2026-12-03-chat-model-fine-tuning-design.md`). The lab re-renders and
  checks its total against Ollama's `prompt_eval_count`; if they differ, the
  screen says so and shows both. For models without a local tokeniser, segment
  sizes stay in bytes, as today.
- Answers are graded by Outpost's rules, re-implemented and checked against
  Outpost's own judge on the same replies.
- Unavailable, and said so: attention, activations, the rendered prompt Ollama
  actually built, and whether Ollama reused a cached prefix (to verify before
  building how this changes `prompt_eval_count`).

## How it is done in real work, and where the lab's small version differs

Teams keep a frozen evaluation set, run candidate models on it and compare paired
results before changing anything. Outpost already does this:
`apps/server/test/eval/answers-eval.ts`, `judge.ts`, `questions.ts` and
`packages/shared/src/model-trials.ts` in the Outpost repository (read in this
session). The lab's set is tens of cases on one machine; production sets are
larger and often graded by people or a judge model. Ollama's chat API fields:
`docs.ollama.com/api` (to verify before building).

## What exists already

- Recorder: `server/modellab/recorder/{routes,proxy,capture,protocol,runtime,model_assets}.py`,
  `web/src/features/recorder/{CaptureDetail,ExchangeEvidence}.tsx`, `evidence.ts`,
  `runtime/recorder/README.md`. One model per session; the proxy refuses others.
- Context bars: `web/src/features/chat/ContextBar.tsx`, `web/src/features/knowledge/Context.tsx`.
- Planned shape: Phase 5A in `docs/superpowers/plans/2026-11-30-connected-later-labs.md`.
- Missing: segment tokens, case sets, replay, comparison, Outpost-eval reading.

## What will be built

1. Server: segment splitter over a saved `/api/chat` body; tests on authored captures.
2. Server: Qwen3 template re-render and tokeniser count; test equals
   `prompt_eval_count` on a real saved capture.
3. Server: read-only reader of Outpost's eval questions; refuses writes.
4. Server: case-set manifest, replay runner (new session per model), grader; tests
   with a fake Ollama.
5. Web: context bar on the capture, case-set builder, comparison table, with
   loading, empty and error states, keyboard and 390 px tests.
6. One real run, two models, saved as evidence.

## Out of scope

Changing Outpost or its live Ollama; other runtimes; cloud models; automatic adoption
of a tuned model.

## Risks and decisions for the owner

- **A second model means a download.** Only `qwen3:0.6b` is installed. Recommend
  `lfm3:1.7b` (1.7 GB per Outpost's trials file; licence and size to verify).
- **Replay or fresh first?** Recommend replay first: one variable changes.
- **Reading Outpost's eval files** from the sibling checkout, read-only. Recommend yes.
- **Re-implementing Outpost's judge** could drift. Recommend a check test against
  saved Outpost judgements.

## Needs the Mac's model files?

Yes: the installed `qwen3:0.6b`, the Qwen3 `tokenizer.json` from the approved
bundle, and one more Ollama model if approved.
