# Thinking models: what the model writes before it answers

Short design for `lab-5rj.2`. Not approved. Nothing here is built.

## What the person will see and do

1. **One question, two runs.** On a new **Thinking** panel in Knowledge-base lab →
   Answers, the person picks an installed Ollama model and a question, then presses
   **Run with thinking** and **Run without**. Nothing runs on page load.
2. **Side by side.** Each column shows the thinking text (grey, labelled *text the
   model wrote before its answer*), then the answer. Under each: output tokens,
   time to first answer word, total time and whether the answer was right on the
   Falcon checks.
3. **How the template marks it.** A panel shows the model's chat template from
   `/api/show`, with the parts that switch thinking highlighted. For the installed
   `qwen3:0.6b`, read in this session: with thinking off, the template adds
   ` /no_think` to the last user message and opens the reply with an empty
   `<think>` … `</think>` block; with it on, it adds ` /think`.
4. **Share of the window.** A bar shows thinking tokens beside answer tokens and the
   window size (40,960 for `qwen3:0.6b`, from `ollama show`).
5. **The lab's own model tries.** A separate, labelled exercise trains a small lab
   GPT on question / reasoning / answer text and shows its output beside Qwen's,
   however poor.

## What they will learn

Reasoning models and test-time compute; chain-of-thought; the difference between
text a model writes and the computation inside it; chat templates and special
tokens; how thinking costs output tokens and time; when it helps and when it only
costs.

## What is real and measured

- From Ollama, per run (code path `server/modellab/knowledge/ollama.py`):
  `message.thinking`, `message.content`, `eval_count`, `eval_duration`,
  `prompt_eval_count`, `total_duration`, plus the lab's wall-clock time.
- Thinking tokens alone: Ollama reports one `eval_count`. Whether it includes the
  thinking is to verify before building. If it does, the lab shows the total and a
  count of the thinking text made with the Qwen tokeniser, labelled as a re-count.
- Fixed teaching data: the Falcon question set and its answer checks.
- Not measurable: why the model wrote what it wrote. The screen says the thinking
  text is output, not a faithful record of its internal working.
- If the 0.6B model thinks at length and answers wrongly, that is shown. Outpost's
  own trials record that some thinking models were "poor on library answers because
  it thinks too long" (`packages/shared/src/model-trials.ts` in the Outpost
  repository, read in this session).

## How it is done in real work, and where the lab's small version differs

Reasoning models are trained to write a reasoning section first; applications
choose to show, hide or limit it. Sources to verify before building: "Chain-of-Thought
Prompting Elicits Reasoning in Large Language Models" (Wei et al., 2022); the
Qwen3 technical report; "DeepSeek-R1" (2025); "Language Models Don't Always Say
What They Think" (Turpin et al., 2023); Ollama's thinking documentation. The lab
uses one 0.6B model and a few questions; production models are far larger and
evaluated on thousands of tasks.

## What exists already

- `server/modellab/knowledge/ollama.py`: `_chat_payload` sets `think: false` for Qwen
  models; `_generate` keeps `thinking` apart from `content`.
- `web/src/features/knowledge/Answers.tsx` shows "Separate Ollama thinking output".
- `server/modellab/tuning/chat_lesson_contract.py` and
  `server/modellab/fine_tuning/qwen_preparation.py` fix the no-thinking mode.
- The recorder keeps thinking in raw bytes but `web/src/features/recorder/evidence.ts`
  does not show it.
- Missing: a thinking-on choice, a paired run, template highlighting, the lab-model
  exercise.

## What will be built

1. Server: `think` becomes an explicit request field (default off, as now); test the
   payload.
2. Server: paired run saves both arms with settings; tests with a fake Ollama.
3. Server: template reader marks the think-switching lines; test on the saved
   `qwen3:0.6b` template text.
4. Web: Thinking panel, template panel, token bar; states, keyboard, 390 px tests.
5. Recorder: show `message.thinking` when present.
6. Lab-model exercise: authored question / reasoning / answer dataset trained with the
   existing scratch workflow.
7. One real paired run on `qwen3:0.6b`, saved as evidence.

## Out of scope

Claude extended thinking (needs a paid key); thinking budgets other than on/off;
fine-tuning Qwen to think.

## Risks and decisions for the owner

- **Claude via API?** Costs money and sends data out. Recommend no for now.
- **Default stays off?** Recommend yes; turning it on changes existing results.
- **Long thinking runs.** Recommend a stop at 2,048 output tokens, shown on screen.

## Needs the Mac's model files?

Yes: the installed `qwen3:0.6b` (522 MB, already present). Nothing to download.
The token re-count uses the Qwen `tokenizer.json` from the approved bundle if present.
