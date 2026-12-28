# Thinking models: text written before the answer

Some chat models are trained to write a section of text before their answer, often
called **thinking** or **reasoning**. An application can show that section, hide it or
switch it off. This guide follows one question through a local model with the section
switched on and off, and says what the lab can measure about it and what it cannot.

[Open Thinking on and off](http://127.0.0.1:8321/knowledge/thinking) in the Knowledge-base lab.

## The idea

A language model writes one token at a time, and every token it writes becomes part of
what it reads before writing the next. Writing working-out first gives the model more
text to read before the answer: partial products of a multiplication, a list of letters,
a chain of comparisons. Wei and others showed that prompting large models to write such
steps ("chain-of-thought prompting") improved their answers on arithmetic and reasoning
tasks, and that the gain appeared in sufficiently large models rather than small ones.
Source: Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language
Models", 2022 (https://arxiv.org/abs/2201.11903).

Thinking models are trained to write that section by themselves. The Qwen3 technical
report describes one model that can work in both modes: a thinking mode for multi-step
problems and a non-thinking mode for quick replies, chosen by the user's message or the
chat template. Source: Qwen Team, "Qwen3 Technical Report", 2025, abstract and section
4.3 (https://arxiv.org/abs/2505.09388).

The thinking section is **output**. The model writes it with the same weights and the
same next-token calculation as the answer. It is not a record of the calculation inside
the model. Studies of written-out reasoning found it can misstate the real reason for an
answer: Turpin and others, studying chain-of-thought explanations from prompted models
given inputs with an added bias, found such explanations "can systematically
misrepresent the true reason for a model's prediction". They studied prompted models,
not models trained to think. Source: Turpin et al., "Language Models Don't Always Say
What They Think", 2023 (https://arxiv.org/abs/2305.04388). The lab shows what the model wrote and
whether its answer was right; it cannot show why.

```mermaid
flowchart LR
  accTitle: One question with thinking on and off
  accDescr: The lab sends the same question to Ollama with think true and with think false. Ollama builds the prompt from the chat template, the model writes the reply, and the lab saves the thinking text, the answer, Ollama's counts and its own timings, then checks the answer.
  A[Fixed question] --> B[Ollama chat request with think true or false]
  B --> C[Chat template builds the prompt text]
  C --> D[Model writes thinking then answer]
  D --> E[Lab saves pieces, counts and times]
  E --> F[Answer checked against the expected answer]
```

## How the switch works for Qwen3 in Ollama

Ollama's chat request takes a `think` field: true asks for thinking output, false asks
for none, and left out the model's default is used. The reply keeps the two apart, as
`message.thinking` and `message.content`. Source: Ollama documentation, Thinking
(https://docs.ollama.com/capabilities/thinking). For the installed `qwen3:0.6b`,
`/api/show` reports the default as thinking on.

Ollama turns the field into text with the model's chat template. Read from the installed
`qwen3:0.6b` on 6 December 2026 (Ollama 0.40.16), the template does this for the last user
message:

| `think` | Added to the question | Start of the reply |
| --- | --- | --- |
| true | ` /think` | left open: the model writes its own `<think>` section |
| false | ` /no_think` | an empty `<think>` section, already closed |
| left out | nothing | left open |

So "off" is done in the prompt: the reply starts after an empty thinking section, and
the model was trained to answer straight away after one. The Qwen3 report describes the
`/think` and `/no_think` flags and says replies trained without thinking keep an empty
thinking block (section 4.3).

Ollama does not return the text it built. The lab writes it out from its copy of this one
template (`server/modellab/thinking/template.py`, `render_prompt`). On 6 December 2026,
with Ollama 0.40.16, that written-out text sent to `/api/generate` in raw mode gave the
same `prompt_eval_count` as the chat request, with thinking on and with it off. An equal
count supports the rendering but does not prove every character: the same text with an
extra blank line before `<|im_start|>assistant` also gave the same count.

A stronger check you can make yourself, without changing how Ollama runs: send the
lab's text to `/api/generate` with `"raw": true` and the same `options` (including
`seed`) as the chat request, then compare the reply word for word with the chat reply.
Measured on this machine on 6 December 2026 (Ollama 0.40.16, `qwen3:0.6b`, 40 output
tokens, the pens question): the lab's text gave the same reply as the chat request with
thinking on and with it off, and the text with the extra blank line gave a different
reply both ways. Matching replies are stronger evidence than matching counts,
but still not proof: two slightly different prompts could give the same reply.

## What is measured, and where it comes from

| Value | Source |
| --- | --- |
| Thinking text and answer text | Ollama's streamed `message.thinking` and `message.content`, kept exactly |
| Prompt tokens | Ollama's `prompt_eval_count` |
| Output tokens | Ollama's `eval_count`: one count for thinking and answer together |
| Thinking and answer pieces | The lab counts the streamed lines carrying each kind of text |
| Time to first piece, to first answer piece, total | The lab's clock from sending the chat request |
| Prompt tokens read from cache | Ollama's `prompt_eval_cached_count`, part of `prompt_eval_count`; seen in Ollama 0.40.16 and shown as not reported when absent |
| Durations for loading, reading the prompt and generating | Ollama's `load_duration`, `prompt_eval_duration`, `eval_duration`, `total_duration`, in nanoseconds |
| Right, wrong, could not check or cut off | The question's rule applied to the answer text only (`server/modellab/thinking/checks.py`); the screen shows the rule as the code writes it |

The lab's clock starts when it sends the chat request, so its times include any time
Ollama spent loading the model and reading the prompt. The screen shows Ollama's
`load_duration` and flags a run where loading was a quarter or more of the lab's time
as one that "included loading the model". Ollama can also reuse a prompt it read
before: on this machine, the same short prompt sent twice gave a
`prompt_eval_cached_count` of 3 the first time and 18 of 19 the second. So "reading the
prompt" times are not comparable between a first and a later run.

The check reads only the answer. It prefers a marked final answer (`\boxed{…}`, a line
starting "Answer:", or bold text), compares numbers by value, and does not read number
words. When its rule cannot pick one answer, the verdict is "could not check" with the
reason, and a reply that Ollama stopped at the output limit is shown as cut off rather
than checked. The answer text is always shown beside the verdict.

Ollama documents `eval_count` as the "number of tokens in the response" and all
durations in nanoseconds. Source: Ollama API reference
(https://github.com/ollama/ollama/blob/main/docs/api.md). Ollama does not report thinking
tokens separately. Checked on this machine on 6 December 2026: a one-word answer with
thinking on was reported with far more output tokens than the same answer without, so
the count includes the thinking. The lab's piece counts split it, but Ollama does not
promise one piece per token, so the screen shows the pieces as pieces and shows any
output tokens that arrived in no piece of text as a separate part it cannot name.

## Can a small model learn to show its working?

Qwen was trained by its makers to write its thinking first. The lab cannot repeat that,
but it can ask the same question of a model it trains itself:
[open the worked-steps exercise](http://127.0.0.1:8321/knowledge/thinking/steps).

**The idea, from research.** Nye and others trained language models on text in which the
working of a calculation is written out before the answer, and called that working a
**scratchpad**: "we train Transformers to perform multi-step computations by asking them
to emit intermediate computation steps into a 'scratchpad'". For addition they fine-tuned
models of 2 million to 1 billion parameters on 1- to 8-digit sums, and report that
"beyond a critical model size" the models trained with the steps could do the addition,
while models trained without them "fail to do so even at the largest tested scale". Their
smallest models did poorly either way. Source: Nye et al., "Show Your Work: Scratchpads
for Intermediate Computation with Language Models", 2021, sections 2 and 3 and figure 3
(https://arxiv.org/abs/2112.00114, read 6 December 2026). Prompting a model to write steps
(Wei and others, above) is a different thing: nothing is trained.

**The lab's toy version.** One task, adding two numbers from 10 to 99, written three ways
for the same problems, one problem per line:

| Form | 47 + 38 written as | What it tests |
|---|---|---|
| Answer only | `47+38: so 85` | The model must produce the sum straight after the question. |
| Worked steps, then answer | `47+38: 7+8=15, 4+3+1=8 so 85` | Column addition, units first, then tens with the carry. |
| Dots, then answer | `47+38: ............... so 85` | The control: as long as the steps, with no working in them. Only the number of dots varies (14 to 16: one more when the units carry, one more when the sum reaches 100). |

Three fresh copies of the lab's Tiny GPT (2 layers, width 64, 105,472 parameters with a vocabulary
of 19 characters and the unknown token) are trained, one on each text, with the Train form's Tiny
settings and the same number of updates on batches of the same size, so each reads the
same number of characters (the **token budget**). In that budget the answer-only model
reads more problems, because its lines are shorter. 300 pairs of numbers are left out of
all three texts in both orders, and each model is asked 200 of them, writing the most
likely character each time; code reads the number after `so` and checks it, and for the
steps model also checks every written step against the real column addition. The code is
`server/modellab/thinking/steps.py`: the model, batches, training step and schedule are
the same functions a Train run uses, and update *n* uses the learning rate a Train run uses
for its update *n*. (Until 6 December 2026 each update here used the rate of the update
before it, so the first update had a rate of 0; that was fixed and the result below was
recorded again.)

**What happened on the lab's Mac.** Recorded on 6 December 2026 on an Apple Silicon Mac
(macOS 15.6.1, Python 3.15.2, PyTorch 2.15.0), on the CPU with PyTorch's default of 8
threads there, by `scripts/record_steps_training.py`: 4,000 updates per model, seeds 0, 1
and 2. Seed 0's three models were trained again the same day with 8 threads and gave
exactly the same checks. The result
is saved in `server/modellab/thinking/steps_recorded.json`, and the exercise shows it
beside your own runs.

| Form | Right of 200, seeds 0, 1, 2 | Problems read in training | Right at 2,000 updates |
|---|---|---|---|
| Answer only | 146, 196 and 194 | 602,162 | 15, 156 and 175 |
| Worked steps, then answer | 200, 200 and 200 | 276,214 | 199, 40 and 176 |
| Dots, then answer | 3, 4 and 4 | 276,214 | 1, 5 and 2 |

Each count is over the 200 held-back problems for one trained model. The exercise gives each its 95% interval (Wilson) over those problems: answer only, seed 0, 146 of 200 is 0.66 to 0.79, and seeds 1 and 2, with 196 and 194, lie far outside it. An interval over problems says how much the count could move with other problems drawn the same way; it says nothing about another training run, which only more seeds can show.

- The steps model got every held-back sum right by 2,500 updates in all three seeds and
  stayed there to the end, and every step it wrote was right too: it learned the working,
  not only how it looks. Before that the seeds differed widely: 199, 40 and 176 right at
  2,000 updates.
- The answer-only model learned the sums later and less evenly: 73% to 98% right at the
  end, and seed 0 had only 15 right at 2,000 updates. It read more than twice as many
  problems in the same budget.
- The dots did not help: at most 4 of 200 right at the end in any seed, and at most 8 at
  any check. So the steps helped by what they say, not by making each line longer. Why
  the dots did so much worse than the answer-only text was not measured.
- Each model took 66 to 81 seconds to train, on the lab's clock, with other work running
  on the Mac at the same time, so the times are not a benchmark.

A run of your own may differ: another machine, another PyTorch version, another number of
CPU threads or fewer updates can give other numbers, and with 1,000 updates the answer-only
model may get almost none right. The thread count matters even on the same computer: it
changes the order in which numbers are added, and the tiny rounding differences grow during
training. Seed 0's steps model with 1,000 updates got 12 of 200 right with one thread and
138 with eight, on the same Mac. The lab itself uses half the computer's processors unless
`MODELLAB_THREADS` says otherwise, so a run in the lab is not expected to repeat the recorded
numbers exactly. The exercise shows your own result as measured, with its thread count.

**What this does not show.** It is the same idea at toy scale, not a repeat of the study:
a model of about a hundred thousand parameters trained from nothing, 2-digit sums only,
checked on unseen 2-digit sums but not on longer numbers. And it is not what happens
inside Qwen's thinking mode: Qwen was trained by its makers, on data and with methods the
lab does not have. What the two share is the shape, text written before the answer that
the model then reads. Here code can check whether the written steps are right and whether
the answer follows from them; for Qwen's thinking text nothing can check that it is the
real reason for the answer.

## Before your first run: turn Ollama's cloud features off

The lab sends nothing to Ollama to generate until the person who starts the lab says
that Ollama's cloud features are off. Ollama can also run models on Ollama's own
servers, and the lab, which only talks to the Ollama on this computer, cannot see
whether that Ollama passes a prompt on. Connecting and reading the model list work
without the setting; a run is refused (`server/modellab/agents/ollama_tools.py`
`local_only`, `server/modellab/knowledge/ollama.py` `generate`).

1. Quit the Ollama app, then run `OLLAMA_NO_CLOUD=1 ollama serve` in a Terminal and leave
   it open. Or put `{ "disable_ollama_cloud": true }` in `~/.ollama/server.json` and
   restart the app. Ollama's log then says `Ollama cloud disabled: true`
   ([Ollama's FAQ](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features),
   read 6 December 2026).
2. Stop the lab (Ctrl-C) and start it again from its folder with
   `MODELLAB_OLLAMA_LOCAL_ONLY=1 scripts/start.sh`, adding any other setting you used
   before (`PORT`, `MODELLAB_DATA`).
3. Reload the page and press Connect: the notice that asked for the setting is gone and
   the run button can be pressed once a model is chosen.

The full set-up is in the knowledge-base guide,
[use an already installed local Ollama model](../knowledge-base-lab.md#use-an-already-installed-local-ollama-model).

## See it

**Knowledge-base lab → Thinking on and off**:

1. **Connect to local Ollama** reads the installed models and each one's chat template.
   The lines that switch thinking are marked.
2. Choose a question. Each has an expected answer and the rule that checks it: a fact
   that needs no working out, two arithmetic questions, a short logic puzzle and a letter
   count.
3. **Run with thinking** and **Run without thinking**. The text streams in while the
   model writes, with **Stop this run**. Both runs use the same settings; only `think`
   changes.
4. The two saved runs are shown side by side: the verdict, the thinking text, the answer,
   a table of counts and times naming where each comes from, the share of the
   context window, and a chart of when each piece arrived.

Things to look for in your own runs: whether thinking changed the answer at all; how
many more output tokens and how much longer the first answer piece took; whether the
thinking text supports the answer it ends with. A small model can spell a word out
correctly in its thinking and still give the wrong count. That is worth seeing: the
written steps and the final answer are both outputs, and nothing forces them to agree.

## Read it

- [`server/modellab/thinking/runs.py`](../../server/modellab/thinking/runs.py), excerpt `thinking_run`: how the lab times each streamed piece and counts thinking and answer pieces.
- [`server/modellab/thinking/template.py`](../../server/modellab/thinking/template.py), excerpt `thinking_template`: the marks that find the template lines that switch thinking.
- [`server/modellab/knowledge/ollama.py`](../../server/modellab/knowledge/ollama.py): `chat_payload`, where `think` is put into the request.
- [`server/modellab/thinking/steps.py`](../../server/modellab/thinking/steps.py), excerpts `steps_text` and `steps_train`: the three forms of a training line, and training one form and checking its held-back answers.
- [`server/modellab/thinking/steps_runs.py`](../../server/modellab/thinking/steps_runs.py), excerpt `steps_run`: training every form for every seed and saving the run.

## How it is done in real work, and how the lab differs

Production reasoning models are far larger than the 0.6-billion-parameter model here and
are evaluated on thousands of tasks, not five questions. Applications choose whether to
show the thinking, and can limit it: the Qwen3 report describes a thinking budget that
stops the thinking at a set length and asks the model to answer from what it has
(section 4.3). The lab uses only on and off, with a fixed limit of 2,048 output tokens
for the whole reply; a run that reaches it is marked as cut off and not checked.

## Common misunderstandings

- **"The thinking is what the model really did."** It is text the model wrote. It can
  help the answer, and it can also be wrong or disagree with the answer.
- **"Thinking off means the model skips a step inside."** The same weights run the same
  way. Off changes the prompt so the reply starts after an empty thinking section.
- **"Thinking is free."** Every thinking token is generated like an answer token: it
  costs output tokens, time and room in the context window.
- **"Thinking always helps."** For a fact recalled in one step it is not expected to help,
  and it adds tokens and time; on some questions a small model thinks at length and is
  still wrong.
