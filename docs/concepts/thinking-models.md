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
the model, and it can give a reason that was not the real one: Turpin and others found
that chain-of-thought explanations "can systematically misrepresent the true reason for
a model's prediction". Source: Turpin et al., "Language Models Don't Always Say What They
Think", 2023 (https://arxiv.org/abs/2305.04388). The lab shows what the model wrote and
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

Ollama does not return the text it built. The lab writes it out for this one template
(`server/modellab/thinking/template.py`, `render_prompt`). On 6 December 2026, with Ollama
0.40.16, that written-out text sent to `/api/generate` in raw mode gave the same
`prompt_eval_count` as the chat request, with thinking on and with it off. An equal
count is evidence for the rendering, not proof of every character.

## What is measured, and where it comes from

| Value | Source |
| --- | --- |
| Thinking text and answer text | Ollama's streamed `message.thinking` and `message.content`, kept exactly |
| Prompt tokens | Ollama's `prompt_eval_count` |
| Output tokens | Ollama's `eval_count`: one count for thinking and answer together |
| Thinking and answer pieces | The lab counts the streamed lines carrying each kind of text |
| Time to first piece, to first answer piece, total | The lab's clock from sending the chat request |
| Durations for loading, reading the prompt and generating | Ollama's `load_duration`, `prompt_eval_duration`, `eval_duration`, `total_duration`, in nanoseconds |
| Right or wrong | The question's written rule applied to the answer text only |

Ollama documents `eval_count` as the "number of tokens in the response" and all
durations in nanoseconds. Source: Ollama API reference
(https://github.com/ollama/ollama/blob/main/docs/api.md). Ollama does not report thinking
tokens separately. Checked on this machine on 6 December 2026: a one-word answer with
thinking on was reported with far more output tokens than the same answer without, so
the count includes the thinking. The lab's piece counts split it, but Ollama does not
promise one piece per token, so the screen shows the pieces as pieces and shows any
output tokens that arrived in no piece of text as a separate part it cannot name.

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

## How it is done in real work, and how the lab differs

Production reasoning models are far larger than the 0.6-billion-parameter model here and
are evaluated on thousands of tasks, not five questions. Applications choose whether to
show the thinking, and can limit it: the Qwen3 report describes a thinking budget that
stops the thinking at a set length and asks the model to answer from what it has
(section 4.3). The lab uses only on and off, with a fixed limit of 2,048 output tokens
for the whole reply; a run that reaches it is marked as cut off.

## Common misunderstandings

- **"The thinking is what the model really did."** It is text the model wrote. It can
  help the answer, and it can also be wrong or disagree with the answer.
- **"Thinking off means the model skips a step inside."** The same weights run the same
  way. Off changes the prompt so the reply starts after an empty thinking section.
- **"Thinking is free."** Every thinking token is generated like an answer token: it
  costs output tokens, time and room in the context window.
- **"Thinking always helps."** For a fact recalled in one step it only adds tokens and
  time; on some questions a small model thinks at length and is still wrong.
