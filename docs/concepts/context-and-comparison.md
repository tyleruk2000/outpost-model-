# Context and model comparison: what Outpost sends, and what another model does with it

Outpost is a separate app that answers questions about a person's own documents by
asking a local language model through Ollama. When an answer is wrong, there are
several places the fault can be: the search did not find the right passage, the
instructions were unclear, the request ran out of room, or the model did not use what
it was given. This guide follows one recorded Outpost question through the lab's
two tools for telling those apart: a view of **what was in the context**, and a
**comparison** that sends the same saved request to other local models.

[Open the recorder's captures](http://127.0.0.1:8321/recorder?view=captures) ·
[Open Compare models](http://127.0.0.1:8321/recorder?view=compare)

## The idea

A language model reads one run of tokens and continues it. For a chat request, Ollama
builds that run from the request's parts using the model's **chat template**, then
tokenises it. Everything in that run is the model's **context** for this one request;
the most it can hold is its **context window**. The model keeps nothing between
requests: an earlier turn the application did not send again is not there, and a
passage pasted into the request is read for this answer only. It does not change the
model's weights.

Outpost builds each request from these parts:

| Part | Where it comes from |
| --- | --- |
| **System prompt** | Outpost's standing instructions: answer only from the numbered sources, cite them, say so when they do not answer. |
| **Tool definitions** | The operations Outpost offers, such as `search_library`, in the request's `tools` field. |
| **Earlier turns** | Questions and replies of the same conversation that Outpost chose to send again. |
| **Retrieved passages** | Pieces of the person's documents found by Outpost's search, numbered and fenced between two marker lines. |
| **The question** | What the person typed. |
| **Tool calls and results** | In a later round of the same turn: what the model asked for and what Outpost sent back. |

```mermaid
flowchart LR
  accTitle: From a question to the tokens the model reads
  accDescr: Outpost chooses passages, adds its instructions, tools and earlier turns, and sends one request. Ollama writes the parts out with the chat template and tokenises the text. The lab rebuilds the same text from the saved request to count each part, and checks its total against the count Ollama reported.
  A[Question] --> B[Outpost: search, instructions, tools, history]
  B --> C[Saved request bytes]
  C --> D[Ollama: chat template and tokeniser]
  D --> E[Tokens the model reads]
  C --> F[Lab: same template and tokeniser]
  F --> G[Tokens per part]
  E -. prompt_eval_count .-> H{Totals agree?}
  G --> H
```

## How the lab counts tokens, and how it checks itself

Ollama reports one number for the whole prompt, `prompt_eval_count` ("Number of tokens
in the prompt", https://docs.ollama.com/api/chat). It does not say how many tokens each
part took. To count each part, the lab needs the model's own tokeniser and its chat
template:

1. **The tokeniser comes from the model file Ollama runs.** An Ollama model is a GGUF
   file whose header holds named settings, including the whole tokeniser: every
   token's text, its type, and the merge list (GGUF specification,
   https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The lab reads only those
   settings, never the weights, from the local Ollama model folder.
2. **The template is followed by hand.** The lab writes out the installed Qwen3 template
   branch by branch, remembering which part of the request each run of characters came
   from. It does this only for the template it checked; for any other model the sizes
   stay in bytes.
3. **Each token is credited to a part** by where its first character lies. A token can
   run across the end of one part into the next; the screen says how many did.
4. **The total is checked against Ollama's**, but only when the model file the lab
   counted with is the one the recording names: the recorder keeps the digest Ollama
   listed for the tag when the session started, and the lab compares it with the digest
   the tag points to now. When they differ, or the recording has none, the screen says
   the count was made with the model now installed under the tag and shows the two
   numbers side by side rather than as a check. On the owner's Mac with Ollama 0.40.16
   (6 December 2026), a request with a system message "You answer briefly." and one
   question, thinking off, came to 35 tokens by both counts. Requests with earlier
   turns, passages, a tool call and result, thinking text and non-English text also
   matched exactly.

Two things did not match at first, and both are in the screen's wording:

- **A request with no `think` field.** Ollama counted 2 more tokens than the lab. Ollama's
  `/api/show` reports thinking on by default for these models, and Ollama's chat API
  page says a null think "uses the model default"; with the template written as if think
  were true, the counts agreed.
- **Tool definitions.** Ollama writes each tool into the prompt in a form the lab could
  not reproduce: none of the forms tried gave Ollama's counts. So the lab does not
  count tool definitions itself. It counts everything else, and the tools' share is
  Ollama's total minus that, which also holds the template's own instructions for using
  tools (the text from "# Tools" to the `<tool_call>` example), not only the
  definitions. For the authored return-desk request in the lab's tests,
  Ollama reported 555 prompt tokens and the lab counted 384 outside the tool list, so
  the one tool definition with its wrapping took 171. The same tool in a second request
  came to 171 again.

**Very long requests.** Counting is bounded: a rebuilt prompt longer than 300,000
characters is not counted, and the screen says it is too long to count here while still
showing Ollama's own total. The slowest text to count is one unbroken run (such as
spaces or a single long word); on the owner's Mac (6 December 2026) 200,000 such
characters took about 0.6 seconds, ordinary prose about a tenth of that.

## What can be cut, and by whom

Outpost decides what to send before the request exists. In chat, Outpost keeps at most
5 passages (24 when the question is limited to chosen documents) and the passage text
its `answers.contextChars` setting allows (6,000 characters by default; the first
passage is kept even when it alone is longer), and can leave older messages of a long
conversation out. This was read from Outpost's `apps/server/src/modules/chat/run.ts`
(`CHAT_PASSAGES`, which is `ANSWER_PASSAGES` in `answers/index.ts`),
`retrieval/index.ts` (the assembler; its own default of 12 passages is not the one chat
uses) and `settings/service.ts`, in the Outpost checkout beside the lab at commit
`ddee6baf25e923bf90b41a313a6de29c37dd9138` (6 December 2026; its working tree had
changes only outside those files). A later Outpost may differ.
Whatever it left out never reaches the recorder. Outpost also sends `truncate: false`
and `shift: false`; its code says this makes a prompt that does not fit be refused
rather than cut
([`provider.ts`](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/answers/provider.ts)).
Ollama's chat API page does not document those two fields, and Ollama does not report
whether it cut a prompt: its `prompt_eval_count` is counted after any cutting. So the
screen compares the larger of the lab's count and Ollama's with the window, and says
whether the recorded request sent `truncate: false`. The context view shows
the request's window (`options.num_ctx`), the prompt's share of it and the reply limit
(`num_predict`) on one bar, because the prompt and the reply share the window.

## Comparing models on the same request

A **case set** freezes recorded turns: for each, the exact bytes of the request that
produced the answer, with their SHA-256, the recorded model and digest, Outpost's
revision and the settings. A **replay** sends that request to another installed model
with its `model` field changed. Everything Outpost decided (instructions, passages,
history, tools, options such as temperature) stays the same. What is not the same,
from the code (`replay.py`):

- The lab reads the saved JSON and writes it out again, compact and in the same field
  order. Outpost sends `JSON.stringify(body)`, the same compact form; for the lab's three
  test requests written that way, writing them out again with the model unchanged gave
  the same bytes and SHA-256. It can differ, for example where Python writes a number
  otherwise (JavaScript writes `5e-7`, Python `5e-07`). So each reply says, computed
  for its request, whether the bytes sent were the recorded bytes with only the model
  field changed. The exact bytes sent are kept.
- The HTTP headers are the lab's and its HTTP library's, not Outpost's.
- The lab adds no seed and no `keep_alive`: sampling and how long a model stays loaded
  are whatever the recorded request said, or Ollama's defaults. The screen quotes the
  recorded temperature and seed.
- The requests go model by model: every case to the first model, then every case to
  the next. A model's first case may include loading it, and later cases can reuse
  prompt work Ollama kept from the case before; Ollama reports that as
  `prompt_eval_cached_count`, which the screen shows. A reply where loading is a quarter
  or more of its time is marked "includes loading the model" (the same rule as the
  thinking lesson). The person can choose to send each model one loading request first
  (the first case's request without its messages and tools); it is off by default, and when chosen it is
  saved with the comparison, with its exact bytes. On the owner's Mac with Ollama 0.40.16
  (6 December 2026) and `qwen3:1.7b`, the first case after such a loading request
  reported a `load_duration` of 4 ms; after a loading request that left out the case's
  `truncate` and `shift`, it reported 832 ms, so the lab keeps every field but the
  messages and tools.

Starting a comparison needs `MODELLAB_OLLAMA_LOCAL_ONLY=1`. That setting is the
operator's own statement that their Ollama keeps requests on this machine; the lab does
not check it.

For each case and model the lab saves the exact request and response bytes, and shows
the reply, the thinking text if any, Ollama's `prompt_eval_count` (and the cached part
of it), `eval_count` (which counts thinking and reply tokens together) and
`load_duration`, the lab's own time to the first token and to the last byte, and the
memory Ollama's `/api/ps` reported holding for the model afterwards.

Case sets and comparisons are copies of recorded requests, which can hold passages
from private documents. They are kept in the lab's data folder under `outpost_chat/`,
listed on the Storage page, and deleted on the Compare models screen (a case set with
its comparisons, or one comparison) after a preview of what goes, or by a full data
reset.

**Grading.** Outpost keeps its own evaluation questions in
`apps/server/test/eval/questions.ts`: 45 at the revision read, each naming the passage
that answers it and patterns a right answer must and must not match, or saying the
library does not answer it. The lab reads that file (and `library.ts` for document
titles) without changing anything, and re-implements Outpost's judge
(`apps/server/test/eval/judge.ts`); Outpost's own judge tests are repeated against the
lab's copy. When a recorded question is word for word one of Outpost's, its replies are
graded by that re-implementation, and every verdict on the screen says so. Any other
case waits for your grade: the lab does not guess.

Outpost's patterns are JavaScript regular expressions, and judge.ts runs `says` and
`mustNotSay` case-insensitively and each `holds` with its own flags (none in Outpost's
file, so case matters). Python's regular expressions differ (JavaScript's `\s` matches
Unicode spaces while its `\d`, `\w` and `\b` are ASCII, for example), so the lab
rewrites each pattern construct by construct and refuses, naming it, any construct it
does not translate; such a reply is left for the person to grade. Without the `u` flag
JavaScript also counts UTF-16 code units, not characters: an emoji is two, so `.` matches
half of one, and the judge's 260-character refusal window is 260 units. The lab matches
and cuts the same way. On Outpost's 58
patterns at commit `ddee6baf25e9` and 3,000 generated texts, the rewritten patterns gave
the same answer as Node on every one. The lab also records Outpost's git commit and
whether its working tree was clean when it read the questions (git is asked read only,
without taking its index lock). One difference remains: Outpost's evaluation lists the
passages from its answer's `sources` event, and a replay has none, so the lab lists them
from the request's own passage header lines.
Outpost's 17 tool questions are left out, because they are judged over several tool
rounds and a replay is one request.

```mermaid
flowchart TD
  accTitle: From a comparison to the right fix
  accDescr: A wrong reply is first checked for whether the answering passage was in the request. If not, the gap is in search. If it was, the gap is in the model or the prompt, and only then is tuning worth considering, with the same case set as its test.
  A[Reply graded wrong] --> B{Was the answering passage in the request?}
  B -->|No| C[Search gap: fix retrieval, record again]
  B -->|Yes| D{Do other models get it right?}
  D -->|Yes| E[Model gap: a different model, or tuning]
  D -->|No| F[Check the prompt and the case itself]
  E --> G[Tune, then rerun the same case set]
```

## See it

**Outpost recorder → Inspect captures → What was in the context**:

1. Choose a recorded turn and the stage **What was in the context**. The last model
   exchange of the turn is selected.
2. Read the two counts: **Reported by Ollama** and **Counted by the lab**, and the
   sentence under them saying whether they agree, differ, or how the tool share was
   worked out.
3. The bar is the context window. Each colour is one kind of part, the pale strip after
   it is the reply limit. Choose a part in the table to read its exact text and its
   token IDs.

**Outpost recorder → Compare models**:

1. Tick recorded turns and choose **Freeze into a case set**.
2. **Find installed models**, tick two or more, and **Run comparison**.
3. Read the replies side by side, grade the ones without an Outpost rule, and read
   **A gap worth taking further**. It keeps three groups apart: replies the rule found
   wrong although the answering passage was in the request, answers to questions the
   library does not answer, and replies you graded wrong (for which the lab has not
   checked what the request carried).

Things to look for: how small a share of the context the question itself is; whether a
reply cites a passage that does not support it (the rules cannot tell; you can); how
much of the wait comes before the first token when a model thinks first.

## Read it

- [`server/modellab/outpost_chat/tokeniser.py`](../../server/modellab/outpost_chat/tokeniser.py), excerpt `outpost_bpe`: encoding text with the merges read from the model file.
- [`server/modellab/outpost_chat/tokeniser.py`](../../server/modellab/outpost_chat/tokeniser.py), excerpt `outpost_byte_table`: the printable stand-in for every byte.
- [`server/modellab/outpost_chat/template.py`](../../server/modellab/outpost_chat/template.py), excerpt `outpost_template`: the Qwen3 chat template, part by part.
- [`server/modellab/outpost_chat/context.py`](../../server/modellab/outpost_chat/context.py), excerpt `outpost_context_count`: crediting each token to a part.
- [`server/modellab/outpost_chat/replay.py`](../../server/modellab/outpost_chat/replay.py), excerpt `outpost_replay`: the replay with only the model changed.
- [`server/modellab/outpost_chat/outpost_eval.py`](../../server/modellab/outpost_chat/outpost_eval.py), excerpt `outpost_judge`: Outpost's rules, re-implemented.

## How it is done in real work, and how the lab differs

Outpost's own answers evaluation runs a fixed question set through a fresh Outpost
with each candidate model and counts the verdicts
(`apps/server/test/eval/answers-eval.ts`). The lab's replay is narrower: it fixes the
request, so search and tool rounds cannot change between models, and it runs each case
once. That isolates the model, but one run per case is not enough to say one model is
better in general. For how cases, baselines and repeatable comparisons are set up more
widely, see [evaluation and experiments](../real-world/evaluation.md#make-comparison-runs-repeatable).

## Common misunderstandings

- **"The model remembers the conversation."** It reads only what the request carries.
  Outpost decides which earlier turns to send again.
- **"A passage in the context teaches the model."** It is read for this answer only.
  Training changes weights; context does not.
- **"A citation proves the answer."** A marker can point to a real passage that does not
  support the sentence. Outpost's rules check that the marker leads to a given passage,
  not that the passage says what the reply claims.
- **"A wrong answer means the model needs tuning."** Check first whether the request held
  what was needed. If it did not, no amount of tuning fixes the search.
