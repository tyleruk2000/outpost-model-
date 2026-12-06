# Context: everything the model can see

A model's **context** is the input available for its next prediction: your words,
any conversation history the app includes, and any retrieved passages. The model
also uses its **weights**, the numbers adjusted during training. Those numbers can
encode learned patterns and information; they do not guarantee accurate recall.

Chatting in this lab does not update those weights. To use a new note or an earlier
message, the app must include it in the current input. Saving a conversation in an
app does not by itself make it visible to the model. This is why a knowledge-base
app retrieves relevant passages and adds them to the context before asking for an
answer.

## Try it in the lab

In [Chat](http://localhost:8321/chat), open **Explore context** beside the
conversation. After you send a message, the reading uses the recorded input for
that reply. Opening the reading does not send another message or train the model.

```mermaid
flowchart TD
  A["Earlier messages + your new message"] --> B["The app builds a script"]
  B --> C["The tokeniser produces IDs"]
  C --> D["Older IDs outside the window: excluded"]
  C --> E["IDs this prediction can read"]
  E --> F["Model calculates scores and selects a token"]
  W["Saved weights: unchanged by chatting"] --> F
  F --> G["One new token"]
  G --> H["Available to the following prediction"]
```

Read the window from left to right. Its segments belong to messages, not to
different models. The dropped area is text excluded from the prediction. The
separate new-token box is the result of that prediction; it was not part of its
own input. The numbers and token table come from your actual reply. The diagram
above explains the sequence of operations rather than measuring their sizes.

| What you want to inspect | Where to look | What it tells you |
| --- | --- | --- |
| The conversation the app assembled | Exact script in Chat's context reading | Includes text that might be too old to fit. |
| The text pieces available for the prediction | Context window and token IDs | Which earlier pieces were kept, which were dropped, and the new token written afterwards. |
| Your notes supplied with a question | **Preview model input** in [Knowledge](http://localhost:8321/knowledge) | The selected passages included in a proposed request. Previewing does not generate an answer. |
| What the model learned earlier | Saved weights in [Model microscope](http://localhost:8321/microscope) | A different kind of evidence: learned numbers, not a list of messages. |

**Try a comparison.** Send a short message, inspect its input, then send a
follow-up. See whether the earlier words still fit. A message can remain visible
in the conversation while being absent from the model's current input. Changing
that input can change a reply without changing a single model weight.

## The idea

**In this lab's chat**, the context is a script. For each reply the app lays the whole
conversation out as text, one line per message, and ends it where the model's line
begins:

```
You: Hi
Model: Hello
You: How are you?
Model:
```

Your messages go as text, cut into tokens afresh; the model's finished replies go as the
very token ids it wrote, so it reads them exactly as it wrote them; the last line,
`Model:`, is the cue the reply follows. Each reply is a new request that sends the whole
conversation again. The server keeps nothing between requests: no conversation, no
key-value cache, no notes. The model seems to follow a conversation only because the conversation
is re-sent, in full, every time.

**It is measured in tokens**, because tokens are what the model reads: one position per
token, each with its own position embedding in a model that has them (see
[embeddings](embeddings.md)). With the
character tokeniser a token is one character; with byte-pair encoding it is often a few
characters, so the same window holds more text (see [tokens](tokens.md)).

**The window has a fixed size**, the model's context length `block_size`: 64 tokens for
a Tiny model, 128 for Small and 256 for Medium (the Train screen takes 8 to 1,024). The
model is built for at most `block_size` positions (it has one position embedding for
each, and was only ever trained on windows that long), so generation cuts any longer
text to its last `block_size` tokens.

**When the script does not fit**, nothing is refused and nothing is summarised: the
model reads only the last `block_size` tokens. The cut can fall inside a message or a
word. Tokens outside the window are absent from that prediction's direct input.

**The reply joins the context as it is written.** Each prediction adds one token
after reading its input. Chat's bar shows that new token to the right of the window.
A later turn can read the final token of a reply if it is carried in the script and
fits. Chat omits a generated token that ends the line and inserts the script's line
break. Once the window is full, each new token read by a following prediction pushes
one off the front. The maximum new tokens setting bounds how much the reply writes.

## The arithmetic

`chat_prompt_ids` in `chat/routes.py` lays the script out and records which tokens are
which line, as segments `{kind, turn, tokens, start}`: `kind` is `you` or `model` for a
line of the conversation and `cue` for the closing `Model:`; `start` is an offset into
the prompt's ids. The segments tile the prompt exactly, so their `tokens` add up to its
length. The first event of `POST /api/chat` carries them with:

```
total   = len(ids)                    the script's tokens
window  = block_size                  the most the model reads at once
dropped = max(0, total - window)      tokens at the front it cannot see
```

`dropped` is for the reply's first token. Generation (`_next_logits` in
`model/sampling.py`) then reads, at step `n` of the reply (counting from 0):

```
sequence = ids + the n tokens written so far      length total + n
window   = sequence[-block_size:]                 (1, T), T = min(total + n, block_size)
```

so after `n` tokens, `max(0, total + n - block_size)` are out of sight. While the text
fits, the key-value cache runs only the newest token through the model and reuses the
keys and values of the rest; once the window slides, every token is at a new position
each step, so nothing cached is still right and every step runs the whole `(1,
block_size)` window again (see [the key-value cache](kv-cache.md)).

The OpenAI-compatible API under `/v1` takes the same path, with any system messages
first as plain lines (segments of kind `system`); its `usage.prompt_tokens` is `total -
dropped`, the tokens the model reads.

## In large models

A hosted assistant uses the same idea, often with more room and more kinds of input.
In the lab you can inspect supplied passages in Knowledge and captured request
bodies in Recorder.

The idea is the same at a vastly larger scale. A large model's window holds from
thousands to hundreds of thousands of tokens or more, depending on the model, and
everything an application sends shares that one window:

- a **system prompt**: instructions from whoever built the application, sent before the
  conversation;
- the **descriptions of tools** the model may call, and the **results** of calling them;
- **documents looked up** for the question (retrieval);
- **every earlier turn** of the conversation, re-sent each time, as here.

The model still sees only what is in the window. A feature that seems to remember works
by storing text somewhere and putting it back into the window later.

**A longer context costs more.** In a plain transformer, reading a whole prompt takes
attention work that grows with the square of its length, since every token is compared
with every token before it. With a key-value cache, each new token then takes work that
grows in proportion to the context, and the cache's memory grows with every token too.
(Some models use other kinds of attention to cut these costs.) Replies over long
contexts come more slowly. A hosted service may charge for every token sent as well as
every token written: Anthropic's API, for example, prices input and output tokens
per million, at different rates
([pricing](https://platform.claude.com/docs/en/about-claude/pricing), read
6 December 2026).

**When a conversation outgrows the window**, something has to be left out. This lab
simply cuts the oldest tokens, wherever that falls, mid-message or inside "You:".
Other software makes other choices. Ollama, for example, drops whole messages, oldest
first, and always keeps the system messages and the latest one (`chatPrompt` in
[`server/prompt.go`](https://github.com/ollama/ollama/blob/main/server/prompt.go), read
6 December 2026). Anthropic's API refuses a request whose input alone is longer than the
window, with an error ("prompt is too long"), rather than cutting it; it also offers
compaction, which summarises earlier parts of the conversation so it can go on
([Context windows](https://platform.claude.com/docs/en/build-with-claude/context-windows),
read 6 December 2026). A summary keeps the gist and loses the detail. Either way,
something the person said is no longer there for the model to read.

In this lab, and in its OpenAI-compatible API, system lines sit at the front of the
script, so they are the first to be cut; Ollama's `chatPrompt`, above, keeps them instead.

Deciding what goes into the window, in what order, and what to leave out is what
Anthropic calls **context engineering**: "the set of strategies for curating and
maintaining the optimal set of tokens"
([Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents),
29 September 2025, read 6 December 2026). It decides what the model can possibly take
into account.

## See it

In **Chat**, expand **How replies work and what the model reads** below the
conversation. Find these views under **What the model reads: its context**.

- A bar the length of the model's window, with one segment per line of the script, in
  order, sized by its tokens and labelled with its turn and who wrote it, and the limit
  marked at its end. Point at a segment, or focus the bar and use the arrow keys, to
  read its tokens and where it sits in the window; **Every part, with its tokens** lists
  them all as a table.
- Whatever no longer fits, struck through to the left of the window with its token
  count, and a sentence saying which turns were lost.
- The bar growing as a reply streams, and, once the window is full, more falling off
  the front. The bar shows what the latest step read; the token that step wrote sits
  apart, to the right of the window as the new token for this prediction.
- **Show the tokens in the window**: the exact tokens, with their ids, the dropped ones
  shown apart.

![Chat context after one token was generated from a long script. The latest step used 64 tokens from the script and dropped 115 earlier positions. The +1 box shows the generated token.](../screenshots/chat-context-phone-light.png)

Try it on a Tiny model. Send a longer message and use the bar and the exact token
display to find the first token the last step could read.

## Follow one question through saved inputs

You have a project note that says **Falcon uses three servers.** You want the
count and a way to check where it came from. These three views show how a
conversation, a retrieved passage and a tool result can reach a reply. The
tables record an authored practice run on one CPU GPT and a separate
scripted tool example. Use the setup below to make your own copy. The
token counts and replies describe the saved practice model and inputs.

```mermaid
flowchart TD
  accTitle: Three ways of giving a reply useful input
  accDescr: Chat resends earlier turns with the new question. Knowledge finds a saved passage before writing. In the authored tool example, the host reads a record between two requests and includes the result in the second.
  Q[How many servers does Falcon use?]
  Q --> C[Chat resends earlier turns]
  Q --> K[Knowledge finds a saved passage]
  Q --> T[Tool example proposes a lookup]
  T --> H[Host reads the Falcon register]
  H --> R[Next request includes the result]
```

### Chat sends the earlier turns again

In the recorded exercise, the first [Chat](http://127.0.0.1:8321/chat)
message named Falcon and included several repeated practice sentences. After the model replied, the second message asked
**How many servers does it use?**

The second request included the earlier message and the four token IDs
the model wrote. The transcript still displayed the original message.
The beginning of it, including your reference to Falcon, was outside the
first window. The rest of the message, the earlier reply and the follow-up
fit. For the follow-up alone, only the message list changed. Both
follow-up requests used the same checkpoint, settings and seed.

| Chat request | Assembled tokens | First window | Original reply and stop |
| --- | ---: | --- | --- |
| Earlier message alone | 559 | 128 retained, 431 omitted | `ordinator`, token limit |
| Follow-up with earlier turns | 587 | 128 retained, 459 omitted | `[1].`, newline |
| Identical follow-up alone | 23 | 23 retained, 0 omitted | `Falcon uses three servers`, token limit |

Chat supplied no numbered passage, even when it wrote `[1].` The replies
came from a model trained on the practice text. In Chat, use **Show the tokens in the window** to see the
cut directly. For a fresh comparison, choose **New conversation** and send
the same follow-up. Before sending, set the seed to the one the second
reply used. In Chat, each successive reply normally adds one to the seed.

### Knowledge finds a passage before asking for an answer

In [Knowledge-base lab](http://127.0.0.1:8321/knowledge), word search
ranked the passage containing the practice note for the self-contained
question **How many servers does Falcon use?** The two replies used the
same saved practice GPT, a 128-token window and an eight-token output
budget. Knowledge sent the complete input in both cases and did not
include conversation history.

| Exact saved input | First window | Original reply |
| --- | --- | --- |
| Instructions, question and `A:` cue | 40 tokens retained, 0 omitted | ` Falcon uses three servers. Its co` |
| Same input with the numbered Falcon passage | 71 tokens retained, 0 omitted | ` Falcon uses three servers [1].`, followed on a new line by `Use re` |

The one supplied passage added 31 input tokens. The practice model had
already trained on this question and answer. Both arms reached the output
limit. The incomplete phrases are part of the saved outputs.

In **Answers**, **Read passage [1]** opens the exact supplied text. In the
note, the words “Falcon uses three servers” support the server count.
The marker only links to the numbered passage. You still need to read it
and check each claim. The model-only reply shows how the same words can
come from a model's training without a supplied source.

Try **Saffron meteor** on the same notes. Word search returns no ranked
passages because none of their indexed words matches. The default RAG
comparison has no passages to preview. You can choose **Model only** and
preview a different input yourself. [Run a Knowledge experiment](../knowledge-base-lab.md#find-passages)

### A host adds a tool result in a second request

**Authored protocol example with scripted replies.** The tool request and
both replies were written for this example. A small Python host actually
reads the authored Falcon register and adds its result to the next
request. Run it from the repository root with Python 3. It reads its
local register and prints the original JSON bodies and UTF-8 byte counts.

```sh
python3 examples/context/request_trace.py
```

| Round | What the request carries | What comes back | Request and response bodies |
| --- | --- | --- | --- |
| 1 | System instruction, earlier user and assistant messages, follow-up, tool definition | Scripted call to `read_register` with project `Falcon` | 574 and 165 bytes |
| 2 | The same messages and tool definition, the structured call and the returned record | Scripted answer `Falcon uses three servers [1].` | 823 and 109 bytes |

The tool result’s text occupies 64 UTF-8 bytes. The request grew by 249
bytes, including the call, result, JSON labels and punctuation. Here is the
record returned by the host and supplied in the second request’s tool message.

```json
{"record":"Falcon register","text":"Falcon uses three servers."}
```

The example has no provider input or output token totals or first-window
reading. Those depend on the model’s tokeniser and on how its runtime
turns messages into input. The byte counts describe those two bodies.
[Read the offline example’s source](../../examples/context/request_trace.py)

[Recorder](http://127.0.0.1:8321/recorder) reads these same fields from saved
captures. Its **Messages and tools** view shows the instruction, earlier
messages, structured call and returned data. **Ollama exchanges** keeps
each request and response together and offers the original bytes.
[Read a saved exchange in Recorder](../outpost-recorder.md#check-one-native-exchange-from-its-saved-bodies)

### Repeat the practice example

From the repository root, run these commands in a terminal with Python 3.
They print the three new file paths after writing the authored material into
a fresh temporary folder.

```sh
practice=$(mktemp -d)
python3 examples/context/falcon_practice.py notes > "$practice/falcon-notes.txt"
python3 examples/context/falcon_practice.py training > "$practice/falcon-training.txt"
python3 examples/context/falcon_practice.py earlier-message > "$practice/earlier-message.txt"
ls "$practice"/*
```

1. Open **Datasets → New dataset** twice. Use **Paste text** to paste the
   contents of `falcon-notes.txt` into one dataset and
   `falcon-training.txt` into another. Name the first **Falcon notes** and the
   second **Falcon practice**. Leave the text settings at their defaults.
2. Open **Tokenisers → New tokeniser**, select **Falcon practice** and fit
   **Byte-pair** with vocabulary size **330**. In **Train**, use that
   dataset and tokeniser for a GPT. Set **CPU**, **1 layer**, **2 attention
   heads**, **width 24**, **context length 128** and **dropout 0**. Under
   Training, set **batch size 4**, **240 steps**, **learning rate 0.006**,
   **warm-up 0**, **weight decay 0.1**, **gradient clip 1** and **seed 91**.
   Leave random sampling selected. Set **Evaluate every** and **Save every**
   to **240**, leave **Save starting weights** selected, set **Snapshot every**
   to **0**, and use `Falcon` as the sample prompt. When the run finishes,
   use its saved **step 240** in both apps.
3. In **Chat**, paste the text of `earlier-message.txt` as the first message.
   In **Reply settings**, use temperature **1**, top-k **0**, seed **74** and
   **4 maximum new tokens**. Send the earlier message and then
   **How many servers does it use?**. Open the context view on the second reply.
   For the follow-up alone, choose **New conversation**, set seed **75** and
   send just the follow-up again. The first prediction's exact window is in
   the saved request evidence.
4. In **Knowledge**, choose **Falcon notes**, chunk size **80** and overlap **8**.
   Preview and save the snapshot. Find passages for
   **How many servers does Falcon use?** using **Word search** and **Top
   passages** set to **1**. Build model input, pin the GPT at **step 240** and
   set an **8** token budget, temperature **0**, top-k **1**, and seed **72**.
   Leave **Keep input through output** selected. Preview the input, compare
   answers, and open the linked passage if your
   output includes it. Try **Saffron meteor** after the saved comparison.

The browser exercise also builds these inputs in a disposable lab and saves
the original Chat streams, comparison receipt and scripted tool bodies. After
[setting up the project for development](../../README.md#development) with
Chromium available, you can run it from the repository root. It prints its
pass or failure and keeps the evidence and screenshots in the folder below.

```sh
pnpm --dir e2e exec playwright test context-trace.spec.ts --trace off --output "$practice/browser"
```

[Read the practice material generator](../../examples/context/falcon_practice.py)

## Read it

- [`server/modellab/chat/routes.py`](../../server/modellab/chat/routes.py), excerpt `chat_context`: `chat_prompt_ids`, the script laid out line by line, as token ids and as segments.
- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `kv_cache`: `_next_logits`, where the sequence is cut to its last `block_size` tokens.

## Common misunderstandings

- **"The model remembers the conversation."** Chat keeps the transcript.
  The model does not carry earlier turns between requests. Chat re-sends the
  available messages and the model reads what fits. The weights can still
  retain patterns from training.
- **"The context is the last few messages."** It is the last `block_size` tokens, cut
  wherever that falls, even mid-word.
- **"A dropped message is still there somewhere."** Not for the model. The server sent
  it, but the model reads only the window, so for the reply it might as well not exist.
- **"The model is told when something was dropped."** Nothing tells it. It sees a
  script that starts part-way through, and carries on from that.
- **"Only the conversation counts against the window."** In large applications the
  instructions, tool descriptions, tool results and documents count too: all of it is
  tokens in the one window.

Back to the [concept guides](README.md).
