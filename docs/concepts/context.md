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

This section describes the assistants you may have used. The lab does none of it; it is
here so that what you see in the lab can be carried over.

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
contexts come more slowly, and hosted services usually charge by the token, for what is
sent as well as what is written.

**When a conversation outgrows the window**, something has to be left out. This lab
simply cuts the oldest tokens, wherever that falls, mid-message or inside "You:".
Applications usually do better: they drop whole turns, oldest first, while keeping the
system prompt, or replace older turns with a summary, which keeps the gist and loses
the detail. Hosted model services typically refuse a request that is too long rather
than cut it silently, leaving the choice to the application. Either way, something the
person said is no longer there for the model to read.

In this lab, and in its OpenAI-compatible API, system lines sit at the front of the
script, so they are the first to be cut; real applications protect the system prompt.

Deciding what goes into the window, in what order, and what to leave out is often
called **context engineering**, since that decides what the model can possibly take
into account.

**Later in this project.** A later part of this project is planned to add a context
inspector: the same kind of view as Chat's bar, for a request to another model, with
every part of what was sent shown by where it came from and how many tokens it is. It is
not built yet.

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
- **Show the tokens the model read**: the exact tokens, with their ids, the dropped ones
  shown apart.

![Chat context after one token was generated from a long script. The latest step used 64 tokens from the script and dropped 115 earlier positions. The +1 box shows the generated token.](../screenshots/chat-context-phone-light.png)

Try it on a Tiny model. Send a longer message and use the bar and the exact token
display to find the first token the last step could read.

## Read it

- [`server/modellab/chat/routes.py`](../../server/modellab/chat/routes.py), excerpt `chat_context`: `chat_prompt_ids`, the script laid out line by line, as token ids and as segments.
- [`server/modellab/model/sampling.py`](../../server/modellab/model/sampling.py), excerpt `kv_cache`: `_next_logits`, where the sequence is cut to its last `block_size` tokens.

## Common misunderstandings

- **"The model remembers the conversation."** It remembers nothing. The app re-sends the
  conversation for every reply, and the model reads what fits.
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
