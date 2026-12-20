# Chat and generation

Open [Chat](http://127.0.0.1:8321/chat), choose a checkpoint and send a short
message. The lab’s model learned by predicting the next token in a text. The
Chat screen writes the conversation as a script and asks the model to continue
after `Model:`. It uses saved weights. This use of an already trained model
is called **inference**.

A model can learn instruction-following behaviour by training on examples of
requests and suitable answers. A chat template formats those messages the way
its particular model expects. The lab’s scratch model only learns from the
text and next-token targets supplied in its run. The interface and API put its
generation in a chat-shaped conversation. A fluent-looking continuation can
still get the answer wrong.
[Transformers chat templates](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)

```mermaid
flowchart TD
  accTitle: How one lab reply is written
  A[Your messages and earlier replies] --> B[Format and tokenise the script]
  B --> C[Take the last tokens that fit]
  C --> D[Predict and pick the next token]
  D --> E[Append the token]
  E --> C
  E --> F[Finish after newline, reply budget or Stop]
```

## Context and reply budget

The **context window** is how many tokens the model can use for one next-token
prediction. The server keeps the most recent tokens that fit. As a reply grows,
new tokens can push old prompt tokens out at the front. The sampler recomputes a
sliding window. With learned positions the retained tokens use earlier position
rows. Even without those rows, dropping a token can change later layers’ inputs.

The **maximum new tokens** setting limits how many tokens one reply may
write. It counts tokens rather than words. Chat starts at 100, the server's
default, and the server allows up to 500 (`server/modellab/generation_limits.py`);
a number outside that stays in the field with a message, and Chat waits. A smaller
budget can stop a reply even if most of the context window is free. A longer
reply can keep writing while the window slides. One limit controls work for a
reply and the other controls how much goes into each prediction.

On the lab's own GPT, `POST /api/generate` (Explore and the lessons that have a model
write) keeps to a second limit: one request may need at most **1.2 trillion estimated
multiply-adds**. The limit is sized so every one of the lab's presets can write a
full request with a vocabulary of up to 8,192 tokens, the cap of the byte-pair and
whole-word tokenisers: the worst case is the Medium preset at 8,192 tokens writing 500
tokens with every step over its whole 256-token window, about 1.18 trillion
(`server/modellab/generation_limits.py` `GENERATION_MAX_MACS`). So it stops a model
larger than the presets. A preset can pass it in one case: a character tokeniser has no
cap, and with more than 8,743 distinct characters (a vocabulary of more than 8,744, with
the unknown token), Medium's full request past its context needs more. It is not the 600
million the microscope, Runs scoring and the Knowledge lab keep to. The server estimates a request before the model writes anything,
step by step as the sampler will run it (`server/modellab/inspect/model_prompt_forward.py`
`step_macs`): while the text fits the context and the key-value cache is on, a step runs
only its new token; without the cache, with parts switched off, or once the text is
longer than the context, every step runs the whole window. A request over the limit is
refused before it starts, and the message says how many tokens would fit. Chat keeps to
no such limit: its maximum is only a ceiling, since a reply ends at its first line break,
and a long conversation would otherwise stop working on larger models, so a long reply is
slower instead. Models of other kinds are not estimated.

Open **Explore context** beside the conversation to inspect the selected reply.
Its exact script shows what the app assembled before generation. Its token view
shows the latest recorded prediction's input: which earlier tokens fitted and
which fell outside the window. Selecting an earlier reply changes the reply being
read; this overview still shows that reply's latest prediction, rather than an
arbitrary selected token's decision. **Explain this reply** has the individual
decision readings.

A generated token is read only when another
prediction uses it. The last generated token in one reply might be included in
a later turn if it is carried into that turn's script and fits. The server
carries finished reply IDs where available so it can use exactly the tokens
the model wrote.

## Try a temperature experiment

Choose a saved checkpoint in **Chat** and open **Try a temperature experiment**
below the conversation. Enter one short message and choose the second temperature
(0.5, 1 or 1.5). Predict whether both replies will start with the same token, then
choose **Run both replies**. Each fresh request uses just that message, the same
saved model and tokeniser, seed 0, all candidates and up to 24 new tokens. A
newline can stop a reply sooner. Ordinary Chat has its own conversation and settings.

The saved model scores each possible next token. At temperature 0 the highest
scoring token is chosen. At a positive temperature the model draws from the
adjusted chances. Temperature 1 with all candidates leaves the original
probabilities as they were. Lower positive temperatures favour the strongest
scores more, while higher temperatures spread the chances more evenly. The
seed makes the random draw repeatable. [Sampling](concepts/sampling.md)

The two cards show the recorded first tokens and their IDs. Each card's bars
give the chance of its own chosen token before and after the settings. The first
tokens can match even if these chances change. If a later chosen token differs,
it becomes part of its reply's next input if generation continues. From that
point both the input and the temperature can affect the chances. A byte-pair
token can hold part of a character. The server decodes the tokens together for
the finished reply.

In the screenshot, the first token has a **0.7%** original chance but a
**100%** chance after the zero-temperature choice rule. This does not mean the
model learned something or became certain that its answer was correct. It means
we told the selector to take the highest-scoring token every time. The saved
weights and the original probabilities have not changed. Training is the separate
process that updates those weights.

![The shared message and saved checkpoint lead to two different first choices. Both cards show the measured chances for their own chosen token.](screenshots/chat-temperature.png)

[See the same experiment in the phone layout.](screenshots/chat-temperature-phone.png)

The comparison checks that both first decisions recorded the same saved-model
revision and the same retained input tokens, with the expected settings for
each reply. The cards keep the evidence they received if a stream stops or
fails. When the starting conditions differ or the server did not send enough
evidence, you can still read the individual records. Choose **Explain this
reply** to follow one recorded decision, then **Calculate this token’s path**
to reconstruct it after checking the saved revision. Drafts and results stay
in this tab and are cleared when you choose another checkpoint. The first
request is sent only when you run the pair. **Stop** keeps the tokens that
already arrived.

## How fast a reply was written

Open **Generation speed** under a reply. With every token the server sends the time of
one pass of the sampling loop (`generate` in `server/modellab/model/sampling.py`, timed
with `time.perf_counter`): the forward pass, temperature and top-k, the draw and
appending the token. The first step also reads every prompt position, so it is shown on
its own. **Later tokens per second** divides the tokens after the first by the sum of their
step times. That is throughput; the wait for the first token is latency. With inference
measurements turned on before sending, the panel adds the server's wall-clock time to the
first token, which also counts opening the saved model and preparing the input tokens,
and a wall-clock rate for the later tokens, which includes waits while each token was
sent. Chat runs on the CPU, so the numbers describe this computer, this model and this
prompt; nothing is estimated.

## Why a reply ended

| What happened | What to look for |
| --- | --- |
| The model wrote a newline | Chat stops at that token. The text of the reply ends before the newline. |
| The reply reached the budget first | The transcript reports the limit. Use **Continue this text in Explore** to generate more directly from the script and reply. Extra turns in Chat add new script lines. |
| You pressed **Stop** | The transcript keeps the part already received and marks it stopped. |
| The stream failed | The message shows the failure. Use **Retry** after checking the selected checkpoint and connection. |

### Follow one token of your reply

Choose **Explain this reply**. **Previous token** and **Next token** move through
its decisions. Each begins with the exact ids that still fitted in the context
window before the selected token was written.

- **Read the input** shows the formatted conversation, the ids still visible
  and the number of earlier tokens that had fallen out of view.
- **Score the next token** compares the chosen token’s original probability
  with its chance after the temperature and top-k settings.
- **Choose and append** shows where the actual random point fell. The sampler
  divides a line among the tokens in id order. A token’s interval is as wide
  as its probability. A later step can draw from a different interval.

Choose **Calculate this token’s path** to recompute one position using the
saved model. The lookup vectors and attention weights are reconstructed. The
sampled point and probabilities were recorded during generation. Cached and
recomputed values can differ slightly through rounding. Attention measures
how a head mixes input positions and cannot establish why a token won.

**Explore attention at this decision** and **Open the full calculation** open
the retained input before the draw. **Continue this text in Explore** includes
the chosen output for the next prediction. The links carry conversation data
in this tab’s memory. Reloading or opening a new tab loses that data. Older
replies without ids use their text and report that it will be tokenised again.
External Ollama captures belong in Outpost recorder. These calculations use
the local training lab’s saved weights.

**Try it.** Keep the same checkpoint and message. In separate new conversations,
use the same seed and temperature with two different reply budgets. Read the
actual ending in both cases. If the smaller budget ends first, continue the text
in Explore and compare the shown context with the Chat display. Which limit
stopped the first reply? Which limit decides whether the oldest message is
still in view?

## Call the chat API

Under [Settings → Local chat API](http://127.0.0.1:8321/settings), turn on the
chat API and choose a model name from **Available models**. The Settings
preview lets you send a test message. An external client can list names at
`GET /v1/models` and send messages to `POST /v1/chat/completions`. The API
follows the same text continuation and reports `length` at the reply maximum,
or `stop` for a newline or requested stop string. Check the return value
before assuming which reason applied. See [API and network access](architecture.md#the-api-in-outline)
and the [network guide](running-on-another-machine.md).

A compatible model name such as `lab-<run id>` follows the run's latest
saved step. Keep that in mind when comparing two requests across a new save.
The compatible client sends `role` and `content` in each message. The lab's
own [recorded Chat exercise](chat-by-hand.md) sends `role` and `text` to
`/api/chat` and chooses an explicit saved step.

The lab accepts up to 1 MiB (1,048,576 bytes) of JSON per completion request,
including the Settings preview. It enforces this as the body arrives to bound
the memory used before parsing and tokenising the history. A larger body gets
HTTP 413. Shorten the history and send the request again.

OpenAI’s Python client 3.60.0 was tested against a local lab for model listing
and retrieval, text and text-part completions, streaming with final usage, and
errors for unsupported options and the API switch. For a separate training and
reload exercise, see [Train with standard tools](standard-tools.md).

The Settings page also shows how to point Outpost’s chat client to the lab
address. Use a compatible local setup as described there and keep retrieval
off for this model. A local checkpoint can continue a script through that API.
An application that searches documents and grounds answers in them also needs
retrieval and evaluation. [Application stack](the-stack.md)

### Try the compatible API in a terminal

Complete steps 1 and 2 of the
[Terminal training lesson](run-a-training-lesson.md) to start a fresh practice
lab and train its sample model. Keep Terminal 1 running. In Terminal 2, start
in the checkout root and paste the practice folder when prompted. The shell
block runs a Python 3 client using the standard library. The client checks
the server's data folder and local mode before changing the practice switch.
The lab server loads the latest saved weights and generates the reply.

```mermaid
flowchart LR
  accTitle: A client lists a model name and sends a message
  accDescr: After checking the practice folder and enabling the compatible API, the client reads the returned model name. The server loads that run's latest save and returns text, a finish reason and token counts.
  L["List model names"] --> M["Send a returned name and a message"]
  M --> W["Load latest saved step and generate"]
  W --> R["Read reply, finish reason and token counts"]
```

Running this block enables the compatible API on the separate practice lab
for one request. If you chose a different practice port in Terminal 1,
replace `18321` here with that port.

```sh
printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
python3 - "$practice" <<'PY'
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path
import sys

if not sys.argv[1]:
    raise SystemExit("Paste the practice folder from Terminal 1.")
practice = Path(sys.argv[1]).resolve(strict=True)
run_id = json.loads((practice / "lesson.json").read_text(encoding="utf-8"))["run_id"]

def send(method, path, body=None):
    with closing(HTTPConnection("127.0.0.1", 18321, timeout=30)) as lab:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        lab.request(method, path, None if body is None else json.dumps(body), headers)
        with lab.getresponse() as response:
            if response.status != 200:
                raise SystemExit(f"{method} {path}: HTTP {response.status}")
            return json.load(response)

def check_practice():
    system = send("GET", "/api/system")
    if system["network"] is not False or system["data_dir"] != str(practice):
        raise SystemExit("Use the separate local practice lab from Terminal 1.")

check_practice()
previous = send("GET", "/api/settings")["openai_api"]
try:
    if not previous:
        send("PUT", "/api/settings", {"openai_api": True})
    models = send("GET", "/v1/models")["data"]
    print("Returned model names:", [model["id"] for model in models])
    chosen = next((model for model in models if model["id"] == f"lab-{run_id}"), None)
    if chosen is None or chosen.get("privacy_warning"):
        raise SystemExit("The public practice model is unavailable.")
    reply = send("POST", "/v1/chat/completions", {
        "model": chosen["id"],
        "messages": [{"role": "user", "content": "The rain fell on"}],
        "stream": False,
        "max_tokens": 8,
        "temperature": 0,
        "seed": 0,
    })
    choice = reply["choices"][0]
    print("Model:", reply["model"])
    print("Reply:", repr(choice["message"]["content"]))
    print("Finish reason:", choice["finish_reason"])
    print("Usage:", reply["usage"])
finally:
    if not previous:
        check_practice()
        restored = send("PUT", "/api/settings", {"openai_api": previous})
        if restored["openai_api"] is not previous:
            raise SystemExit("Could not restore the practice Chat API switch.")
        print("Restored practice Chat API switch:", restored["openai_api"])
PY
```

The reply is the exact `choices[0].message.content` text, shown with quotes and
any spaces or newlines preserved. The small practice model may produce only
spaces. `choices[0].finish_reason` says how generation ended. In `usage`,
`prompt_tokens` counts what the model kept in its input window after formatting
and tokenising the message. `completion_tokens` counts the tokens the model
generated and `total_tokens` adds the two counts. The number of generated
tokens can differ from the number of characters shown in the reply.

The script restores the prior practice switch after the request, including
on a request failure if the practice server is still available. If the client
is interrupted, you can check the switch on the practice lab's Settings page
at `http://127.0.0.1:18321/settings`. Press **Ctrl-C** in Terminal 1 when
finished to stop the practice server.

## Read it

- [`server/modellab/chat/routes.py`](../server/modellab/chat/routes.py), excerpt `chat_context`, builds the script and its token IDs.
- [`server/modellab/model/sampling.py`](../server/modellab/model/sampling.py), excerpt `generate_loop`, predicts and chooses each token.
- [`reply_pieces`](../server/modellab/openai/routes.py) implements API stop strings and finish reasons.
- [Context](concepts/context.md) · [Sampling](concepts/sampling.md) · [The key-value cache](concepts/kv-cache.md)

## Run the same experiment by hand

[Follow a real Chat reply from Terminal](chat-by-hand.md) gives a separate
practice server, exact commands and a saved evidence file. Compare two actual
replies from the same checkpoint, inspect recorded probabilities and follow
the first calculation without changing your usual lab data.

## See the next-token loop another way

If the loop is still hard to picture, open
[Dentro’s next-token graphic](https://dentro.de/ai/visualizations/next-word-prediction/graphic.html).
Pause when a token is selected and find where it joins the next input. Its example
uses recorded sequences; the four displayed candidate bars are renormalised over
that shortlist. The moving diagram illustrates the process. These are not your
model's values. Return to [Chat → Explain this reply](http://127.0.0.1:8321/chat) for your actual saved
reply, or [Follow one example](http://127.0.0.1:8321/learn/follow) for the calculations leading to a prediction.
The [visual reference library](resources.md#visual-learning-library) has more
ways to see embeddings, attention and network shapes.
