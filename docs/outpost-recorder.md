# Record and inspect an Outpost chat

The recorder lets you ask a question in a disposable copy of Outpost, then read
what that copy sent to Ollama and what Ollama sent back. You can follow a question
from document passage to cited answer. Use it to ask “Did the model receive the
opening hours?” or “Who changed this citation?” For the wider patterns, start
with [Real-world AI systems](real-world/README.md). To read two tool-call
rounds without starting a session, use the
[authored offline tool example](concepts/context.md#a-host-adds-a-tool-result-in-a-second-request).

A **recorder session** is one isolated setup and its saved evidence. A
**captured turn** is one question and Outpost's attempt to answer it. A
**model exchange** is one request to Ollama and its response. A turn can have
several exchanges when Outpost retries or uses tools. A library search that finds nothing can finish a turn before Ollama
is asked to generate.

## Prepare an offline session

```mermaid
flowchart TD
  accTitle: The two offline runtimes and their recorder
  accDescr: Model lab controls a disposable Outpost locally. Outpost reaches its local relay, which carries approved model requests through a private socket to the recorder and local Ollama. The recorder saves evidence for the lab.
  A[Model lab controls the session] --> B[Offline Outpost]
  B <-->|Local model route| C[Relay beside Outpost]
  C <-->|Private socket| D[Recorder beside Ollama]
  D <-->|Local model route| E[Offline Ollama with local weights]
  D --> F[Saved captures in Model lab]
```

Outpost searches its local library, builds the messages, runs eligible tool
requests and prepares the displayed answer. Ollama runs the selected model from
local weights. The recorder saves model traffic between them. Model lab controls
the session and presents the evidence. The helpers share their respective
runtime's local network view, with a private socket carrying approved model traffic
between the two sides. Outpost can reach its model relay. Access to the private
control socket and the raw Ollama port is blocked.

1. Open [Outpost recorder](http://127.0.0.1:8321/recorder) and read the setup status. It uses a local Docker engine on
   macOS or Linux, the required Outpost source revision in a local checkout,
   prepared images, a Linux Ollama image and a local Ollama model store.
   [Runtime requirements and defaults](../runtime/recorder/README.md)
2. Under **Get a local model**, choose **Download Qwen3 0.6B and Ollama**.
   Qwen3 is already trained. Its weights are learned numbers used to predict the
   next token. This download gets about 523 MB of model files. Ollama is the separate program that runs
   them. Docker keeps its Linux runtime image on this machine. This image can
   take several additional gigabytes, depending on the platform. Each new model
   file temporarily needs space for both its download and the verified copy.
   Read the local model folder shown on screen. The default is `~/.ollama/models`
   on the machine running Model lab. You can also use an already installed model
   by entering its full tag at **Start**.
3. Choose **Prepare** to prepare the Outpost and recorder images. This explicit
   step can need downloads for Outpost's build dependencies. It builds from a
   pinned source archive, so edits in the working checkout are outside the build.
   A missing image or other asset is shown as a setup problem.
4. Enter the full installed model name, including its tag, and choose **Start**.
   Start checks that exact tag against the isolated Ollama inventory. It starts
   the prepared images with pulling disabled and mounts the model store read-only.
   Read the recorded Outpost revision, image IDs, Ollama version, model tag and
   digest. The digest identifies the artifact reported by Ollama. Keep it with
   your notes if you repeat a trial another day.
5. Choose **Check** between turns to inspect what the session can reach. Read both
   sides' interfaces and routes, the public HTTP and DNS probe outcomes, Outpost's
   raw Ollama port check and the successful relay check. Treat unavailable checks
   as missing evidence. The network layout and probe results together establish
   whether the session can run. An Ollama address or a local-only setting supplies
   only part of that evidence.
6. Choose **Stop setup** when you finish. This removes the owned runtime and its
   disposable Outpost database and library. Start again for a fresh library and
   conversation. Continue an earlier conversation while its session is running.
   Use saved captures to revisit an earlier experiment.
   [Runtime architecture](../runtime/recorder/README.md)

The offline boundary covers the running Outpost and Ollama instances. Preparation
can build assets before they start. All imports and questions go to the disposable
copy. Your live Outpost, original documents, source checkout and model weights sit
outside that copy. The Model lab Chat screen for trained checkpoints is a separate
workflow. [Chat with a Model lab checkpoint](chat-and-generation.md)

In the Docker protocol check, both sides listed only loopback as a usable
interface. The numeric public HTTP and explicit DNS checks were blocked on both
sides. Outpost could reach its relay while the raw Ollama port was blocked.
The backend in that test supplied predetermined responses to check the boundary
and the message flow. The trial with actual local Ollama weights remains to be
run. [Runtime isolation and the Docker protocol test](../runtime/recorder/README.md)

### Follow the model download

The image transfer shows a stage name while Docker works. During the model
transfer, Ollama reports bytes for one file at a time. A counter can start
again when a different file begins. The lab checks each file's size and SHA-256
digest before making the model tag available. A digest identifies the file by
its contents. A completed download fills in `qwen3:0.6b` if you have not
entered another tag. [Model size and files](https://ollama.com/library/qwen3:0.6b)

Try leaving the recorder for **Downloads and tasks** while it works. Select its
task to return to the recorder. Closing the page leaves the lab's worker running.
**Cancel model download** stops the transfer and releases the temporary download
process. **Retry model download** reuses whatever Ollama can resume from its
private staging folder on the model drive. After verification the lab removes the
extra copies of completed model files. It keeps a small ownership marker and the
folder so another install can recognise it. An interrupted download can leave
verified files and partial files there. Restarting the lab can recover an owned
download process. If it reports that cleanup is needed, use **Stop setup**
before trying again.

A saved verification time tells you when the lab last checked the runtime and
model contents. Opening this page reads the saved receipt and the small local
tag manifest. **Check or restore Qwen3 and Ollama** checks the files again and
can fetch missing assets. If a file with the same name contains different data
or the existing tag identifies another model, the lab preserves it and reports
the conflict. You can enter a different installed model tag for the experiment.
Your shared weights stay in the model folder after **Stop setup** or a lab data
reset. [Ollama download API](https://docs.ollama.com/api/pull)

### Setup exchanges and turn exchanges

Setup records discovery calls for Ollama's version, installed models and, where
queried, running models. The native discovery routes are `/api/version`,
`/api/tags` and `/api/ps`. Compatibility model listing uses `/v1/models`.
Outpost's brief setup generation uses the compatibility route too. It talks
to the same isolated Ollama destination. Discovery GETs still belong to setup
when they occur during a question. The setup answer is separate from your reply.

For each exchange in a turn, read the recorded method and path. Ollama's native
generation API uses `POST /api/chat`. The compatibility API uses
`POST /v1/chat/completions`, with an OpenAI-style message and response format.
Both go to the same Ollama instance. Outpost can use compatibility after a failed
native probe. A native check at startup provides evidence about discovery at that
time. Read the path on each turn exchange to identify its protocol.
[Recorder routes](../server/modellab/recorder/proxy.py) ·
[Outpost model provider](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/answers/provider.ts)

Open **Ask Outpost** to import named local text and ask a question. On a fresh empty instance, enter a question and choose **Test an empty library** to search it deliberately. The ordinary library question action becomes available after a copy finishes extraction with usable text. Open **Inspect captures** to select a saved session, its turn and an evidence stage. The address records your selection.

## Find what the model actually received

```mermaid
flowchart TD
  accTitle: From a question to a cited answer
  accDescr: Outpost searches its indexed library if library use is enabled. It packs selected passages with instructions and any retained history. The recorder sees what goes to Ollama and what comes back. Outpost separately saves the reply and processed citation blocks.
  A[Your question] --> B[Outpost selects library passages]
  B --> C[Instructions, passages, history and tools]
  C --> D[Captured Ollama exchanges]
  D --> E[Saved Outpost reply and citation blocks]
```

This journey groups evidence by where to look. The arrows describe the flow.
The recorded exchanges, saved reply and measurements show what happened in your turn.

| Look at | What you can establish |
| --- | --- |
| Question | The submitted question and, when recorded, the Outpost conversation and assistant reply IDs. |
| Supplied passages | Which passage text the request contains and which sources Outpost attached to the reply. Search candidates that never reach the model or the saved reply are outside the recorder's view. |
| Instructions, history and tools | System messages that tell the model how to respond, the earlier messages included, and the operations offered to the model. The same conversation can have older messages outside this request. |
| Ollama exchanges | The actual model path, request body and options, response body and received status. Attempts can fail or end part-way through. |
| Final answer | The saved Outpost reply text, state, notice and citation blocks. This evidence comes from Outpost separately from the model response. |

A passage is a piece of a document that can be supplied as evidence. Start with
the original request when identifying one. At the pinned Outpost revision a
grounded prompt places numbered passages between a matching pair of delimiter
lines with a per-request code. An inspector may recognise those boundaries
locally. Read the parser and source revision beside any such view. Text inside
the envelope can itself contain marker-like lines. You can still read an
unclassified block in the original message. The body sent
to Ollama is the evidence for message content and settings, including fields
the inspector does not know. The recorder saves the request before it connects
upstream, so check the exchange outcome before assuming it arrived. Ollama
separately builds formatted inputs for the selected model. [Outpost's prompt construction](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/retrieval/prompt.ts)

### Try the same question with and without a passage

**Try.** In an isolated session, import the following fictional Markdown as
`morrow-return-desk.md`. It becomes a copy in the test library. Wait for the
document to finish extraction and become ready before asking a library question.
An accepted import means Outpost saved the copy. Search needs extracted text
to work with. Read any import or extraction error before you retry.

```md
# Morrow tool library return desk

The return desk opens at 16:30 on Fridays.
Returns go in the green tray by the desk.
```

Ask “When does the Morrow tool library return desk open on Fridays?” with library
use enabled. Ask the same words in a fresh conversation with library use off.
Keep the session, model and settings fixed. Use a tools-off session so a tool
lookup cannot add a second source of evidence.

**Observe.** In each turn, record the library switch, any search terms, the text
of each supplied passage, whether a generation request occurred and the reply.
Read the requests before judging the answers. If 16:30 is missing from the
library request, check the import and search evidence. If the request contains
it, read the answer separately to see whether it used it.

**Explain.** Retrieve-then-answer helps when private or changing facts are kept
in documents. A correct-looking reply without the passage gives you no evidence
that the system found the manual. A wrong reply despite a supplied passage points
to a different problem from a search miss. Score passage supply and reply
correctness in two columns for each test question.
[Retrieval and the outside-app context request](real-world/rag.md#what-outpost-does-today) ·
[Measure stages as well as the final answer](real-world/evaluation.md#measure-stages-as-well-as-the-final-answer)

### Try a question the library cannot answer

**Try.** In a fresh conversation with library use on and tools off, ask about
a name and subject absent from your documents. Keep this trial separate from
“Why?” after a known question. Outpost can reuse the previous search for a
follow-up with no new subject.

**Observe.** Look for the saved Outpost state, notice and count of generation
exchanges. When Outpost finds no passage and no tools are offered, it saves
`nothing-found` and sends zero generation calls for that turn. A model-written
reply that says the sources lack the answer follows a generation call. With
tools enabled, Outpost can ask a model to look something up after an empty search.

**Explain.** Compare the search wording with the question. A zero-call
`nothing-found` result establishes what Outpost did with that search and
configuration. A relevant sentence could still exist elsewhere in the library.
Collect several known-answer questions and several deliberately absent subjects
to evaluate a retrieval change. Outpost's missing-subject test uses a fixture
model, checks the saved `nothing-found` row and asserts no generation request.
[Outpost's missing-subject test](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/chat.test.ts#L678) ·
[Outpost's chat runner](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/run.ts) ·
[Design labelled evaluation cases](real-world/evaluation.md#write-cases-and-decide-what-counts)

### Count each part and compare models

Choose **6. What was in the context** on a turn to see each part of the request with its
size in tokens, Ollama's own total beside the lab's count, and the parts drawn inside the
context window. **Compare models** freezes recorded turns into a case set and sends each
saved request, unchanged except for the model, to other installed models.
[Context and model comparison](concepts/context-and-comparison.md)

## Read a stream and its measurements

```mermaid
flowchart TD
  accTitle: Where the timing and size measurements come from
  accDescr: The recorder observes exchange times and counts bytes saved. Ollama may report token totals and generation timings. The saved Outpost reply has its own outcome and may report its own elapsed time.
  A[Captured turn] --> B[Recorder observes body bytes and time]
  A --> C[Ollama may report tokens and durations]
  A --> D[Outpost reports the saved reply outcome]
```

Streaming sends a response in parts as it is produced. HTTP can deliver half
an event in one read or several events at once. Ollama's native stream can send
newline-delimited JSON objects. A compatibility stream can use server-sent
events. Some events contain text, others contain a tool request, usage or a
terminal signal. Count tokens only where the backend reports a corresponding
total. In the recorder's compatibility protocol test, events split across
transfers still produced the same saved body bytes and terminal summary.
That observation concerns transport and parsing.
[Protocol regression](../server/tests/test_recorder_proxy.py) ·
[Read a stream as a sequence of events](real-world/serving.md#read-the-stream-as-a-sequence-of-events)

| Evidence | Read it as |
| --- | --- |
| Exact UTF-8 bytes for a section | Size in bytes of its decoded text when encoded as UTF-8. A character such as é can use more than one byte. |
| Full request or response bytes | Body bytes the recorder kept. JSON syntax, escaping and other fields make the full body a different measure from adding text section sizes. |
| Observed first body byte | Elapsed milliseconds from just before the recorder connects upstream, after saving the request, until it observes the first response body bytes. Those bytes need not contain visible reply text. |
| Observed exchange elapsed time | Elapsed milliseconds from the same start until the recorder has finished writing and syncing the response body. It includes the forwarding and recording work within that interval. Browser display time is a separate measurement. |
| Backend-reported usage and timings | Native fields such as `prompt_eval_count`, `eval_count` and `eval_duration`. Compatibility usage can include `prompt_tokens` and `completion_tokens`. The recorder retains fields the backend supplies. Native durations are in nanoseconds and refer to Ollama's work. |
| Unavailable | No verifiable value for this field in the saved evidence. Leave it blank in your notes instead of writing zero. |

Exact token boundaries, tokens for each message section, the rendered backend
template, hidden reasoning and neural activations are outside what these
captures establish. When a captured reply has a separate thinking field (native
`message.thinking`, or `reasoning` in the compatibility format), the recorder shows it
under its own heading, apart from the visible reply. It describes only the text that
Ollama returned, which Outpost may not show to its user. The context limit is how much the model is
asked to work with at once. The reply limit bounds the requested generation.
Backend usage fields give reported counts for that exchange.
[Recorded fields and timing code](../server/modellab/recorder/capture.py) ·
[Backend report parser](../server/modellab/recorder/protocol.py)

**Try.** Select one completed native exchange and find its terminal event.
If the backend supplied a generated token count and a positive generation
duration, compute tokens per second as the count divided by that duration in
seconds. Divide nanoseconds by 1,000,000,000 to get seconds. Keep the resulting
rate beside your separate record of observed exchange latency.

**Observe.** Compare a first question after Start with a repeated question in
a fresh conversation in the same session. Record Ollama's load duration if
present, both observed timings and whether either reply was cut short. Repeat
several times before describing a typical wait.

**Explain.** A change in observed wait can include a change in loading,
generation, transport or recording. A reported generation rate describes the
work covered by its denominator. A timed exchange can have an empty response
and no generation rate. [Serving measurements and outside-app stream example](real-world/serving.md#read-the-stream-as-a-sequence-of-events)

## Follow a tool round

```mermaid
flowchart TD
  accTitle: One turn with a tool round
  accDescr: Outpost offers eligible tools in a model request. Ollama can return a tool call. Outpost decides whether it can run the call and sends the result in a later request. A model can also answer directly.
  A[Outpost offers permitted operations] --> B[Ollama reply]
  B -->|Tool call| C[Outpost handles or refuses the call]
  C --> D[Next model request carries the result]
  D --> B
  B -->|Answer| E[Outpost saves the reply]
```

A tool is an operation the application can run, such as searching its local
library. A tool definition tells the model the operation's name and expected
arguments. A tool call is the model asking the application to run it. A tool
result is what the application provides back, which can include a refusal or
no match. A reply may depend on several requests in one turn. Outpost limits
the loop. A model that can use tools can still answer directly.

**Try.** Start a tools-enabled session with a local model that advertises tool
support. Import a small fictional note and, with library search off, ask the
model to look for it in the library. Use a read-only lookup. Record what the
model chose as well as which tools were offered.

**Observe.** Look for tool definitions on the request, then for a structured
call and arguments on the response. In the next exchange, look for a matching
result and compare it with Outpost's lookup source metadata if provided. Native
request bodies put the tool name on result messages. In the compatibility format, a call ID can connect a request and its result. Text
that looks like a tool call can still be ordinary reply text. If you see
only an answer, check whether the tool was offered. Record an offered but unused
tool and a failed call as different outcomes.

**Explain.** This pattern helps with a value that only the application can look
up. For a predictable lookup, direct search can solve the same job with fewer
decisions. Record whether the call was offered, chosen, allowed, matched to
a result and used correctly in the answer. The recorder can show the exchanged
messages and saved lookup metadata. Execution details inside Outpost need
their own evidence. In Outpost's tool test, a stand-in requests `search_library`.
The next model request contains the assistant's structured call and a tool
result. The tests check both message formats. A separate fixture requests an
unknown tool and records a refusal with marker 0, which cannot be cited.
[Outpost's tool loop fixture](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/chat-tools.test.ts#L183) ·
[Outpost's tool eligibility and limits](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/tools.ts) ·
[Run a small tool loop outside the lab](real-world/agents.md#follow-a-bounded-tool-loop)

## Compare the model reply with Outpost's citations

Read three records side by side. The model response body is what Ollama sent,
including any events the runner separates from visible answer text. Outpost's
saved answer text is the reply its runner retained. The saved blocks are the
structured version Outpost prepares for display after text and citation
processing. If the model uses tool rounds, identify the round that
contributed answer text.

- **Used** lists the marker numbers Outpost kept in the shown answer.
- **Unsupported** lists markers that named no supplied source with that number.
  Outpost can remove them or record a **repointed** marker when its rule finds a
  matching source. Read the original number and the new source.
- **Omitted** counts earlier conversation messages outside the prompt for this
  reply. That differs from dropped markers and supplied sources left uncited.
- The saved failure and notice describe an unsuccessful or incomplete reply.
  Marker decisions can be absent while a reply is unfinished.

**Try.** Pick a factual sentence from the library answer about the return desk.
Locate it in the response and in Outpost's display blocks. Follow its marker
back to the passage and underline the words that support the claim. Record
“supported”, “contradicted” or “insufficient evidence”. Record an absent citation
as its own outcome.

**Observe.** Outpost's pinned chat test uses a fixture reply with markers
`[1]` and `[7]` when only source 1 was supplied. It verifies that
the saved text retains the markers, the displayed blocks drop `[7]` and
Outpost records 7 as unsupported. Use it to recognise the distinction in your
own capture. This test demonstrates a citation rule with controlled input.
[Outpost's chat test](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/chat.test.ts#L686)

In a second fixture, the display repoints 7 to source 1, the unique source
whose sentence matched. In a third, the model writes a refusal despite receiving
passages. Outpost records a completed reply with no used markers.
[Repointing and refusal tests](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/test/chat.test.ts#L699)

**Explain.** A valid marker can point to a real passage whose words still fail
to support the claim. Citation bookkeeping answers “where does that number
point?” Read the passage to answer “does it support this sentence?”
[Outpost's reply and marker processing](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/store.ts) ·
[Evaluate claim support](real-world/evaluation.md#measure-stages-as-well-as-the-final-answer)

## Stop a turn and keep its evidence

```mermaid
flowchart TD
  accTitle: Stopping and recovering a capture
  accDescr: A person can stop generation while a turn is running. The lab stops Outpost and the captured connection, then keeps the records that settled. After a crash, recovery keeps durable evidence once it can confirm the original writer has stopped.
  A[Running turn] -->|Stop turn| B[Cancel Outpost and model connection]
  B --> C[Keep the settled outcome and recorded bytes]
  A -->|Runtime interruption| D[Confirm the old writer has stopped]
  D --> E[Keep durable evidence and mark interruption]
```

**Try.** Ask for a longer response on a local model, then choose the turn's
**Stop reply** action while it is still running. If it already finished, keep that
completed result and try again. Reload the page and select the saved turn.
Stop the setup when you finish and open the same capture from history again.

**Observe.** Read the recorder's turn state and Outpost's saved reply state
separately. A cancellation stops the Outpost turn and its model connection.
Completion can win that race. A browser tab or observer closing by itself stops
that observation. Look for the response bytes retained, the presence of a
terminal event and any missing reply metadata. In the recorder regression with
a silent local upstream, cancelling the active turn closed the waiting connection
before an idle timeout. That test confirms the cancellation path with controlled
traffic. [Recorder cancellation regression](../server/tests/test_recorder_proxy.py)

**Explain.** A stopped turn can retain some reply text. A partial capture has
evidence missing or incomplete, such as no verifiable terminal model event.
An interrupted capture marks work left unfinished by a lost runtime or recorder.
A failed turn can have a specific error or even earlier successful rounds.
Several attempts can belong to a completed turn if Outpost recovers from an
ordinary backend error and the required capture evidence is intact. Check which
bytes and states survived before interpreting a blank preview.
[Outpost's stop and saved-reply API](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/api.md) ·
[Queueing, cancellation and refusal](real-world/serving.md#decide-what-waits-and-what-gets-refused)

## Export and inspect the record outside the lab

A capture can include your exact question, supplied passages, retained history,
tool arguments and results, raw replies and Outpost's reply metadata. The
recorder keeps request bodies without request authentication headers. Body text
can still contain private information. Use fictional or approved text for a
shareable exercise and inspect an export before you share it. The session data
location shown by the lab tells you where its local copy lives.

The host saves its independently confirmed final Outpost row with its assistant and conversation IDs, the operation that returned it and its observation time. It can survive even if recording was interrupted. An oversized final row can leave IDs, state and an explicit explanation instead of message content. Older captures can supply the final row in their manifest.

After a session stops, export it to keep the manifest and exact body files.
A preview can show only the first part of a large file. Read the total bytes
and the preview warning, then use the full body file for comparisons. The
recorder saves HTTP bodies after transport framing is removed, so this is an
exact copy of the recorded body bytes. Original network packet boundaries are
outside this evidence. Delete a stopped capture when you finish with it.
Clearing lab data previews the captures in its scope. A previously exported
copy stays where you saved it. [Clearing Model lab data](data-reset.md)

Capture space and time have their own limits. For one exchange the recorder
allows an 8 MiB request and a 256 MiB response, requires a 256 MiB free-space
reserve and gives the connection a 20-minute overall deadline with a
120-second idle limit. The session manifest has a 16 MiB limit. An admission
failure can prevent the request from being sent. A mid-stream storage failure
can leave a partial recording. Read the capture state before interpreting
how the model finished. These limits apply to recording separately from the
model's reply budget.
[Capture storage limits](../server/modellab/recorder/capture.py) ·
[Proxy limits](../server/modellab/recorder/proxy.py)

### Check one native exchange from its saved bodies

Start with this authored pair. Python 3 reads it locally, with no packages,
server, Docker images or model needed. In a terminal, run the following
commands to create and enter a temporary practice folder. Save the script
below there as `inspect-exchange.py` using a plain-text editor.

```sh
recorder_practice="$(mktemp -d)" && cd "$recorder_practice"
cat > fixture.request.bin <<'EOF'
{"model":"fixture:local","messages":[{"role":"system","content":"Use the manual."},{"role":"user","content":"Café hours?"}],"stream":true}
EOF
cat > fixture.response.bin <<'EOF'
{"message":{"content":"16:30"},"done":false}
{"message":{"content":""},"done":true,"done_reason":"stop","prompt_eval_count":12,"eval_count":3,"eval_duration":300000000}
EOF
```

```python
import json
from pathlib import Path
import sys

request_path, response_path = map(Path, sys.argv[1:])
request_bytes = request_path.read_bytes()
request = json.loads(request_bytes)

print("Request body bytes", len(request_bytes))
for index, message in enumerate(request.get("messages", []), start=1):
    text = message.get("content")
    if isinstance(text, str):
        print(index, message.get("role"), len(text.encode("utf-8")), "text bytes")

response_bytes = response_path.read_bytes()
print("Response body bytes", len(response_bytes))
try:
    events = [json.loads(response_bytes)]
except json.JSONDecodeError:
    events = []
    for line in response_bytes.split(b"\n"):
        if line.strip():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                print("Unreadable response event. Check the recorded exchange state.")
                raise SystemExit(1)

terminal = next(
    (event for event in reversed(events)
     if isinstance(event, dict) and event.get("done") is True),
    None,
)
if terminal is None:
    print("Native terminal event unavailable")
else:
    for field in ("done_reason", "prompt_eval_count", "eval_count", "eval_duration"):
        print(field, terminal.get(field, "unavailable"))
```

From that practice folder, run
`python3 inspect-exchange.py fixture.request.bin fixture.response.bin`.
The fixture prints the following readings. The accented character takes
two UTF-8 bytes. The usage and duration fields are authored values so you can
check how the script reads them.

```text
Request body bytes 140
1 system 15 text bytes
2 user 12 text bytes
Response body bytes 169
done_reason stop
prompt_eval_count 12
eval_count 3
eval_duration 300000000
```

**Observe.** In [Inspect captures](http://127.0.0.1:8321/recorder?view=captures),
choose one small, complete native `POST /api/chat` exchange. Under its raw
bodies, download the exact request and response or extract their matching
`.request` and `.response` files from the capture ZIP. Run the same
command with those two file paths. This script reads the files as a pair you
selected. Check their exchange IDs before running it. Compare the file sizes
and terminal event fields with the selected exchange in the browser.

A truncated browser preview shows only the beginning of its saved file.
A partial exchange can also lack bytes or a terminal event in the saved file
itself. Use the authored pair if a complete native pair is unavailable. For a
compatibility response, follow the separate event format in
[the serving chapter](real-world/serving.md#read-the-stream-as-a-sequence-of-events).
Move the temporary practice folder to the Trash when you finish.

**Explain.** Source revision, image and model identity, question, supplied
documents, options, status and exact reply are provenance for this result.
They let you repeat a comparison and explain differences. Replacing a model
under the same tag, changing the corpus or changing history can alter the
result. A new request can also differ when everything you intentionally set
is the same, such as Outpost's per-request source delimiter. Compare the
questions, supplied passages, options and outcomes before interpreting
different bytes or reply wording.
[Repeatable comparisons](real-world/evaluation.md#make-comparison-runs-repeatable)

### Run a question from a terminal

This optional Python 3 exercise controls the same isolated runtime through the
lab's loopback API at `127.0.0.1:8321`. Run it on the lab machine with a running
lab, Docker, prepared recorder and Outpost images, the local Linux Ollama image
and a fully installed model tag such as `qwen3:0.6b`. Check the setup screen for
ready assets and the exact model tag. If you are missing any prerequisites,
start with the [authored native body pair](#check-one-native-exchange-from-its-saved-bodies).

Use a temporary practice folder on the lab machine. Save the following as
`record-question.py` there and save the fictional return-desk document above
as a small UTF-8 file named `return-desk.md`. From that folder, with the example
tag installed, run
`python3 record-question.py qwen3:0.6b return-desk.md "When does the return desk open?"`.
Substitute the exact installed tag and filename if you chose different ones.
Add `--prepare` to authorise image preparation, which can download build
dependencies. The other steps use local assets. Add `--port NUMBER` if your lab
uses a different loopback port.

The script starts a fresh session, records its ID, checks isolation, imports
the copy, asks one library question and waits for that turn. Press Ctrl-C
while waiting for the answer to request cancellation. A reply can finish
before the first poll. Compare the capture outcome with the separately
confirmed Outpost state. If the admitted turn operation fails, the example
prints its error, inspects the evidence that survived and exits with a failure
status.

```python
import argparse
import http.client
import json
import shutil
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("document", type=Path)
p.add_argument("question")
p.add_argument("--prepare", action="store_true")
p.add_argument("--port", type=int, default=8321)
args = p.parse_args()
base = "/api/recorder"

def call(method, path="", body=None, output=None):
    # A direct loopback socket has no inherited proxy and follows no redirects.
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=90)
    try:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        conn.request(method, base + path, data, {"Content-Type": "application/json"})
        reply = conn.getresponse()
        if not 200 <= reply.status < 300:
            raise RuntimeError(f"{reply.status}: {reply.read(4096).decode(errors='replace')}")
        if output is None:
            return json.load(reply)
        with output.open("xb") as dest:
            try:
                shutil.copyfileobj(reply, dest, length=65536)
                if dest.tell() != int(reply.getheader("Content-Length")):
                    raise IOError("The export transfer was incomplete.")
            except BaseException:
                dest.close()
                output.unlink()
                raise
    finally:
        conn.close()

def admit(path, body=None):
    job = call("POST", path, body or {})["operation"]
    print("Accepted:", job["kind"], job["id"], "session", job["session_id"], "turn", job["turn_id"], flush=True)
    return job

def wait(job, inspect_failure=False):
    while True:
        latest = call("GET")["operation"]
        if not latest or latest["id"] != job["id"]:
            raise RuntimeError("Another operation replaced the receipt. Inspect the saved capture before repeating anything.")
        if latest["state"] == "failed":
            print("Operation failed", latest["id"], latest["error"])
            if inspect_failure:
                return latest
            raise RuntimeError(latest["error"])
        if latest["state"] == "succeeded":
            return latest
        time.sleep(0.5)

# Read and validate UTF-8 before starting. Preserve the file's original line endings.
text = args.document.read_bytes().decode("utf-8")
if args.prepare:
    wait(admit("/prepare"))
start = admit("/start", {"model": args.model, "tools_enabled": False})
sid = start["session_id"]
session = "/sessions/" + sid
try:
    wait(start)
    wait(admit("/check", {"session_id": sid}))
    print("Isolation reading:", call("GET")["runtime"]["isolation"])
    wait(admit(session + "/documents", {"name": args.document.name, "text": text}))
    document = call("GET", session)["session"]["documents"][-1]
    if document["state"] != "ready" or document["extraction"] != "done" or not document["text_chars"]:
        raise RuntimeError(f"No usable extracted text: {document}")
    turn = admit(session + "/turns", {"text": args.question, "use_library": True})
    tid = turn["turn_id"]
    try:
        receipt = wait(turn, inspect_failure=True)
    except KeyboardInterrupt:
        # A concurrent completion can cause the server to refuse a late stop.
        try:
            admit(session + "/turns/" + tid + "/cancel")
        except RuntimeError as error:
            print("Stop response:", error)
        receipt = wait(turn, inspect_failure=True)
    detail = call("GET", session)
    captured = next((row for row in detail["capture"]["turns"] if row["id"] == tid), None)
    print("Capture outcome:", captured["state"] if captured else "No captured turn was saved.")
    if tid in detail["session"]["confirmed_turn_ids"]:
        final = call("GET", session + "/turns/" + tid + "/result")
        print("Outpost observation:", final["state"], final["source"], final["observed_at"])
        print(final["message"]["text"] if final["message"] else final["result_error"])
    else:
        print("No independent Outpost row was confirmed for this turn.")
        if captured:
            print("Manifest result:", captured.get("outpost_result"), captured.get("result_error"))
finally:
    state = call("GET")
    if state["runtime"]["session_id"] == sid and state["operation"]["state"] != "running":
        wait(admit("/stop", {"session_id": sid}))
    elif state["runtime"]["session_id"] == sid:
        print("An operation is still running. Finish or cancel it, then choose Stop setup.")
output = Path(f"recorder-{sid}.zip")
call("GET", session + "/export", output=output)
print("Saved", output)
if receipt["state"] == "failed":
    raise SystemExit(1)
```

The script stops the settled isolated session and writes `recorder-<session_id>.zip`
in the practice folder. If interrupted, check the session in the lab. Wait for
the active operation or choose **Stop reply** for an active question, then
choose **Stop setup**. If you started a lab server for this exercise, press
Ctrl-C in its terminal after the session has stopped.

The ZIP includes `manifest.json`, `session.json`, the exact recorded request
and response files, and any independently saved `<turn_id>.outpost.json`.
Read the archive after shutdown or reopen the session through **Inspect
captures**. If the lab loses contact after a question is submitted, inspect
its saved turn before sending anything again. A later repetition is a new
model request. Move the temporary practice folder to the Trash when you
have finished with its files.
[Recorder service](../server/modellab/recorder/service.py) ·
[Local control routes](../server/modellab/recorder/routes.py)
