# Serving and operations

[Real-world AI systems](README.md)

Serving is how a model becomes available to another part of the system.
The runtime loads the weights and tokeniser, prepares the input context,
generates and returns output. The application owns request permissions,
which data is sent, who can watch a reply and which outcomes it keeps.

## Read the stream as a sequence of events

```mermaid
flowchart TD
  accTitle: A model stream and an application stream are separate
  accDescr: The app submits messages to a local runtime, receives newline-delimited records, and sends its own browser events. A terminal event reports completion or failure.
  A[Browser submits turn] --> B[App accepts and prepares request]
  B --> C[Local model runtime]
  C --> D[App parses model records]
  D --> E[Send progress and visible content]
  D --> F[Store or report terminal result]
  E --> G[Browser draws reply]
  F --> G
```

1. The app accepts or refuses the request. At this point it can
   report a bad input or a busy service as an ordinary response.
2. The model can return one JSON result at the end, or send a sequence
   of records as it works. Native Ollama streaming uses newline-delimited
   JSON (NDJSON). Parse complete lines and keep a partial line across
   reads. One network read can contain half a line or several lines.
3. The app may forward text immediately, or send its own events
   about progress and changed content. The first progress record,
   first content fragment and first word painted in the browser
   might occur at different times.
4. Treat a completed reply, stop requested by a user, error record
   and connection lost before the terminal result as distinct
   outcomes. If preserving partial content is useful, label it
   accordingly. A reconnectable app can let the client look up a
   turn rather than submit it again.
   [Ollama streaming format](https://docs.ollama.com/api/streaming) ·
   [Ollama chat result fields](https://docs.ollama.com/api/chat)

**Run outside the lab.** With Ollama and a local chat model already
installed, set `chat_model` to the installed name. Make one native
streaming call without contacting an external endpoint. Use a local
model you prepared for offline mode.

This optional exercise needs the prepared Ollama service already running at
`http://127.0.0.1:11434` on the computer where you run the command. Paste the
command into **Terminal**, from any folder. It prints the response there; it
does not start Ollama or install a missing model. If the local service is not
running, start it using your installation's normal launcher before continuing.

```sh
chat_model=llama3.2:1b
python3 -c 'import json, sys; print(json.dumps({
    "model": sys.argv[1],
    "messages": [{"role": "user", "content": "Write one sentence about a library."}],
    "stream": True,
    "options": {"num_predict": 40},
}))' "$chat_model" |
  curl --noproxy 127.0.0.1 --no-buffer --silent --show-error --fail http://127.0.0.1:11434/api/chat \
    -H 'Content-Type: application/json' --data-binary @-
```

The client finishes when the response ends. If you started a dedicated
foreground Ollama session for this practice, stop it with **Ctrl+C in its own
Terminal** afterwards. If you launched a dedicated app or container, stop that
practice instance through its launcher. Leave an already-running shared
service alone. This command creates no separate response file to clean up.

Look for non-empty `message.content` in the intermediate records
and `done: true` at the end. Change `stream` to `False` and compare
the single result. A network fragment or NDJSON record is a transport
unit. It need not correspond to an individual token. For a short
structured response that will only be shown after validation, a single
result can be easier to handle. Streaming is valuable when someone
benefits from visible progress or early usable output.

**Try in this lab.** Open [Chat](http://127.0.0.1:8321/chat) with a saved
checkpoint and watch token events and the stop reason. Model lab's
internal Chat route streams server-sent events (SSE). These events are
a different format from native Ollama records. The optional completion
API has its own request and streaming contract.
[Model lab chat and API](../chat-and-generation.md#call-the-chat-api) ·
[Chat route source](../../server/modellab/chat/routes.py)

Outpost's browser stream is SSE too, while its connection to native
Ollama uses NDJSON. The Outpost server owns the reply and can keep
writing if a browser stops watching. Use Outpost's **Stop** control to
request cancellation. Read the two contracts separately.
[Outpost browser stream](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/index.ts) ·
[Outpost's Ollama provider](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/answers/provider.ts)

## Decide what waits and what gets refused

```mermaid
flowchart TD
  accTitle: Bounded admission for work
  accDescr: New work starts when a worker is free. Eligible work can wait in a bounded queue. Otherwise the app reports a busy state. Cancelled or expired queued work leaves before starting.
  A[New work] --> B{Worker free}
  B -->|Yes| C[Start work]
  B -->|No| D{Room in queue and deadline}
  D -->|Yes| E[Wait with request ID]
  D -->|No| F[Report busy]
  E --> G{Still wanted when worker is free}
  G -->|Yes| C
  G -->|No| H[Cancel or expire]
```

Training and index builds often have durable inputs and can wait
as background jobs. An interactive reply may need a short deadline or
a clear busy response. Give queued work a visible state and record the
time between admission and start. Set a size and waiting limit. Consider
whether workers compete for memory and whether model switches require a
reload. More concurrency can raise throughput while increasing latency
or memory use. Measure each outcome instead of treating concurrency as
a free increase in capacity. [Ollama queueing and concurrency](https://docs.ollama.com/faq#how-do-i-manage-the-maximum-number-of-requests-the-ollama-server-can-queue)

**Try in this lab.** Start two small training runs through
[Train](http://127.0.0.1:8321/train) while the first is still running,
then check their state in [Downloads and tasks](http://127.0.0.1:8321/downloads)
or [Runs](http://127.0.0.1:8321/runs). Model lab holds one active
training slot and queues other eligible runs. Browser tabs can view
the same saved run. Outpost Chat and Answer from my library share
one active reply slot in the inspected source. A conflicting turn
gets a busy result. The downstream Ollama service can have its own
queue, so track the application and runtime separately.
[Model lab queue design](../architecture.md#why-things-are-the-way-they-are) ·
[Outpost's reply runner](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/run.ts)

**A gateway in front of the model.** When several programs call one model, the refusing,
waiting and deadlines can live in one place in front of it: a gateway, with a request log,
an exact-match cache, a rate limit per caller, time limits and a fallback model. The
[Agents lab's tab A gateway](http://127.0.0.1:8321/agents/gateway) builds one in front of
the local Ollama and records what each part did to latency and to the calls that reached
the model, measured on a busy Mac. [An AI gateway](../concepts/an-ai-gateway.md)

## Measure a request from both ends

```mermaid
flowchart TD
  accTitle: Connect observed stages by request ID
  accDescr: A browser records submission, visible content and completion. Correlating with an application request ID adds work and wait times that the browser cannot observe on its own.
  A[Browser records submission] --> B[Application assigns request ID]
  B --> C[Measure queue, lookup and model work]
  C --> D[Browser records first visible text and outcome]
  B --> E[Application records versions and result]
```

Use a request ID to connect events within one turn. A trace can carry a
timed span for queue wait, retrieval, context assembly, model call,
tool call and final delivery. Metrics aggregate counts, rates and time
distributions. Logs retain individual events with result codes and
versions. Choose what to record and for how long. Request and tool
contents may contain private data. Counts, timings and artifact IDs
can often explain a slowdown without saving those contents.
[OpenTelemetry signals](https://opentelemetry.io/docs/concepts/signals/)

| Measure | Define it at the point you can observe |
| --- | --- |
| Queue time | Acceptance to start of application work |
| Time to first visible content | Submission to the first non-empty answer fragment displayed in the browser |
| End-to-end latency | Submission to the chosen terminal outcome at the client |
| Decode rate | Generated tokens divided by the runtime's matching decode time |
| Completion rate | Successful completions divided by accepted requests, with stops and failures broken out |

This **illustrative request timeline** uses elapsed times from one
submission. Imagine application and browser events matched by request ID.

| Elapsed time | Event |
| --- | --- |
| 0 ms | Browser submits and application accepts the request |
| 350 ms | Application worker starts |
| 430 ms | Retrieval finishes and the model request begins |
| 700 ms | Browser displays the first answer text |
| 1,100 ms | Browser displays the completed reply |

The queue accounts for 350 ms of the 700 ms before visible text. If the
runtime reports 16 generated tokens in 400,000,000 nanoseconds of decode,
its rate is 40 tokens per second. That rate leaves queueing and retrieval
unmeasured. The 270 ms between the model request and the first visible
text could include model preparation and delivery. Use additional timed
events to tell them apart.

Use percentiles to describe the slow tail.
By the nearest-rank convention, 20 sorted illustrative latencies
with 18 at 100 ms, one at 220 ms and one at 500 ms have a 95th
percentile of 220 ms, the 19th result. State the sample size and
estimation method. Separate first loads from repeated requests with a
loaded model, and tag failures instead of quietly dropping them.
[Prometheus on latency distributions and quantiles](https://prometheus.io/docs/practices/histograms/)

## Keep a deployment reproducible

Record the app revision, model artifact ID or digest when available,
tokeniser and chat template, runtime version, prompt, tool and index
revisions. Keep hardware and capture date with performance records.
A model name alone can refer to different artifacts over time. Test
a newly assembled version against fixed cases before enabling it,
and keep a previously tested set of compatible artifacts for a
rollback.

Install packages and acquire Ollama models as explicit preparation.
When running this manual's Outpost exercises, keep the app and Ollama
offline and use an intended local connection. Optional built-in
search uses its local files. Keep the runtime reachable only from the
allowed app or user endpoints. Local loopback, a tunnel, a trusted
network listener and a cloud endpoint place different components on
different sides of the communication boundary. Verify who can
connect and what data crosses it. Model lab's optional network mode
and remote download features are separate choices.
[Ollama local-only behaviour](https://docs.ollama.com/faq) ·
[Model lab remote use](../running-on-another-machine.md) ·
[Checkpoint export to Ollama](../export-for-ollama.md)

**Try in this lab.** Open [Train, Run elsewhere](http://127.0.0.1:8321/train/run-elsewhere)
to follow an adapter from training on this computer to a provider that already serves
its base model, Cloudflare Workers AI. The base stays on both sides and only the two
adapter files move, so the questions are whether the base is accepted, whether the
files have the shape the provider asks for, and what exactly leaves the machine. The
lab shows every request before it is sent and sends it only on your press, with your
own account. On the owner's Mac no adapter has yet been sent: the guide says what has
and has not been run.
[Run an adapter elsewhere](../run-an-adapter-elsewhere.md)

**Try in this lab.** In [Outpost recorder](http://127.0.0.1:8321/recorder), compare the recorder's first body byte with the model server's reported timings. Stop a running reply, then inspect which bytes and terminal fields were saved. [Read a stream and its measurements](../outpost-recorder.md#read-a-stream-and-its-measurements)

**Try in this lab.** In [Knowledge-base lab](http://127.0.0.1:8321/knowledge),
compare measured search time and native generation time with a saved
question. With an operator-configured local Ollama daemon, also compare
the lab's elapsed call time with the runtime's own reported durations.
[Local layout and business access requirements](../knowledge-base-lab.md#from-local-lesson-to-a-shared-service)
