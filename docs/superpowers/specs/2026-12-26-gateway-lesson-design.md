# Industry track: a gateway in front of the local Ollama

Draft for the owner, ticket `lab-4gh.8` (epic `lab-4gh`). Written 26 December 2026 by a
design agent with the owner away, after his evening answers asked for this draft. Not
approved; nothing in it is built. Calls made for him are marked **(call)** and listed
under "Decisions for the owner" with the options, a recommendation and the reason.

**Later the same day:** the owner approved building it, with each decision's
recommendation taken. Phase 1 (the server core) is built; where building it settled or
corrected something, the section says so in a note marked "phase 1". Phase 2 (the routes,
the experiments, the deletion kind, the reset and the web fixture) is built too; its notes
are marked "phase 2". Phases 3 and 4 (the tab) and phase 5 (real runs, sources, guide) are built; their notes are under their
entry in "Phases".

Every statement about the lab is read from the code at `f1ab4991` (the commit after it on
`main`, `33316d83`, changes only the ledger and tickets). The agent had no network
connection and opened no outside page. **Every statement about an outside product,
including Cloudflare's AI Gateway, is marked [not checked]**: it is what the agent
believes, written so that the last phase can check it, and none of it may reach a page
until it has been read at its address with a date, as the actor lesson's phase 4 did.

## Intent

The owner's words (ticket, 26 December 2026): "a gateway lesson: cache, rate limit,
fallback and time limit in front of Ollama, with what each does to latency and cost",
from his list of what an AI gateway such as Cloudflare's does. He wants to understand and
explain that shape from having built and measured it. The overall time limit of
`lab-zsv` is "a small piece of it". The lesson stays general: a gateway is a pattern, and
Cloudflare's is one product of that kind.

**Who uses a gateway, and why, before any term.** A small company has three things that
call a language model: a help page on its website, an internal tool its support staff use,
and a nightly script that writes summaries. Each was written by a different person, each
holds its own key to a hosted model, and each calls the model directly. Then four things
go wrong in one month:

1. The help page is asked the same question ("What are your opening hours?") hundreds of
   times a day, and every one is paid for and waited for.
2. A bug in the nightly script sends the same request in a loop for an hour; the bill and
   the provider's quota are spent before morning, and the help page is refused.
3. The provider is slow one afternoon; the help page hangs for a minute per visitor,
   because nothing says how long to wait.
4. Nobody can say which of the three spent the money, because nothing kept a record.

The usual answer is to send every model call through one place in front of the
providers: a **gateway**. Each caller sends its request to the gateway instead of the
provider. The gateway keeps a log of every request; answers a request it has seen before
from a copy (a cache); refuses a caller that sends too much too fast (a rate limit); gives
each request a deadline (a time limit); and when one model fails or is too slow, tries
another (a fallback). The people who set one up are the platform or infrastructure
engineers of a team that runs several model-calling programs; the people who feel it are
everyone whose program now gets faster repeats, a clear refusal instead of a hang, and a
bill they can explain.

**The real problem this solves in the lab.** The lab calls Ollama directly from each
feature, through one transport (`knowledge/ollama_transport.py`) whose guards are about
safety (loopback only, no proxies, no redirects, local-only attested) and whose limits are
fixed ceilings per caller (`REPLAY` 15 minutes, `WARM_UP` 3, `AGENTS` 4, kept by the owner
on 26 December). Nothing in the lab answers a repeated request from a copy, limits how
often a caller may ask, tries a second model, or gives a request a deadline the person
chooses. The Map's **Response and embedding cache** card says so: status `missing`
(`web/src/features/map/patterns.ts`, id `response-cache`). This lesson builds those four
things as real code in front of the real local Ollama, and measures what each does.

## What exists today (read in the code)

| Part | Where | What this lesson takes from it |
| --- | --- | --- |
| The one Ollama transport | `server/modellab/knowledge/ollama_transport.py` | `endpoint` (numeric loopback only), `client(limits, transport)` (no proxy, no redirects, identity encoding), `stream_chat` (exact bytes out, exact bytes kept as they arrive), `Limits`, `local_only_required`, `installed_models`, `remote_fields`, `whole_characters`, the injectable `monotonic` clock. |
| The overall time limit (`lab-zsv`, merge `69df03c9`) | `_Deadline`, `_TimedStream` and (since lab-dte) `_DeadlineBackend` in the transport | Every socket wait of a request (the connect, each write, each read) is cut to the time left before the overall limit, so the limit ends the request whatever the daemon does, and the caller gets its `too_slow` error; a read wait that ends first is httpx's timeout, which the callers report as "Ollama is not answering at …". With `stream: false` (every agents call, and the replay's warm-up) Ollama sends nothing until the reply is finished, and each read wait (`read_seconds`: 180 s for `AGENTS`, 120 s for `WARM_UP`) is shorter than its overall limit (4 and 3 minutes), so a slow call is still ended by the read wait. Proved on loopback sockets for all three limits and callers, silent, dripping headers or body and never reading, by `server/tests/test_ollama_silent_daemon.py`. This matters for the gateway's own time limits (below). |
| The agents lab's chat call | `agents/ollama_tools.py` `AgentOllama.chat` | Sends `stream: false`, keeps both sides' bytes, times `wall_ms`. It catches every `httpx.HTTPError`, timeouts included, as `not_running` ("Ollama is not answering"), so it cannot tell a request that ran out of time from a daemon that is down. The gateway needs that difference, so it does not reuse `chat` as it is. `models()` (Connect) is reused unchanged. |
| What Ollama reports per call | `agents/runner.py` `Run.call` | `prompt_eval_count`, `prompt_eval_cached_count`, `eval_count`, `total_duration`, `load_duration`, `prompt_eval_duration`, `eval_duration`, `done_reason`. The gateway records the same fields. |
| Ollama's own prompt cache | `knowledge/ollama.py` `CACHED_METRIC`; Map card `prompt-caching`; glossary "Prompt caching" | `prompt_eval_cached_count`: prompt tokens Ollama read from its own cache "seen in Ollama 0.40.16's chat reply". A different thing from the gateway's cache: it saves reading the start of a prompt again inside a loaded model; the gateway's cache skips the model altogether. The lesson shows both numbers side by side. |
| Parallel calls are measured, not assumed | `docs/concepts/agents.md`, `docs/concepts/agentic-workflows.md` | Whether Ollama works on calls at once is its `OLLAMA_NUM_PARALLEL` setting, which the lab does not change; the screen compares the span, the calls' times added up and Ollama's working time added up. The burst experiment reuses that reasoning. |
| What Ollama does when a caller goes away | `docs/concepts/agents-that-sleep.md` | Measured once on Ollama 0.40.16, "whose runner here has one slot": after the waiting process was stopped, the runner's processor time stopped rising within one reading, and a one-token request took 59.0 ms. A gateway that gives up on a request closes its connection; whether Ollama stops then is the same question asked a second way, and the lesson measures it again. |
| Busy rule and reset | `agents/service.py` `AgentsLab._lock`, `_active`; `reset_data.py` `WRITER_PREFIXES` includes `agents-` | Thread names starting `agents-` make the data reset refuse while they run. |
| Agents storage | `agents/store.py` `folder`, `total_bytes` (everything under `agents/`) | The gateway's files live under `agents/gateway/`, so storage already counts them. |
| Deletion kinds | `deletion_kinds.py` (`agent-run`, `agent-actor`) | A new kind for the gateway's records. |
| Request checks in the lab's style | `openai/routes.py` (the lab's OpenAI-compatible chat API, off by default) | Its rule for fields: honoured, refused when ignoring them would give the wrong answer, and a clear list. The gateway's front door follows it for an Ollama-shaped body. |
| Loopback and origin checks | `hosts.py` | Every route is covered: a web page on another site cannot call it; a program with no `Origin` header (curl) passes. `require_page` guards GETs that connect out. |
| Child processes | `child_exchange.py` | Not used: the gateway runs in the lab's own process (see "Approaches"). |
| Map cards | `patterns.ts` `response-cache` (missing), `cost` (missing), `latency`, `prompt-caching` | `response-cache` becomes **runs** for the exact-match half; a new card for the gateway. |
| Glossary | `docs/glossary.md` | Existing: Latency, Prompt caching, Response cache (semantic cache), Key-value cache, Token pricing, Idempotency key, HTTP request, Speed limit (the download manager's bandwidth limit, a different kind of limit). |

No file in `server/modellab/agents/`, `knowledge/ollama_transport.py`, `openai/` or
`hosts.py` is named in any `runtime/*/source-hashes.json` (checked 26 December 2026 by
grep). The gateway needs no locked file.

## Goals

1. A real gateway, in the lab's own process, that any program on this computer can send an
   Ollama chat request to, and that the lesson's page drives through the same code: a log
   of every request, an exact-match cache, a rate limit per caller, a time limit per
   attempt and an overall one, and a fallback from one local model to another.
2. One worked example (a garden helper's question, the lab's own garden facts) carried
   through text, a diagram and the person's own tables.
3. Measured on the person's computer: latency of a miss and a hit; what a burst does under
   the limit; what a fallback costs in time, model loading and tokens; what a time limit
   ends and what it leaves behind in Ollama.
4. Cost shown honestly: tokens and model time measured, savings worked out and labelled,
   money only from a price the person types, with their date.
5. A short, dated comparison with real gateways, every outside claim read before it is
   shown.

## Non-goals

Anything that connects out: no hosted provider, no Cloudflare account, no keys (deploying
to Cloudflare is `lab-4gh.10`). Semantic caching (see "Out of scope, and why"). Retries of
the same model, streaming through the gateway, tool-carrying requests, load balancing
across machines, guardrails and redaction, spending limits in money, routing the other
labs' calls through the gateway (decision 9).

## Anti-goals (failure even if it works)

- A cache hit shown as "free" without saying what it skipped and what it may return wrong.
- A saving shown as measured when it is worked out from what the first request cost.
- A money figure the lab made up, or one shown without the person's date.
- The lab's timings presented as a hosted gateway's, or a provider's behaviour stated
  without its source and date.
- A request sent to Ollama because a page opened, a setting changed or a timer passed.
- A time limit that says it ended a request at 10 s when it ended it at 15 s.
- The bucket's "tokens" confused with the model's tokens (see "Words used").

## Approaches considered

1. **A gateway object in the lab's process, with a front door on the lab's own HTTP
   server (chosen) (call).** A `Gateway` class holds the settings, the buckets, the cache
   index and the log; `Gateway.handle(request, caller)` does everything. The lab serves one
   route, `POST /api/gateway/chat`, which takes an Ollama chat body and returns Ollama's
   reply bytes with the gateway's headers; the page's buttons and the experiments call
   `handle` through the same code. So it is literally a gateway (a program sends its
   request to one address and the gateway forwards it), it needs no new port, and the
   lab's loopback and origin checks already cover it. Concurrent requests are real: the
   lab's server runs synchronous routes on its thread pool, and the experiments start
   their own threads.
2. **A separate gateway process on its own loopback port.** Closer to a deployed proxy,
   and Ollama's own clients could be pointed at it unchanged. But it is a new listening
   socket to secure (host, origin and port checks written again), a port to choose that
   must never be 8321 or 8399, and a process to supervise. It teaches nothing the first
   approach does not, so it is left for later (decision 1).
3. **A wrapper the lab's features call, with no front door.** Simplest, but then nothing
   outside the lab can use it, and "every caller goes through one place" is only a
   diagram.

What the page may claim with approach 1: "The gateway is code in the lab's own server.
Every request on this page, and any request you send to its address with curl, goes
through the same function." It may not claim that the lab's other screens use it (they
call Ollama directly; said on the page), or that a hosted gateway runs this code.

## Words used

The page uses each plain name first, with the industry term beside it.

- **Gateway**: one program that every model call goes through on its way to the models.
- **Caller**: the program sending a request; it names itself in a header
  (`x-gateway-caller`), or is `anonymous`. The page's buttons are caller `page`; an
  experiment's requests are `experiment`, and a burst's are all `burst` (one caller, so the
  bucket can refuse some: **corrected in phase 2**, where this said `burst-1` and so on).
- **Request log**: one line per request the gateway received, whatever happened to it.
- **Exact-match cache**: kept replies, each found by its **cache key**; a **hit** is
  answered from the copy, a **miss** goes to a model; a kept reply expires after its
  **time to live**.
- **Rate limit** and **token bucket**: a bucket per caller holds up to *capacity*
  **permits**, and one is added every *refill* seconds; each request takes one; with none
  left it is refused at once with status 429 and a **Retry-After** time. The industry
  name is "token bucket"; the page calls what it holds **permits**, because in this lab a
  token is always a model's token, and says so in the glossary entry.
- **Attempt**: one request from the gateway to one model.
- **Time limit**: the most one attempt may take (**attempt limit**), and the most the whole
  request may take across its attempts (**overall limit**).
- **Fallback**: a second model the gateway tries when the first attempt fails in a way a
  second model could help with.
- **Burst**: many requests arriving at almost the same moment.

## The worked example, carried through

**The setting.** The community garden from the Agents lab (`agents/fixtures/notes.json`:
Greenhouse A has 48 tomato plants; each needs 0.5 litres a day) has a helper page. Every
volunteer who arrives in the morning presses **How much water today?**, which sends the
same question to the model. One volunteer's phone, on a bad connection, sends the press
eight times in a second. And on busy mornings the larger model is slow, so the helper
should fall back to the smaller one rather than keep a volunteer waiting.

**The request (`agents/gateway/fixtures/example.json`)** **(call)**:

```json
{"model": "qwen3:1.7b", "stream": false, "think": false,
 "messages": [
   {"role": "system", "content": "You help run a community garden. Answer in one sentence."},
   {"role": "user", "content": "Greenhouse A has 48 tomato plants and each needs 0.5 litres of water a day. How many litres is that a day?"}],
 "options": {"num_ctx": 2048, "num_predict": 64, "seed": 1}}
```

Code check on any reply: `{"number": 24}`, the agents lab's own rule (`tasks.py` `check`:
the answer contains the number 24, commas ignored; its known weakness, that a reply listing
several numbers passes if one is right, is stated as it is on the other tabs). Route: first model `qwen3:1.7b`, fallback `qwen3:0.6b`,
the two models the lab's evidence already uses.

| Stage | Source | Operation and why | Output | Next consumer |
| --- | --- | --- | --- | --- |
| 1. Received | The page's **Send through the gateway**, or curl | Check the body against the accepted fields; give it an id; start its log line | A checked request, or 422 with the field named | Key |
| 2. Key | The checked body and the routed model's digest | SHA-256 of the canonical JSON of everything that can change the reply (see "What makes two requests the same") | A key such as `9f2c…` (illustration) | Limit |
| 3. Limit | Caller `page`'s bucket: 3 permits | Take one permit; none left would mean 429 now | Bucket 3 → 2 | Cache |
| 4. Cache | The key | Look it up: empty cache, so a **miss** | Miss | Attempt 1 |
| 5. Attempt 1 | `qwen3:1.7b`, attempt limit 20 s, overall 45 s | Send the exact body to Ollama; time it; keep both sides' bytes | 200, a sentence with `24`, Ollama's counts and durations | Store |
| 6. Store | The reply | Keep it under the key for the time to live (10 min) | One cache entry | Caller |
| 7. Same again | The same body, pressed again | Key equal → **hit**; no request to Ollama | The kept reply's bytes, `x-gateway-cache: hit` | Tables |
| 8. One space more | The question with a trailing space | Key differs → miss → attempt | A second entry; a second model call | "What counts as the same" table |
| 9. Burst | Experiment: 8 different questions (48 + k plants, k = 1…8) from caller `burst` at once | Each takes a permit: 3 admitted, 5 refused with Retry-After | 3 replies, 5 refusals in about a millisecond each | Burst table |
| 10. Fallback | Experiment: the first model's attempt limit set to 1 s | Attempt 1 ends at its limit; attempt 2 to `qwen3:0.6b` within what is left of the overall limit | A reply from the 0.6b, the time lost on attempt 1, the 0.6b's load time | Fallback table |
| 11. Time limit | Experiment: a long answer (num_predict 512) with a 3 s attempt limit and no fallback | Attempt ends; the gateway answers 504; then a one-token probe to the same model | 504 at about 3 s; the probe's time | Time-limit table |
| 12. Cost | The log of stages 5 to 11 | Add up measured tokens and model time; work out what the hits did not spend | The cost table | The person's decision |

Nothing in this table is a measured value except where it names Ollama's own reply; the
counts (3 admitted, 5 refused) follow from the bucket's rule and are what the tests
assert. The last phase records real runs of every stage.

## What makes two requests "the same"

The key is `sha256` of the canonical JSON (`json.dumps(sort_keys=True, separators=(",",
":"), ensure_ascii=False)`) of:

| In the key | Why |
| --- | --- |
| The model the attempt goes to, and its digest as recorded when the person last pressed Connect | The same name can be pulled again as different weights; a reply from the old weights is not a reply from the new. A fallback reply is stored under the fallback model's key, never the first model's (call). |
| `messages`: each role and content, exactly | One space, one capital letter or one changed order makes a different request, and the model may answer differently. |
| `options` as sent (`num_ctx`, `num_predict`, `seed`, `temperature`, `top_k`, `top_p`, `stop`) | Each can change the reply. An option left out is not the same as the option given at Ollama's default, because the gateway does not know Ollama's defaults; the page shows this with a measured pair. |
| `think` | Thinking changes the reply. |
| Not in the key: `stream` (always false), the caller, the time | The caller's name does not change the reply, so two callers share entries (call). |

Fields the front door does not accept are refused, not ignored, so nothing that changes
the reply can be left out of the key by accident: `tools`, `format`, `images`,
`keep_alive`, `stream: true`, and any unknown field. Limits on what it accepts: at most 32
messages, each at most 8,000 characters; roles `system`, `user`, `assistant`; `num_ctx`
one of the agents lab's `CONTEXT_CHOICES` (1024, 2048, 4096, 8192); `num_predict` 1 to
512 (`runner.NUM_PREDICT`); body at most 256 KiB.

**Settled in phase 1** (`gateway/request.py`): 1 to 32 messages, each only `role` and
`content` (any other message field is refused); `seed` 0 to 2³¹ − 1, `temperature` 0 to 2,
`top_k` 1 to 1000, `top_p` 0 to 1, `stop` at most 4 texts of 1 to 64 characters; any other
option is refused; a boolean is never read as a number. `stream` may be left out: the
gateway always sends `stream: false`, from its own serialisation of the checked fields
with the attempt's model (so a fallback attempt names the fallback). A field left out is
not the same as one given: no `options` and `"options": {}` are two keys, as are `1` and
`1.0`. A message holding half of a UTF-16 pair (`"\ud800"`) is refused, since no UTF-8
text can carry it. A refused request takes no permit.

**Two identical requests at once (settled in phase 1).** Both are misses and both go to
the model: no request waits for another's reply (no request coalescing). The later reply
replaces the earlier entry. The page's sends are one at a time and the burst's questions
all differ, so the lesson never shows this case; a test asserts it.

**What a cache can get wrong, said on the page.** A hit returns the first reply again.
Without the cache, a model sampling at random might have written another. With a fixed
`seed` Ollama is expected to repeat itself, but that is **not verified** here: the
lesson measures it (the same seeded request sent twice with the cache off, replies
compared byte for byte; and twice without a seed). The page then says what was found on
this computer. Whether to cache requests with no seed is decision 4.

**What an exact-match cache misses.** "How many litres is that a day?" and "How many
litres do they need each day?" are two keys. A gateway that matched by meaning (a
semantic cache) would treat them as one; this one does not (see "Out of scope").

## The rate limit

A token bucket per caller **(call)**, on the lab's monotonic clock (injectable for tests,
as the transport's `monotonic` is):

- Settings: capacity 1 to 10 (default 3); one permit added every 1, 2, 5, 10, 30 or 60
  seconds (default 10). A bucket starts full and never holds more than its capacity.
- Each request takes one permit before the cache is consulted, so a hit counts against
  the caller too **(call; decision 5)**: the limit is on how often a caller asks, not on
  how often the model works.
- With no permit, the answer is 429 at once, `Retry-After` set to the whole seconds until
  the next permit, and the log line says `limited`. No waiting queue **(call; decision 6)**.
- At most 16 buckets (callers) are kept; a 17th caller name is refused with 429 and the
  reason, so a script cannot grow memory by inventing names. **Corrected in phase 1:** a
  new name when 16 are kept first forgets the buckets that are full again (a full bucket
  is the same as a new one, so nothing is lost); it is refused only if none is full.
  Without this, the 17th name ever used would be refused until the lab restarted.
- Buckets are kept in memory only: a lab restart starts every caller's bucket full.
- Separately, at most 8 attempts may be in flight to Ollama at once; a ninth is answered
  503 "the gateway is full". This is a guard, not the lesson, and is said once.

**Who the caller is (phase 2, `gateway/routes.py`).** A request with the lab's page header
(`x-modellab-page: 1`, which the page sends on every request) is caller `page`; any other is
the name in `x-gateway-caller`, or `anonymous`, whether it comes from this computer or another.
The names `page`, `experiment` and `burst` are refused from the front door (422), so a program
cannot spend the page's or an experiment's permits. A program can send the page's header as
well, and is then the page: no more than it could already do with the lab's own API. Each line
records `from`, "this computer" (a loopback address) or "network", as the lab's MCP server and
chat API do. Only the burst experiment takes permits; the cache, fallback and time-limit
experiments pass `limit: False` (their lines' `bucket` is null), so the rate limit never hides
what they measure, and the burst's caller starts with a full bucket each time. **Review of
phase 2:** the buckets of `page`, `experiment` and `burst` are kept outside the 16-caller
bound, so a program that invents a name per request cannot leave the page or the burst
without a bucket; the front door takes `content-type: application/json` only (415
`gateway_content_type` otherwise, logged as `refused_request`), as the Agents lab's routes
read their bodies, so a form on another site cannot post to it; a routed model's name must be
printable ASCII with no space, since it goes back in `x-gateway-model`; and the settings and
the cache cannot be changed while the gateway's records are being deleted (409
`gateway_paused`).

## Time limits and fallback

**Route.** A first model and at most one fallback, both chosen from the models Connect
lists, each recorded with its digest. A request must name the first model or the fallback;
naming the first gives the route [first, fallback]; naming the fallback gives one attempt
**(call)**. Any other model is refused (422, "this gateway does not route that model").

**Limits.** Attempt limit 2, 5, 10, 20 or 60 s (default 20); overall limit 5, 10, 30, 45,
90 or 180 s (default 45), never less than the attempt limit. Each attempt is given the
smaller of its attempt limit and what is left of the overall limit; with less than one
second left, no further attempt is made. 180 s keeps every gateway request inside the
`AGENTS` limit the owner kept on 26 December (4 minutes).

**How a time limit is enforced, exactly.** Because Ollama sends no byte of a
`stream: false` reply until it is finished, the gateway's own upstream call sets the
**read wait** to the attempt's time, by giving `client` a `Limits` per attempt with
`read_seconds` and `overall_seconds` both `t` (so `httpx.Timeout(t, connect=5)`: read,
write and pool `t`; `client` fixes the connect wait at `CONNECT_SECONDS`, and the
transport is not edited), and catches `httpx.TimeoutException` as **timed out** rather
than "not answering". Those waits alone would leave two gaps: a body that arrives in
pieces would end only within `2t`, and headers that arrive a byte at a time would be
bounded by neither (the transport's known gap, ticket `lab-dte`). **Corrected in phase 1
(26 December 2026):** `send` therefore has its own **watchdog**, inside the gateway's
module (the transport is not edited). The attempt's connection is opened through a
network backend of its own (`httpcore.ConnectionPool(network_backend=...)`, with a small
transport over it in place of `httpx.HTTPTransport`) that keeps the socket; a timer started
with the attempt shuts that socket down (`shutdown(SHUT_RDWR)`, which wakes a read blocked
on it, where closing it from another thread does not on Linux) when `t` has passed, and the
connect wait is cut to what is left of `t`. So every attempt through a real socket ends
within `t` plus the time the system takes to run the timer and wake the read, whether the
daemon is silent, drips its body or drips its headers; the socket tests measured about
`t + 0.02 s` on the Mac for each and assert `t + 2 s`. An attempt the watchdog ended is
`timed_out` even if its reply then looked complete (a reply that ends at a closed
connection may be cut short). This is a new function, `gateway/upstream.py` `send`, built
on the transport's `client`, `stream_chat` and guards; `AgentOllama.chat` is not changed.
The page shows the measured end time beside the limit, never the limit alone.
Since lab-dte (merged the same day) the transport itself also cuts every socket wait to the
time left before `overall_seconds` and raises its own `too_slow` error; `send` treats that
error as **timed out** too, so the watchdog and the transport are two bounds on one attempt.

**When the gateway falls back** (each with its reason in the log):

| First attempt ended | Fall back? | Why |
| --- | --- | --- |
| Timed out at its attempt limit | Yes | A smaller model may answer in time. |
| Ollama not answering (connection refused) | Yes, but it will fail too, since both models are in the same Ollama; the page says so | Shows what a fallback cannot fix when both routes share one failure. |
| Ollama answered 5xx | Yes | |
| Ollama answered 4xx: context too long (`CONTEXT_OVERFLOW`), model not found | No | The request itself is wrong; a second model gets the same request. "Model not found" is the exception a real multi-provider gateway would fall back on; here both models are checked at Connect. |
| Injected failure (experiment only, labelled "the lab refused this attempt itself, before sending it") | Yes | Measures the fallback's own cost without waiting for a timeout. |
| 200 | No | |
| Reply over the 2 MiB budget (`too_large`), or a 200 that is not a JSON object (`bad_reply`) | No (added in phase 1) | Neither is a failure a second model is known to fix; the request fails with 502. |
| The local-only statement missing (`local_only_required`) | No (added in phase 1) | Nothing was sent; the answer is the transport's 403. |

**What fallback costs, measured.** The time spent on the failed attempt; the fallback
model's `load_duration` (a second model may have to load, and may push the first out of
memory, which is Ollama's choice and **not verified**: measured by the next first-model
call's `load_duration`); the fallback reply's tokens and durations; and whether the
smaller model's reply passes the code check. Tokens spent by an attempt that timed out
are **not known**: Ollama sends no counts for a request it did not finish.

## The request log

One JSON line per request in `agents/gateway/log.jsonl`, appended **(call)**, at most
2,000 lines; when full, the file is rewritten without its oldest 500 (whole-file
replacement through `safefs`, as every other lab write). Each line:

```json
{"v": 1, "id": "g-20261226-0001", "at": "2026-12-26T09:00:00.000Z", "caller": "page",
 "source": "page", "experiment": null, "key": "9f2c…", "outcome": "answered",
 "status": 200, "model_asked": "qwen3:1.7b", "model_answered": "qwen3:1.7b",
 "bucket": {"before": 3.0, "after": 2.0, "capacity": 3, "refill_seconds": 10},
 "cache": "miss", "gateway_ms": 1843.2, "check_ms": 0.4, "lookup_ms": 0.2,
 "attempts": [{"n": 1, "model": "qwen3:1.7b", "digest": "…", "limit_s": 20,
   "started_ms": 0.7, "ended_ms": 1842.9, "ended": "ok", "status": 200,
   "usage": {"prompt_eval_count": 61, "prompt_eval_cached_count": 0, "eval_count": 14},
   "timings_ns": {"total_duration": 1790000000, "load_duration": 1200000, "prompt_eval_duration": 90000000, "eval_duration": 1600000000},
   "done_reason": "stop", "request_bytes": 412, "response_bytes": 690}],
 "check": {"rule": {"number": 24}, "passed": true}, "other_ollama_work": false}
```

(The numbers in this example are illustration.) **Phase 2:** a line also holds `from`
("this computer", "network", or null for the page's own code and experiments). `outcome` is one of `answered`,
`answered_by_fallback`, `cached`, `limited`, `timed_out`, `failed`, `refused_request`,
`full`. `other_ollama_work` is true when an agents run (`AgentsLab.active()`) or another
gateway attempt was in flight when this one started, so the page can say its timing may
include waiting. The exact bytes of each attempt's request and reply are kept for the
newest 200 requests in `agents/gateway/bodies/<id>-<n>-request.json` and
`-response.json`; older lines keep their SHA-256 and sizes only.

**As built in phase 1** (`gateway/log.py`, `gateway/core.py`): when an append makes 2,001
lines the file is replaced by its newest 1,501. A line also holds `error` (the error's
code only, never its text), `retry_after`, and per attempt `wall_ms`, `request_sha256` and
`response_sha256`; `cache` may also be `off`, `skip` or `damaged`, and an attempt's
`ended` may be `injected` or `refused_by_lab`. A line never holds message or reply text:
only the caller's name, the models and digests, the key, counts, times, statuses and the
bytes' SHA-256 and sizes, at most 16 KiB. Ids count on per day of `at` (UTC) from the log as
read at start. A line that cannot be read (a crash mid-append) is skipped and counted,
and the next append starts on a new line. Requests in flight at once append as they finish, so pages go by the ids, not the file's order. A log or bodies folder that is not a plain file or folder is named as damage and read as empty, rather than stopping the gateway from starting.

**As built in phase 2.** *The kept bytes are bounded in bytes too*: at most 64 MiB for all
kept requests together as well as the newest 200 (without it, 200 requests of two attempts
with 256 KiB requests and 2 MiB replies could hold about 900 MiB); past either bound the
oldest request's bytes go first, all its attempts and both sides together, and its line
keeps the SHA-256 and sizes. The sizes are counted in memory from a listing at start and
from each write. *A damaged log does not stop a request*: when its line, its kept bytes or
its cache entry cannot be written (the log is a folder or a link, the disk is full), the
request is still answered or refused in the lab's shape, with `x-gateway-log: not-kept` when
its line was lost; `GET /api/gateway` names each failure under `damage` until **Delete the
gateway's records** clears it (the gateway reads its emptied folder again afterwards).

## The cache's storage

`agents/gateway/cache/index.json` (at most 64 entries **(call)**: key, model, digest, the
request's canonical bytes' SHA-256, created, expires, hits, last hit, size) and
`agents/gateway/cache/<key>.json` (the reply's exact bytes as Ollama sent them). An entry
over 256 KiB is not kept. When full, the least recently used goes. Expired entries are
removed when next looked up and by **Empty the cache**. The cache survives a lab restart
(the files are read again at start) **(call; decision 3)**. Changing the route or a model's
digest does not delete entries; they simply stop matching, and the cache view marks them
"for a model digest no longer routed".

**As built in phase 1** (`gateway/cache.py`): the index also holds each reply's SHA-256;
`created`, `expires` and `last_hit` are seconds since 1970 on the wall clock (entries
outlast a restart, which a monotonic clock does not); an entry expires when
`now >= expires`, or when the clock reads earlier than `created` (a clock set back, so no clock change stretches an entry past its time to live). The reply file is written before the index, both whole through
`safefs`; at start, reply files no index names and temporary files are removed. A reply
file that is missing or whose size or SHA-256 differs from the index is a miss and its
entry is dropped. A damaged index makes the cache read as empty and keep nothing (the
log's `cache` is `damaged`) until **Empty the cache** removes it; it is left on disk for
the person to see.

**Corrected in phase 2: a hit writes nothing.** As built in phase 1, every hit wrote the
index durably (its count, time and place in the least-recently-used order), and a hit
measured about 1 ms. Now a hit keeps those in memory; they reach the index with the next
change that writes it (a reply kept, an entry removed or expired) or when the lab stops. A
lab that stops without that (a crash, a power cut) loses only those counts and that order;
every kept reply and its expiry were written durably when it was kept. Measured on the
owner's Mac on 26 December 2026, 60 hits on a small reply with the Mac busy with other
work: the lookup's median 0.3 and 0.4 ms in two runs, the whole hit (`gateway_ms`) 0.45 and
0.65 ms, against 0.95 and 1.1 ms with the durable write.

`agents/gateway/settings.json`: `{"v": 1, "cache": {"on": true, "ttl_seconds": 600},
"limit": {"capacity": 3, "refill_seconds": 10}, "route": {"first": {"name", "digest"},
"fallback": {"name", "digest"} | null}, "limits": {"attempt_seconds": 20,
"overall_seconds": 45}}`. Time to live choices: 1, 10, 60 minutes, 1 day.

`agents/gateway/experiments/<id>.json`: kind, the settings used, the request ids, the
started and ended times, state (`running`, `complete`, `stopped`, `failed`), and the
summary the page shows (computed by the server from the log lines, so the page and the
evidence file cannot disagree).

**As built in phase 2** (`gateway/experiments.py`): ids are `e-<yyyymmdd>-<hhmmssmmm>-<6 hex>`,
so they sort in the order the experiments started; a record is at most 64 KiB (one past it
is kept as `failed` without its summary) and at most 50 are kept, the oldest going first;
one left `running` by a stopped lab reads as `interrupted`. What each sends: **cache**
removes the example's kept reply first (`removed_first`), so its first request is a miss
whatever was sent before, then sends the example five times one after another (refused
while the cache is off or its index damaged); **burst** sends 4, 8 or 12 different
questions released together, all skipping the cache (read and write), so every admitted
request reaches the model and a burst run twice measures the model twice; **fallback** first
sends the example directly to the fallback model (the baseline), then the example with only
the first attempt given 1 s (`first_attempt_seconds`; the fallback attempt keeps the
settings' attempt limit, which a 1 s limit for both would have defeated) or refused by the
lab before it is sent (`injected`, whose summary says "The lab refused this attempt itself,
before sending it: no model was asked."); **time_limit** sends the long answer
(`fixtures/example.json` `long`, `num_predict` 512) with a 3 s attempt and overall limit and
no fallback, then the one-token probe (`probe`) to the same model. The fallback and time-limit
experiments skip the cache. Each is bounded: 5, at most 12, 2 and 2 requests; each request
within its overall limit (at most 180 s); each reply at most 2 MiB. **Stop** sends no further
request; a burst once released has sent all of its requests. None starts while an agents run
is going or an agent that sleeps is awake, without the local-only statement (403), while
another experiment runs, or while the gateway's records are being deleted. While one runs,
the settings cannot be saved and the cache cannot be emptied or changed by hand (409).

## What is measured and how it is labelled

| Shown | How | Label |
| --- | --- | --- |
| Gateway time | `perf_counter` from `handle` entering to the reply bytes ready | Measured, in the lab's server |
| Check, key and lookup time | The same clock around each stage | Measured |
| Attempt time | From sending to the last byte (as `wall_ms` is) | Measured |
| Outside the model | Attempt time − Ollama's `total_duration` | Worked out from two measured values; "connecting, waiting in Ollama's queue and the reply's journey" |
| Hit against miss | The gateway time of each, side by side, every value shown (no averages of fewer than 5; with 5 to 20, the median and every value) | Measured |
| Time in the browser | The page's own `performance.now()` around its fetch | Measured by this browser, shown, not saved |
| Bucket level | Before and after each request, from the bucket | Measured (the gateway's own state) |
| A burst's admitted and refused | Counted from the log | Measured |
| Did Ollama work on admitted calls at once | Span, calls' times added up, Ollama's working time added up (`prompt_eval_duration + eval_duration`), as `agentic-workflows.md` reasons | Worked out; says only what the numbers show |
| Fallback's cost | Failed attempt's time; fallback's `load_duration`; total against a direct call to the fallback model sent just before | Measured |
| Tokens of a timed-out attempt | None reported | Not known |
| What a time limit leaves behind | A one-token probe to the same model straight after; its attempt time and `total_duration` | Measured; whether Ollama stopped is inferred from the probe and said as an inference |
| Tokens and model time spent | Sums of `prompt_eval_count`, `eval_count`, `total_duration` over attempts | Reported by Ollama |
| Tokens and model time a hit did not spend | The tokens and `total_duration` of the miss that stored the entry | **Estimated**: assumes a repeat would have cost what the first did |
| Money | Tokens × the person's price per million input and output tokens, with the date they give; kept in the browser tab only | Your figure; nothing shown without one |
| Seed repeatability | Two cache-off sends of the same seeded body, replies compared by SHA-256 | Measured on this computer and this Ollama version |
| Diagrams, the example's expected path | Authored | Illustration |
| Other gateways | Quoted from their documentation with address and read date | Outside claim, dated |

## How cost is shown honestly

There is no bill locally. The page says so first: "Ollama on this computer charges
nothing per request. What a request costs here is the computer's time; what it would cost
on a hosted model is its tokens times that provider's price." Then three rows per
experiment, each labelled:

1. **Measured**: tokens read and written, and model seconds (`total_duration`), added up
   over every attempt that reached Ollama, including failed attempts that reported
   counts.
2. **Estimated**: what the cache hits did not spend, from the entries' first misses.
3. **Your figure**: with a price per million input tokens and per million output tokens
   and the date the person read it, the money for rows 1 and 2. With no price typed, the
   money cells say "type a price to see this". The lab ships no price (the industry track's
   decision 5). The price is not saved **(call; decision 7)**.

A line under the table names what the estimate leaves out: a hosted provider's own
caching discounts, the gateway's own running cost, and that a fallback to a smaller model
is also a fallback to a cheaper one on most price lists [not checked], which the person's
two prices can show.

## Out of scope, and why

- **Semantic caching.** It needs an encoder and a similarity threshold, and a hit then
  returns the answer to a different question. Choosing and testing that threshold is a
  lesson of its own (the knowledge-base lab has the encoder); this lesson shows the
  measured misses that a semantic cache would aim to catch, and names the trade-off.
- **Anything that connects out.** No hosted provider, no key, no Cloudflare. The front
  door forwards only to the configured loopback Ollama, with the transport's guards.
- **Retries of the same model.** A real gateway often retries before falling back [not
  checked]; here the overall limit and one fallback are enough to show the trade-off.
- **Streaming through the gateway.** A cache of streamed replies and a time limit on a
  stream are different problems; `stream: true` is refused with that reason.
- **The other labs' calls.** They keep calling Ollama directly (decision 9).

## What the person sees

A new tab after **MCP and code mode**: **A gateway** (`/agents/gateway`) **(call; decision
2)**. `AgentsLab.tsx` gains one link and one branch; everything else is in new files. The
Connect panel at the top of the Agents lab gives the models.

1. **What a gateway is for.** The company story above in four short lines, then a diagram
   (SVG with a text alternative and a table twin, labelled illustration): three callers →
   the gateway (log, limit, cache, route with time limits, fallback) → Ollama's two
   models. A note: "The lab's other screens call Ollama directly; only requests sent to
   this gateway go through it."
2. **The gateway's settings.** Cache on or off and its time to live; bucket capacity and
   refill; first model and fallback; attempt and overall limits. **Save** writes
   `settings.json` and sends nothing. The front door's address and a curl line are one
   disclosure away.
3. **Send one request.** The worked example's body, with the question, seed and
   `num_predict` editable (the rest shown as JSON, read only). **Send through the
   gateway**, **Send the same again**, **Send with one space added**. The result: status,
   outcome, cache hit or miss, the model that answered, each attempt's bar on a time axis
   (the gateway's stages, the attempt, Ollama's `load`, `prompt`, `eval` durations inside
   it), the reply text and the code check, the browser's own time beside the gateway's.
   A table builds up below: one row per send, so the person sees a miss beside its hits.
4. **Experiments.** Four buttons, one experiment at a time, each refusing to start while an
   agents run is going ("its model calls would share Ollama with this one's"), each with
   **Stop** (no new request is sent; requests in flight end at their limits):
   - **Cache: one miss, then hits** (1 miss, 4 hits; cache must be on).
   - **A burst** (4, 8 or 12 different questions at once from one caller): a table of
     each request's arrival offset, permits before and after, outcome, time; a small chart
     of the bucket's level over time; the parallel-work reading.
   - **Fallback** (attempt 1 with a 1 s limit, or the injected failure): the attempts
     table, the fallback's load time, the direct-call baseline, both models' code checks.
   - **A time limit** (a long answer, 3 s limit, no fallback, then the probe).
5. **What counts as the same.** A table from the person's own log: pairs of requests,
   what differed (the gateway computes the field-level difference of the canonical
   bodies), same key or not, and the seed-repeatability result.
6. **The request log.** Newest first, 50 at a time; filters by caller and outcome; each
   row opens its details: canonical request, the key, the attempts, and the exact bytes
   while they are kept. **Delete the gateway's records** goes through the lab's deletion
   kinds.
7. **Cost.** The table in "How cost is shown honestly", per experiment and for the whole
   log, with the price fields.
8. **The same idea elsewhere.** One row per idea (log, exact-match cache, cache key,
   rate limit, fallback, time limit, cost display), columns: this lab (what the code does)
   and each outside gateway read (decision 8). Each outside cell is a dated quotation with
   its link, or "not stated in the pages read". Before the last phase checks them, the
   column is not shown.
9. **Try it from a terminal.** A curl command with `x-gateway-caller: my-script`,
   `content-type: application/json` (the front door refuses any other, review of phase 2) and
   `-w '%{time_total}'`, and what the reply's `x-gateway-*` headers mean.

**Reply headers** on every front-door answer: `x-gateway-request` (the log id),
`x-gateway-cache` (`hit`, `miss`, `off`, `skip`), `x-gateway-model` (the model that
answered), `x-gateway-attempts`, `x-gateway-ms`, and on 429 `Retry-After`. A request
header `x-gateway-cache: skip` bypasses the cache for one request, read and write.

## States, keyboard, 390 px

Loading, empty ("No requests yet: send one") and error with retry for every query. Not
connected ("Press Connect to choose the models"); local-only not attested (the
transport's refusal, shown as the other tabs show it); a routed model missing or its
digest changed since Connect; no fallback chosen (the fallback experiment explains why it
is disabled); the cache off (the cache experiment disabled with the reason); an
experiment running, stopping, stopped, failed; another agents run going; the log or the
cache file damaged (named, the rest still shown, **Delete the gateway's records**
offered); every gateway outcome in the result card. Every control reachable by keyboard
in reading order, live regions for results and experiment progress, every table in
`TableScroll`, the bucket chart with a table twin, no page scroll at 390 px, both themes,
colour and type tokens only, reduced motion respected.

## How it fits the architecture

### Server (all new files unless named)

- `server/modellab/agents/gateway/__init__.py`.
- `gateway/request.py`: `check(body) -> Checked` (the accepted fields and bounds, errors
  naming the field), `canonical(checked, model, digest) -> bytes`, `key(...) -> str`,
  `difference(a, b) -> list[str]`.
- `gateway/bucket.py`: `Buckets(clock)`, `take(caller, capacity, refill_seconds) ->
  Taken(allowed, before, after, retry_after)`; at most 16 callers.
- `gateway/cache.py`: `Cache(folder, clock)`: `get(key)`, `put(key, meta, reply_bytes)`,
  `entries()`, `empty()`, bounds and least-recently-used order, rebuilt from the index at
  start; damaged index read as empty with the damage reported.
- `gateway/upstream.py`: `send(body_bytes, seconds, transport=None) -> Attempt` on the
  transport's `client`, `stream_chat` and `local_only_required`; outcomes `ok`,
  `timed_out`, `not_answering`, `refused` (4xx), `server_error` (5xx), `too_large`, and
  (phase 1) `bad_reply`; keeps both sides' bytes; its own watchdog (see "How a time limit
  is enforced, exactly").
- `gateway/log.py`: append, bound, read pages, read one, bodies kept for the newest 200.
- `gateway/core.py`: `Gateway(data_dir, lab, clock=..., upstream=...)`: settings,
  `handle(raw_body, caller, source, experiment=None, cache_mode=None) -> Answer`, the
  in-flight bound, `other_ollama_work`. As built: `Gateway(data_dir, lab=None, *,
  clock=perf_counter, wall=time.time, upstream=send)` and `handle(..., check_rule=None,
  overrides=None)`, where an experiment's `overrides` set `attempt_seconds` and
  `overall_seconds` (1 to 180 s), `fallback` and `inject_failure`; `save_settings` validates
  and writes; a route of `null` (nothing chosen yet) answers 409.
- `gateway/experiments.py`: one experiment at a time in a thread named
  `agents-gateway-experiment` (so the data reset refuses while it runs); a burst's
  requests in threads named `agents-gateway-burst-<k>` released together by a
  `threading.Barrier`; stop; summaries computed from log lines.
- `gateway/routes.py`: `APIRouter(prefix="/api/gateway")`, registered in `app.py`;
  `Gateway` made in the app's state and shut down in `stop_services` (stop the
  experiment; attempts in flight end at their limits).
- `gateway/fixtures/example.json`: the worked example's body, check and burst questions.
- Shared files touched: `app.py`, `deletion_kinds.py` (kind `agent-gateway`, "gateway
  records": `agents/gateway/` except `settings.json`; locked while an experiment runs),
  `reset_data.py` (only the agents description text, if it lists what is removed),
  `docs/glossary.md`. `service.py`, `routes.py`, `ollama_tools.py` and the transport are
  not edited.
- **As built in phase 2.** The deletion kind's one record is `records` (the log, `bodies/`,
  `cache/`, `experiments/`), listed in `GET /api/deletions/agent-gateway`; it is refused while
  any request is being handled (`Gateway.busy()`, which counts every request from entering
  `handle` to its line being written, not only those with Ollama) or an experiment runs;
  while it runs the gateway is paused (each request answered 503 `gateway_paused`, writing
  nothing) and afterwards reads its folder again. `reset_data.py` also refuses while the
  gateway is busy or an experiment runs, pauses the gateway while the files go, and then
  reopens it with every bucket full. `storage_routes.py` gives the agents row's
  `gateway_bytes`. The guide's API path list gains the gateway's GET routes; no environment
  variable is added. At shutdown the experiment is stopped and the cache's hit counts written.

### Routes

| Route | What it does | Contacts Ollama |
| --- | --- | --- |
| `GET /api/gateway` | Settings, route, buckets now, in flight, the running experiment, log and cache counts, storage bytes | No |
| `PUT /api/gateway/settings` | Validate and save | No |
| `POST /api/gateway/chat` | The front door: an Ollama chat body; reply bytes and headers; errors in the lab's shape with the gateway's headers; behind exactly the access rules of the Agents lab's other model-calling routes (**corrected in phase 2**, see below) | On a miss |
| `GET /api/gateway/requests?before=&limit=&caller=&outcome=` | Log page | No |
| `GET /api/gateway/requests/{id}` and `/{id}/attempts/{n}/{side}` | One line; exact bytes while kept | No |
| `GET /api/gateway/cache`, `DELETE /api/gateway/cache`, `DELETE /api/gateway/cache/{key}` | Entries; empty; remove one | No |
| `POST /api/gateway/experiments` | `{kind: "cache" \| "burst" \| "fallback" \| "time_limit", size?, failure?}`; 202 with the id | Yes, by the press |
| `GET /api/gateway/experiments`, `/{id}`; `POST /{id}/stop` | List, one, stop | No |

Models come from the Agents lab's existing `POST /api/agents/connect`.

**Corrected in phase 2: who can reach the front door.** This table said "loopback callers
only, even in network mode". As built, the front door sits behind exactly the rules of the
Agents lab's other model-calling routes (`POST /api/agents/runs`): the host and origin checks
and the browser's cross-site marking (`hosts.py`), the access token when the lab requires one
(`access.py`, which lets this computer in without it) and the data reset's gate. In network
mode the owner's own browser reaches the lab at the machine's network address, not at
loopback, so a loopback-only door would refuse his page, while a computer on the network
could still start an agents run; it would add a refusal without closing anything. As built,
`GET /api/gateway/requests/{request_id}/attempts/{n}/{side}` gives the kept bytes,
`DELETE /api/gateway/cache/{key}` removes one entry, and the burst's `size` and the fallback's
`failure` (`time` or `injected`) are the only experiment options. Phases 3 and 4 read the
replies' shapes from `web/src/features/agents/gatewayFixture.json`.

**Decided by the owner, 28 December 2026: the gateway answers this computer only.** The
question the guide left open (whether the front door should refuse the network when no
token is required) is settled more widely. As built after the decision, every gateway route
(each `/api/gateway` route above, and the deletion of its records at
`/api/deletions/agent-gateway` and `/api/deletions/agent-gateway/records`) refuses a socket
peer that is not a loopback address with 403 and code `gateway_this_computer_only`, in every
network mode and whatever the bind address, allowed hosts or access token
(`agents/gateway/local_only.py`, a middleware; review of 28 December: moved inside the access
check, so a remote caller without the token gets the lab's usual `access_required` and learns
nothing more, and in container mode the refusal's hint says what a browser on the Docker host
meets). The peer is the socket's (`access.loopback`, uvicorn runs with
`proxy_headers=False`), so no header makes another computer this one. The rest of the lab is
reachable from the network exactly as before. The cost, said on the page and in the guide: in
network mode the owner's own browser on another computer sees the gateway refused, and in a
container a request the lab sees arrive from outside it (from the container network's gateway
address, as `docs/docker.md` says the network's computers do) is refused; not tried in a
container, so whether the Docker host's own browser is refused there is not measured.
**Decided by the owner, 29 December 2026: the lab-wide reset is refused to another computer
too.** Deleting the lab's data (Settings, Delete lab data) deletes the whole `agents` folder,
the gateway's records with it, so another computer could have deleted what it may not read.
As built, the same middleware and the same check (`local_only.refusal`, the socket's peer,
`access.loopback`) refuse both the reset's preview (`GET /api/settings/reset-preview`) and
the deletion (`POST /api/settings/reset`) from a peer that is not a loopback address, with 403
and code `reset_this_computer_only`: "Lab data can be deleted from this computer only: the
deletion includes the gateway's records, and the gateway answers this computer only. This
request came from another computer on the network." and the hint "Delete lab data from the
computer the lab runs on (at 127.0.0.1 or localhost). Nothing was deleted." (in container
mode the hint says what a browser on the Docker host meets, not tried in a container). The
preview is refused as well, so the person learns it before typing the confirmation phrase;
the Settings card shows the server's words with no Try again and leaves Preview deletion off.
The routes that delete the gateway's records are these two, the gateway's own cache routes and
the shared deletion of its records (`/api/deletions/agent-gateway/records`, from the Storage
page and the tab), all covered by one test in `test_gateway_local_only.py`. A remote caller
without the token still gets `access_required` first. The cost: in network mode, and in a
container where the browser arrives from Docker's network address, lab data can no longer be
deleted from a browser on another computer. The server tests' default client is now this
computer (`conftest.running_lab`, peer `127.0.0.1`), as every request to a lab in its default
mode is.

`test_gateway_local_only.py` reads
every gateway route from the app's own schema and checks a remote peer is refused with and
without a token, this computer reaches each one, a forwarded header changes nothing, and a
route that is not the gateway's is unaffected; `test_access.py`'s route-table test expects
this refusal on the gateway's routes. Lines in a log kept from before may still say
`from: network`.

### Web

`web/src/features/agents/`: `GatewayTab.tsx` (sections 1 to 9), `GatewayDiagram.tsx`,
`GatewaySettings.tsx`, `GatewaySend.tsx` (one request and its result card, with the
attempt bars), `GatewayExperiments.tsx` (the four experiments' tables and the bucket
chart), `GatewayLog.tsx`, `GatewayCost.tsx` (the arithmetic in `gatewayMeasures.ts`, tested
alone), `GatewayElsewhere.tsx` with `gatewaySources.ts` (address, read date, quotation),
`gatewayApi.ts`, `gatewayWords.ts`, `gateway.css` (a few `ag-gw-` rules with tokens),
`gatewayFixture.json` (made by the server code against the fake Ollama, phase 2) and
`gatewayEvidence.json` (real runs, last phase). Reused: `ConnectPanel`, `GlossaryTerm`,
`StateViews`, `TableScroll`, `CodeExcerpt` (new excerpts `gateway_handle`,
`gateway_key`, `gateway_bucket`). Shared: `AgentsLab.tsx` (one link, one branch),
`agents.css` only if needed, `web/src/features/map/patterns.ts` (`response-cache` to
**runs** with this tab as its place, and a new `gateway` card).

## Rules that bind it

- **Connecting out.** Opening the tab, saving settings, reading the log or the cache, and
  starting the lab send nothing. Ollama is contacted only by **Send** buttons, an
  experiment's start, and a request a program on this computer sends to the front door, each
  the direct result of something a person did. No timer sends a request.
- **Local only.** Every attempt goes through the transport's guards and
  `local_only_required`; the front door is reachable only where the Agents lab's other
  model-calling routes are (corrected in phase 2, see "Routes").
- **Source locks.** None touched; `python scripts/relock.py --check` unchanged after each
  phase.
- **Fresh clone on Linux.** Every test uses a fake Ollama (in process through
  `httpx.MockTransport`, or a loopback `ThreadingHTTPServer` for the time-limit and
  burst tests); the one real-Ollama test skips with a stated reason through
  `server/tests/prerequisites.py`.
- **Ports.** End-to-end runs set `MODELLAB_E2E_PORT`, never 8321 or 8399; the last
  phase's real runs use a lab started on its own port and data folder, as the actor
  lesson's did, not the owner's lab or `data/`.
- **Teaching text.** British spelling, sentence case, plain words; "permit", never "token",
  for the bucket's contents on the page; only measured or coded claims; new terms in the
  glossary; outside claims quoted with address and date.

## Risks

- **Hits look too good.** A hit took 0.45 to 0.65 ms in the server on the owner's Mac
  (phase 2, measured with the Mac busy; see "The cache's storage"), and will take a few in
  the browser; the page shows both and says what the hit skipped and what it may get
  wrong, beside the number.
- **Ollama's one slot.** If the runner has one slot (as recorded on 0.40.16), admitted
  burst requests queue inside Ollama, and the burst's later replies are slower for a
  reason that is not the gateway's. The parallel-work reading and "outside the model"
  column show this; the page says what Ollama's setting is not known to the lab.
- **Fallback loads a second model.** On a small memory machine, loading `qwen3:0.6b` may
  unload `qwen3:1.7b` [not verified]; the next first-model call's `load_duration` is
  recorded so the page can say whether that happened.
- **The 1 s attempt limit may not fail.** A warm `qwen3:1.7b` writing 64 tokens may finish
  inside it (the actor lesson recorded 512 tokens in 6.76 s, so 64 may take under a
  second). The experiment then records "the first model answered in time; no fallback",
  and offers the injected failure. It never presents an injected failure as a real one.
- **Time-limit overshoot.** The read wait is per socket read; a daemon that dripped body
  bytes could stretch an attempt to the overall limit's next check (at most `2t`), and
  one that dripped its headers could stretch it without bound. The gateway's own watchdog
  (phase 1) ends both at `t` plus the time to wake the read; the tests cover a silent
  daemon and both drips, and the measured end time is shown.
  Since lab-dte the transport also cuts every socket wait to the time left, so either
  bound may end the attempt first; both are reported as timed out.
- **Shared files with `lab-4gh.9` and `lab-4gh.10`.** Both may touch `patterns.ts`,
  `glossary.md` and the Agents lab or Guides; each edit is a few lines.

## How it is tested and accepted

- **Server, in process** (`server/tests/test_gateway.py`): field checks and bounds, every
  refused field named; canonical form (key order irrelevant; one space, one option or the
  digest relevant; caller and `stream` not in the key); bucket arithmetic on a fake clock
  (full at start, never above capacity, refill, Retry-After rounding, callers independent,
  17th caller refused); cache bounds, expiry, least-recently-used, restart reads the
  index, damaged index; fallback table row by row with a scripted upstream; the overall
  limit stops a second attempt; a fallback reply stored under the fallback's key; log
  bounds, rewrite, bodies kept for 200; deletion kind and lock; reset refuses during an
  experiment; local-only refusal; no Ollama contact from any GET or settings save
  (the fake counts requests).
- **Server, real sockets** (`server/tests/test_gateway_sockets.py`): a loopback
  server (a plain socket listener, as built) that answers after a set delay, stays silent,
  or drips its body or its headers: an attempt to each slow server ends within its limit
  plus a stated tolerance (with the reason in a comment), and each is reported `timed_out`, not `not_answering`; connection refused is
  `not_answering`; a burst of 8 through `Barrier`-released threads gives exactly
  capacity-many admitted; the in-flight bound gives 503; the front door's headers.
- **Fixture drift**: `gatewayFixture.json` regenerated by the server code against the fake
  and compared, as the actor and MCP fixtures are.
- **Web** (Vitest): each component's states; `gatewayMeasures.ts` (sums, medians shown only
  from 5 values, estimated savings, money only with a price and date); keyboard paths;
  the bucket chart's table twin.
- **End to end** (`e2e/agents-gateway.spec.ts`): a seeded `agents/gateway/` folder, at
  desktop and 390 px in both themes, by keyboard, with no request to Ollama on opening.
- **Real runs on the Mac** (last phase), on a lab started for them on its own port and
  data folder, Ollama's version recorded: the worked example's miss and 4 hits, twice
  (cold and warm model); the trailing-space pair; the seed-repeatability pairs; a burst
  of 8 at the default bucket and once at capacity 8; the fallback with the 1 s limit and
  with the injected failure, each twice; the time limit with its probe; a curl from a
  terminal through the front door. Recorded in the ledger and `gatewayEvidence.json`
  (made by `python -m modellab.agents.gateway.evidence <data folder>` from the saved
  log and experiments, with a test that every figure on the page recomputes from the
  file's rows).
- **Acceptance (lab-sf8)**: a second agent follows the worked example on the real saved
  records, recomputes every figure, checks every outside quotation against its page, and
  records what a first-time reader would not understand.

## Real-world comparison (all [not checked])

What the agent believes, for the last phase to read and date or drop. None may be shown in
this form. **Phase 5 (28 December 2026)** read the pages: the page shows only the quotations
in `web/src/features/agents/gatewaySources.ts`. Read there: exact-match caching with a
SHA-256 key and a TTL of 60 seconds to a month; rate limits as requests in a time frame,
fixed or sliding, answered 429; fallbacks on request errors or timeouts; a request timeout
counted to the first part of the reply; logs with token usage, cost and duration; cost an
"estimation"; LiteLLM's exact-match caches, fallbacks after retries, rate limits per minute
and a timeout for the complete response. Not used: whether Cloudflare's rate limit is a
token bucket (its page describes fixed and sliding windows instead) and anything about
prices.

- Cloudflare AI Gateway sits between an application and model providers, and is used by
  changing the provider's base address to a gateway address [not checked].
- It offers caching of identical requests, with a time to live that can be set per
  request by a header, and a header to skip the cache [not checked].
- It offers rate limiting by a number of requests in a period, fixed or sliding [not
  checked]; whether it uses a token bucket is not known.
- It offers fallbacks across providers through its universal endpoint, and request
  time-outs and retries [not checked].
- It logs requests and shows analytics, including an estimated cost from provider prices
  [not checked]; if so, its cost is an estimate as this page's is.
- Open-source gateways and proxies (for example LiteLLM's proxy) offer caching, rate
  limits and fallbacks between models [not checked].

## Phases

Each is one builder and one reviewer.

1. **The gateway's core, in process** (server only). `request.py`, `bucket.py`, `cache.py`,
   `upstream.py`, `log.py`, `core.py`, the example fixture, `test_gateway.py` and
   `test_gateway_sockets.py` (minus the routes). No route, no page.
2. **Routes, experiments and the fixture** (server only). `routes.py`, `experiments.py`,
   `app.py`, the deletion kind, reset text, the front door's headers and loopback rule,
   the remaining socket tests, `gatewayFixture.json` and its drift test.
3. **The tab, first half** (web). Sections 1, 2, 3, 6 and 9: purpose and diagram,
   settings, one request with its result card and table, the log, the curl disclosure;
   states; glossary entries for the terms these sections use; Vitest; the end-to-end spec
   for these sections.
4. **The tab, second half** (web). Sections 4, 5 and 7: the four experiments' views, the
   bucket chart, the "same" table, the cost table and `gatewayMeasures.ts`; their states;
   the remaining glossary entries; the end-to-end spec extended.

   **As built in phase 4** (28 December 2026; no server change, no route, no environment
   variable). On the page, after Connect (1): 2 purpose, 3 settings, 4 send, **5
   Experiments**, **6 What counts as the same**, 7 the log, **8 Cost**, 9 the terminal.
   *Experiments* (`GatewayExperiments.tsx`): the newest kept record is shown on opening, the
   others listed with Show; a record is read again every 0.7 s only while it runs or stops (review: the running one even
   while another is shown, and a failed read ends the reading),
   and when it ends the overview, log and cache are read again. Each Start says why it is
   disabled (no route, an experiment or an agents run going, local-only not attested, the
   cache off or damaged, no fallback); any other refusal (an agent that sleeps is awake) is
   the server's, shown. Every figure comes from the record's server-made summary. The
   burst's bucket chart is the shared `LineChart` (the level before and after each request
   at its thread's release, as the record holds no time for reaching the bucket; review: the page says
   two released together may reach it in the other order) with a table twin; its parallel reading is the workflows tab's rule
   (working time added up over 1.1 times the span). The time limit's probe reading is said
   as an inference, with no threshold. *What counts as the same* (`GatewaySame.tsx`): the
   pairs are each of this tab's sends beside the one before, from the bodies and replies the
   tab holds (the log keeps no bodies, so a program's requests are not paired). The
   field-level difference is worked out in the browser (`gatewayMeasures.ts` `differences`,
   named as `request.py` `difference` names them, over model, messages, options and
   `think`); "same key" is from the two lines' keys, so a digest change shows as a different
   key with no field differing. **Corrected:** the seed's repeatability compares the
   replies' text, not their SHA-256, because Ollama's reply bytes carry `created_at` and
   durations and never repeat; a pair counts when both went to a model with the same key
   (the cache off). Send gains **Send with no seed**, so the unseeded case can be measured.
   *Cost* (`GatewayCost.tsx`): the whole log is read 200 lines at a time (at most 11 reads)
   and added up in the browser for the whole log, the requests no experiment sent, or one
   experiment's lines. The design's three rows became two (spent, measured; not spent by
   hits, estimated) with a money column, your figure, shown only with both prices and a
   date; the prices live in the tab's memory and a reload forgets them. A hit is costed as
   the latest earlier line with its key that was a miss answered by the model it asked; a
   hit whose miss has left the log is counted and left out. Not built: Ollama's own prompt
   cache count beside the cache experiment's hits (the summary's attempts do not carry
   `prompt_eval_cached_count`; Send's attempts table shows it). **Built later (28 December
   2026, the leftovers builder; not yet reviewed):** the cache experiment's view now has
   "Ollama's own cache, on the requests that reached it (reported by Ollama)": for each
   request of the experiment that reached a model, its log line is read
   (`GET /api/gateway/requests/{id}`, a file) and each attempt's `prompt_eval_cached_count` is
   given beside its `prompt_eval_count` ("not reported" when Ollama sent none; a line that has
   left the log says its counts cannot be read). It is read from the log, not added to the
   summary, so the recorded evidence, whose saved summaries a test remakes with `summarise`,
   is unchanged. A hit in the gateway never reaches Ollama and has no line there. Glossary: **Burst**, and
   **Token pricing** no longer says the lab shows no money figure (nor do the Map's cost
   card and `designing-an-agentic-workload.md`); the Map cards themselves are phase 5's.
5. **Real runs, sources, guide** (needs the owner's Mac, Ollama with both models, and a
   networked session for the sources). Read every outside claim and write
   `gatewaySources.ts` and section 8; the real runs and `gatewayEvidence.json`; the guide
   `docs/concepts/an-ai-gateway.md` in the Guides catalogue, a line in
   `docs/real-world/serving.md`, `docs/CURRENT-STATE.md`, README, the Map cards; the
   ledger rows. If no networked session is allowed, section 8 stays hidden and the ticket
   stays open for it.

   **As built in phase 5** (28 December 2026; no route, no setting, no environment
   variable). *Real runs*: `gateway/evidence.py` has two commands, `record <lab address>
   <journal>` (drives a lab started for it through its own routes; refuses any address but
   loopback and the ports 8321 and 8399; presses Connect, saves the settings before each
   step, starts each experiment and waits, sends to the front door as a program with its
   own caller name, runs the page's curl command with `-o /dev/null`, and reads the load
   average before and after each step) and `build <journal> <evidence>` (copies every
   figure from the routes' answers; `check` refuses a file without the page's shape or one
   naming `/Users/`, `/home/` or `/private/`). It differs from "made from the saved log and
   experiments" in reading them through the routes, so the load and settings of each step go
   with them. Run once, through a lab on port 18651 with a scratch data folder, against
   Ollama 0.40.16 on an Apple M2 Max, 32 GB, with the gateway's defaults (attempt 20 s,
   overall 45 s) and the bucket at 8 for the second burst only: all 16 steps took 27 s, at a
   1-minute load of 74.38 to 76.59. The cache: misses 2,210 ms (1,932 ms of it loading the
   model) and 179 ms, hits 0.2 to 8.3 ms, 1 of 5 requests reaching the model each time;
   one space more a miss (267 ms); curl 8.4 ms for a hit the server took 0.6 ms on; both
   seeded and both unseeded replies the same text (one pair each). The burst of 8: 3
   admitted and 5 refused (0.1 to 33 ms) at 3 permits; 8 admitted at 8, with the calls'
   times added up (13.4 s) over the span (3.1 s) and Ollama's working time (3.0 s) under
   it. Fallback: the 1 s first attempt timed out at 1,013 and 1,017 ms each time (so the
   risk that it answers in time did not happen here), the whole request 2,354 and 2,174 ms,
   and the fallback model reported 837 and 844 ms of loading although the direct call had
   just used it; after the lab's own refusal, about 1.5 ms. The time limit: the attempt
   ended at 3,007.8 ms; the probe took 94.9 ms (Ollama 63.0 ms). Not done: a cold model
   was not forced (the first run happened to find no model loaded; the lab sends no unload),
   so "cold and warm" is the first and second run; each experiment ran once or twice. A
   server test recomputes every saved summary from its lines with `summarise`; a web test
   recomputes every page figure from the summaries; a test keeps the guide's tables equal to
   the file. *The page*: section 6 **Measured on a busy computer** (after Experiments) and
   section 10 **The same idea elsewhere** (before the terminal), both fixed content that
   reads nothing from the lab. *Sources*: 20 quotations from Cloudflare AI Gateway's pages
   (logging, caching, rate limiting, fallbacks, request handling, costs; read in the
   Markdown its documentation serves at `<page>index.md`) and LiteLLM's (caching, budgets,
   fallbacks, timeouts; HTML, text taken out), each found word for word with spacing and
   Markdown marks set aside, read 28 December 2026 with a generic client. LiteLLM's pages
   read gave nothing quoted for the request log; no price is quoted. *Cost (phase 4's
   review)*: a currency field, named in the money column's heading, and a date after
   today on this computer refused with its reason. *Docs*: the guide
   `docs/concepts/an-ai-gateway.md` (index row 29, the Guides catalogue), a paragraph in
   `serving.md`, CURRENT-STATE and README, the glossary's **AI gateway** with a dated
   quotation, the Map's **Response and embedding cache** card now **runs** and a new **AI
   gateway** card (also in `engineering-patterns.md`), `/agents/gateway` among the guides'
   lab screens. The builder left out the code excerpts; **the review** added `gateway_key`
   (`request.py`), `gateway_bucket` (`bucket.py`) and `gateway_handle` (`core.py`, the permit
   and the cache), the guide's See it, Read it and Common misunderstandings sections, and put
   the guide in `test_docs.py`'s concept list; the tab shows no excerpt. The front door's
   answer to the network with no access token is described in the guide (what it can do, and
   that it reaches only the local Ollama with its disk use capped) and left as it is, for the
   owner (decided 28 December 2026: this computer only; see "Routes"). **Review corrections:** the first cache run is labelled "the first of these runs",
   not "of the day" (the build takes labels from the plan); the seed pairs, both matching,
   are said to show nothing about the seed; a hit's and a refusal's times are given as
   ranges measured on these runs.

Order: 1, 2, then 3 and 4 (4 may start once 2 is merged, beside 3, if they agree the
shared `GatewayTab.tsx` outline first), then 5.

## Glossary entries (when each phase ships)

New: **AI gateway (gateway)**; **Exact-match cache** (a cross-reference to "Response
cache", which is updated: the lab now keeps an exact-match response cache, in the
gateway only); **Cache key**; **Cache hit and miss**; **Time to live (TTL)**; **Rate
limit**; **Token bucket** (its permits are not model tokens); **Retry-After (HTTP 429)**;
**Fallback (model fallback)**; **Time limit (deadline, timeout)**, with the attempt and
overall limits; **Burst**; **Request log**; **Semantic cache** only if the page emphasises
it (the existing "Response cache" entry already names it). Existing, linked: Latency,
Prompt caching, Key-value cache, Token pricing, Model digest, HTTP request.

## Decisions for the owner

1. **Where the gateway runs.** (a) In the lab's server, its front door a lab route; (b) its
   own process on its own loopback port. **Recommendation: (a)**: real concurrency, the
   existing host checks, no new port. (b) could follow if you want Ollama's own clients
   pointed at it unchanged.
2. **Where the lesson lives.** (a) A tab in the Agents lab, `/agents/gateway`, "A gateway";
   (b) a lesson in the industry track's fourth course, which is not built; (c) a new
   screen. **Recommendation: (a)**, with a link from `serving.md` and, when the track
   exists, from its serving chapter: the Connect panel, the models and the busy rule are
   there, and it is what the actor and MCP lessons did.
3. **The cache across a restart.** (a) On disk, kept; (b) in memory, emptied at restart.
   **Recommendation: (a)**: the person can read the files, storage counts them, and the
   deletion kind removes them; (b) is simpler and needs no deletion kind.
4. **Caching requests with no seed.** (a) Cache every 200 reply, and say what a hit may
   get wrong; (b) cache only requests with a `seed` (and say that unseeded ones always go
   to the model). **Recommendation: (a)**, because that is what makes the lesson's point
   about caches, with the measured repeatability shown beside it; choose (b) if you would
   rather the lab's gateway never return a reply the model might not have given.
5. **Do hits use a permit?** (a) Yes: the limit is checked first; (b) no: the cache is
   checked first. **Recommendation: (a)**, simpler to explain; the page states the order
   and that gateways differ.
6. **When the bucket is empty.** (a) Refuse at once with 429 and Retry-After; (b) also offer
   "wait up to N seconds for a permit". **Recommendation: (a)** first; (b) is a small
   addition after the real runs if you want the queue's latency shown too.
7. **The typed price.** (a) Kept in the browser tab only; (b) saved with the gateway's
   settings. **Recommendation: (a)**, matching the industry track's "the lab ships no
   price" and its typed figure.
8. **Which outside gateways to quote.** (a) Cloudflare AI Gateway only; (b) Cloudflare and
   one open-source proxy (LiteLLM); (c) none, the pattern only. **Recommendation: (b)**,
   so the page separates the general pattern from one provider, as the epic asks. Needs a
   networked session in the last phase.
9. **The lab's other model calls.** (a) Leave them calling Ollama directly; (b) later, an
   option to send the Agents lab's calls through the gateway. **Recommendation: (a)** now;
   (b) is a separate ticket, since it would change recorded runs' timings.
10. **Small numbers.** Bucket 3 permits, one per 10 s; cache 64 entries, 10 minutes; attempt
    20 s, overall 45 s (at most 180 s); log 2,000 lines, bytes for the newest 200; 16
    callers; 8 in flight; burst 8. **Recommendation: accept as starting values**, chosen so
    the default burst shows both outcomes and every request stays inside the 4-minute
    agents limit you kept.

## What could not be established

- Every statement about Cloudflare's AI Gateway or any other product: no page was opened.
- Whether Ollama repeats a reply exactly for the same seed and options on this computer.
- What `OLLAMA_NUM_PARALLEL` is on the owner's Mac now, and so whether admitted burst
  requests queue; only the one-slot reading of 0.40.16 is recorded.
- Whether loading `qwen3:0.6b` unloads `qwen3:1.7b` on the owner's Mac.
- Whether Ollama stops generating when the gateway closes a timed-out connection (as
  opposed to the waiting process dying, which was measured once).
- How long a miss, a hit, a burst and a fallback take here: nothing was run.
