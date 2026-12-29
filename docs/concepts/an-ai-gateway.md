# An AI gateway: a cache, a rate limit, a fallback and time limits in front of the model

A small company has three programs that call a language model: a help page on its
website, a tool its support staff use, and a nightly script that writes summaries. Each
was written by a different person and each calls the model directly. Then, in one month,
the help page is asked the same question hundreds of times a day and every answer is paid
for and waited for; a bug sends the nightly script's request in a loop and spends the
quota, so the help page is refused; the model is slow one afternoon and the help page
hangs, because nothing says how long to wait; and nobody can say which program spent the
money, because nothing kept a record.

The usual answer is to send every model call through one place in front of the models: an
AI gateway. It keeps a request log; answers a request it has seen before from a kept copy;
refuses a caller that asks too often; gives each request a time limit; and when a model
fails or is too slow, tries another. This guide is for anyone who wants to see that shape
built small and measured. It goes with **Agents lab → A gateway** (`/agents/gateway`).
Everything below about the lab says what its code does
(`server/modellab/agents/gateway/`); the results are real runs on the owner's Mac on
28 December 2026, copied from the file the page shows them from,
`web/src/features/agents/gatewayEvidence.json`.

## The idea

```mermaid
flowchart LR
  accTitle: A gateway in front of the local models
  accDescr: Three callers send their requests to the gateway instead of the model. The gateway checks the request, writes its line in the request log, takes a permit from the caller's bucket, looks the request up in its cache, and only on a miss sends it to the first model with a time limit, then to the fallback model if the first fails. A hit is answered from the cache without asking any model.
  A[Help page] --> G
  B[Support tool] --> G
  C[Nightly script] --> G
  G[Gateway: check, log, permit, cache] -- "hit: the kept reply" --> R[Reply]
  G -- "miss" --> M1[First model, with a time limit]
  M1 -- "timed out or failed" --> M2[Fallback model]
  M1 --> R
  M2 --> R
```

The lab's gateway is code in the lab's own server, in front of the Ollama on this
computer. Every request on the page, and every request a program sends to its front door,
`POST /api/gateway/chat`, goes through the same function. The lab's other screens call
Ollama directly; only requests sent to the gateway go through it.

1. **Check.** The body must be an Ollama chat request the gateway understands: at most 32
   messages, known options only, `stream` false or left out. A field it does not know is
   refused (422), not ignored, so nothing that changes the reply can be left out of the
   key by accident.
2. **Key.** The cache key is SHA-256 of the model, its digest as Connect last read it, the
   messages, the options and `think`, written in one fixed form. The caller and the time
   are not in it. One space more is another key.
3. **Permit.** Each caller has a bucket of permits: 3 by default, one more every 10 s.
   Every request takes one before the cache is looked at, so a hit counts too. With none
   left the answer is 429 at once, with `Retry-After` in whole seconds. The bucket holds
   permits, not tokens: in this lab a token is always a model's token.
4. **Cache.** An exact-match cache on disk, at most 64 replies, each kept for its time to
   live (10 minutes by default). A hit returns the kept reply's bytes and asks no model.
5. **Attempts.** On a miss the gateway sends the request to the first model with an attempt
   limit (20 s by default) inside an overall limit (45 s). The gateway asks Ollama for the
   reply in one piece, so nothing arrives before it is finished, and the limit covers the
   whole reply; a watchdog closes the connection when the time is up.
6. **Fallback.** If the first attempt timed out, Ollama was not answering, or it answered
   with a server error, the gateway tries the fallback model with what is left of the
   overall limit. A request that was itself wrong (too long for the context, for example)
   is not sent again.
7. **Log.** One line per request in `agents/gateway/log.jsonl`, whatever happened to it:
   the caller, the models and digests, the key, the outcome, the times and Ollama's
   counts, never the message or the reply. The exact bytes of each attempt are kept apart
   for the newest 200 requests.

## What the real runs measured

These are runs of every experiment on the page and of the front door, made by
`python -m modellab.agents.gateway.evidence` through a copy of the lab started for them
with its own port and data folder, against Ollama 0.40.16 on an Apple M2 Max, 32 GB,
macOS 15.6.1, with `qwen3:1.7b` first and `qwen3:0.6b` as the fallback, and the gateway's
default settings unless a row says otherwise. **The machine was busy**: other work was
running on it all through, and its 1-minute load average, read before and after every
step, was between 74.38 and 76.59. Every time below is of a busy machine, not a best case.
The system updates that reading every few seconds, so steps close together share one.

### The cache

| Run | Miss, ms | Model loading in the miss, ms | Each hit, ms | Reached the model | Load (1 min) |
| --- | --- | --- | --- | --- | --- |
| Cache: one miss, then four hits (the first of these runs) | 2,210.2 | 1,932.4 | 0.3, 8.3, 0.3, 0.2 | 1 of 5 | 76.43 to 75.03 |
| Cache: one miss, then four hits (run again straight after) | 179.2 | 1.1 | 0.5, 0.7, 0.6, 0.5 | 1 of 5 | 75.03 |

The model-loading column is Ollama's own figure, part of the miss's time: the first miss
loaded `qwen3:1.7b` into memory, the second found it loaded, so "first run" and "second
run" here are a miss with the model loading and one without. A hit skipped the model: on
these two runs the eight hits took 0.2 to 8.3 ms in the lab's server. It also returned the
first reply again, whatever the model might have written the second time. The cache experiment
removes its own kept reply first, so each run starts with a miss.

Straight after, requests were sent to the front door as a program sends them:

| Request | Cache | Gateway's time, ms | Load (1 min) |
| --- | --- | --- | --- |
| The worked example sent again from a program, straight after the cache runs | hit | 1.2 | 75.03 |
| The same question with one space added at the end | miss | 267.0 | 75.03 |
| The curl command the page shows, run from a terminal | hit | 0.6 | 75.03 |
| Seed 1, the cache skipped: first of a pair | skip | 261.8 | 75.03 |
| Seed 1, the cache skipped: second of the pair | skip | 328.8 | 75.03 |
| No seed, the cache skipped: first of a pair | skip | 200.8 | 75.03 |
| No seed, the cache skipped: second of the pair | skip | 204.8 | 75.03 |

A different caller shares the cache, because the caller is not in the key; one space made
a miss. curl measured 8.4 ms in all for its hit, against 0.6 ms in the server: the rest is
the connection and the reply's journey. Both seeded replies had the same text, and so did
both unseeded ones. That is one pair each, of a one-sentence reply, on this machine and
this Ollama. Because the pair with no seed matched as well, this check shows nothing about
what the seed did: it does not show that a seed makes a reply repeat, nor that a model
with no seed always repeats itself.

### A burst

Eight different questions released together from one caller, the cache skipped:

| Bucket | Admitted | Refused (429) | Reached the model | First call sent to last reply, ms | Calls' times added up, ms | Ollama's working time added up, ms | Load (1 min) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3 permits | 3 | 5 | 3 | 1,046.6 | 1,865.1 | 965.7 | 75.03 to 76.55 |
| 8 permits | 8 | 0 | 8 | 3,142.8 | 13,402.2 | 3,025.6 | 76.55 |

With the default bucket the limit kept five of the eight requests away from the model:
each was refused without waiting for a permit, in 0.1 to 33.0 ms in the lab's server on
this run. With eight permits all eight reached the model. The calls'
times added up are more than the time from the first call to the last reply, so calls were
in flight at the same time; Ollama's own working time added up is less than that span, so
much of each call's time was spent outside Ollama's work on it, which includes any waiting
in its queue. The lab does not know how many requests this Ollama works on at once.

### Fallback

The worked example sent straight to the fallback model first, then through the route
with the first attempt made to fail:

| Run | Straight to the fallback, ms | First attempt | Through the fallback in all, ms | Fallback model's loading, ms | Reached the model | Load (1 min) |
| --- | --- | --- | --- | --- | --- | --- |
| Fallback: the first attempt given 1 s | 1,564.2 | timed out at 1,013.3 | 2,354.4 | 837.2 | 3 | 76.55 to 76.59 |
| Fallback: the first attempt given 1 s, again | 905.8 | timed out at 1,017.1 | 2,173.7 | 844.4 | 3 | 76.59 to 75.98 |
| Fallback: the first attempt refused by the lab itself | 888.9 | refused by the lab | 794.6 | 1.4 | 2 | 75.98 |
| Fallback: the first attempt refused by the lab itself, again | 823.1 | refused by the lab | 950.4 | 1.6 | 2 | 75.98 to 74.38 |

A fallback after a timed-out attempt cost the second given to that attempt, then the
fallback model's whole answer. In both of those runs Ollama reported loading the
fallback model again, although the call straight to it a moment before had used it; after
the lab's own refusal, which sent nothing to the first model, it reported about a
millisecond. Ollama decides which models stay in memory and the lab does not ask it, so
these runs do not show why. The lab's own refusal is not a real failure: it measures the
fallback's cost without waiting for a timeout. A timed-out attempt reports no tokens, so
what it spent is not known. Every answer in the four fallback runs passed the code check
(the number 24).

### A time limit

A long answer (up to 512 tokens) was given 3 s with no fallback: the attempt ended at
3,007.8 ms and the gateway answered 504. A one-token request to the same model straight
after took 94.9 ms in all, of which Ollama's own time was 63.0 ms. Ollama does not report
whether it stopped writing the long answer when the gateway closed the connection; the
probe's time is all this shows.

### What was not measured

The same runs on a quiet machine; more than one or two runs of each; the browser's own
time; and any hosted gateway or provider. These are one machine's figures on one day.

## Cost, shown honestly

Ollama on this computer charges nothing per request. What a request costs here is the
computer's time; what it would cost on a hosted model is its tokens times that provider's
price. The tab's **Cost** section adds up Ollama's own counts (measured), works out what
the hits did not spend from the miss that kept each reply (estimated: it assumes a repeat
would have cost what the first did), and shows money only from a price you type, with its
currency as your price list writes it and the date you read it. A date after today is
refused, the lab converts no currency, and the price is kept in the tab only.

## The same idea elsewhere

The tab's section **The same idea elsewhere** puts each idea beside the words of two real
gateways' documentation, read on 28 December 2026: Cloudflare's AI Gateway, a hosted
service, and LiteLLM's proxy, an open-source program. For example, Cloudflare's caching
page says "This means caching is based on exact match of the entire request."
(<https://developers.cloudflare.com/ai-gateway/features/caching/>), and LiteLLM's says
"Exact-match caches (redis, s3, gcs, local) key on a hash of the whole request, so any
change to the conversation is a miss." (<https://docs.litellm.ai/docs/proxy/caching>).
One difference the quotations show: Cloudflare's request handling page says "The timeout
is based on when the first part of the response comes back."
(<https://developers.cloudflare.com/ai-gateway/configuration/request-handling/>), while
this lab's time limit covers the whole reply. Every quotation on the page was found word
for word on its page; what either product does beyond them was not checked.

## Who can reach the front door

This computer only, by the owner's choice (28 December 2026). Every gateway route refuses
a request from another computer with 403 and the code `gateway_this_computer_only`: the
front door, the overview and settings, the log and the kept bytes, the cache, the
experiments and the deletion of the gateway's records. That holds whether or not the lab
listens on the network (`MODELLAB_NETWORK=1`), whatever address it is bound to and whatever
hosts it allows, and whether or not the request carries the access token (where the lab
asks for the token and the request has none, it gets the lab's usual sign-in refusal first,
as on any other route). The lab tells
this computer apart by the connection's own address (a loopback address such as
`127.0.0.1` or `::1`), not by any header the sender sets. Deleting the lab's data in
Settings deletes the gateway's records too, so it is refused to another computer in the same
way. The rest of the lab is reachable from the network exactly as before.

Two things follow. On a lab that listens on the network, a browser on another computer,
the owner's own included, sees the **A gateway** tab refused while the other tabs work.
And in a container ([Docker](../docker.md)), a loopback address is the container's own, so
a program inside the same container reaches the gateway; a request from outside it that the
lab sees arrive from the container network's address is refused, and the refusal says so (not tried in a container). The host and origin checks still stop a web
page on another site from sending to it from this computer.

Programs on this computer can still name themselves caller `page` and so spend the page's
permits, or give themselves a new caller name and so a full bucket. What any caller cannot
do follows from the code too. The gateway sends only to the
Ollama this lab is set to, which must be a loopback address on this computer, and only to
the models named in its settings (the settings check a name's form, not that Connect listed
it, so whoever can change them can name any model that Ollama has); it connects to nothing
else and spends no money, only this computer's time. At most 8
requests are with Ollama at once, and a request may take at most 180 s. What it can make
the gateway keep on disk is bounded: the log at 2,000 lines of at most 16 KiB each, the
kept bytes at 64 MiB for the newest 200 requests, the cache at 64 replies of at most
256 KiB, and 50 experiment records of at most 64 KiB, so about 115 MiB in all. Lines kept
from before this rule may still say `from: network`; new lines all say `from: this
computer`.

## See it

Open **Agents lab → A gateway**, press **Connect**, choose the models and save the
settings. Press **Send through the gateway**, then **Send the same again** and **Send with
one space added**, and watch the result card and the log. Start **Cache: one miss, then
hits**, then **A burst**. Copy the curl command from **Try it from a terminal** and run it
twice. See the [glossary](../glossary.md) for the terms, and
[Serving](../real-world/serving.md) for where a gateway sits when a model is served.

## Read it

- [`server/modellab/agents/gateway/request.py`](../../server/modellab/agents/gateway/request.py), excerpt `gateway_key`: the cache key, the SHA-256 of everything that can change the reply, written in one fixed form.
- [`server/modellab/agents/gateway/bucket.py`](../../server/modellab/agents/gateway/bucket.py), excerpt `gateway_bucket`: a caller's bucket of permits, refilled with time, and the whole seconds a refused caller is told to wait.
- [`server/modellab/agents/gateway/core.py`](../../server/modellab/agents/gateway/core.py), excerpt `gateway_handle`: one request takes a permit, then is answered from the cache or goes on to the models.

## Common misunderstandings

- **"A cache hit is free."** It skipped the model, but it took a permit, and it returned the
  first reply again, whatever the model might have written the second time.
- **"Two questions that mean the same are one cache entry."** This is an exact-match cache:
  one space more is another key, and nothing matches by meaning.
- **"A rate limit's tokens are the model's tokens."** The bucket here holds permits, one
  per request, whatever its length.
- **"A fallback costs only the second model's answer."** In these runs a fallback after a
  timed-out attempt also cost the second that attempt was given.
- **"A time limit stops the model."** It ends the gateway's wait and closes the connection.
  Ollama does not report whether it stopped writing; the probe after it is all the lab
  shows.
