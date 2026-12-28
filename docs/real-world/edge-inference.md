# Running a model close to the person

A small team is adding "suggest the rest of the sentence" to a notes app that works
offline. They have one small model and three questions. Where should it run: on the
person's own device, on a server in a city near them, or in one large data centre far
away? How long will the person wait for the first suggestion, and how much longer when
the app has been quiet? Can they store the model in fewer bits without worse
suggestions?

Running a model close to the people using it is
[edge inference](../glossary.md#edge-inference-edge-location-running-a-model-close-to-the-person).
This chapter follows the team's questions on a GPT you trained, with the lab's
**Speed, size and quality** screen. It says plainly which parts of the person's wait one
computer can measure and which it cannot.

Every figure about your model comes from a bench you run, on your computer. A table
labelled **worked out** was computed by the lab's code from the model's shapes before
anything ran. Statements about other products are quotations from their own pages, with
the address and the date they were read; nothing else here describes another product.

## Where the wait comes from

```mermaid
flowchart LR
  accTitle: The parts of one person's wait for a first word
  accDescr: The request travels over the network to the machine. If the model is not in memory the machine starts it. The machine makes the first token, then the later tokens. The reply travels back over the network. Only the machine's own parts are measured on one computer.
  A[The person asks] --> B[Network to the machine]
  B --> C{Model in memory}
  C -->|No| D[Cold start]
  C -->|Yes| E[First token]
  D --> E
  E --> F[Later tokens]
  F --> G[Network back to the person]
```

The person's wait has parts that belong to the network and parts that belong to the
machine. Moving the model closer shortens the network parts. It does not change the
machine's own work, and a machine close to a few people sits idle more often, so a
[cold start](../glossary.md#cold-start) happens more often. That is reasoning, not a
measurement: the lab runs on one computer and has no network between you and another
place to time.

| | On the device | A nearby data centre | One central region |
| --- | --- | --- | --- |
| Network round trip | None | Short (not measured here) | Longer (not measured here) |
| How big the model can be | What the device holds | What that location's machines hold | The largest of the three |
| How often a copy sits idle | Only when the person stops | Often, if few people are near it | Least often |
| Measured in the lab | This computer stands in for it | Only the machine's own work | Only the machine's own work |

The table is reasoning, not measured, as the screen labels it.

### What platforms say about themselves

These are each platform's own words, read on 28 December 2026. The lab did not run or
measure any of them.

- Cloudflare describes where its Workers run: "a growing global network of thousands of
  machines distributed across hundreds of locations"
  ([How Workers works](https://developers.cloudflare.com/workers/reference/how-workers-works/)).
  Of its Workers AI product it says: "Run machine learning models, powered by serverless
  GPUs, on Cloudflare's global network."
  ([Workers AI](https://developers.cloudflare.com/workers-ai/)).
- The same Workers page says how it avoids one kind of cold start: "Instead of creating a
  virtual machine for each function, an isolate is created within an existing
  environment. This model eliminates the cold starts of the virtual machine model." An
  [isolate](../glossary.md#isolate-v8-isolate) starts differently from the lab's Python
  processes, so the lab's cold start says nothing about it.
- On the device, PyTorch's documentation describes ExecuTorch as "an end-to-end solution
  for enabling on-device inference capabilities across mobile and edge devices including
  wearables, embedded devices and microcontrollers"
  ([ExecuTorch overview](https://docs.pytorch.org/executorch/stable/intro-overview.html)).
  The lab does not use ExecuTorch and has measured no phone or other device.

## Choose a model and see the files before anything runs

**Try in this lab.** Open [Speed, size and quality](http://127.0.0.1:8321/edge). Choose a
saved GPT run (the newest is chosen first) and a saved step. Before you press **Start the
bench**, the screen shows each
[variant](../glossary.md#variant-number-format-variant) the bench will write, what it
stores, what it computes in, and its size worked out from the shapes.

The bench makes up to six variants of the one saved step:

| Variant | Stores | Computes in |
| --- | --- | --- |
| 32-bit (as trained) | 32-bit floats | 32-bit floats |
| 16-bit (F16) | 16-bit floats | 16-bit floats |
| 16-bit brain float ([BF16](../glossary.md#bf16-bfloat16-brain-float)) | 16-bit brain floats | 16-bit brain floats |
| 8-bit storage | 8-bit codes with a scale and zero point a row | 32-bit floats |
| 4-bit storage | 4-bit codes, two a byte, with a scale and zero point a row | 32-bit floats |
| 8-bit compute | PyTorch's packed 8-bit weights | 8-bit matrix products |

For a Small GPT (4 layers, 128 wide, context 128) with the 57 tokens the character
tokeniser made of the built-in sample on 28 December 2026, the lab's own code
(`worked_out_bytes` in [variants.py](../../server/modellab/edge/variants.py)) works out
817,024 parameters and these numbers of bytes. A saved file adds its header: the files
of the Small GPT recorded below are these sizes plus a few thousand bytes.

| Variant | Rule | Bytes of numbers, worked out |
| ---: | --- | ---: |
| 32-bit | 4 × 817,024 | 3,268,096 |
| F16 or BF16 | 2 × 817,024 | 1,634,048 |
| 8-bit storage | each matrix: rows × columns, plus 5 bytes a row; 1-D tensors at 4 bytes | 861,725 |
| 4-bit storage | each matrix: rows × half the columns rounded up, plus 5 bytes a row; 1-D tensors at 4 bytes | 456,669 |
| 8-bit compute | PyTorch's own packed format | measured only |

The run's own saved file is larger than the 32-bit variant when it is a
[full checkpoint](../glossary.md#full-checkpoint): it also holds the optimiser's two
averages, so it is about three times the weights. What you would ship is the weights.

The 16-bit files are [safetensors](../glossary.md#safetensors) files, whose header names
each tensor's number type; the format's own description gives the header as "a dict like
`{"TENSOR_NAME": {"dtype": "F16", "shape": [1, 16, 256], "data_offsets": [BEGIN, END]}, "NEXT_TENSOR_NAME": {...}, ...}`"
([safetensors README](https://github.com/huggingface/safetensors)).

## Smaller on disk is not the same as smaller while running

The lab's teaching quantiser stores 8-bit or 4-bit codes, but turns them back into 32-bit
numbers before the model runs. That is
[storage-only quantisation](../glossary.md#storage-only-quantisation-compute-quantisation):
the file is smaller and the model's work is the same. PyTorch's
[dynamic quantisation](../glossary.md#dynamic-quantisation-quantisation-q8-per-channel-quantisation)
keeps the linear layers' weights in 8 bits and does those matrix products in 8 bits: compute
quantisation. The bench measures both on the same model, so you can see whether fewer bits
changed the speed on your processor rather than assume it.

The 8-bit compute variant uses `torch.ao.quantization`. PyTorch's Quantization page for
version 2.16 (its own date: last updated 28 October 2026; read 28 December 2026) says of
it: "please migrate to use torchao eager mode quantize_ API instead" and "We plan to
delete torch.ao.quantization in 2.10 if there are no blockers, or in the earliest PyTorch
version until all the blockers are cleared."
([PyTorch, Quantization](https://docs.pytorch.org/docs/2.16/quantization.html)). The lab's
locked environment has PyTorch 2.15.0, where `torch.ao.quantization` is still present, and
no `torchao`. The screen labels the variant deprecated and shows the warning PyTorch
itself gave when the bench made it. Where PyTorch has no engine for 8-bit matrix
products, the variant says so instead of a blank.

## Read the cold-start ladder

Each variant is timed in new processes. The ladder has three rungs:

- **New process**: from just before the process starts to it saying it is ready, on the
  lab's clock. This is mostly Python, PyTorch and the lab's code importing.
- **Loaded process**: a process that has imported everything builds the model from the
  file's bytes and makes a first token. The screen shows it as that measured build and
  first token plus the measured time to read the file, labelled as a sum of two
  measurements.
- **Warm**: the first token and later tokens from a model already built and already used.

The bars are drawn to one scale, so you can see which rung dominates. After the first
bench a file is usually read from the operating system's
[page cache](../glossary.md#page-cache), which the lab cannot empty, so the file read can
understate a first read from disk. The screen says so.

Then **Speed and memory by variant** gives, for each variant, the
[time to first token](../glossary.md#time-to-first-token-ttft) and later tokens a second
when warm, both cold-start rungs and the peak
[resident memory](../glossary.md#resident-memory-resident-set-size-rss). The median and
range of every figure are worked out in the page from the raw repetitions the bench saved.

Timings move with whatever else the computer is doing. Every bench records the
[load average](../glossary.md#load-average) before and after, and whether a training run
or the knowledge-base lab was running; read them beside the times.

## Check the quality of each variant

**Quality by variant** compares each variant with the 32-bit model on the same held-back
windows of the run's own text:

- [Held-back loss](../glossary.md#held-back-loss), with the 32-bit figure checked against
  the loss the run itself recorded at that step, where it recorded one.
- [Top-token agreement](../glossary.md#top-token-agreement): the share of positions where
  the variant's most likely next token is the 32-bit model's.
- The largest score difference at any position.
- A [greedy](../glossary.md#greedy) reply of 64 tokens from the same prompt, with the first
  token that differs outlined and named.

A difference in the fourth decimal place of one small model's loss is one measurement.
The replies and the agreement show what such a difference does to the text.

With two or three runs on the same dataset and tokeniser, **Size against quality** sets
their parameters, file sizes and held-back loss side by side on shared windows at the
shortest context of the chosen runs. Only the chosen run is timed.

## What one computer cannot show

**Near or far** lists each part of the person's wait with how the lab knows it:

| Part of the wait | In the lab |
| --- | --- |
| The model's own work | Measured on this computer |
| A cold start, if the copy was idle | Measured on this computer, with this lab's Python and PyTorch |
| The lab's own HTTP and the browser | One Chat reply timed in the browser and on the server, over `127.0.0.1` |
| The network between the person and the machine | Your own figure, if you type one; kept in the browser tab |
| Waiting behind other people's requests | Not measured: the bench runs one request at a time |
| A phone's or another device's processor | Not measured |
| A platform's own start | Not measured |

If you type a [round-trip time](../glossary.md#round-trip-time-network-round-trip) and
say how you measured it, the page adds it to this computer's measured first token and
labels the sum as worked out from your figure. The figure is never sent to the server.

## An Ollama model for reference

**Time one reply in Ollama** sends one reply to a model the local Ollama already has,
only when you press it, and shows the times and sizes Ollama reports, labelled as Ollama
reported them. It shows no quality figure: a model with another tokeniser, trained on
other text, has a loss that means nothing beside your GPT's.

Whether the model was already in memory changes its load time. Ollama's documentation
says: "By default models are kept in memory for 5 minutes before being unloaded." Its
`keep_alive` field can be set to "'0' which will unload the model immediately after
generating a response" ([Ollama FAQ](https://docs.ollama.com/faq)). The lab never sends
`keep_alive` and never unloads a model, because other programs share the same Ollama; it
reports whether Ollama listed the model as loaded before the reply, beside Ollama's own
`load_duration`.

## Recorded on the owner's Mac, 28 December 2026

Once you have a bench of your own, the screen follows the worked example on it in
**The worked example, on your bench**: the same stages (the run's parameters, each
variant's file, the ladder, speed and quality figures) beside the recorded bench timed on
the same device, each read or worked out from the two saved benches, with every setting
in which the two were not measured alike said with what it changes (another shape,
device, thread count, number of repetitions, PyTorch or computer), and the load each was
taken under. A bench does not record which text its run learned from, so the losses are
the same kind of figure, not a loss on the same text.

With no bench of your own, the screen opens two benches recorded on the owner's Mac
(macOS on Apple silicon, 12 processor cores, Python 3.15.2, PyTorch 2.15.0) through the
lab's own routes by
[record_edge_evidence.py](../../scripts/record_edge_evidence.py): a Small GPT (817,024
parameters, vocabulary 57 tokens), a Tiny GPT and a Medium GPT, each trained for 500
updates with the Train screen's defaults on the built-in sample with the character
tokeniser, then benched at one thread with the lab's own settings (3 new processes and 5
warm replies a variant): the Small GPT on the CPU with the Tiny and Medium GPTs beside it
for the size comparison, and the Small GPT alone on MPS. The figures are in
[edgeEvidence.json](../../web/src/features/edge/edgeEvidence.json). It was recorded a second time
later that day, after the lab's bound on the 32-bit loss changed (below); the sizes,
losses and agreement of the Tiny and Small GPTs came out as in the first record, and the times
did not.

**The machine was busy.** Other programs were running, and the one-minute load average
stayed between 41.32 and 43.96 during the CPU bench and between 37.79 and 42.58 during the
MPS bench, on 12 cores. Every time below was taken under that load; none is this Mac's
best, and the record does not say how much faster a quiet machine would be. Sizes, losses
and agreement do not depend on the load. Read the speed figures as one busy hour's,
not as a ranking of the variants: on this record 32-bit made more later tokens a second
than 16-bit (F16), the other way round from the first record that day. In that first record
(the CPU bench at a load of 51.18 to 65.48), 32-bit made a median of 768 later tokens a
second (163 to 1,709 over 15 warm replies) and F16 1,472 (139 to 1,752); in this one, 32-bit
made 1,465 (498 to 1,544) and F16 1,213 (305 to 1,528). Each variant's replies spread over
most of the other's range both times. So one busy run does not say which variant is faster.

Measured on the CPU, from the saved bench (medians of the raw rows, as the screen works
them out):

| Variant | File | Held-back loss | Top-token agreement | Greedy reply against 32-bit |
| --- | ---: | ---: | ---: | --- |
| 32-bit | 3,272,736 bytes | 1.98411 | 1 | the reference |
| F16 | 1,638,648 bytes | 1.98413 | 0.998645 | the same |
| BF16 | 1,638,704 bytes | 1.98414 | 0.98855 | the same |
| 8-bit storage | 869,629 bytes | 1.98423 | 0.993872 | the same |
| 4-bit storage | 464,557 bytes | 2.00079 | 0.885376 | first differs at token 19 (from 0) |
| 8-bit compute | 946,139 bytes | 1.98512 | 0.97644 | the same |

For the 32-bit variant on the CPU, a start from nothing was mostly the new process: a
median of 2,155 ms (1,438 to 2,379 over 3 processes) from just before the process started
to it saying it was ready, which is Python, PyTorch and the lab's code importing, against
37.4 ms to build the model and make the first token in it, and 1.17 ms for a warm first
token. The later tokens are the 63 after the first of each 64-token warm reply, timed on
the process's own wall clock: a median of 1,465 a second, from 498 to 1,544 over the 15
warm replies. On MPS the new process took a median of 1,242 ms, building and the first
token 296 ms, a warm first token 12.4 ms, and the later tokens a median of 62 a second (30
to 72 over 15 replies). For this 817,024-parameter model, at one CPU thread, on this busy
machine that day, the graphics processor was slower; one bench of one small model
says nothing about larger models or a quiet machine. The 8-bit compute variant was not
timed on MPS, since PyTorch's dynamic 8-bit layers run on the CPU only.

The 32-bit held-back loss, 1.98411, differs from the run's own recorded validation loss
by 1.2e-8. The run trained at 6 threads (the lab's default on this Mac, half its cores)
and the bench measures at 1, which adds the same numbers in another order. The loss is the
mean of 20 batch losses, each a 32-bit float: 1.2e-8 is two of them one rounding step
apart. The bench allows one or two rounding steps on every batch (2.4e-7 at this loss),
and the recorded example was made under that bound and shows it (2.4e-7). That is about 20
times the largest difference measured between thread counts, and small enough to find a
fault such as one weight of the model set to 0 in an MLP layer. A smaller fault, such as one weight of an attention layer
set to 0, can move the loss by less and would not be found.

After 500 updates the three runs' losses on the same shared windows were the Tiny GPT's,
1.86863 (107,840 parameters, a 433,800-byte 32-bit file), the Small GPT's, 1.97256
(817,024 parameters, a 3,272,736-byte 32-bit file), and the Medium GPT's, 2.19146
(6,085,152 parameters, a 24,347,512-byte 32-bit file). After the same number of updates at
these settings each larger model's loss was higher, so a larger file did not buy a lower
loss here. What these runs were matters: each learned from the same 17,802 training tokens
of the built-in sample (one token a character), with 1,977 held back, and a larger preset
reads longer windows, so in its 500 updates the Tiny GPT went over the training text about
58 times, the Small GPT about 115 and the Medium GPT about 230. The Medium GPT's training
loss at its last evaluation was 0.794 against a validation loss of 2.518 (the Tiny GPT's
1.785 against 1.885, the Small GPT's 1.794 against 1.984): it fitted the text it trained on
far more closely than text it had not seen. That is these three short runs on one small
sample, and says nothing about larger models in general.

One reply from `qwen3:0.6b` in the local Ollama, timed straight after the benches (load 73.69
before, 73.69 after), reported a load time of 2.25 s (Ollama did not list it as loaded
before the reply), 64 tokens in 0.852 s, `parameter_size` 751.63M and
`quantization_level` Q4_K_M. Those are Ollama's own figures for one reply from another
model, about 900 times the Small GPT's parameters, run by another program in another
number format. They are not a speed comparison with the GPT's figures above, and there is
no quality comparison.

## Sources

Read on 28 December 2026 with a plain request that sent nothing about this lab or its
owner. The quotations above are copied word for word from these pages; the lab and its
tests read only the list in
[edgeSources.json](../../web/src/features/edge/edgeSources.json), which names the saved
copy each was checked against.

- Cloudflare, [How Workers works](https://developers.cloudflare.com/workers/reference/how-workers-works/)
- Cloudflare, [Workers AI](https://developers.cloudflare.com/workers-ai/)
- PyTorch, [ExecuTorch overview](https://docs.pytorch.org/executorch/stable/intro-overview.html)
- PyTorch, [Quantization](https://docs.pytorch.org/docs/2.16/quantization.html)
- Hugging Face, [safetensors README](https://github.com/huggingface/safetensors)
- Ollama, [FAQ](https://docs.ollama.com/faq)

The [glossary](../glossary.md) explains unfamiliar terms. The design, with every
measurement behind the lesson's limits, is in the repository's design notes.
