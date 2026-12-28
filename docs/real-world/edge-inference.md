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

For a Small GPT (4 layers, 128 wide, context 128) with a vocabulary of 58 tokens, the
lab's own code (`worked_out_bytes` in
[variants.py](../../server/modellab/edge/variants.py)) works out 817,152 parameters and
these numbers of bytes. A saved file adds its header.

| Variant | Rule | Bytes of numbers, worked out |
| ---: | --- | ---: |
| 32-bit | 4 × 817,152 | 3,268,608 |
| F16 or BF16 | 2 × 817,152 | 1,634,304 |
| 8-bit storage | each matrix: rows × columns, plus 5 bytes a row; 1-D tensors at 4 bytes | 861,858 |
| 4-bit storage | each matrix: rows × half the columns rounded up, plus 5 bytes a row; 1-D tensors at 4 bytes | 456,738 |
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

The 8-bit compute variant uses `torch.ao.quantization`, which PyTorch is moving elsewhere.
Its documentation says: "please migrate to use torchao eager mode quantize_ API instead"
and "We plan to delete torch.ao.quantization in 2.10 if there are no blockers, or in the
earliest PyTorch version until all the blockers are cleared."
([PyTorch, Quantization](https://docs.pytorch.org/docs/2.16/quantization.html)). The lab's
locked environment has PyTorch 2.15.0, where it is still present, and no `torchao`; the
screen labels the variant deprecated. Where PyTorch has no engine for 8-bit matrix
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
