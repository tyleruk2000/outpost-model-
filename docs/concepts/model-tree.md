# The model tree: fine-tune, adapter, merge and quantisation, made by hand

On the Hugging Face Hub, a model's page has a box called **Model tree**. It shows the
base model the model came from and the models made from it, sorted into four kinds:
fine-tunes, adapters, merges and quantisations. The Hub builds it from the
`base_model` field each model card declares, and works out the relation (`"adapter",
"merge", "quantized", "finetune"`) or reads it from `base_model_relation`
([model cards, "Specifying a base model"](https://huggingface.co/docs/hub/model-cards),
read 6 December 2026).

Those four words name four quite different operations on a model's numbers. The
**Model tree** screen makes one of each from a GPT you trained, saves each as a file,
and measures it. This guide says what each one is, what the lab does, and what was
measured here.

## What you need

A finished fine-tune made with **Fine-tune a saved GPT** on Train
([fine-tune a saved model](../fine-tune-your-model.md)). That run already holds two
models: its step 0 is the parent's exact weights (the **base**), and its last save is
the **full fine-tune**. Its new dataset's training split trains the adapter, and its
held-back (validation) split measures every model. Nothing is downloaded.

```mermaid
flowchart TD
  base[Base: the fine-tune's step 0] --> fine[Full fine-tune: its last save]
  base --> adapter[Adapter: A and B per attention layer]
  adapter --> merged[Merged: W0 + B A]
  merged --> q8[8-bit copy]
  merged --> q4[4-bit copy]
  fine --> average[Average of the two fine-tunes]
  merged --> average
```

The base is at the top. Each arrow points from a model to one made from it; the
average has two parents.

## Full fine-tune

Training every weight further on new text. Every number can change, so the result is a
new file as large as the base. The lab's own fine-tuning
(`server/modellab/fine_tuning/native.py`) does this; the tree reads its result and
counts how many numbers differ from the base. Its held-back loss is measured on the
same windows the run's own evaluations use (seed plus `EVAL_SEED_OFFSET`, in
`training/loop.py evaluate`), so it equals the run's last validation loss: the test
`server/tests/test_model_tree.py` checks that.

## Adapter (LoRA)

LoRA, from Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
(2021, section 4.1, read 6 December 2026), leaves a weight matrix W0 frozen and learns
its change as the product of two thin matrices: W0 + ΔW = W0 + B A, with B of shape
(d × r), A of shape (r × k) and the rank r much smaller than d and k. The paper starts
A as random Gaussian numbers and B as zeros, so B A is zero at first, and scales the
change by α / r, setting α to the first r tried. Its experiments adapted only the
attention weights (section 4.2).

The lab writes this out in `server/modellab/model/lora.py` (excerpt `lora_layer`),
with no outside library. For each block it adapts the attention's query, key and value
matrix (`qkv`, the three side by side) and its output projection (`proj`), with α equal
to the rank, so the scale is 1. The paper leaves the spread of A's random start open;
the lab divides by the square root of the layer's input width.

The adapter is trained on exactly the batches the full fine-tune saw, in the same
order (the same seed), with the same schedule (no warm-up, cosine decay to a tenth) and
the same gradient clipping. Two things differ: dropout is off, so the run can be
repeated exactly, and you may choose a different learning rate. Left empty, it uses the
fine-tune's, so only the method differs.

What to notice on the screen:

- **Numbers learned.** Rank r on a layer with I inputs and O outputs learns r × (I + O)
  numbers instead of I × O. The adapter's file holds only those.
- **Files to run it.** The adapter cannot run on its own: you load the base and the
  adapter together.
- **Rank.** The *rank* of a matrix is how many independent directions it has. The
  screen shows the **singular values** of one real layer's change (worked out with
  `torch.linalg.svdvals`): the full fine-tune's change has as many directions as the
  layer is wide; the adapter's has at most r.

## Merge

**Folding the adapter in.** W = W0 + B A is an ordinary matrix of the same shape, so the
merged model runs without any adapter. Hu et al. call this "No Additional Inference
Latency": the merged weights are used "as usual". The lab's `merge_adapters` (excerpt
`lora_merge`) adds B A once to each adapted weight. The merged model and the
base-plus-adapter model add the same numbers in a different order, so their scores can
differ only by rounding. The lab compares their next-token scores on every position of
the held-back windows and requires the largest difference to be at most 1e-4, a
tolerance fixed in `model_tree/build.py` before measuring.

**Averaging two fine-tunes.** A second kind of merge: every number of the new model is
the mean of the same number in two models (excerpt `weight_average`). The lab averages
the full fine-tune and the merged adapter model: two models tuned from the same base on
the same text. Starting from the same base matters: a weight in one place then does the
same job in both. Whether the average beats either parent is measured, and the screen
says which way it went.

## Quantisation

Storing each weight in fewer bits. The lab's teaching quantiser
(`server/modellab/model/quantise.py`, excerpt `quantise_affine`) works one row at a
time: it takes the row's lowest and highest value (stretched to include zero), divides
that range into 255 steps (8 bits) or 15 steps (4 bits), stores each weight as the
number of its nearest step, and keeps the step size (**scale**) and the step that means
zero (**zero point**). A stored number q comes back as (q − zero point) × scale. Four-bit
numbers are packed two to a byte. Biases and layer-norm numbers stay 32-bit.

It is a teaching quantiser. It turns the small numbers back into 32-bit weights before
the model runs, so it saves disk space, not memory or time while running. The
quantisers people run language models with are different:

- **llama.cpp** converts a GGUF model with `llama-quantize` to types such as Q8_0 and
  Q4_K_M; its README lists them with their bits per weight for one 8-billion-parameter
  model (8.5008 for Q8_0, 4.8944 for Q4_K_M) and says quantisation loss "can be
  minimized by using a suitable imatrix file"
  ([tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md),
  read 6 December 2026). Ollama runs GGUF files and "does not quantize GGUF models
  during import" ([Ollama, importing a model](https://docs.ollama.com/import), read
  6 December 2026).
- **bitsandbytes** gives PyTorch "LLM.int8() or 8-bit quantization" and "QLoRA or 4-bit
  quantization" ([bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/main/en/index),
  read 6 December 2026).

The lab's file layout is its own (codes, scales and zero points as safetensors
tensors); no other program reads it.

## The files

Every model in a tree is saved in `model_tree/<tree id>/` in the lab's data folder as a
safetensors file, written by hand in `server/modellab/model_tree/files.py` from the
format's README ([safetensors](https://github.com/huggingface/safetensors), read
6 December 2026): an 8-byte little-endian header length, a JSON header naming each
tensor's dtype, shape and byte offsets, then the numbers. `tree.json` beside them
records each model's parents, how it was made, its file size, the numbers it learned
and changed, and its held-back loss, and copies the fine-tune's own lineage record (the
parent run, step and revision). Nothing already saved is changed. A tree's files stay
until you delete that tree (**Delete this tree** under Saved trees, or Storage, Other
saved records) or reset the lab's data (Settings). Deleting a tree previews its folder
first and leaves the fine-tune it was grown from; it is refused while a tree is growing,
or if another tree or a run's settings name it (none do today).

## Measured on this computer

One tree, grown on the owner's Mac (Apple M2 Max, macOS 15.6.1, arm64, one CPU thread)
on 6 December 2026, from a GPT of 2 blocks, 32 wide (narrower than the Tiny preset's 64), context 64, 28,480 weights,
trained 120 updates on an authored hen story, then fine-tuned 200 updates at learning
rate 0.001 on an authored practice text (seed 7, batch 4). Adapter rank 4. Growing the
whole tree took 0.52 s; training the adapter 0.36 s.

| Model | File | Learned | Changed | Held-back loss |
| --- | ---: | ---: | ---: | ---: |
| Base | 116,320 B | 0 | 0 | 3.6869 |
| Full fine-tune | 116,320 B | 28,480 | 28,480 | 1.6484 |
| Adapter (rank 4, learning rate 0.001) | 7,024 B | 1,536 | 0 | 3.0756 |
| Adapter merged into base | 116,320 B | 0 | 8,192 | 3.0756 |
| Average of the two fine-tunes | 116,320 B | 0 | 28,480 | 2.4744 |
| 8-bit copy of the merged model | 38,758 B | 0 | 27,583 | 3.0761 |
| 4-bit copy of the merged model | 24,934 B | 0 | 27,584 | 3.0782 |

"Changed" counts the numbers that differ from the base; for the two quantised copies it
counts those that differ from the merged model they were made from.

- The merged and unmerged models' scores differed by at most 1.43e-6 on 5,120
  held-back positions, within the 1e-4 tolerance.
- At the fine-tune's learning rate, the adapter learned much less than the full
  fine-tune: 3.08 against 1.65. With the adapter's learning rate at 0.01 instead, on the
  same fine-tune, it reached 2.5328, the average 2.4652, the 8-bit copy 2.5335 and the
  4-bit copy 2.5501. A poor result here is a real result: a 1,536-number adapter on a
  model this small, trained for 200 updates, does not match training all 28,480 numbers.
- The average was between its parents both times: better than the merged adapter
  model, worse than the full fine-tune.
- On row 0 of `blocks.0.attn.proj.weight`, the largest rounding error was 0.00019 at
  8 bits (scale 0.00038) and 0.0032 at 4 bits (scale 0.0065).

These are single measurements on one small model, not benchmarks.

## How it is done in real work, and how the lab differs

Adapters are made with libraries such as PEFT, and on the Hugging Face Hub an adapter can
be published on its own, with its model card naming the base model it applies to
([model cards, "Specifying a base model"](https://huggingface.co/docs/hub/model-cards),
read 6 December 2026); the lab's standard-tools example makes one for GPT-2
([standard tools](../standard-tools.md)). Hu et al. report that on GPT-3 175B,
with r = 4 and only the query and value matrices adapted, the saved checkpoint shrank
"from 350GB to 35MB" (section 4.2). llama.cpp and Ollama run quantised models as
GGUF files (sourced above). The lab's tree uses a model of tens of thousands of
weights on one CPU, its own quantiser and its own file layout, so the sizes and losses
above say what the operations do, not how they behave at scale.

## See it

- The **Model tree** screen (`/model-tree`).
- [Which tool runs which model](../which-tool-runs-which-model.md): the file formats and
  the programs that run them.

## Read it

- [`server/modellab/model/lora.py`](../../server/modellab/model/lora.py), excerpt `lora_layer`: a frozen layer with a low-rank adapter.
- [`server/modellab/model/lora.py`](../../server/modellab/model/lora.py), excerpt `lora_merge`: folding the adapter into the base.
- [`server/modellab/model/lora.py`](../../server/modellab/model/lora.py), excerpt `weight_average`: averaging two fine-tunes.
- [`server/modellab/model/quantise.py`](../../server/modellab/model/quantise.py), excerpt `quantise_affine`: 8 and 4 bits with a scale and zero point.
- [`server/modellab/model_tree/build.py`](../../server/modellab/model_tree/build.py): growing and measuring the tree.
- [`server/modellab/model_tree/files.py`](../../server/modellab/model_tree/files.py): the safetensors file, by hand.
