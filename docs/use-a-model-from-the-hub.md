# Use a model from the Hub

You found a model on the Hugging Face Hub. Its page has a card, a list of files and a
block of Python. This guide, and the lab's screen **Use a model from the Hub**
(`/hub-model`), follow one model from that page to a result on your own picture, then
to a script that does the same without the lab.

Anyone who builds something with a published model does the same three things: read the
[model card](glossary.md#model-card), load the model with the library it names, and turn
its output into something a person can use. The lesson does those three things on one
model, end to end.

## The model, and the one it stands in for

The model many people meet first is SAM 3 (`facebook/sam3`), whose card holds about
twenty blocks of Python. The lab cannot run it: it is a
[gated model](glossary.md#gated-model) (Meta approves each person's access by hand, and
the lab handles no [Hub token](glossary.md#hub-token-hugging-face-token-hf_token)), it needs transformers 5.0.0 or
later where the lab's environments use 4.57.6, and its weights are 3.44 GB.

So the lesson runs **CLIPSeg** (`CIDAS/clipseg-rd64-refined`, revision `999e0328`), a
smaller open model that also takes a picture and a phrase, and explains SAM 3's code
beside it without running it. CLIPSeg is not gated, its licence is Apache-2.0 and its 8
files are 604.6 MB. Its [task tag](glossary.md#task-tag-pipeline-tag) is
`image-segmentation`; its card calls it "zero-shot and one-shot image segmentation"
([zero-shot](glossary.md#zero-shot)).

The two differ in what comes out. CLIPSeg gives one grid of scores for each phrase, 352 ×
352 squares, stretched over the picture. SAM 3's example gives a separate mask, box and
score for each object it finds ([instance segmentation](glossary.md#instance-segmentation)),
so it can say there are two cats where CLIPSeg cannot. The steps of the code are the same.

## The worked example

The example is the one in the library's own docstring (transformers v4.57.6,
`modeling_clipseg.py` lines 1251 to 1269): the picture
`http://images.cocodataset.org/val2017/000000039769.jpg` (640 × 480, two cats on a pink
blanket with two remote controls) and the phrases "a cat", "a remote" and "a blanket".
The picture is "Cats and remote controllers" by DocChewbacca on Flickr, licensed
CC BY-SA 2.0; the lab shows that attribution wherever it draws the picture. The lab does
not ship it: **Fetch the example picture** downloads it when you press it and checks its
size and SHA-256 (the address is plain `http`, so the checksum is what makes the file
trustworthy). Every step can use your own picture instead.

## Step 1: read the card

A card's facts, and where they are on the Hub page:

| Fact | Where on the page | Why it matters |
| --- | --- | --- |
| Repository | The name at the top | What `from_pretrained` is given |
| Task | A tag under the name | What goes in and what comes out |
| Library | A tag under the name | The package whose classes load the model |
| Gated | A box asking you to sign in and agree | An account and approval before any file downloads |
| Licence | A tag under the name | The terms on which you may use and share it |
| Size | The Files and versions tab | What a download costs; the weights are almost all of it |
| Revision | The Files and versions tab | One exact set of files |

The screen shows CLIPSeg's and SAM 3's values side by side, as the lab recorded them on
20 December 2026. **Check the Hub now** asks huggingface.co for both models' public
details and says, fact by fact, what changed; it sends no picture and no account.
**Download CLIPSeg** fetches the 8 files at the pinned revision through Downloads and
checks each file's size and SHA-256 before the lab uses it. CLIPSeg's card turns out to
be short: it points to the library's documentation, where the example code is.

## Step 2: read the code

The screen first maps SAM 3's card: its section headings, grouped by what each needs.
You need one block, "Text-Only Prompts", for a picture and a phrase; the others are
variations. Then it shows CLIPSeg's example one line at a time. For each line it says
what the line does, what goes in, what comes out and why it is there, and which source
line says so. The lines fall into the parts every Hub example has:

1. **Load**: the [processor](glossary.md#hugging-face-processor-processor-class) (a
   tokeniser for the phrases and an [image processor](glossary.md#image-processor) for the
   picture) and the model, both with `from_pretrained`.
2. **Prepare the inputs**: the processor turns the picture and phrases into tensors.
3. **Call the model**, inside [inference mode](glossary.md#inference-mode-torchinference_mode-no_grad).
4. **Use the output**, which this example leaves out: it stops at the logits. The lab
   adds a sigmoid, which turns each logit into a score between 0 and 1, and a
   [mask threshold](glossary.md#mask-threshold): this is
   [post-processing](glossary.md#post-processing), and it is the lab's, not the library's.

The lab's run changes the example in exactly three ways: the picture comes from a file on
your computer, not a web address; `from_pretrained` reads the lab's folder with
`local_files_only=True` (and `use_safetensors=True`), so nothing is fetched; and the
sigmoid and threshold are added. After a run of your own, each line shows the real shape
and number type of what it made. SAM 3's example is explained the same way, marked not
run in the lab.

## Step 3: run it here

Choose the example picture or your own (PNG or JPEG, at most 10 MiB and 4,096 pixels a
side) and one to four phrases, then press **Run**. The lab takes its one model slot at
once or refuses; it never queues. It checks all 8 files again, then starts the model in
a separate process under macOS's `sandbox-exec`, which cannot reach the network and can
write only into the run's own folder. Your picture stays on your computer, in that folder,
until you clear the run or start the next one (the lab also removes a run's folder older
than 24 hours when it starts, and Storage and Delete lab data remove it); it goes in no
address, log or event.

The result draws each phrase's [segmentation mask](glossary.md#segmentation-mask) over
your picture, filled lightly and outlined, and gives its numbers in a table: the highest
score and where it is, the mean score, how many squares are at or above the threshold,
the box around them and the lowest and highest logit. Moving the threshold redraws the
masks and the table without running anything again. A score is the model's output for a
square, not a measured chance that the thing is there.

The times and memory measured on the owner's Mac on 21 December 2026 are recorded in
`runtime/hub_models/measurement.json`; the
screen quotes them from that record before you press Run, and shows a recorded result of
the example picture if you want to see one first. Step 3 runs only on a Mac with
`/usr/bin/sandbox-exec` and the lesson's environment installed; on Linux and in the lab's
Docker container the screen says so.

## Step 4: run it yourself

The same run from Terminal, without the lab:

```sh
cd examples/hub_models
uv sync --locked --python 3.13
uv run --locked --offline python clipseg_segment.py --model "<the lab's model folder>" --image "<your picture>" --phrase "a cat" --phrase "a remote" --phrase "a blanket" --threshold 0.5
```

The screen shows these commands from
`examples/hub_models/reproduce.json` with your
model folder and picture filled in, each with a Copy button and what each part means.
`uv sync` is the only one that connects out: the first time it downloads the locked
packages from PyPI (and, on Linux, PyTorch from the PyTorch index). The script and the
lab's model process call the same function, `segment` in
`examples/hub_models/clipseg_segment.py`, so
they print the same numbers. On the owner's Mac on 21 December 2026 the commands printed
the same table as the lab's run, value for value (the measurement record above). The
environment is locked for Macs with Apple silicon and for Linux on x86_64 and aarch64; it
cannot run inside the lab's Docker container, which has no `uv`.

## Step 5: other kinds of model

A table of other jobs and a small open model for each (text generation, sentence
embeddings, image classification, speech to text, segmentation from a click), with what
goes in, what comes out, its size and licence, and whether the lab has it yet. Nothing is
downloaded from this step.

## Limits

- One model runs: CLIPSeg at one pinned revision. The lesson does not read any card you
  type in, and does not run SAM 3.
- CPU only. The run stops after its time limit, or when the model process holds more
  memory than its limit (both shown on the screen and set from the measurement).
- 1 to 4 phrases of 1 to 60 characters, each at most 77 tokens; a longer phrase is
  refused, never cut short.
- CLIPSeg's squares are coarse (352 × 352 for any picture), and the lab has not measured
  how good its masks are.
- The lab connects out only when you press Check the Hub now, Download CLIPSeg or Fetch
  the example picture. Opening any step connects to nothing.

## See it

- The screen **Use a model from the Hub** (`/hub-model`), in the menu under "Build with
  models", with its five steps.
- [Which tool runs which model](which-tool-runs-which-model.md), for where this lesson's
  model process sits among the lab's runtimes.

## Read it

- [`examples/hub_models/README.md`](../examples/hub_models/README.md): the optional
  environment, the script and its tests.
- [`runtime/hub_models/README.md`](../runtime/hub_models/README.md): the source lock and
  the measurement it names.
- `server/modellab/hub_lesson/`: the pinned manifest, the downloads, the Hub check and
  the supervisor that runs the model process.
- `web/src/features/hubLesson/`: the screen.
