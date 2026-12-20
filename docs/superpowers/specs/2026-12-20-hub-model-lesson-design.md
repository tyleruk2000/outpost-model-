# Using a model from the Hub: design

Ticket `lab-5rj.4` (parent `lab-5rj`, the teaching standard `lab-sf8`). Written 20 December
2026 by a design agent to whom the owner delegated the design choices. The calls made for
the owner are marked **(call)** and listed at the end under "Decisions for the owner to
confirm". Nothing here is built.

This design replaces the Hub-model half of the short, unapproved
[Hub models and the model tree](2026-12-05-hub-models-and-the-model-tree-design.md)
(the model-tree half has since been built and stays as it is). It keeps that design's
ideas where the facts checked below still support them and changes them where they do
not: SAM 3 cannot be the model the first release runs, for the reasons in "Facts".

## Intent

The owner, 29 November 2026, on SAM 3's Hub page: "I have no idea how to use that...
bunch of python examples and I just don't understand so can we somehow fold that into
this". The person has found a model on the Hugging Face Hub. Its page has a card, a list
of files and a block of Python. They want to know what the model is for, what the Python
does line by line, and to see it work on something of their own, then to be able to do it
again without the lab.

Who uses this outside the lab: anyone who builds something with a published model, for
example a photo tool that cuts an object out of a picture, a shop that counts items on a
shelf, or a researcher measuring the area of something in a photograph. They all do the
same three things: read the card, load the model with the library it names, and turn its
output into something a person can use. The lesson teaches those three things on one
concrete model, end to end, with the person's own image.

The owner's approval of 20 December 2026: downloading "SAM 3 or a small stand-in" is
allowed, after checking gating.

## Facts checked on 20 December 2026

Each fact was read from a public page or the Hub's public API without signing in. No
weights were downloaded. The seven small CLIPSeg files (card, configuration and
tokeniser, 1,591,735 bytes in all) were fetched once to measure their SHA-256, and each
matched the Hub's published git blob id.

### SAM 3 (`facebook/sam3`)

| Fact | Value | How it was checked |
| --- | --- | --- |
| Gated | Yes, `"gated": "manual"`: the person signs in, accepts the conditions and agrees to share their Hub information under Meta's privacy policy; the owners approve by hand | `https://huggingface.co/api/models/facebook/sam3` and the model page `https://huggingface.co/facebook/sam3` ("You need to agree to share your Hugging Face information to access this model") |
| The card itself | Not readable without access: the raw `README.md` at the revision returns "Access to model facebook/sam3 is restricted" | `https://huggingface.co/facebook/sam3/raw/3c879f3…/README.md` |
| Revision | `3c879f39826c281e95690f02c7821c4de09afae7`, last modified 20 November 2025 | the API above |
| Size | 0.9B parameters stored as F32; `model.safetensors` 3,439,938,512 bytes (the repository also holds `sam3.pt`, 3,450,062,241 bytes, for Meta's own package) | the API with `?blobs=true`; the model page |
| Licence | "SAM License" (the Hub says `other`): royalty-free use, modification and redistribution, with the licence passed on; forbids military, weapons, nuclear, espionage and ITAR uses and reverse engineering | `https://github.com/facebookresearch/sam3/blob/main/LICENSE` |
| Library | transformers `Sam3Model` and `Sam3Processor`, which first appear in transformers **v5.0.0** (not in v4.57.6, the version every lab environment pins); also Meta's `sam3` package | `src/transformers/models/sam3/__init__.py` exists at tag `v5.0.0` and not at `v4.57.6` on GitHub; `docs/source/en/model_doc/sam3.md` at `v5.0.0` says "added to Hugging Face Transformers on 2025-11-19" |
| Example code | "Text-Only Prompts": image plus `text="ear"` in, `post_process_instance_segmentation` gives masks, boxes and scores, one per object found | `docs/source/en/model_doc/sam3.md` at `v5.0.0`, lines 42 to 77 (whole file's SHA-256 `8faeb3724ce2b2c1d0b7412e2ecd76f6c1334b23aef3e073268766578c006fde`) |
| Device | The example picks `cuda` if available, else `cpu`. Apple's `mps` is not mentioned. Speed and memory on a Mac: **not known**; the weights alone are 3.44 GB in F32, and the processor resizes images to 1,008 pixels square (`Sam3ViTConfig` default `image_size: 1008`) | the model page; the transformers docs page `https://huggingface.co/docs/transformers/main/en/model_doc/sam3` |

**Conclusion.** SAM 3 is not the model the first release runs. Running it would need
the person's own Hub account and approval, an access token handled by the lab (it
handles none today: `datasets/hub.py` refuses gated datasets and every native child is
refused if `HF_TOKEN` is set), a second Python stack on transformers 5, and a 3.44 GB
download whose speed and memory on a Mac nobody has measured. SAM 3 stays in the lesson as
the model the person was looking at: its recorded facts, its gating, and its example code
explained step for step beside the stand-in's, marked **Not run in the lab**. Running it
with the person's own access is a separate later ticket (below).

### The stand-in: CLIPSeg (`CIDAS/clipseg-rd64-refined`)

**(call)** CLIPSeg is the stand-in: of the open models checked it is the only one whose
input is what SAM 3's is in the owner's example, an image and a phrase, and whose output
is a map of where that phrase is in the image.

| Fact | Value | How it was checked |
| --- | --- | --- |
| Gated | No (`"gated": false`) | `https://huggingface.co/api/models/CIDAS/clipseg-rd64-refined` |
| Revision | `999e0328d9e10b484360c477313983f9afdd7050` (last modified 11 December 2024) | the API above |
| Licence | Apache-2.0 (card metadata and API tag `license:apache-2.0`) | the card at that revision |
| Task tag | `image-segmentation`; library `transformers` | the API |
| What it does | "zero-shot and one-shot image segmentation" (the card); "generates a binary segmentation map for an image based on a free-text prompt" (the paper's abstract, quoted in the transformers docs) | card; `docs/source/en/model_doc/clipseg.md` at `v4.57.6` |
| In transformers | Since 8 November 2022 ("added to Hugging Face Transformers on 2022-11-08"), so in the lab's pinned v4.57.6 | the docs file above |
| Example code | The card has none; it says "Refer to the documentation". The example is the docstring of `CLIPSegForImageSegmentation.forward`, `src/transformers/models/clipseg/modeling_clipseg.py` at `v4.57.6`, lines 1250 to 1270 (whole file's SHA-256 `ccd9cd44258510c49bb8394044a444141540239b168b3bbe00cb652af46c1a6e`) | GitHub at tag `v4.57.6` |
| Image size | The processor resizes to 352 × 352 (`preprocessor_config.json`: `ViTImageProcessor`, `size` 352 × 352, ImageNet mean and std); the output is one 352 × 352 grid of logits per phrase (the docstring prints `torch.Size([3, 352, 352])` for three phrases; the decoder's `squeeze(1)` keeps the batch axis) | the files at the revision; the source |
| Text length | At most 77 tokens per phrase (`text_config.max_position_embeddings`) | `config.json` |

Files the lesson downloads (8 files, **604,641,231 bytes**). `pytorch_model.bin`
(603,143,713 bytes) is not downloaded: the lab loads safetensors only.

| File | Bytes | SHA-256 (measured) | Published digest |
| --- | ---: | --- | --- |
| `model.safetensors` | 603,049,496 | `d00ca85d6b859f9d07b7cfb8ef26fe9771cb275b34c9368f2ecf603139307f55` (published LFS SHA-256; checked on arrival) | same |
| `config.json` | 4,732 | `c023375966d31b3b1392764f7bd91df47098ce19f62f11b0263d8eedcf708bcd` | blob `9c1a3a8693f29070857102aea691cadcb7e8a806` |
| `preprocessor_config.json` | 380 | `4fb09ebcfd7651205ca8299b993c30088e5535ef350a72d46c5c4580eeac0440` | blob `30fe86be4cc83725316cbc68ed8c78f9d1483642` |
| `tokenizer_config.json` | 974 | `4c75d57fd9bd0be8478ad2d6f8b9cebdd4a45338eb108547329c2b6333476ca6` | blob `446c39016ef7112b9ace812c98641502da0193d1` |
| `special_tokens_map.json` | 472 | `c4864a9376a8401918425bed71fc14fc0e81f9b59ec45c1cf96cccb2df508eac` | blob `2c2130b544c0c5a72d5d00da071ba130a9800fb2` |
| `vocab.json` | 1,059,962 | `e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349` | blob `469be27c5c010538f845f518c4f5e8574c78f7c8` |
| `merges.txt` | 524,619 | `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a` | blob `76e821f1b6f0a9709293c3b6b51ed90980b3166b` |
| `README.md` (the card) | 596 | `c1e26ac022542015a04d804460bdc1159d753c4349b628e086f127475d2fcf25` | blob `bdb1f87160d83a7fc2aa6a4837f09a17546ea099` |

How CLIPSeg differs from SAM 3, said on the page in these words: CLIPSeg gives **one**
blurry map per phrase at 352 × 352, stretched to the image; SAM 3 gives a separate sharp
mask, box and score for **each** object it finds, at the image's own size. Two cats are
one region to CLIPSeg and two objects to SAM 3. The three steps of the code are the same.

Memory and time for CLIPSeg on the owner's Mac: **not measured yet**. From the file size
the weights are 603 MB in F32 (about 151 million numbers); the lab measures the run's
time per stage and the child's peak memory in task 6 of the plan and shows those, never an
estimate, on the page.

### Other models considered for the stand-in

| Model | Why not first |
| --- | --- |
| `facebook/sam-vit-base` (SAM 1; rev `70c1a07f…`; Apache-2.0; ungated; 374,979,480-byte safetensors; transformers `SamModel`) | The same family as SAM 3 and its card has transformers code, but the prompt is a point clicked on the image, not a phrase. **The first model to add after release** (a ticket below): it shows separate masks with scores, which CLIPSeg cannot. |
| `facebook/sam2.1-hiera-tiny` (Apache-2.0; 155,908,064 bytes) | Point or box prompts; its card's code uses Meta's `sam2` package, not transformers. |
| `IDEA-Research/grounding-dino-tiny` with `facebook/sam-vit-base` (Apache-2.0; 1,064,338,576 bytes together) | Phrase to boxes to masks is closest to SAM 3's behaviour, but it is two models, two cards and two downloads: too much for the first lesson. A later option. |

### The tour of kinds of model (recorded, not run, in the first release)

| Kind | Small open model | In the lab today |
| --- | --- | --- |
| Text generation | `openai-community/gpt2` (MIT; rev `607a30d7…`; 548,105,171-byte safetensors) | Yes: local GPT-2 and the standard-tools example |
| Sentence embeddings | `sentence-transformers/all-MiniLM-L6-v2` (Apache-2.0; rev `1110a243…`; 90,868,376 bytes) | Yes: Knowledge-base lab and pretrained encoders |
| Image segmentation from a phrase | `CIDAS/clipseg-rd64-refined` (this lesson) | Yes, after this lesson |
| Image classification | `google/vit-base-patch16-224` (Apache-2.0; rev `3f49326e…`; 346,293,852 bytes) | No |
| Speech to text | `openai/whisper-tiny` (Apache-2.0; rev `169d4a43…`; 151,061,672 bytes) | No |
| Segmentation from a click | `facebook/sam-vit-base` (above) | No |
| Gated example | `facebook/sam3` (above) | No: gated, transformers 5 |

All from the Hub API on 20 December 2026. Rows marked No say so on the page.

## Goals

- From the lesson alone the person can say what a model card tells them (task, input,
  output, size, licence, gating, library, revision) and where each fact is on the page.
- They can read the example code and say for each line what goes in, what comes out
  (with the real shapes from their own run) and why the line is there.
- They run the model on their own image and phrases, see the masks drawn, and can check
  each number in a table.
- They can run the same thing without the lab from a script, and get the same numbers.
- They know, before downloading, what a model costs in disk and whether it is gated.

## Non-goals

- Reading any model the person types in (the 5 December design's "Read card" box). The
  first release has one pinned model; "read any card" is a later ticket.
- Generated explanations of code the lab has not seen.
- Running SAM 3, video, training or fine-tuning a vision model, MPS for this lesson.
- Any Hub access token.

## Anti-goals

- **An explanation that drifts from the code.** If the pinned example changes, a test
  fails.
- **A picture of numbers the lab did not compute.** Before the first run, the page shows
  only what the source code itself prints (`torch.Size([3, 352, 352])`, labelled as
  printed in the library's example), never an illustrative mask.
- **The person's image leaving the machine**, or appearing in a URL, a log or browser
  storage.
- **A download or Hub request the person did not ask for.** Opening the page connects
  to nothing.

## Constraints

As the lab: the lab connects out only as the direct result of something the person does
and says where; every screen has loading, empty and error states, works by keyboard, has no
page scroll at 390 px and uses tokens only; British spelling, sentence case; new terms in
the glossary; source-locked files are not edited (the plan uses
`tuning/chat_process.py`, `training/auxiliary.py` and `tuning/chat_ownership.py`
read-only); gates pass from a fresh Linux clone with tests that need the model, the
optional environment or `sandbox-exec` skipping with a stated reason.

## Approaches

1. **SAM 3 itself, with the person's own token.** The owner's model. Needs the token
   handling the lab has never had, transformers 5 in a new stack, 3.44 GB and an
   unmeasured run on a Mac; and the person may never be granted access. Too much risk
   for the first release. Kept as a later ticket.
2. **A small open stand-in run end to end, with SAM 3 shown beside it as the gated
   model it explains (chosen).** Everything the owner asked for is real for one model;
   SAM 3's code is explained step for step and its limits shown with real facts.
3. **A card reader for any Hub model, without running anything.** Teaches cards but not
   code or results, which is what the owner did not understand.

For the explanations of code:

- **Authored for the pinned example (chosen).** The example is fixed bytes at a pinned
  tag. Each line's explanation is written once, checked against the library source and
  a real run, and tied to the line's text by a test. It can be true.
- **Generated** (by a language model, or by matching patterns in any card's code). A
  language model would need a connector or a download and could write plausible wrong
  text the lab cannot check; pattern matching explains only the lines it recognises and
  cannot know what a model-specific call returns. Kept for the later "read any card"
  ticket, where pattern notes would be labelled "matched by pattern, not checked".

## What the person sees: one page, five steps

Route **`/hub-model`**, menu group **Build with models**, title **Use a model from the
Hub**. One step at a time, each its own address (`/hub-model/card`, `/code`, `/run`,
`/yourself`, `/kinds`), with the step list as navigation in the Panel index style
(`features/explore/PanelIndex`): arrow keys move between steps, the open one has
`aria-current="page"`, and on a phone the list folds into one button ("Step 2 of 5:
Read the code").

The first screen says the purpose before any term: "You found a model on the Hugging
Face Hub. Its page has a card, some files and some Python. This page follows one model
from that page to a result on your own picture, then shows you how to do it without the
lab." Then a `LearningFlow` of the steps: **the card → the code → run it here → run it
yourself**, and a fifth, **other kinds of model**.

**The one example followed throughout (call):** the example in the library's own
docstring: the image `http://images.cocodataset.org/val2017/000000039769.jpg` (640 × 480
JPEG, 173,131 bytes, SHA-256 `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`,
two cats on a pink blanket with two remote controls) and the phrases "a cat", "a remote",
"a blanket". The lab does not ship the image (it belongs to its Flickr author under the
terms COCO lists); **Fetch the example picture** downloads it from that address when the
person presses it, through Downloads, and checks size and SHA-256. Every other screen
can use the person's own image instead.

### Step 1: read the card

- A table of the facts a card gives, each row: the fact, CLIPSeg's value, where it is on
  the Hub page ("the tag under the title"), why it matters ("a gated model needs an
  account and approval before any file downloads"). Facts come from the manifest, with
  "Recorded from the Hub on 20 December 2026".
- Beside it, SAM 3's column with the same rows: **Gated: yes**, 3.44 GB, transformers
  5.0.0 or later, licence "SAM License", **Not run in the lab** and why, in one line each.
  This is the gated and too-big teaching state, with real recorded values.
- **Check the Hub now** (secondary): says first "Asks huggingface.co for these two
  models' public details. Sends no picture and no account." It fetches
  `/api/models/<repo>` and `/api/models/<repo>/revision/<pinned>` for both. The result
  says per fact "unchanged" or what changed (a new revision on `main`: "The lab stays on
  the revision it checked"; SAM 3 no longer gated: "Running SAM 3 is still not built").
  Offline: an error state saying the lab could not reach the Hub and that the recorded
  facts still stand.
- **Download CLIPSeg (604.6 MB)** (primary), with the licence named and linked and the
  free disk shown (Downloads' `check_room`). It plans the 8 files through Downloads and
  shows progress there and here. When the files are verified the card's own text appears
  (596 bytes, rendered as plain text; links shown as text, not fetched) with a note:
  "This card is short. It points to the library's documentation, where the example code
  is. Many cards are like this; the next step reads that code."
- States: loading; not downloaded; downloading (progress, Pause, Cancel through
  Downloads); verifying; ready; a file that failed its check ("Its SHA-256 did not match.
  Remove and download again"); not enough disk (the refusal names the free space and
  the size); download turned off (Docker setting).

### Step 2: read the code

- The pinned example, verbatim with the `>>> ` and `... ` prompts removed (the page says
  so), one line per row, as a list the arrow keys move through; Enter or click selects a
  line. The selected line has the "selected code line" mark (`DESIGN.md`: a side rule is
  allowed there).
- Beside it (below it at 390 px) the line's explanation, four short parts: **what it
  does**, **what goes in**, **what comes out**, **why it is there**, plus "Where the lab
  teaches this on its own model" (the processor's text half → Tokenisers; `logits` →
  Explore's next-token scores; `inference_mode` → the training step that needs gradients).
  Lines are grouped by the three steps every Hub example has: **load** (processor,
  model), **prepare inputs**, **call the model**, then **turn the output into something
  useful**, which this docstring stops short of: the page says the example ends at
  logits and that the lab's next line, a sigmoid and a threshold, is the lab's, not the
  library's.
- After a run, "what comes out" shows the run's real shapes and dtypes (for example
  `pixel_values: float32 [3, 3, 352, 352]`), marked "from your run at 14:02".
  Before a run it shows only what the source says.
- **Same steps in SAM 3's example**: a switch showing SAM 3's "Text-Only Prompts" example
  (v5.0.0 docs, lines 45 to 76, the code inside the fence) with each line tagged by the same step names and an
  explanation of its own, including `device_map`, `.to(device)` and
  `post_process_instance_segmentation` (the step CLIPSeg lacks). Marked: "Not run in the
  lab; shapes are not shown because the lab has not run it."
- The install line: what `pip install transformers` would do outside the lab, and that the
  lab instead uses a locked environment, with its exact versions.

### Step 3: run it here

- **Picture:** Choose a picture (PNG or JPEG, at most 10 MiB and 4,096 pixels a side), or
  **Use the example picture** once fetched. The preview is drawn on a canvas from
  `createImageBitmap` (the content policy allows `img-src 'self' data:` only, and a
  canvas needs neither). A line says: "Your picture stays on this computer. The lab
  sends it to its own model process, which cannot reach the network."
- **Phrases:** one to four, each 1 to 60 characters; the example's three are filled in for
  the example picture; empty with a hint for the person's own.
- **Run** (primary). The run waits for the shared model slot; if training or another
  model job holds it, the refusal names it. While it runs: the stages as a list that fills
  in, each with its measured time: start the process, load the processor, load the weights,
  prepare the inputs (with the tensors' shapes), call the model (with the output shape),
  turn the logits into chances. **Stop** ends it at once.
- **Result:** the picture with one coloured layer per phrase (`--series-1` to
  `--series-4`, each named in a legend below with its phrase, and each drawn with an
  outline as well as a fill so colour is not the only mark). Per-phrase show and hide.
  A **threshold** slider (0.05 to 0.95, step 0.05, default 0.5, its value written beside
  it) decides which grid cells count as "in the mask", with a line: "CLIPSeg gives a
  chance for each of 352 × 352 squares. The lab colours the squares whose chance is at
  least the threshold. The library's example stops before this step."
- **The numbers, always beside the picture** (the accessible alternative and the check),
  one row per phrase, in a `TableScroll`: highest chance, its square (row, column of
  0–351) and where that is in the picture's pixels; mean chance; squares at or above the
  threshold (count and share of 123,904); the box around them in the picture's pixels;
  lowest and highest logit. A keyboard read-out: focus the picture and the arrow keys move
  a cursor square by square (Shift moves 16), announcing "row 120, column 200: a cat
  0.91, a remote 0.02, a blanket 0.33".
- **What was measured:** per stage time, the child's peak resident memory (sampled every
  125 ms; "sampled, so a short peak can be missed"), the device (`cpu`), the versions and
  the model revision.
- States: no picture chosen (empty, with Choose a picture); model not downloaded (refusal
  linking to step 1); environment not installed (refusal with the exact `uv sync`
  command and `MODELLAB_HUB_MODELS_PYTHON`, and how the page will show it worked); not
  available on this computer (no `sandbox-exec`: Linux, Docker), using `MacOnly`; the
  slot is busy; running; stopped; failed (unreadable picture, too large, a phrase over 77
  tokens, deadline passed, memory backstop passed, the process ended with an error), each
  with what to do.

### Step 4: run it yourself

The "Reproduce this" script, shown with `ReproduceThis`'s layout (`LearningFlow` of three
steps, Terminal lines, Copy, expected output):

```
cd examples/hub_models
uv sync --locked --python 3.13
uv run --locked --offline python clipseg_segment.py \
  --model "<the lab's model folder>" --image "<your picture>" \
  --phrase "a cat" --phrase "a remote" --phrase "a blanket" --threshold 0.5
```

It prints the same table as step 3. The script and the lab's model process call the
same function (`segment` in `examples/hub_models/clipseg_segment.py`), so they cannot
drift; a test runs both on a small random-weight CLIPSeg and compares every number. The
page also shows the line to load straight from the Hub at the pinned revision
(`from_pretrained("CIDAS/clipseg-rd64-refined", revision="999e0328…")`) and says that line
connects to huggingface.co.

### Step 5: other kinds of model

The tour table above, with one line per kind on what goes in and comes out, the model's
size and licence, and **In the lab** or **Not in the lab yet**. Rows in the lab link to
their screens. No downloads from this step in the first release.

## How it works

### The manifest and the Hub check

`server/modellab/hub_lesson/manifest.json` records, for CLIPSeg, the repository,
revision, licence, task tag, the 8 files with bytes, measured SHA-256, upstream algorithm
and digest (the shape of `tuning/chat_asset_manifest.json`), and the pinned example
sources (transformers tag, path, line range, SHA-256 of the excerpt); for SAM 3 and the
tour models, the recorded facts above with the date. It is read at start; a test checks
it against its schema.

**Check the Hub now** is a POST (or a GET with `require_page`), the only Hub request
this lesson makes besides downloads. It uses the existing checked fetcher
(`datasets/fetch.py`), sends no token, and is limited to `huggingface.co/api/models/…`.

### The download

Like the chat lesson's Qwen asset (`tuning/chat_assets.py`): `POST
/api/hub-lesson/download` with `acknowledge: true` starts one Downloads entry per file
at `https://huggingface.co/CIDAS/clipseg-rd64-refined/resolve/<revision>/<name>`, with its
exact size and SHA-256 and `purpose: {kind: "hub-lesson", …}`; a worker claims each
completed file, checks size and SHA-256 again, and publishes the folder
`<data>/hub-models/clipseg-rd64-refined-999e0328/` read-only, with a receipt. Remove in
Storage deletes it. The example picture is one more pinned Downloads entry, published to
`<data>/hub-models/examples/coco-000000039769.jpg`.

### The model process

- **Environment (call):** a new optional environment, `examples/hub_models/`, with the
  MiniLM environment's pins (Python 3.13, torch 2.15.0, transformers 4.57.6, tokenizers
  0.22.2, safetensors 0.8.0, numpy 2.5.5) plus Pillow 13.0.0 (already pinned in
  `examples/data_tools/mlflow/uv.lock`), which transformers needs for image
  processing. Found through `MODELLAB_HUB_MODELS_PYTHON`, default
  `examples/hub_models/.venv/bin/python`. Not adding Pillow to the MiniLM or
  standard-tools environment keeps those locks and their measurements unchanged.
- **Sandbox:** started with `/usr/bin/sandbox-exec -p <profile>` from
  `tuning/chat_process.seatbelt_profile` (no network; reads only the job folder, the
  model folder and the interpreter's folders; writes only the job's `output/` and
  `cache/` and `/dev/null`; exec only the interpreter), `runtime_environment` (with
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), `python -I -B`, a new session, no
  inherited environment; refused if `HF_TOKEN` would be passed. Loads with
  `from_pretrained(<folder>, local_files_only=True, use_safetensors=True)`. Where
  `sandbox-exec` is missing it does not run (`unsupported_platform`).
- **One job at a time with other model work:** the run holds the shared heavy slot
  (`training.auxiliary.operation(worker, operation_id, cancelled, heavy=True,
  kind="hub-run")`, which does not jump queued runs and runs the prior-job guard) and the
  shared native flock (`modellab-chat-native-<uid>.lock` in the temporary folder), which
  the child inherits so a surviving child blocks the next native job. **(call)** This uses
  the locked `auxiliary.py` and `chat_process.py` as they are; `auxiliary.job` and the
  prior-job guard's folder list are not extended, because both are locked.
- **Limits:** picture at most 10 MiB, PNG or JPEG by its first bytes, at most 4,096 pixels
  a side and 16,777,216 pixels (checked by the server from the header, then by the child
  with `Image.MAX_IMAGE_PIXELS`); 1 to 4 phrases of 1 to 60 characters, each at most 77
  tokens; a deadline of 180 seconds for the whole run (first estimate, to be set from the
  measurement in plan task 6 to at least three times the measured time); a sampled
  memory backstop of 4 GiB for the child, with the run refused if the machine has less
  than 2 GiB available at start. Device: CPU only in the first release (as Explore and
  Chat). Thread limits as `child_exchange.THREAD_LIMITS` except torch's intra-op threads
  left at its default (stated on the page).
- **Exchange:** one request (JSON: job id, phrases, threshold not needed) on stdin, one
  reply (JSON: stage timings, shapes, dtypes, versions, per-phrase statistics, image
  size) on stdout, within size limits; the probability maps as one float32 little-endian
  file `output/maps.f32` of `phrases × 352 × 352` values (at most 1,982,464 bytes). The
  server checks the size and serves the maps to the page base64-encoded so the page's
  threshold slider works on exact values.
- **Stop and teardown:** Stop sets the cancel flag; the supervisor sends SIGTERM to the
  group, then SIGKILL after 0.25 s, collects with `waitid(WNOWAIT)` and
  `reap_owned_group`, writes a receipt, then frees the slot. A teardown that cannot be
  confirmed keeps the slot and says so.

### The person's picture

Sent once to the lab's own server on the loopback address (`POST /api/hub-lesson/runs`,
the picture as the body, phrases in a JSON header field, 10 MiB checked while reading).
Stored only in the run's job folder, `<data>/hub-lesson/jobs/<id>/` (mode 0700), with
the result. Never in a URL, browser storage, a log line or an event; phrases are treated
the same. The latest run's folder is kept so the page can be reopened; it is deleted by
**Clear this run**, by the next run, by a sweep of folders older than 24 hours at start
(as uploads are), by Storage, and by Delete lab data. The page says all this in one
disclosure. The model process cannot reach the network.

### How the lesson's text stays true

- The pinned example's excerpts are stored in the repository as text files with their
  source tag, path, line range and SHA-256
  (`examples/hub_models/pinned/clipseg_forward_example_v4.57.6.py`,
  `sam3_text_prompt_example_v5.0.0.py`); both are Apache-2.0 (transformers). A test fails
  if an explanation's line text differs from the excerpt's line, if a line has no
  explanation, or if the excerpt's hash differs from the manifest.
- Each explanation names its source: a file and line of transformers v4.57.6 or v5.0.0, or
  "measured by the lab's run".
- SAM 3's card text is not copied into the lab (it cannot be read without access and its
  licence for the card text is not stated).

## Tests

- **On GitHub's Linux runner, without the model or the environment:** manifest schema;
  Hub check with recorded API replies (no network); download plan, verification and
  publishing with the Downloads test server; picture and phrase validation; the
  supervisor with a stand-in child (a small script run by the test interpreter, no
  sandbox) for success, timeout, oversize reply, stop, crash and slot busy;
  `unsupported_platform` without `sandbox-exec`; route privacy (no picture bytes or
  phrases in events, logs or error bodies); Vitest for every component and state with
  fixtures; the excerpt-and-explanation test; the end-to-end spec for the card, code and
  kinds steps, the not-downloaded and not-installed states, keyboard and 390 px, and no
  outbound request on opening the page.
- **Skip with a stated reason (`server/tests/prerequisites.py`):** the sandboxed real
  child (`needs_macos_sandbox` and a new `needs_hub_models_runtime`); the real-model run
  (`needs_clipseg_files`, from `MODELLAB_TEST_CLIPSEG_DIR`).
- **In `examples/hub_models/tests` (run by hand, like the standard-tools suite):**
  `segment` on a random-weight CLIPSeg built from a tiny `CLIPSegConfig` in the test (no
  download): shapes, sigmoid, statistics, threshold edge cases; the script and the
  child give identical output; the real model on the example picture when
  `MODELLAB_TEST_CLIPSEG_DIR` is set.

## Glossary

New entries in `docs/glossary.md`: **Model card**; **Gated model** (beside "Gated
dataset", which is updated to point to it); **Image segmentation** and **Segmentation
mask**; **Processor (pre-processing)**: the tokeniser and image processor that turn
inputs into tensors; **Post-processing**; **Mask threshold**; **Zero-shot**; **Task tag
(pipeline tag)**; **Inference mode (`torch.inference_mode`, `no_grad`)**. Existing
entries linked: Hugging Face Hub, Revision, Safetensors, Logit, Sigmoid, Device,
Inference, Prompt.

## Tickets to create (the coordinator writes them; this agent cannot)

1. `lab-5rj.4.1` Hub lesson: manifest, Hub check and pinned download (plan tasks 1–3).
2. `lab-5rj.4.2` Hub lesson: optional environment, `segment` and the Reproduce script
   (task 4).
3. `lab-5rj.4.3` Hub lesson: sandboxed model process and run routes (task 5).
4. `lab-5rj.4.4` Hub lesson: web page, card, code and kinds steps (tasks 7–8).
5. `lab-5rj.4.5` Hub lesson: run step, mask drawing and table (task 9).
6. `lab-5rj.4.6` Hub lesson: source lock, real measurement and acceptance on the Mac
   (tasks 6, 10, 11).
7. Later, not in this plan: SAM 1 (`facebook/sam-vit-base`) by click; run SAM 3 with the
   person's own Hub access (token in memory only, transformers 5 environment, measured
   first); read any card (metadata and pattern notes, labelled); the rest of the tour
   (image classification, speech to text); MPS for this lesson.

Each ticket carries the `lab-5rj`/`lab-sf8` learner-facing acceptance text unchanged.

## Decisions for the owner to confirm

1. **CLIPSeg as the stand-in, not SAM 3**, because SAM 3 is gated by hand, needs
   transformers 5 and a token, and is 3.44 GB unmeasured on a Mac. SAM 3 is shown and
   its code explained, marked not run.
2. **The download: 604,641,231 bytes of CLIPSeg** plus the 173,131-byte example picture,
   each only when the person presses its button.
3. **A new optional environment `examples/hub_models/`** with Pillow 13.0.0 as its one
   package not already in the MiniLM environment (about 175 MB of wheels; most already
   in uv's cache if the MiniLM environment was synced). A new dependency.
4. **The docstring's COCO picture as the worked example**, fetched on the person's action,
   not shipped.
5. **Authored explanations only** for the two pinned examples; no generated ones.
6. **A new source lock `runtime/hub_models/`** for the child and its supervisor, created
   with the first real measurement (plan task 6), so the measurement names the code.
7. **CPU only** in the first release.
8. **No locked file edited**: the run uses `auxiliary.operation` directly with a new
   kind string rather than adding a kind to `auxiliary.job`, and relies on the inherited
   native flock rather than adding its folder to `chat_ownership`'s prior-job guard. If
   a reviewer wants either, that is a locked-file change for the owner.
9. **First release narrow**: one model run end to end; the tour is a table.

## Risks

- CLIPSeg's maps are coarse and sometimes wrong; the page must not oversell them. The
  real example's result is measured before any teaching text about it is written.
- CLIPSeg on the Mac CPU may be slower or larger than guessed: the deadline and memory
  backstop are set from the measurement (task 6), not from this document.
- The sandbox profile allows Pillow to decode an untrusted image inside a process with
  no network and limited writes; a decoder bug could still read files outside the
  protected roots (the profile allows reads of `/etc`, `/Library`, `/System`), as for
  every native child.
- The Hub may change or remove the pinned revision; the lab then reports the check and
  download failures honestly and keeps any files it already verified.
- transformers 4.57.6 may print warnings when it builds a fast tokeniser from
  `vocab.json` and `merges.txt` (the repository has no `tokenizer.json`); the child
  discards error output, and the first real run confirms it loads offline.
- COCO lists each image's Flickr licence; the lab does not redistribute the picture, but
  the page should name its source and licence once checked (plan task 2).
