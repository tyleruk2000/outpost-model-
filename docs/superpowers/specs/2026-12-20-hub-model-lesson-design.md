# Using a model from the Hub: design

Ticket `lab-5rj.4` (parent `lab-5rj`, the teaching standard `lab-sf8`). Written 20 December
2026 by a design agent to whom the owner delegated the design choices, and corrected
the same day by an independent design review (its changes are in this file and the
plan; the facts it re-checked say so). The calls made for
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
matched the Hub's published git blob id. The design review fetched them again, and the
example picture (173,131 bytes), on 20 December 2026: every SHA-256 in this document
matched.

### SAM 3 (`facebook/sam3`)

| Fact | Value | How it was checked |
| --- | --- | --- |
| Gated | Yes, `"gated": "manual"`: the person signs in, accepts the conditions and agrees to share their Hub information under Meta's privacy policy; the owners approve by hand | `https://huggingface.co/api/models/facebook/sam3` and the model page `https://huggingface.co/facebook/sam3` ("You need to agree to share your Hugging Face information to access this model") |
| The card itself | **Shown to anyone on the model page** (rendered, no sign-in), though the raw `README.md` file (26,038 bytes) returns HTTP 401 without access. The rendered card is what the owner saw: about 20 code blocks under these headings: "Basic Usage" (Meta's own `sam3` package, image and video); "Usage with 🤗 Transformers" → "SAM3 - Promptable Concept Segmentation (PCS) for Images" ("Text-Only Prompts", "Single Bounding Box Prompt", "Multiple Box Prompts (Positive and Negative)", "Combined Prompts (Text + Negative Box)", "Batched Inference with Text Prompts", "Batched Mixed Prompts", "Semantic Segmentation Output"); "SAM3 Video - …" ("Pre-loaded Video Inference", "Streaming Video Inference"); "SAM3 Tracker - Promptable Visual Segmentation (PVS) for Images" ("Automatic Mask Generation with Pipeline", "Basic Image Segmentation", "Batch Inference"); "SAM3 Tracker Video - …" ("Basic Video Tracking", "Multi-Object Video Tracking", "Streaming Video Inference"). The card's "Text-Only Prompts" block is line for line identical to the transformers docs excerpt below (compared 20 December 2026) | `https://huggingface.co/facebook/sam3` (HTML, read by the reviewer without signing in); `https://huggingface.co/facebook/sam3/raw/3c879f3…/README.md` (401) |
| Task tag | `mask-generation` (library `transformers`) | the API |
| Revision | `3c879f39826c281e95690f02c7821c4de09afae7`, last modified 20 November 2025 | the API above |
| Size | 0.9B parameters stored as F32; `model.safetensors` 3,439,938,512 bytes (the repository also holds `sam3.pt`, 3,450,062,241 bytes, for Meta's own package) | the API with `?blobs=true`; the model page |
| Licence | "SAM License" (the Hub says `other`): royalty-free use, modification and redistribution, with the licence passed on; forbids military, weapons, nuclear, espionage and ITAR uses and reverse engineering | `https://github.com/facebookresearch/sam3/blob/main/LICENSE` |
| Library | transformers `Sam3Model` and `Sam3Processor`, which first appear in transformers **v5.0.0** (not in v4.57.6, the version every lab environment pins); also Meta's `sam3` package | `src/transformers/models/sam3/__init__.py` exists at tag `v5.0.0` and not at `v4.57.6` on GitHub; `docs/source/en/model_doc/sam3.md` at `v5.0.0` says "added to Hugging Face Transformers on 2025-11-19" |
| Example code | "Text-Only Prompts": image plus `text="ear"` in, `post_process_instance_segmentation` gives masks, boxes and scores, one per object found. Its picture is a different COCO image (`000000077595.jpg`), fetched with `requests` | `docs/source/en/model_doc/sam3.md` at `v5.0.0`: the section is lines 42 to 78; the code inside the fence is lines **45 to 77** (whole file's SHA-256 `8faeb3724ce2b2c1d0b7412e2ecd76f6c1334b23aef3e073268766578c006fde`) |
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
| Example code | The card has none; it says "Refer to the documentation". The example is the docstring of `CLIPSegForImageSegmentation.forward`, `src/transformers/models/clipseg/modeling_clipseg.py` at `v4.57.6`: the fence is lines 1250 to 1270, the example inside it lines **1251 to 1269**, of which line 1269 (`torch.Size([3, 352, 352])`) is printed output, not code (whole file's SHA-256 `ccd9cd44258510c49bb8394044a444141540239b168b3bbe00cb652af46c1a6e`). It fetches its picture with `load_image(url)` and never calls a sigmoid | GitHub at tag `v4.57.6` |
| Image size | The processor resizes to 352 × 352 (`preprocessor_config.json`: `ViTImageProcessor`, `size` 352 × 352, ImageNet mean and std); the output is one 352 × 352 grid of logits per phrase (the docstring prints `torch.Size([3, 352, 352])` for three phrases; the decoder's `squeeze(1)` keeps the batch axis) | the files at the revision; the source |
| Text length | At most 77 tokens per phrase (`text_config.max_position_embeddings`; `tokenizer_config.json` `model_max_length` 77). The example pads (`padding=True`) and does not truncate, so a longer phrase is an error in the model, not silently cut | `config.json`, `tokenizer_config.json` |
| Processor classes | `tokenizer_config.json` names `CLIPTokenizer` (the repository has `vocab.json` and `merges.txt`, no `tokenizer.json`); `preprocessor_config.json` names `ViTImageProcessor`. Which classes transformers 4.57.6 actually builds (fast tokeniser converted from the two files; the slow image processor when torchvision is absent, as in this environment) is recorded by the first real run, not assumed | the files at the revision; `models/auto/image_processing_auto.py` at `v4.57.6` |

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
grid of scores per phrase, 352 × 352 squares, stretched over the picture; SAM 3's
example gives a separate mask, box and score for **each** object it finds, resized to
the picture's own size (the docs' own comment). Because CLIPSeg has one grid per phrase,
it cannot say that there are two cats; SAM 3's output has a mask per object. The steps
of the code are the same. (Words such as "sharp" or "blurry" are not used: neither
model's quality on this picture has been measured by the lab, and SAM 3 is not run.)

Memory and time for CLIPSeg on the owner's Mac: **not measured yet**. From the file size
the weights are 603 MB in F32 (about 151 million numbers); the lab measures the run's
time per stage and the child's peak memory in task 6 of the plan and shows those, never an
estimate, on the page.

### Other models considered for the stand-in

| Model | Why not first |
| --- | --- |
| `facebook/sam-vit-base` (SAM 1; rev `70c1a07f…`; Apache-2.0; ungated; 374,979,480-byte safetensors; transformers `SamModel`) | The same family as SAM 3 and its card has transformers code, but the prompt is a point clicked on the image, not a phrase. **The first model to add after release** (a ticket below): it shows separate masks with scores, which CLIPSeg cannot. |
| `facebook/sam2.1-hiera-tiny` (Apache-2.0; rev `de431c40…`; 155,908,064-byte safetensors) | Point or box prompts, not a phrase. Its card has both Meta's `sam2` package and transformers code (`Sam2Model`, `Sam2Processor`; `models/sam2` exists at transformers `v4.57.6`), so it is the smallest SAM-family model the lab's pinned library can run: a strong candidate, beside SAM 1, for the "by click" follow-up. (Corrected by review on 20 December 2026: the first draft said its card used only the `sam2` package.) |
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

All from the Hub API on 20 December 2026 (revisions, licences, task tags and safetensors
sizes were checked again by the design review the same day and matched). Rows marked No
say so on the page.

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
lab." The next sentence says the swap plainly, before any step: "The model you may have
been looking at, SAM 3, needs approval from Meta and a newer version of the library than
the lab has, so the lab cannot run it. This page runs CLIPSeg, a smaller open model that
also takes a picture and a phrase, and explains SAM 3's code beside it without running
it." Then a `LearningFlow` of the steps: **the card → the code → run it here → run it
yourself**, and a fifth, **other kinds of model**, and a labelled diagram of the one
example's path (picture and phrases → processor → tensors → model → logits → the lab's
sigmoid and threshold → coloured squares), each box naming its file or line, as
`lab-sf8` asks.

**The one example followed throughout (call):** the example in the library's own
docstring: the image `http://images.cocodataset.org/val2017/000000039769.jpg` (640 × 480
JPEG, 173,131 bytes, SHA-256 `dea9e7ef97386345f7cff32f9055da4982da5471c48d575146c796ab4563b04e`,
two cats on a pink blanket with two remote controls) and the phrases "a cat", "a remote",
"a blanket". The picture is "Cats and remote controllers" by DocChewbacca on Flickr
(`https://www.flickr.com/photo.gne?id=210383891`), licensed **CC BY-SA 2.0**: COCO's
val2017 annotations give it licence id 5 (Attribution-ShareAlike) and the Flickr page
says "Some rights reserved" linked to CC BY-SA 2.0 (both read by the design review on
20 December 2026; the COCO record was read through a public mirror of the annotations,
`phiyodr/coco2017` on the Hub, and task 2 confirms it against COCO's own
`annotations_trainval2017` listing if it can, else keeps the Flickr page as the source).
The page shows that attribution and licence wherever the picture appears. The lab does
not ship the image; **Fetch the example picture** downloads it from that address when the
person presses it, through Downloads, and checks size and SHA-256. The address is plain
`http`: `https://images.cocodataset.org` did not answer on 20 December 2026, so the
SHA-256 is what makes the file trustworthy, and the button says the address is not
encrypted. Every other screen can use the person's own image instead.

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
- States: loading; status could not be read (error); not downloaded; downloading
  (progress, Pause, Cancel through Downloads); verifying; ready; a download that failed
  (the Downloads error, with Try again); a file that failed its check ("Its SHA-256 did
  not match. Remove and download again"); files changed on disk after verifying (the
  same action); not enough disk (the refusal names the free space and the size); the
  Hub could not be reached (Downloads' own error); download turned off (Docker setting).
  The example picture has the same states.

### Step 2: read the code

- **A map of SAM 3's card first**, because that is where the owner got lost: the card's
  section headings as recorded above, grouped by what they need (Meta's `sam3` package
  or transformers; image or video; a phrase, a box or a click), with one line: "You need
  one block: the transformers 'Text-Only Prompts' example for a picture and a phrase.
  The others are variations: other prompts, several pictures at once, video, or the
  other library." The headings are recorded facts with their date; the card's prose and
  its other code are not copied.
- The pinned example, one line per row, as a list the arrow keys move through; Enter or
  click selects a line. The display rule, applied to the verbatim excerpt (the page says
  so): remove the docstring's common indentation, then a leading `>>> ` or `... `
  (a bare `...` becomes an empty line); a line with no prompt is **printed output**, shown
  as "the library's example prints this", not as code (CLIPSeg's line 1269). The selected line has the "selected code line" mark (`DESIGN.md`: a side rule is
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
- **What the lab's run changes from the example**, as a short list beside it, each tied
  to a line: the picture comes from a local file, not `load_image(url)`;
  `from_pretrained` gets the lab's folder with `local_files_only=True` and
  `use_safetensors=True` instead of the Hub name; the sigmoid and threshold are added.
  Everything else is the example's own call.
- After a run, "what comes out" shows the run's real shapes and dtypes (for example
  `pixel_values: float32 [3, 3, 352, 352]`), marked "from your run at 14:02".
  Before a run it shows only what the source says.
- **Same steps in SAM 3's example**: a switch showing SAM 3's "Text-Only Prompts" example
  (v5.0.0 docs, lines 45 to 77, the code inside the fence; the same text as the card's
  block of that name) with each line tagged by the same step names and an
  explanation of its own, including `device_map`, `.to(device)` and
  `post_process_instance_segmentation` (the step CLIPSeg lacks). Marked: "Not run in the
  lab; shapes are not shown because the lab has not run it."
- The install line: what `pip install transformers` would do outside the lab, and that the
  lab instead uses a locked environment, with its exact versions.

### Step 3: run it here

- **Picture:** Choose a picture (PNG or JPEG, at most 10 MiB and 4,096 pixels a side), or
  **Use the example picture** once fetched. The preview is drawn on a canvas from
  `createImageBitmap(file, {imageOrientation: "from-image"})` (the content policy allows
  `img-src 'self' data:` only, and a canvas needs neither), so the preview is turned by
  its EXIF orientation as the child's `ImageOps.exif_transpose` turns it; the overlay is
  drawn at the width and height the child reports. A line says: "Your picture stays on this computer. The lab
  sends it to its own model process, which cannot reach the network."
- **Phrases:** one to four, each 1 to 60 characters; the example's three are filled in for
  the example picture; empty with a hint for the person's own.
- **Run** (primary). The run does not wait or queue: it takes the shared model slot at
  once or is refused. The refusal says which, as far as the lab can tell without changing
  locked files: "A training run is using the model slot" or "Training runs are waiting"
  (from `worker.work_status()`), else "Another model job is using the model slot" (the
  locked `training_busy` and `model_slot_busy` errors do not name their holder). While it
  runs: the stages as a list that fills in, each with its measured time: check the model
  files, start the process, load the processor, load the weights, prepare the inputs
  (with the tensors' shapes), call the model (with the output shape), turn the logits
  into scores. **Stop** ends it at once.
- **Result:** the picture with one coloured layer per phrase (`--series-1` to
  `--series-4`, each named in a legend below with its phrase, and each drawn with an
  outline as well as a fill so colour is not the only mark). Per-phrase show and hide.
  A **threshold** slider (0.05 to 0.95, step 0.05, default 0.5, its value written beside
  it) decides which grid cells count as "in the mask", with a line: "CLIPSeg gives a
  logit for each of 352 × 352 squares. The lab turns each into a score between 0 and 1
  with a sigmoid and colours the squares whose score is at least the threshold. The
  score is the model's output, not a measured probability that the thing is there. The
  library's example stops before this step."
- **The numbers, always beside the picture** (the accessible alternative and the check),
  one row per phrase, in a `TableScroll`: highest score, its square (row, column of
  0–351) and where that is in the picture's pixels; mean score; squares at or above the
  threshold (count and share of 123,904); the box around them in the picture's pixels;
  lowest and highest logit. A keyboard read-out: focus the picture and the arrow keys move
  a cursor square by square (Shift moves 16), announcing, for example, "row 120, column
  200: a cat 0.91, a remote 0.02, a blanket 0.33" (the format only: these numbers are
  not measured).
- **What was measured:** per stage time, the child's peak resident memory (sampled every
  125 ms; "sampled, so a short peak can be missed"), the device (`cpu`), the versions and
  the model revision.
- States: loading; no picture chosen (empty, with Choose a picture); picture refused
  before sending (not PNG or JPEG, over 10 MiB, over 4,096 pixels a side); model not
  downloaded, still downloading, or changed (refusal linking to step 1); environment not
  installed (refusal with the exact `uv sync` command and `MODELLAB_HUB_MODELS_PYTHON`,
  and how the page will show it worked); not available on this computer (no
  `sandbox-exec`: Linux, Docker), using `MacOnly`; too little free memory to start; the
  slot is busy (refused, as above); running; stopped; failed (unreadable picture, too
  large once decoded, a phrase over 77 tokens, deadline passed, memory backstop passed,
  the process ended with an error), each with what to do; teardown not confirmed (the
  slot stays held; "Restart the lab to free the slot. When it starts, the lab checks
  whether the model process has ended." since locked batch 4 of 25 December 2026, which
  replaced "Restart the lab; if this stays, restart the computer");
  result; the last result reopened after a reload (its picture read back from the job
  folder, below).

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

It prints the same table as step 3. The page says that `uv sync` downloads the locked
packages the first time (about 175 MB of wheels, from PyPI and the PyTorch index, when
the person runs it in Terminal) and that the second command is offline. The commands
come from one file, `examples/hub_models/reproduce.json`, which the page shows and the
examples suite runs as written (with the tiny model, and with the real model when its
folder is given), so the page cannot show a command nobody ran. The script and the
lab's model process call the same function (`segment` in
`examples/hub_models/clipseg_segment.py`), so they cannot drift; a test runs both on a
small random-weight CLIPSeg and compares every number. The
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
tour models, the recorded facts above with the date; SAM 3's card headings; the example
picture with its attribution and licence. It is read at start; a test checks it against
its schema.

The excerpts are stored **verbatim**: the exact upstream lines, indentation and prompts
included, joined with `\n` and ending in one `\n`, as `.txt` files (they are not valid
Python). Measured by the design review on 20 December 2026 from the tagged files:

| Excerpt | Lines | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt` | `modeling_clipseg.py` 1251–1269 | 806 | `9237320825b6ca010dcddfa65626e7cbad5f921ce8a053cdaa2ac471c5b833fd` |
| `examples/hub_models/pinned/sam3_text_prompt_example_v5.0.0.txt` | `docs/source/en/model_doc/sam3.md` 45–77 | 1,121 | `c7a0b279be9a8fa5fd66d09fe74c9f38bf976fd266b7b1b02b4b86d2a19a4eb5` |

The page applies the display rule in step 2; the hash is of the verbatim bytes, so
anyone can check it against the tag.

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

Verification is in two places. The status route only compares each published file's
`stat` (size, inode, modification time) with the receipt, so opening the page reads no
file bytes; a difference shows "changed". Every run re-hashes all 8 files in full
against the manifest after it holds the slot and before the child starts (the stage
"check the model files", timed and shown), and refuses with "the model files changed"
on any difference. A partial or failed download is never published: Downloads keeps it
in its own folder until it completes and matches its SHA-256. A URL names the commit, not
`main`, so a moved `main` cannot change what is fetched; a deleted revision makes the
download fail with Downloads' error. Files are 0444 in a 0500 folder; the gap between
the re-hash and the child's own read is the residual risk, named in "Risks".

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
  through the worker's public `worker.auxiliary_operation(operation_id, cancelled)`
  (which calls the locked `training.auxiliary.operation(..., heavy=True)`: it refuses at
  once, never queues, never jumps queued runs, and runs the prior-job guard
  `assert_jobs_settled`) and the shared native flock (`modellab-chat-native-<uid>.lock`
  in the temporary folder, opened and checked exactly as `NativeWorker._acquire_model_slot`
  does), which the child inherits. **(call)** This uses the locked `auxiliary.py`,
  `chat_process.py` and `chat_ownership.py` as they are. The lease must be used as the
  locked code expects, or it fails:
  - before launch, `lease.assert_active()` and `lease.register_owner(process_record,
    settled)`, where `settled()` is true only once the child's exit is confirmed by
    `waitid(WNOWAIT)` and its group reaped;
  - the supervisor treats `lease.cancelled` (set when the lab shuts down) like Stop;
  - after teardown, `lease.confirm_teardown()`, then the context exits and releases.
    Without `confirm_teardown` the locked `release()` raises and the slot stays held,
    which is the intended behaviour only when teardown truly cannot be confirmed.

  What this does and does not guarantee, said in the guide as well:
  - While the lab's supervisor is alive, no training run, GPT-2 or own-examples job,
    chat export or chat lesson native job can run beside a Hub run, and a Hub run
    cannot start beside any of them: they hold the same lease or the same flock. A
    queued training run starts when the Hub run releases the slot (the locked
    `_hand_over_in_background`). `/api/system` shows the lab busy and Delete lab data
    refuses while the lease is held, because both read `worker.work_status()`.
  - Explore, the MiniLM sessions and the Knowledge-base lab's model work do not use this
    slot today, so they can run beside a Hub run, as they can beside training. The
    free-memory check at start (below) is the only guard there.
  - If the lab itself dies while a child runs, the child keeps the flock, which blocks
    only the chat lesson's native jobs. The locked prior-job guard does not look in
    `hub-lesson/jobs/`, so a training run or Delete lab data would not see it. To bound
    this without editing locked files: the child exits on its own when its deadline plus
    10 seconds passes or when its parent process changes (`os.getppid()` checked every
    second), and the lesson's start-up sweep never deletes a job folder without a
    confirmed `supervisor.json` while the native flock is held by someone else; it
    reports "an earlier Hub run may still be ending". Adding `hub-lesson/jobs/` to
    `chat_ownership`'s guard closes the gap fully; that edits the `gpt2_product` lock
    and is put to the owner (decision 8).
- **Limits:** picture at most 10 MiB, PNG or JPEG by its first bytes, at most 4,096 pixels
  a side and 16,777,216 pixels. The server checks the header itself (it has no Pillow): a
  small parser reads the PNG `IHDR` or the JPEG `SOFn` marker and refuses anything else,
  a truncated header, or more than one frame type. The child checks again before
  decoding: `Image.open(path, formats=["PNG", "JPEG"])` reads only the header, the child
  refuses if either side is over 4,096 or the product over 16,777,216, and only then calls
  `load()`. `Image.MAX_IMAGE_PIXELS` alone is **not** enough: Pillow raises
  `DecompressionBombError` only above twice that value and merely warns between one and
  two times, so the child also turns `DecompressionBombWarning` into an error. EXIF and
  other metadata are read only by `exif_transpose`; the reply carries width and height,
  never the metadata, and nothing in the job folder is sent anywhere. 1 to 4 phrases of 1 to 60 characters, each at most 77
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
(as uploads are, except a folder whose exit is not confirmed, above), by Storage, and by
Delete lab data. The page says all this in one disclosure. The model process cannot
reach the network.

To draw the latest result again after a reload, the page fetches
`GET /api/hub-lesson/runs/latest/picture` (same origin, `Cache-Control: no-store`,
`X-Content-Type-Options: nosniff`, the content type from the checked first bytes) and
decodes it with `createImageBitmap`; the address names no file and carries nothing
about the picture.

### How the lesson's text stays true

- The pinned example's excerpts are stored in the repository verbatim, with their
  source tag, path, line range and SHA-256 in the manifest
  (`examples/hub_models/pinned/clipseg_forward_example_v4.57.6.txt`,
  `sam3_text_prompt_example_v5.0.0.txt`); both are Apache-2.0 (transformers). A server
  test (it runs on GitHub) fails if an excerpt's hash differs from the manifest; a web
  test fails if an explanation's line text differs from the displayed line, if a line
  has no explanation, or if a printed-output line is explained as code.
- Each explanation names its source: a file and line of transformers v4.57.6 or v5.0.0, or
  "measured by the lab's run".
- SAM 3's card prose and code are not copied into the lab (the raw card cannot be read
  without access and no licence for the card text is stated). Its section headings are
  recorded as facts with their date for the card map, and its "Text-Only Prompts" code
  is explained from the identical Apache-2.0 docs excerpt.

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
  outbound request on opening the page. The end-to-end server is started with
  `MODELLAB_HUB_MODELS_PYTHON` pointing at a path that does not exist, so the
  not-installed state is the same on the owner's Mac (where the environment may be
  installed) as on Linux; on Linux the page shows "not available on this computer"
  first, and the spec accepts whichever the platform gives, naming which.
- **Skip with a stated reason (`server/tests/prerequisites.py`):** the sandboxed real
  child (a new `needs_macos_sandbox_and_hub_runtime`; not the existing
  `needs_macos_sandbox`, which also requires the standard-tools environment); the
  real-model run (`needs_clipseg_files`, from `MODELLAB_TEST_CLIPSEG_DIR`).
- **In `examples/hub_models/tests` (run by hand, like the standard-tools suite):**
  `segment` on a random-weight CLIPSeg built from a tiny `CLIPSegConfig` in the test (no
  download): shapes, sigmoid, statistics, threshold edge cases; the script and the
  child give identical output; the real model on the example picture when
  `MODELLAB_TEST_CLIPSEG_DIR` is set.

## Glossary

New entries in `docs/glossary.md`: **Model card**; **Gated model** (beside "Gated
dataset", which is updated to point to it; the alias "gated" already belongs to Gated
dataset, so the new entry takes no bare "gated" alias); **Image segmentation** and **Segmentation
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
7. Later, not in this plan: SAM 1 (`facebook/sam-vit-base`) or SAM 2.1 tiny
   (`facebook/sam2.1-hiera-tiny`, both runnable with transformers 4.57.6) by click; add
   `hub-lesson/jobs/` to the prior-job guard if the owner approves the locked change
   (decision 8); run SAM 3 with the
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
   `scripts/relock.py --check` finds every `runtime/*/source-hashes.json` by itself, so
   the new lock is checked with no script change; `measurement.json` records the lock's
   identity and a test fails if they differ, which is what makes the lock mean something.
7. **CPU only** in the first release.
8. **No locked file edited**: the run uses the worker's public
   `auxiliary_operation` (the locked `auxiliary.operation` with `heavy=True`) rather than
   adding a kind to `auxiliary.job`, and relies on the inherited native flock, the
   child's own deadline and parent check, and the lesson's careful sweep rather than
   adding its folder to `chat_ownership`'s prior-job guard. The design review found this
   sound while the lab runs, with one gap after a crash of the lab itself (see "The
   model process"). Recommendation: build as designed now; approve the one-line
   `chat_ownership` change (and its relock of `gpt2_product`) as a separate follow-up.
9. **First release narrow**: one model run end to end; the tour is a table.
10. **A map of SAM 3's card** (its section headings, recorded and dated) in the code
    step, so the person learns which of its 20 or so code blocks to read. Added by the
    design review because the rendered card is public and is what the owner saw.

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
  discards error output, and the first real run confirms it loads offline and records
  the tokeniser and image processor classes it built.
- The re-hash before launch and the child's own read of the weights are separate reads;
  a process running as the same user could swap a file between them. The folder is lab
  owned, read-only and outside any shared location; this is the same trust as every
  other pinned model in the lab.
- SAM 3's card headings may change on the Hub; Check the Hub now reports the card's
  revision, and the map says the date it was recorded.
- The example picture is CC BY-SA 2.0: the page must show its attribution wherever it
  is drawn. The lab does not ship it.
