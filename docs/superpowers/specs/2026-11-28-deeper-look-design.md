# Deeper look: design

Date: 2026-11-28. Status: approved by the owner, 2026-11-28. Builds on
[the model lab design](2026-11-28-model-lab-design.md), which stays in force: its goals,
non-goals, anti-goals and constraints apply here unless this document says otherwise.

## Intent

The lab today lets a person train a small GPT and look at the results of each stage.
The owner wants to go further in: to see the arithmetic itself, to watch a single
training step happen, to take the model apart and break it, and to come away able to
build one. It is "a playground to tweak, break and train a model so I could build my
own after".

The owner also wants the common open-source AI stack explained inside the app, layer by
layer, and to train on text other than Outpost's guides.

The model this produces will still be a poor writer. That is accepted; see "Where this
is going" for the parts of the programme meant to produce something Outpost can use.

## Where this is going (the programme, in order)

The owner's aim, stated on 2026-11-28: after playing with and reading this tool, to
understand how AI works and how companies use it now, in enough depth to work at an AI
company. The lab is a learning tool and a public portfolio piece; it cannot promise a
job, and says so.

1. **Deeper look** (this design).
2. **Other models and comparison**: connectors, each switched on by the person, to
   models the lab did not train: Ollama on the same machine, open models loaded locally
   through Hugging Face `transformers` (GPT-2 first: the same shape as the lab's model,
   a hundred times larger), and Claude through its API with the person's own key. A
   Compare-models view: what each writes for the same prompt, next-token odds where a
   provider exposes them, parameters, training-data scale, speed and cost. Local open
   models get every Explore view their adapter can support. **Thinking models** (the
   owner's brief, 2026-11-29): a section on models that reason before they answer
   (open ones through Ollama, and Claude's extended thinking). It shows that the
   thinking is ordinary tokens written first by the same next-token predictor: the
   thinking text beside the answer, its token count, time and cost, and its share of
   the context in the context inspector; the same question asked with thinking on and
   off; and where thinking helps (multi-step problems) and where it only costs.
   The lab's own models take part too (the owner, 2026-11-29: "if my models can do
   it but it's just crap that's fine"): a run trained on text laid out as question,
   reasoning, answer writes its reasoning first in the same way, and its poor result
   is shown honestly beside the real models as the same mechanism at a small size.
   **Which tool runs which model** (the owner's question about facebook/sam3,
   2026-11-29): Ollama runs language models packaged as GGUF, and nothing else. Any
   other model on the Hub, such as SAM 3 (an image and video segmentation model, 0.9
   billion parameters, gated, run with `transformers` or Meta's own package), is
   loaded with the library its model card names. The connector page says this for
   each model it lists, and one non-language model (SAM 3 if the person has been
   granted access, else an open segmentation model) can be run on an image to show
   that "a model" is not always a chat model. Needs the person's Hub access token.
   **Using a model from the Hub** (the owner's brief, 2026-11-29, on SAM 3's page: "I
   have no idea how to use that... bunch of python examples and I just don't
   understand so can we somehow fold that into this"). Large enough to be designed as
   its own part of this project, or split off as its own project when this one is
   designed. For any model on the Hub the lab should take a person from its page to a
   result they can see:
   - **Read the model card with them**: what kind of model it is (the task tag), what
     goes in and what comes out, its size and what hardware that needs, its licence,
     whether it is gated and how to get access, and which library runs it.
   - **The page's Python, explained**: the example code shown beside a line-by-line
     explanation in plain words (install; the processor that turns an image or text
     into numbers; loading the weights; choosing the device and number format;
     calling the model; turning its output back into something a person can use),
     each term linked to where the lab already teaches it on its own small model.
   - **Run it here**: the same steps run by the lab with the person's own input and
     the result drawn (for SAM 3: an image and a phrase in, the masks and boxes drawn
     over the image out), with the shapes and sizes of what passed between the steps,
     how long each took and the memory used, and the exact script to run it without
     the lab ("Reproduce this").
   - **A tour of the main kinds of model**, one small open model each, all through the
     same three steps: text generation, embeddings, classification, translation or
     summarising, speech to text, image classification, image segmentation, and
     image generation where the machine can manage it.
   - Honest limits: a model too large for the machine says so before downloading
     (using the downloads page), and a gated one says what to do.
3. **A fleet of machines** (the owner's brief, 2026-11-29: "if we have multiple
   clients I want that also to be a thing so I can manage a fleet"): one lab acting as
   the control point for several machines each running the lab (a Mac, a Linux machine
   with an NVIDIA card, a Raspberry Pi, a container). Add a machine by its address and
   access token; see every machine's state at a glance (reachable or not, hardware,
   lab version, what it is training, its queue, free disk); send a run or a guided
   experiment to a chosen machine or to whichever is free; follow all of them live;
   bring a run's results back to compare across machines (tokens per second, time to
   reach a given loss, memory, where the bottleneck is); and see when machines run
   different versions. Builds on network mode (this design, section Q), whose token
   and system report are shaped with this in mind. Teaches the hardware and operations
   side: why accelerators matter and when they do not, and what scheduling work across
   machines involves.
4. **Embedding model lab** (the owner's brief, 2026-11-28): Outpost's search by meaning
   uses all-MiniLM-L6-v2, a small sentence-embedding model from the Sentence
   Transformers project (384 dimensions, 256 tokens, mean pooling), shipped as an ONNX
   file quantised to 8 bits (about 23 MB) and run with onnxruntime-web. The lab should
   (a) train a model of that kind from scratch, hand-written, to show how one is made
   and the vector space it learns; (b) load all-MiniLM-L6-v2 itself, show what is
   inside it, and fine-tune it on pairs of questions and the passages that answer them;
   (c) export a tuned model in exactly the form Outpost loads (ONNX, 8-bit, the same
   tokeniser files and pooling) and score it with Outpost's own search evaluation
   (`scripts/search-eval`, 95 graded questions, nDCG@5) against the built-in model, so
   that a tuned model replaces the built-in one only if it measurably wins.
5. **Tuning lab**: fine-tuning small open models (full and low-rank); export for Ollama.
   Includes how a model is taught to think: fine-tuning on examples that carry the
   reasoning before the answer, and comparing the tuned model with and without it.
   **The model tree, made by hand** (the owner's brief, 2026-11-29, on the "Model
   tree" box of a Hub model page: "I don't understand these either so make sure
   making whatever they are is added"). The four kinds of model derived from a base
   model, each made in the lab from the same base, measured, and compared:
   - a **fine-tune**: every weight trained further on new data; the result is a whole
     new copy of the model. Shown: which weights moved and by how much, what was
     gained on the new data and what was lost on the old.
   - an **adapter** (LoRA first): the base is frozen and a small pair of matrices is
     trained beside chosen layers; the result is a file a hundredth of the size that
     only works with its base. Shown: the arithmetic of the low-rank update, the
     trainable share of the weights, rank against quality, and merging the adapter
     back into the base.
   - a **merge**: two fine-tunes of the same base combined without training
     (averaging first, then one named method), with what the merged model keeps
     from each.
   - a **quantisation**: the same weights stored in fewer bits (16, 8, 4): size on
     disk, memory, speed, and the loss in quality measured, with the histogram of a
     layer's weights before and after and the rounding error. This is what GGUF
     files for Ollama and the 8-bit ONNX file Outpost loads are.
   The lab's own small transformer is the first base, so every step is visible, then
   one small open model. The model-card reader in "Using a model from the Hub"
   explains the tree on any model's page with links to these.
6. **Knowledge-base lab**: how a company puts a model to work on its own documents,
   with Outpost's guides as the knowledge base: chunking, embeddings, search, answers
   with citations, evaluation against a question set, a strong model generating
   training data and judging answers, and the measured comparison of prompting,
   retrieval, fine-tuning and their combination, with cost and latency.
7. **Agents lab** (the owner's brief, 2026-11-28: "what companies are doing with the
   agentic thing"): an agent is a model run in a loop that can call tools and act on
   the results. The lab shows that loop with nothing hidden: the tools described to the
   model, the model's decision to call one, the call, the result fed back, and the next
   decision, as a trace that can be stepped through; then the things companies build
   on it: tool design, planning and multi-step tasks, memory, retrieval as a tool,
   several agents working together, the Model Context Protocol, guardrails and
   permissions, evaluating whether an agent did the job, cost and failure modes.
   Outpost already offers read-only tools to a model and to other programs over MCP,
   so Outpost's own tools are the worked example. Needs a capable model through a
   connector (project 2).
8. **Industry track**: a written curriculum tied to the labs: how training at scale
   differs from this, serving and cost, evaluation and safety, the roles in an AI
   company, and interview-style exercises. Includes experiment tracking as teams do it:
   sending a run's metrics to TensorBoard, trackio or Weights & Biases and seeing what
   those tools add. Claims about industry practice are sourced and dated.
   **Models that are not neural networks** (the owner's question, 2026-11-29: "not
   all are neural networks are they?"): a hands-on section on the other families
   companies still use every day, mostly on tables of numbers: linear and logistic
   regression, decision trees, random forests and gradient-boosted trees, nearest
   neighbours, clustering, naive Bayes. Each trained in the lab on a small table with
   scikit-learn, drawn (the line, the tree, the clusters), and set beside a small
   neural network on the same data, with when a company would pick which (data size,
   tables against text and images, cost, the need to explain a decision). For text,
   a model that only counts which token follows which (an n-gram model) is trained on
   the same dataset as the lab's transformer and scored with the same loss, so the
   person sees what the neural network adds over counting.
9. **A narrow model for Outpost**: a tiny from-scratch model for typo correction and
   search-box completion.
10. **Audit, then refactoring**: a full audit of the codebase to the owner's written
   brief (findings by severity with evidence, effort and regression risk; Beads tickets;
   an implementation plan; no code changed during the audit), then refactoring only
   when authorised.

Projects 2 to 9 each get their own design. From project 2 the lab may connect outside
the machine, but only through a connector the person has switched on, each stating what
is sent where; with none switched on the lab is as offline as it is today. Projects 4,
5, 6 and 9 share a stated goal: **export what is trained in a form Outpost can load,
and score it with Outpost's own tests**.

## Other tools: learn from them, link to them

The owner named tools to take inspiration from and to send the learner to where they
do something better (2026-11-28): TensorFlow Playground, Transformer Explainer,
TensorBloom, Weights & Biases, TensorBoard, trackio and LLaMA-Factory. The rule for
this and every later project:

- Where another tool shows an idea better or at a scale this lab cannot, the relevant
  panel and guide say so and link to it ("See this at full size in …"), with one line
  on what to look at there. A **Resources** page collects them by topic.
- Every link is opened and checked when it is added, described from what is actually
  there, and dated. Nothing is described from memory.
- Ideas worth borrowing are named as borrowed. For this project: instant feedback when
  a setting changes (TensorFlow Playground) for the break-it switches and the odds
  controls; the guided, animated single pass (Transformer Explainer) for the
  Walkthrough; run comparison and tracked settings (Weights & Biases, TensorBoard,
  trackio) for Compare runs; and a point-and-click fine-tuning flow (LLaMA-Factory) for
  the later tuning lab.

## Goals

- Every number on a new screen can be traced to a line of code the person can read, and
  reproduced by a snippet the person can run.
- A person can change one thing about a model or its training and see what that did.
- A person can remove a part of the architecture and see why it is there.
- A person who works through the exercises has written each part of a GPT themselves.
- Any text the person has can become a dataset.
- The app explains the layers of a typical AI application and says honestly which of
  them it demonstrates.

## Non-goals

- A better model. Nothing here improves output quality.
- New model kinds, open models, embeddings, retrieval (projects 2 to 4).
- Notebooks inside the app, or running the person's code in the app.
- Downloading models (project 2), crawling a site (one address is one page or file),
  or fetching anything the person did not ask for.

## Anti-goals

- **Pictures of made-up numbers.** Every value shown is computed from the person's own
  checkpoint and prompt. No illustrative data.
- **A walkthrough that drifts from the code.** If the steps on screen and the code could
  disagree, a test must fail.
- **Cleverness added to the teaching code.** The switches and hooks this design adds to
  `model/gpt.py` and `training/loop.py` must leave them as readable as they are now. If
  a feature cannot be added plainly, it goes in a separate file that wraps the model.
- **Experiments with no stated lesson.** A switch or preset that breaks the model says
  what to look for and why it happens.

## Constraints

As the model lab, with one change the owner made on 2026-11-28: **the model lab may use
the internet.** Outpost itself must work offline; this is a training tool and need not.
The rule is now: the lab connects out only as the direct result of something the person
does (downloading a text or, later, a model; calling a model provider), says what it is
fetching or sending and where, and never connects on its own. It still listens on the
loopback address only and keeps its Host and Origin checks; that is about who can reach
the lab, not what the lab can reach.

Otherwise unchanged: one person, files on disk, CPU-only tests in a few minutes that
need no network, no black boxes in the teaching code, British spelling, every screen
has loading, empty and error states and an explanation. Inspection stays on the CPU.
All new server work on a checkpoint must be bounded: no request may take more than a
few seconds on a Medium model on a laptop CPU without being a background task with
progress.

## Approaches

1. **Extend the existing app** with new Explore panels, a new training view, new routes
   and docs. *Chosen.* The model, adapter, excerpt and explain-panel machinery already
   exist; everything here is another view of the same checkpoints.
2. **A separate notebook-based companion.** Good for running code, but it splits the
   lab in two and loses the live link between a picture and the model on screen.
3. **Adopt an interpretability library** (for example TransformerLens) for attribution
   and ablation. It would do more with less code, but it is a black box in exactly the
   place this project exists to open, and it expects models in its own format.

The owner left the how to the builder; option 1 is the builder's call. The second is
kept in a small form as runnable example scripts.

## What gets built

### A. Follow one token (Explore → "Walkthrough")

For the chosen prompt and token, every operation of the forward pass in order, each as
a step:

`look up token embedding → look up position embedding → add → [for each block: layer
norm → query, key, value → scores → mask → softmax → weighted sum of values → output
projection → add to the stream → layer norm → MLP up → GELU → MLP down → add to the
stream] → final layer norm → unembed → softmax`

Each step shows: its formula in the code's own names; the shapes; the actual input and
output values for the chosen token (a vector as a strip of numbers with a heat tint,
readable exactly on hover or focus; a matrix as a small heatmap with the row in use
marked); a one-sentence statement of what just happened in terms of this prompt ("the
score against 'm' is the largest, 3.1"); and the code excerpt with the executing line
highlighted. The person steps forwards and backwards, or picks a step from the list.
Attention steps are per head, with a head picker.

The server returns the trace from one forward pass; the steps and their line anchors
are declared beside the model code and checked by a test that every operation the
forward pass performs appears as a step and every anchor resolves to a line that
exists.

### B. One training step in slow motion (Runs → a checkpoint → "One step")

Starting from a checkpoint (or from fresh weights), on one batch chosen by a seed,
without changing the run:

1. **The batch**: the windows of text, inputs beside targets, shifted by one.
2. **Forward**: the loss, and the loss at each position shaded over the text.
3. **Backward**: the gradient norm arriving at each layer, from the output back to the
   embeddings, and the total norm against the clipping threshold.
4. **The optimiser**: for one weight the person picks (a parameter and an index, or
   "the weight with the largest gradient"): its value, its gradient, AdamW's two running
   averages, the learning rate at this step, the weight decay term, and the resulting
   update, as the arithmetic written out with the numbers in it.
5. **After**: the loss on the same batch after the update, and how much it fell.

Each stage has its explanation and its excerpt. "Step again" takes another step from
the new weights, in memory only, so a person can watch ten steps one at a time.

### C. What produced this answer (Explore → "Attribution")

For the chosen position and a chosen candidate token (default: the model's top guess):

- **Contribution**: how much the embeddings, each attention head and each MLP layer
  pushed the candidate's score up or down, as a signed bar per component. Computed by
  passing each component's output through the final layer norm (with the norm's scaling
  held fixed) and the unembedding. The panel says plainly that this is the *direct*
  effect only: a component can also matter by feeding later ones.
- **Switch it off**: tick any heads or MLP layers, or a whole block, to remove their
  output (replaced by zero, or by their average over the prompt: both offered and
  explained), and see the next-token odds before and after, and the change in the
  candidate's probability. Any number of components can be off at once.

Step-through generation gains the same switches, so a person can generate text from the
damaged model.

### D. Where the model is surprised (Explore → "Surprise")

Paste or type any text. Every token is shaded by how unexpected it was (the loss at
that position, −ln of the probability the model gave it), with the average, which is
the loss, and for a chosen token: its probability, its rank, and what the model
expected instead. Texts longer than the context are read in overlapping windows so
every token is predicted with as much context as the model allows; the panel says how.
A second checkpoint can be chosen to shade by the *difference*, showing what was learnt
between the two.

### E. Learning over time (Runs → "Timeline")

A scrubber over a run's checkpoints, with play, for:

- one attention head's pattern on a fixed prompt, forming;
- the embedding map, with each frame rotated to best match the previous one so that
  points move only when the embeddings do (and the panel says that this is done);
- the surprise shading of a fixed passage;
- the sample text.

It needs checkpoints to scrub. A full checkpoint holds the weights and the optimiser's
state (about three times the weights: roughly 70 MB for the Medium preset), so twenty of
them would cost over a gigabyte a run. The timeline therefore uses **snapshots**:
weights only, a third of the size, saved on their own interval ("about 20 across the
run" is offered). Full checkpoints stay as they are, on their own interval. Everything
in Explore works from either; "One step" and carrying a run on need a full checkpoint,
and say so. The Train form shows the disk a run will use before it starts, the run page
shows what it used, and a run (or just its snapshots) can be deleted from the app.

### F. What a neuron responds to (Explore → "Neurons")

For a chosen layer and MLP neuron: the passages of the training text that activate it
most, with the triggering token marked and the activation shown across the passage; the
tokens whose scores it raises and lowers most when it fires (its output weights passed
through the unembedding); and how often it fires at all. A neuron picker sorted by "most
active on this prompt". Building the index for a checkpoint is a background task over a
fixed sample of the training text (bounded: a few thousand windows), with progress,
stored beside the checkpoint. The panel is honest that most neurons in a model this
small have no tidy meaning.

### G. Break it (Train → "Experiments")

**Switches** in the model and training settings, each off by default, each with what to
look for and why:

| Switch | What the person should see |
| --- | --- |
| No position embeddings | The model cannot tell order; loss stalls near a bag-of-characters level |
| No causal mask | Loss falls to almost nothing: it reads the answer. Samples are noise |
| No residual connections | Deep models barely train; gradients vanish towards the embeddings |
| No layer norm | Training is fragile; a normal learning rate diverges |
| Attention only (no MLP) | It still learns, less well: what the MLP adds |
| No weight tying | More parameters, little change at this scale |
| No learning-rate warm-up | An early spike in the loss |
| No gradient clipping | Occasional jumps in the loss |

**The claims are checked, not assumed.** Several of these effects may not appear at
this scale with this code (the residual branches are already scaled down at the start,
clipping may never trigger, the schedule is gentle). So the build includes a calibration
pass: each switch and guided experiment is run on the built-in sample text, and its
preset (size, steps, learning rate) is chosen so the effect shows reliably. The wording
on screen describes what was actually observed, with the measured numbers kept in the
docs. A switch whose effect cannot be shown reliably at a size that trains in a couple
of minutes is either reworded to what does happen or dropped, and the builder reports
which. A slower test that guards each effect exists but is not part of the default
suite.

**Guided experiments**: a list on the Train screen, each one a pre-filled pair of runs
(a baseline and a variant) with a sentence on what to compare and where to look. They
cover the switches above and the classic settings: learning rate too high and too low,
one head against many, a wide shallow model against a narrow deep one, a tiny context,
character against byte-pair tokens, overfitting a tiny dataset.

**Queue**: runs still train one at a time, but a second run can be queued behind the
first, so an experiment's two runs can be started together.

### H. Compare runs (Runs → "Compare")

Choose any runs: their training and validation loss on one chart (by step, or by
tokens seen), a table of the settings that differ between them (and only those), their
samples at matching steps side by side, and their final losses. A run belongs to an
experiment when started from one, and the experiment page opens this view.

### I. Run it yourself

- **"Reproduce this" on every Explore and training panel**: a short Python snippet,
  filled in with this run, checkpoint and prompt, that computes what the panel shows
  using the lab's own code, ready to paste into a Python prompt or notebook started in
  the repository. Every snippet template is executed by a test and its result compared
  with the server's.
- **`examples/`**: small self-contained scripts, each under about 60 lines with
  comments: train a model; sample with temperature and top-k; read attention; the logit
  lens; one training step by hand; train a byte-pair tokeniser; score a text. Each is
  run by a test.
- **Attention in plain NumPy** (`examples/attention_numpy.py` and a concept guide):
  one block's forward pass with arrays only, loading the weights from a checkpoint and
  matching the PyTorch model's output to within rounding, proved by a test.
- A small public module, `modellab.lab`, with the few functions the snippets and
  examples need (`load(run, step)`, `encode`, `forward` with captures), so they are
  short and do not reach into internals.

### J. Build it yourself

`exercises/`: the same model with parts removed, in order: character tokeniser;
byte-pair merge step; embeddings; one attention head; the causal mask; multi-head
attention; the MLP; a block; the full model; the loss; the training step; sampling.
Each exercise is a file with a function left to write, a description of what it must
do, and tests. `docs/build-your-own.md` leads through them, pointing at the concept
guide and the app screen for each. The repository's own code is the answer; a test
checks that every exercise passes when given the lab's implementation, so the exercises
cannot rot.

### K. More data

A dataset can be made from any mixture of:

- **folders** (as now), with a choice of which file types to read;
- **uploaded files**;
- **pasted text**;
- **a web address**: the lab fetches that one page or file when asked (plain text,
  Markdown, HTML or PDF), with a size limit, and records where it came from;
- **a short list of well-known public texts** offered for download, each with its
  source, size and licence stated (for example a collection of plays, a public-domain
  novel, a set of simple stories), so there is larger and more varied data to try than
  Outpost's guides. An entry is listed only if its address and licence were checked
  when the list was written.

Readable types: plain text and Markdown (as now); HTML (text extracted, markup
dropped); PDF (text extracted; a scanned PDF with no text layer is reported as such and
skipped); and any other extension the person names, read as plain text (source code,
CSV, logs). A dataset records each source and what was taken from it. Uploaded, pasted
and downloaded text is stored in the data folder; source folders are still only read. The
dataset page gains statistics: characters, words, the commonest characters and words,
and a note on what a model can be expected to learn from this much text.

The Outpost guides stay the suggested first dataset.


**From the Hugging Face Hub** (the owner's brief, 2026-11-29): any public text dataset
on huggingface.co/datasets can be searched, opened (configurations, splits, columns,
licence, a preview of its rows) and brought in as a dataset by choosing a split and
its text column(s), up to the lab's size cap, with the Hub id, revision and licence
recorded. Fetched only when the person asks; no code from a dataset is run; gated
datasets are listed with the reason and wait for access tokens in the next project.

**Bigger datasets, downloads and other storage** (the owner's brief, 2026-11-29):
sources above 50 MB are fetched as downloads on a **Downloads and tasks** page that
follows Outpost's (resumable, retried, checksummed, a speed limit, how many at once,
pause and resume, a page per download with its speed over time, and the lab's other
background work listed as tasks). Large datasets are encoded to a token file and read
through a memory map, so training does not hold them in memory. Datasets, downloads,
token files and a run's checkpoints can live on a named **storage location** such as a
mounted NAS share; each location has a speed test. Training is timed by phase (waiting
for data, moving to the device, forward, backward, optimiser, evaluation, writing
checkpoints) and the run page shows **where the time goes**, names the bottleneck and
compares the same run on local disk and on the NAS.

**Everything a person might want to train on** (the owner's brief, 2026-11-29):
besides the above, books and documents (EPUB, DOCX, ODT and plain formats), a whole
website followed politely from a start page, Outpost's own library read in place and
read-only (documents, saved web pages, notes, books, and articles from its downloaded
ZIM collections through kiwix-serve or zimdump, never by linking GPL code), and
personal notes. A dataset can be marked private: a model trained on private writing
can repeat it word for word, the lab shows that happening, and export, the chat API
and network mode warn before serving such a model.

**The data pipeline as real training does it** (the owner's brief, 2026-11-29): there
is no single standard format, but there is a common shape, and the lab takes it and
shows it: raw sources, named cleaning steps with a funnel of what each removed,
records in Parquet with fixed splits and a manifest of hashes (a dataset
fingerprint), token ids in flat binary shards read through a memory map, and a
loader that draws batches (random windows as now, or epochs). A run records the
fingerprint of the data it was trained on. Each stage can be opened and inspected,
with what companies use for it at scale.

### L. The stack, explained (a "Map" page and a guide)

A page in the app and a matching guide, drawn afresh (not a copy of any published
diagram), that lays out the layers of a typical open-source AI application:

| Layer | What it is for |
| --- | --- |
| Models | The trained weights that turn tokens into next-token odds |
| Model access and serving | Loading a model and offering it to programs over an API |
| Embeddings and retrieval libraries | Turning text into vectors and finding relevant passages |
| Data and vector stores | Keeping passages and vectors and searching them quickly |
| Backend and orchestration | The program that takes a question, retrieves, prompts, and returns an answer |
| Frontend | What the person sees and types into |

For each layer: what problem it solves in plain words; the well-known open tools
(named as examples, without endorsement, and noting that these change quickly); what
this lab uses for that layer and why; and **where in the lab the layer can be seen
working**, marked "here now", or "comes with the embedding / tuning / retrieval lab".
The page is honest that today the lab demonstrates the bottom of the stack in depth and
the upper layers hardly at all.

### M. Talk to it from other programs

The lab offers the chat API that Ollama, LM Studio and llama.cpp's server offer (the
"OpenAI-compatible" one): list models, and chat completions with and without streaming.
Each run with a checkpoint appears as a model. Outpost's Chat, or any other program
that can use such a server, can then be pointed at the lab and will get replies from a
model the person trained. The conversation is laid out as the lab's Chat lays it out,
and the same honesty applies: a reply is a continuation, not an answer. Off by default,
switched on in the lab (it lets another local program drive the model); loopback only,
like everything else. The stack page uses it as the live example of the "model access
and serving" layer, with instructions for pointing Outpost at it.

Exporting a from-scratch model to a file Ollama can load is not attempted: its
home-made tokeniser does not fit the formats those tools expect. Export belongs to the
tuning lab, where it is the normal route.

### N. Storage, and keeping runs somewhere else

A full checkpoint of the Medium preset is about 70 MB; a run with snapshots can reach
half a gigabyte, and later projects bring models of a gigabyte or more. A **Storage**
page shows the data folder, the free space on its disk, and what each run, dataset and
tokeniser uses, with delete beside each.

An **archive location** can be set: any folder the machine can see, such as a mounted
NAS share. A run's checkpoints and snapshots can be moved there and brought back. An
archived run stays in the list, marked, with its charts and settings (those stay
local); opening one of its checkpoints reads from the archive, more slowly, and says
so. If the archive is not connected, archived runs say that instead of failing. The
archive is identified by a marker file the lab writes there, so a share that comes back
at another path is recognised and a different disk at the old path is not mistaken for
it. Training always writes to the local data folder: network shares are too slow and
too unreliable for live writes, and the page explains this. Putting the whole data
folder on another disk remains possible with `MODELLAB_DATA`, with the same caution.

### O. Export for Ollama (tried, not promised)

The owner wants a model trained here to run in Ollama. Whether the hand-written GPT can
be converted is not known: the architecture is GPT-2-shaped, which the conversion tools
support, but the tokenisers are the lab's own. This is a time-boxed experiment: write
the checkpoint in the GGUF format with its tokeniser expressed in a form those tools
accept, and verify by loading it in a GGUF runtime and comparing its next-token odds
with the lab's on fixed prompts. If they match, the lab gains "Export for Ollama" on a
checkpoint (the file, the Modelfile, and the two commands to run), limited to whichever
tokeniser types convert faithfully, with the mismatch cases stated. If they cannot be
made to match, nothing ships except a written account of exactly why, in the docs, and
the route that will work (the tuning lab's export of open models).

### P. Context, made visible

The owner asked (2026-11-29) for the lab to teach what "context" is and what is in it.
Context is everything the model can see when it predicts the next token, and nothing
else: it has no other memory. In this project that is taught with the lab's own model:

- **A context view in Chat.** The exact script sent to the model, drawn as a bar the
  length of the model's context, split into labelled segments (earlier turns, the
  latest message, the cue for the model's reply) with the token count of each, how
  full the window is, and what no longer fits and has been dropped from the front.
  As the conversation grows the person watches the oldest turns fall out, and sees
  that the model then cannot know they were ever said.
- **A concept guide, "Context"**: what a context window is; why it is measured in
  tokens; why a model forgets (it never remembered: the conversation is re-sent every
  time); what fills a real assistant's context (instructions from the application,
  the conversation, documents that were looked up, the descriptions of tools and the
  results of using them); what happens when it is full (dropping, summarising); why
  longer contexts cost more time and memory; and where each of those is shown in this
  lab now or will be later.

The full version belongs to the later projects, where there is something to put in a
context besides a conversation: a **context inspector** for any request to any
connected model (project 2), showing every segment by where it came from with token
counts and cost; retrieved passages entering the context (project 6); tool
descriptions and tool results entering it, and the context filling as an agent works
(project 7).

### Q. Server on one machine, browser on another

The owner asked (2026-11-29) to run the lab's server on one machine and use it from
another, and agreed the scope: a home network the person trusts, never the open
internet; from outside the home, an SSH tunnel or a private network tool such as
Tailscale. The SSH tunnel already works with no change and the docs say how.

**Network mode**, off by default. When switched on (by a setting given at start-up, not
from the browser), the lab listens on the machine's network address as well as
loopback, and because it can read folders on the machine it runs on, two protections
apply that loopback-only use does not need:

- **An access token.** Generated at first start in network mode, shown in the server's
  terminal and stored in the data folder; the browser asks for it once and keeps it.
  Every API request, the event stream and the `/v1` chat API require it. Loopback
  requests on the server machine itself do not.
- **Allowed folders.** Dataset source folders and the archive location must be inside
  folders listed at start-up; anything else is refused. The folder picker in the
  browser shows only those.

The Host and Origin checks stay, widened to the names and addresses the server was
told it is reachable at. The connection is plain HTTP on the home network; the docs
say what that means (anyone on that network could read the traffic, token included)
and that a tunnel or a private network tool is the answer where that matters. The
header shows which machine the lab is running on and that it is in network mode.

Managing several machines as a fleet, sending runs to them and comparing hardware, is a
later project (see the programme). So that it can build on this, `GET /api/system`
reports what a control point will need to know about a machine: its name, the lab's
version, the devices PyTorch can use, CPU count, memory, PyTorch's version and thread
count, free disk in the data folder, and whether a run is active or queued.

### R. Running in Docker

The owner asked (2026-11-29) that the lab can run in Docker, "if possible; if not, no
issue". It is possible, with one honest limit. One image holds the server and the
built web app (the "client" is a browser; there is nothing else to containerise), and a
compose file runs it with the data folder on a volume and, optionally, a folder of
text mounted read-only for datasets (for example an Outpost checkout's `docs`).

- The published port is bound to the host's loopback address by default, so the
  container is reachable from that machine only, as an ordinary install is. To reach
  it from other machines, network mode (section Q) is switched on through the compose
  file, with its token and allowed folders.
- **Hardware inside a container**: on Linux with an NVIDIA card and the NVIDIA
  container toolkit, a second compose file gives the container the GPU. On a Mac,
  Docker cannot use the Apple GPU at all, so a container there trains on the CPU; the
  docs say so plainly and recommend the ordinary install on a Mac when speed matters.
- The image is built from the repository; nothing is published to a registry by this
  project.

### S. What the hardware is doing

The owner asked (2026-11-29) that GPU, memory and disk use be recorded and shown. While
a run trains, the lab samples what the machine is doing and keeps it with the run:

- **Processor**: how busy the lab's process is and how many threads PyTorch is using.
- **Memory**: the lab's own memory and the machine's free memory.
- **GPU**, where there is one: memory in use by the lab on the device (Apple GPU or
  NVIDIA), and, on NVIDIA only, how busy the card is and its temperature. Apple's GPU
  does not report how busy it is to programs like this one; the lab says so and does
  not invent a number.
- **Disk**: what the run's folder holds as it grows, and free space on the data disk,
  with a warning before it runs out.
- **Speed**: tokens per second (already recorded), shown beside the above so the
  cause of a slowdown can be seen.

The run page shows these over time on the same step axis as the loss; Compare runs can
put two runs' speed and memory side by side; a small live meter in the header shows
the machine's state while anything is training; and the Storage page shows disk. A
peak-memory figure and average speed are kept with each run as a summary, so runs can
be compared after the fact and, later, across machines. Sampling must cost almost
nothing and never slow a training step.

## Which views work for other model kinds

The earlier design promised that open models could later use the Explore views. For the
new ones:

- **Through the adapter, as optional abilities** a kind may offer: Surprise (needs only
  next-token odds), Attribution and switching off (needs each component's output, the
  ability to replace one, and the final norm and unembedding), Neurons (needs MLP
  activations), Timeline. A kind lists which it supports; a view a model cannot offer is
  absent, with a line saying why.
- **For the hand-written GPT only**: the Walkthrough and One step. They are tied to the
  lines of this code by design.

The abilities are defined now with one implementation (the GPT). They are expected to
be revised when the tuning lab brings the second, and that is acceptable.

## Changes to the teaching code

`model/gpt.py` gains: boolean switches on `GPTConfig` for the architecture items in G,
each a plain `if` with a comment saying what is being left out and why anyone would;
and one optional `edits` argument to `forward`, alongside the existing `capture` and
`cache`, through which a caller can replace a named component's output (used by C).
`training/loop.py` gains switches for warm-up and clipping. Tracing for A and the
single step for B live in new files that call the model's own modules in order; a test
asserts the trace's final output equals the model's `forward`. If the switches make
`gpt.py` noticeably harder to read, the builder moves them into a subclass and says so.

## Error handling

As the model lab. New cases: a text too long to score (bounded, with a clear limit); a
PDF with no text; an upload too large (limit stated); a neuron index not built yet (the
panel offers to build it); a checkpoint from before this version without the fields a
view needs (the view says what is missing; old runs keep working everywhere else).

## Testing

Server: the trace equals the forward pass; every operation is a step and every anchor
resolves; one sandbox step matches one real training step from the same state; the
direct contributions of all components sum to the candidate's score (to within the
stated approximation, with the layer-norm scale fixed, exactly); ablating nothing
changes nothing and ablating everything in a block equals removing the block; surprise
averaged over a text equals the loss; each switch changes the model as described (for
example, with no causal mask an early output depends on a later token); every snippet,
example and exercise runs; the NumPy block matches PyTorch. Web: each new panel's
states; the walkthrough's step logic; comparison's settings diff. End to end: one
journey through the walkthrough, one ablation, one queued experiment compared.

## Calls the builder made (not decided by the owner)

- Everything in G beyond "break it", H, J, and the run queue: added because the owner
  asked for a playground to "tweak, break and train" and to "build my own after".
- Other data arrives by folder, upload, paste, a web address or the list of public
  texts. PDF and HTML are read; anything else is read as plain text if the person names
  it.
- Ablation offers zero and average replacement; attribution is direct effect only.
  Activation patching between two prompts is left for a later round.
- The stack page names tools as examples and adopts none of them here. The lab keeps
  FastAPI, PyTorch and React.
- The exercises reuse the lab's code as the answers.
- Attribution, switching off, Surprise, Neurons and Timeline go through the adapter as
  optional abilities; the Walkthrough and One step are for the hand-written GPT only.
- The break-it claims are calibrated on real runs and reworded or dropped where the
  effect does not show.
- Timeline snapshots are weights-only; runs and snapshots can be deleted from the app;
  disk use is shown before and after a run.

## Left to the builder

Screen layout and navigation for the new views, the exact API, the upload size limit,
how line anchors are declared, the PDF and HTML text extraction libraries (small,
permissively licensed, added to THIRD-PARTY.md), chart details, the wording of
explanations, and the order of work.
