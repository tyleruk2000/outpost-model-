# Current state of the lab

Where Model lab stands on 6 December 2026: what works, what has been measured, what
needs files or programs the lab does not ship with, and what is left. The
[README](../README.md) describes each screen; the [learning path](learning-path.md)
orders the ideas.

## What works with nothing extra installed

After `scripts/start.sh`, on the CPU, with the built-in sample text:

- **Make a model.** Datasets (files and ZIPs, including CSV, JSON lines, JSON and
  Parquet tables read by one chosen column; numbered snapshots of a Notion export, with
  what changed between two; **One format for every source**, a lesson that lines up
  the first saved row of each source under the same six columns), Tokenisers (character, whole-word, byte-pair), Train
  (Tiny, Small and Medium GPT presets, guided experiments, a short training lesson,
  fine-tuning a saved lab GPT), Runs (live loss, samples, comparison, one step,
  timeline). A run's page opens with a summary strip (what was trained, on what, updates
  done, the first and latest loss beside ln V, held-back loss, status) and the loss
  curve; every other measurement is a closed tile with its key number that opens in
  place, and old links into the page open their tile.
- **Look inside it.** Explore (one panel at a time, chosen from an index grouped under
  five questions; older addresses still open their panel), the Model microscope (its nine
  views grouped the same way), Chat, Follow one example, the
  Learning path, the Tiny laboratory, the N-gram lab and **Classic models** (logistic
  regression, decision trees, gradient boosting, k-means and least squares in NumPy on a
  table built from a saved count model's text, beside that count model).
- **The model tree.** From a finished fine-tune, the **Model tree** screen makes an adapter
  (LoRA, written by hand), merges it into the base, averages two fine-tunes and stores
  8-bit and 4-bit copies, saves each as a safetensors file and measures each on the same
  held-back text ([the model tree](concepts/model-tree.md)). A tree can be deleted on its
  own, from the screen or from Storage. Which program runs which
  kind of model file: [which tool runs which model](which-tool-runs-which-model.md).
- **Search.** Embeddings (a scratch encoder trained from nothing) and the Knowledge-base
  lab with word search, the scratch encoder and the lab's own GPT as the answer model.
- **Agents.** The Agents lab opens saved runs and their evidence without anything
  extra; new runs need Ollama (below). Its **Workflows** tab runs the workflow patterns
  (prompt chaining with gates, routing, parallel sections and votes, evaluator and
  optimiser, a human approval point) beside one call and the agents on the same tasks.
  Its **Durable steps** lesson runs the prompt chain with a journal saved after every
  model call and a write to the run's notes: interrupt it at a chosen point, resume it
  with or without the journal, and see which calls were replayed and whether the write
  happened once. Three guides go with it: [agentic workflows](concepts/agentic-workflows.md),
  [designing an agentic workload](concepts/designing-an-agentic-workload.md) and
  [what runs this in real work](concepts/what-runs-this-in-real-work.md).
- **A pipeline as a graph.** [The Airflow example](airflow-pipeline.md)
  (`examples/data_tools/airflow/`) writes the lab's build, fit, train and evaluate steps
  as four tasks. Here its plain Python version ran end to end on the sample text, and its
  tests ran the tasks in dependency order; Airflow itself was not installed, so the Dag
  file was not loaded and its test was skipped with the reason.
- **Map patterns.** The Map's **Engineering patterns** tab lists the common patterns
  these systems are built from, marks each as running here, explained only or not in
  the lab yet, and shows your latest saved measurement where there is one.
- **Read.** Guides holds every reader document in the repository, including the
  exercises and their hints, and a test fails when one is missing.
- **Every control explains itself.** Each setting and each button that acts shows a
  short line and a help button with the detail, from one shared component
  (`web/src/components/ControlHelp.tsx`). Tests fail when a control has neither an
  entry nor a recorded exemption. See the [settings inventory](settings-inventory.md).
- **Asks before throwing work away.** Chat's New conversation and checkpoint change,
  Open and Play back during a reply, GPT-2's Refresh source status and Reveal ranks ask
  first in the page; the coding lab, the tokeniser lesson and the N-gram lab keep the
  replaced text and offer to bring it back. Lines before Stop say what stopping loses.
- **Delete one thing at a time.** A shared preview-then-confirm deletion
  (`server/modellab/deletion.py`, `components/ConfirmDeletion.tsx`) lists exactly what
  goes, with sizes and what still uses it, and refuses while work runs or a saved record
  depends on it. Knowledge practice attempts, thinking runs, learn-or-look-up comparisons, temporary uploads, embedding
  corpora, MiniLM exports, ONNX comparisons, older development reports and model trees
  use it; Storage lists them under **Other saved records**. Outpost chat and the lab
  folder on a storage location use its page half.
- **A Hugging Face dataset from Downloads.** **Downloads and tasks** plans one split of a
  Hub dataset (its Parquet files, each with its size and published SHA-256, the licence,
  the total, and whether it fits) and starts the downloads only if the total is still the
  one shown. Builds do not yet reuse these files; Datasets fetches its own copy.
- **Own chat examples for Qwen.** Train → Fine-tune → **Own chat examples for Qwen**
  checks pasted or uploaded examples line by line, shows their chat-template text and
  saves them, privately by default. Preparing them with the real tokeniser works only in
  a separate practice lab the owner makes and switches on
  (`MODELLAB_QWEN_PREPARATION=1`); everywhere else the page lists the reasons. Training
  on them is not built ([own chat examples for Qwen](own-qwen-examples.md)).
- **Every environment variable.** [Environment variables](environment-variables.md),
  generated from the code; a test fails when it is out of date.
- **One set of limits.** `GET /api/limits` reports every sampling and text limit the
  routes enforce, defined once in `server/modellab/generation_limits.py` and
  `text_limits.py`; the web app's fields read them from there, count text in UTF-8 bytes
  as the server does, and refuse an out-of-range value with a message rather than
  clamping it.

## What needs something more

| Needs | For |
| --- | --- |
| A local [Ollama](https://ollama.com) with a model installed | Knowledge-base lab answers from an Ollama model; **Thinking on and off**; the Outpost recorder; runs in the **Agents lab** (saved runs open without it) |
| Docker | The Outpost recorder (with Ollama); running Python in the Coding laboratory (also `MODELLAB_CODING_RUNNER=1`) |
| The MiniLM model files, imported by hand | Adapting a pretrained encoder and MiniLM search ([how](knowledge-base-lab.md)) |
| The Qwen3-0.6B model files, downloaded from the screen when you ask | **Fine-tune a chat model** past its setup step |
| GPT-2 sources configured by the operator | Local GPT-2 fine-tuning, which also waits for acceptance (below) |
| `examples/standard_tools/.venv` | The [standard-tools](standard-tools.md) GPT-2 example outside the app |
| An Apple or NVIDIA GPU | Training on `mps` or `cuda`; Explore and Chat always run on the CPU |

In a Docker container (Linux), chat tuning, GPT-2 fine-tuning, the ONNX export and the
Evaluate encoder rerun cannot run: their workers start under macOS `sandbox-exec`. Those
screens say **Not available on this computer** and why, and the chat lesson's model
download is turned off ([Docker](docker.md)).

## Measured on this machine

Each figure is in the guide named, with its conditions. They are single measurements on
the owner's Mac, not benchmarks.

- A 100-step Tiny GPT: 1.51 seconds on the CPU, 5.27 seconds on MPS, 30 November 2026
  ([README](../README.md#troubleshooting)).
- Recording gradients by layer: the norms alone took about 1.4 per cent of a Tiny step
  and 1.8 per cent of a Small one on the CPU, 5 December 2026; on a GPU it was not
  measured ([read the training measurements](read-training-measurements.md#gradients-by-layer-live)).
- Thinking on and off with `qwen3:0.6b` in Ollama 0.40.16, 6 December 2026
  ([thinking models](concepts/thinking-models.md)).
- Learn or look up: comparisons of four arms on seven questions with the lab's own small
  GPTs, 6 December 2026, five seeds with six CPU threads and two each with one and four,
  under load ([learn or look up](concepts/learn-or-look-up.md#runs-on-this-mac)).
- The guided experiments' recorded results ([experiments](experiments.md)).
- Every chat reply's speed is measured live from the server's step times; nothing about
  it is recorded in advance.

## Teaching coverage

Built from the code and from the coverage table of 5 December, updated for this week.
**Browser** says whether the screen was looked at in a browser this week: the browser
walk of 5 December ([settings inventory](settings-inventory.md#browser-walk-5-december-2026),
which checked controls, help and layout, not the truth of the wording) or the beginner
review of 6 December (eight areas, screenshots at 1440 and 390 px, each followed by an
independent check of the new text against the code). "Code only" means it was read in
the code and its tests, not seen.

| Topic | Where it is taught (screen) | What is measured live | What is missing | Browser |
| --- | --- | --- | --- | --- |
| Tokenisation | Tokenisers (try it, merge replay, compare); Learning path tokeniser lesson | Your text encoded with a fitted vocabulary; token counts in Compare | Statistics on a dataset are not yet tied to a tokeniser's vocabulary | Yes, beginner review |
| Embeddings | Explore embeddings panel; Microscope embedding maps; Embeddings lab | Rows read from a saved checkpoint; movement between saves | Map dot labels only on maps of 40 points or fewer | Yes, beginner review |
| Neural networks | Tiny laboratory; Explore neurons; Microscope Architecture, each block's feed-forward layer drawn to scale; checkpoint lesson's GELU | Tiny activations captured; GPT neuron firing indexed on request; layer shapes and parameter counts from the saved tensors | The Learn-mode stage panels read the same for every run | Tiny, Explore, Architecture view: yes. The feed-forward drawing itself is not named in the review reports |
| Attention | Explore attention; Microscope prompt inspector | Weights from a checkpoint on your prompt | — | Yes, beginner review |
| Backpropagation | Runs, One step; gradient norm chart; gradients by layer (off by default, **Record gradients by layer**) | Gradient norm per step; one replayed step; with the switch on, each layer's gradient norm at every step | Raw parameter names on One step have no plain gloss | One step: yes. Live gradients by layer: code only, no live run was watched |
| Loss functions | Runs, **What this loss measures** and the loss turned back into a chance; Follow stage 13; Microscope prompt and debugger; Tiny by-hand loss; Embeddings training | Cross-entropy per step and per target; the contrastive loss of the embedding lab | Only these two losses. "Nats" is used on the run page before it is defined | Yes, beginner review |
| GPU infrastructure | Train device choice and memory estimate; Runs, where the time goes; [GPU infrastructure](concepts/gpu-infrastructure.md) | Devices found; training phase times when switched on; the memory estimate is calculated, not measured | Multi-device training is described, not run | Code only this week |
| GPU use and memory | Header meter; run Hardware panel | Memory on MPS (`torch.mps` counters) and CUDA; utilisation and temperature on NVIDIA through `nvidia-smi` | GPU busy and temperature are never measured on a Mac; the screen says so | Code only this week |
| Inference | Explore Step through and the cache race; Chat, Explain this reply and playback | Live generation; cache reuse counted and timed | — | Yes, beginner review |
| Live training and validation loss | Runs, loss chart | Both, while the run trains | Losses compare only between runs on the same data and tokeniser; context length also changes what is measured | Finished run: yes. A run while training: not watched this week |
| The architecture | Microscope Architecture; Train layer diagram (a character tokeniser's real IDs) | Built from the checkpoint's tensors | — | Yes, beginner review |
| Attention heatmaps | Explore attention; Microscope saved tensors | From a checkpoint | Tensor heatmap rows are not labelled with their pieces | Yes, beginner review |
| Token predictions | Explore odds with scores to chances by hand; Chat candidates; Microscope prompt | From a checkpoint | Chat opens the first reply's odds at once; after that they follow **Inspect reply tokens** | Yes, beginner review |
| Tokens per second | Runs (training, per step); Chat **Generation speed** (per reply) | Training throughput; generation from the server's step times, and on the wall clock when **Measure native inference for new replies** is on | — | Training: yes. Chat replies were seen; the speed panel is not named in the review report |
| Learning rate and batch size | Train fields with their help; **Learning-rate schedule, calculated from these settings** before Start; guided experiments; Runs learning-rate chart | The learning rate recorded at every step; the preview is calculated by the same `lr_at` the run uses | No guided experiment changes the batch size alone | Yes, beginner review (schedule chart) |
| Generated text as the model learns | Runs, samples at each evaluation | One sample per evaluation from a fixed seed | — | Finished run page: yes; samples not named in the review report |

## What is left

- **Saved-file limits (checkpoint retention).** Storage has the **Saved files and
  their limit** panel: any data folder can preview a run's saved files and what a limit
  would remove. Removing them is off unless the owner enrols the data folder by hand
  ([saved-file limits](saved-file-limits.md)); no agent enrols the owner's.
- **Your own Qwen chat examples.** Checking, saving and preparing are connected;
  training on them is not built. `/api/fine-tuning/qwen/setup` still reports preparation as
  unavailable even when it is switched on (the field is in a locked file); the page reads
  the true state from its own preparation status. The page writes the 80-character name
  limit and the 1 MiB file limit itself rather than reading them from the server.
- **Learn or look up on Qwen3-0.6B.** The comparison runs on the lab's own small GPTs.
  The arms on the float Qwen3-0.6B bundle (base alone, continued pretraining on the
  notes, with retrieval) are not built: they need the chat-tuning worker, a locked file.
  The lesson uses its authored notes only, not a person's own notes snapshots.
- **Deletion, not done yet.** Runs and their snapshots, datasets, tokenisers, n-gram
  models, recorder sessions, knowledge evidence and Delete lab data keep their own
  routes. Agents and workflow runs, notes snapshots, Qwen example sets and preparations,
  and the GPT-2 and Qwen model copies cannot be deleted one at a time (the last three
  need locked files). Downloads, including Hub ones, are removed from Downloads.
  Storage counts practice attempts, thinking runs and learn-or-look-up comparisons twice:
  in the knowledge row and again under Other saved records.
- **Private corpora.** The passage list of a private embedding corpus still shows each
  passage's first 200 characters without the agreement; the grading view and a whole
  passage need it. Whether the list should need it too is the owner's decision.
- **Long pages, left.** The Microscope's playback controls and saved-state card still
  come before its views; Explore's odds bars start about 1,100 px down at 1440 px; on a
  phone the run page's summary strip pushes the loss curve below the first screen.
- **Local GPT-2 fine-tuning.** Its source identity changed this week, so its acceptance
  must be re-run on disposable data and reviewed; the owner then activates it.
- **The container image** (`lab-9bu`) and sandbox file writes (`lab-hk`).
- **The next projects**, in the owner's order: Outpost chat through the lab, notes
  against retrieval, Hub models, and a browser agent. Built and merged on 6 December:
  more data sources (Parquet and JSON tables, Notion export snapshots, the One format
  lesson), the Engineering patterns tab, the Agents lab and Classic models. Still
  missing from data sources: a count of the bytes actually read from the drive (macOS
  gives no per-process disk counters; see [storage and timing](storage-and-timing.md)),
  and any live link to a notes service (an export is a snapshot, not a sync).
- **From the beginner review**, proposed and not yet done: a collapsible menu at 390 px;
  names instead of hex ids in run and tokeniser pickers; defining nats and perplexity
  where they first appear; plain decimals for learning rates; glossary links for the Tiny
  form's terms; the Evaluate table at 390 px. Numbering: layers, heads and neurons count
  from 0 (DESIGN.md) in Chat, Follow and the encoder study, but Explore's Neurons and
  Switch off, the run page's Timeline and Follow's token positions still count from 1.
- **Not seen in a browser by anyone this week:** loading states (too quick to catch),
  the access page in network mode, anything needing Ollama, Docker, MiniLM, Qwen or
  GPT-2 files, and a download in progress.
