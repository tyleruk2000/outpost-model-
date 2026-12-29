# Current state of the lab

Where Model lab stands on 21 December 2026: what works, what has been measured, what
needs files or programs the lab does not ship with, and what is left. The
[README](../README.md) describes each screen; the [learning path](learning-path.md)
orders the ideas.

## What works with nothing extra installed

After `scripts/start.sh`, on the CPU, with the built-in sample text:

- **A first step for an empty lab.** While the lab holds no dataset and no run, `/`
  opens **Start here** (`/start`), whose one button, **Take the guided course**, opens the
  first lesson of the first course. Once `/start` or a lesson has been opened, a strip at
  the top of each screen names the course you are in (the unfinished one you last worked
  in, else the first unfinished one), which of its lessons you are on, and links back to
  it, until it is hidden (whether it shows is kept in this browser only).
- **Courses.** Three courses of short lessons on the lab's real screens (`/courses`):
  "How a language model writes", "How a model learns" and "From model to assistant",
  each ending in a build. A step is one screen with one idea and, on most, an exercise
  whose feedback says why; answers that depend on the lab are computed from the
  person's own tokeniser and runs, and do-it steps are checked by the server against
  what the lab holds. "How a model learns" reads one run throughout: the newest finished
  run trained from scratch, the one its "finished run" check passed, with that run's own
  tokeniser. Steps that quote an outside document (Hugging Face, OWASP, Anthropic) link
  it one disclosure away; the agent-run view sets a model's last reply, its claim,
  beside the basket the shop really holds. Progress (no scores) is kept in the data folder's `courses/`,
  counted and deleted per course under Storage, and cleared by Delete lab data. Each
  Learning path lesson links to the course lessons on the same ideas. The courses hold
  18 lessons and 128 steps (35, 41 and 52, counted from `web/src/content/courses/` on
  19 December 2026). 95 steps are hands-on (31, 30 and 34): a live view of the person's
  own lab, an answer the lab works out from it, a prediction the lab then shows, a do-it
  the server checks or a try-it. The other 33 are text with a quiz (choose, several,
  order, or a fixed number or word) and no live view: 4, 11 and 18. Four read-only
  endpoints serve the steps that need the lab's own code: `POST /api/courses/agent-request`
  (the browser agent's first two requests, with a stand-in model on an unsaved shop),
  `POST /api/courses/chat-reply` (one reply at temperature 0 by the chat API's path, with
  the window and the script's and the system line's tokens), `POST /api/courses/rag-input`
  (a saved search laid out as the answering model's input) and
  `POST /api/courses/meaning-scores` (which now also gives the sum, lowest and highest of
  every passage's cosine). The menu
  is grouped (Start, Make a model, Look closer, Build with models, Practise and
  reference, Lab) and folds behind a Menu button at 390 px; Train's tabs are in learner
  order. The short lesson run, Fine-tune a saved model and the Microscope choose the
  newest suitable dataset, tokeniser or run themselves. Screens that need Ollama's
  local-only setting say why and give the steps (`components/OllamaLocalOnly`).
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
  table built from a saved count model's text, beside that count model), and **Swap one
  activation** (activation patching on a saved GPT: two prompts, one vector copied from one
  run into the other at every place, beside how different the runs are, a linear probe on
  the lab's copying task and switching heads off, with the outside work it cites, read on
  29 December 2026; [activation patching](concepts/activation-patching.md)).
- **The model tree.** From a finished fine-tune, the **Model tree** screen makes an adapter
  (LoRA, written by hand), merges it into the base, averages two fine-tunes and stores
  8-bit and 4-bit copies, saves each as a safetensors file and measures each on the same
  held-back text ([the model tree](concepts/model-tree.md)). A tree can be deleted on its
  own, from the screen or from Storage. Which program runs which
  kind of model file: [which tool runs which model](which-tool-runs-which-model.md).
- **Inside a reply** (`/inference`, in Look closer). On a saved lab GPT, each section is
  measured in a process of its own on the CPU at 1 or 4 threads or on MPS, with the load
  average before and after and a time limit stated before Measure: the first and second step
  with the key-value cache and without, a whole reply both ways with the gap between their
  scores, the cache's bytes layer by layer, a changed prompt token (which stored keys and values
  change, and rebuilding against reusing), static batching against one after another, one
  next-token distribution under three settings (temperature, top-k and top-p, worked in the
  browser), many seeds under up to four settings, and replies forced to a JSON shape by the
  lesson's own grammar beside free ones. Records are kept until deleted on Storage. Section 9
  can also ask an installed `qwen3:0.6b` or `qwen3:1.7b` the same record cards without and with
  a schema in Ollama's `format`, only when pressed, kept until the lab stops. Measured on two
  Small GPTs on the owner's Mac on 28 December 2026 under a load average of 13 to 16
  ([inside a reply](concepts/inference-internals.md)).
- **Speed, size and quality.** From any saved step of a lab GPT (the newest run first),
  `/edge` makes up to six variants (32-bit, F16, BF16, 8-bit and 4-bit storage, and
  PyTorch's deprecated 8-bit compute where this PyTorch has an engine for it), writes each
  as a file, and measures each in new processes on this computer: quality against the
  32-bit model on the run's own held-back windows, and a cold start in three rungs, time
  to first token, later tokens a second and peak memory, with the load average before and
  after. It measures no network: a round trip the person types is kept in the browser tab
  and added to the measured times. One reply in the local Ollama can be timed for
  reference, only when pressed, and is not saved. A bench is deleted from the screen or
  Storage. With no bench of the person's own, the screen opens benches recorded on the
  owner's Mac on 28 December 2026 under a load average of 38 to 44 (a Small GPT, with a
  Tiny and a Medium GPT beside it for the size comparison, each labelled by its size), labelled as such
  ([running a model close to the person](real-world/edge-inference.md)).
- **Search.** Embeddings (a scratch encoder trained from nothing) and the Knowledge-base
  lab with word search, the scratch encoder and the lab's own GPT as the answer model.
  With the lab's own GPT, two defaults adjust themselves and say so. A reply budget left
  empty is lowered until the comparison fits the 600 million multiply-add limit, and the
  value it was lowered from is recorded (`output_lowered_from`); a budget the person
  types is still refused above the limit. A Context policy left at **Keep input through
  output** that cannot fit (the question, or only the passages) falls back to **Keep
  newest tokens when full**; the preview and the saved comparison record
  `window_policy` and `window_policy_changed_from`, and the page says so before
  Preview, in the reviewed input and on a reopened saved comparison. A policy the person
  chose is never changed, and an Ollama answer model is not affected.
- **Learn the notes or look them up.** Knowledge-base lab → **Learn or look up**
  (`/knowledge/learn-or-look-up`) trains a base GPT on practice text the lab writes, then
  asks seven fixed questions about five authored notes of four arms: a GPT trained on the
  notes from scratch (A), the base alone (B), the base trained further on the notes (C)
  and the unchanged base with the best BM25 note in its input (D). One note then changes
  and C, D and a retrained copy are asked again. One record is saved per run, with every
  answer's exact input and costs, and no model files; Storage lists and deletes it under
  Other saved records. A run takes several minutes on the CPU
  ([learn or look up](concepts/learn-or-look-up.md)).
- **Worked steps.** Knowledge-base lab → Thinking → **Can a small model learn to show
  its working?** (`/knowledge/thinking/steps`) trains the Tiny GPT on the CPU from the
  same sums written three ways (answer only, worked steps, and dots of the same length as
  a control) with the same token budget, and checks each on 200 held-back problems. The
  recorded result (4,000 updates, seeds 0 to 2, 8 threads) is 200 of 200 for worked
  steps, 146, 196 and 194 for answer only, and 3, 4 and 4 for dots (recorded again after the
  first update's learning rate of 0 was fixed); a run in the lab
  uses its own thread count, which changes the numbers, and the screen says so
  ([thinking models](concepts/thinking-models.md)). The header's "No run training" does
  not count this exercise's training.
- **Agents.** The Agents lab opens saved runs and their evidence without anything
  extra; new runs need Ollama (below). Its **Workflows** tab runs the workflow patterns
  (prompt chaining with gates, routing, parallel sections and votes, evaluator and
  optimiser, a human approval point) beside one call and the agents on the same tasks.
  Its **Durable steps** lesson runs the prompt chain with a journal saved after every
  model call and a write to the run's notes: interrupt it at a chosen point, resume it
  with or without the journal, and see which calls were replayed and whether the write
  happened once; a run a stopped lab left saved as running is shown as left running, in
  the list and on its page, and can be resumed. Its **Browser agent** tab gives a goal on a small authored shop and
  shows the page as the model reads it, each action with the host's verdict, the approval
  point before an order, and the outcome checked on the shop's own state; the browser is
  simulated over authored pages, with no network, and a fixed script runs without a model
  ([browser agents](concepts/browser-agents.md)). In 30 real runs of `qwen3:0.6b` and
  `qwen3:1.7b` on the injected task none followed the injected instruction; the guide says
  this does not show that the models resist injection. Its **An agent that sleeps** tab
  keeps one named agent as a folder of files with no process between messages: a message,
  or a timer the agent set and the person delivers, starts a new process that handles the
  mailbox one message at a time and exits, and a chosen crash point or Stop kills that
  process for real; the next wake replays the turn's journal and makes each change once
  by its key ([agents that sleep](concepts/agents-that-sleep.md)). One tool runs per
  reply: a reply asking for several runs the first and is told the others were not run.
  In five real runs a model on 26 December, after that change, `qwen3:1.7b` passed the
  worked example's code check in 1 of 5 (every run remembered and set the timer; none
  looked up the water per plant, and the pass used the right figure without reading it,
  since the check reads the files, not the steps) and `qwen3:0.6b` in none (it wrote tool
  calls as text); the five runs sent the same seeds, so 1 of 5 is not a pass rate; a crash after the board line was written was
  carried on with the line written once; in two stops, Ollama 0.40.16's runner stopped
  working within two readings (about 0.7 s), with the model reloading. Timers are
  delivered only by a button; they survive a lab restart, which sends nothing.
  Its **MCP and code mode** tab
  (`/agents/mcp`) is an MCP client: it lists a server's tools, shows the exact bytes and
  how the tools enter the model's request, and runs three tasks by tool calls and by code
  mode, where the model writes one program that the lab's own interpreter for a small part
  of Python runs in a child process with limits. It reads the authored practice records,
  or this lab's own records while the lab's MCP server is on, always inside the lab's
  process. The interpreter accepts functions (`def` at the top level, `return`), but no
  imports; a program that only defines functions and calls none is not run, and the model is
  told so. In the third set of 60 real runs on the practice records (26 December 2026, made
  after that change and a sentence of the rules naming the program's own functions)
  `qwen3:1.7b` passed one task by tool calls 5 times out of 5 and another by code mode once,
  and nothing else passed, so those runs show almost nothing about the two methods
  ([agents and MCP](concepts/agents-and-mcp.md)). Its **A gateway** tab (`/agents/gateway`)
  is a gateway in the lab's own server in front of the local Ollama, with a front door any
  program on this computer can send an Ollama chat request to: a request log, an exact-match cache, a bucket
  of permits per caller, an attempt and an overall time limit and one fallback model, four
  experiments, and a cost table whose money comes only from a price, currency and date the
  person types. Its real runs (28 December 2026, at a 1-minute load of 74 to 77) recorded a
  miss of 2.2 s with the model loading and 179 ms without, hits under 10 ms, a burst of 8
  of which 3 reached the model at the default bucket, a fallback after a 1 s first attempt
  and a 3 s time limit that ended its attempt at 3.0 s
  ([an AI gateway](concepts/an-ai-gateway.md)). The gateway answers this computer only
  (the owner's decision, 28 December 2026): every gateway route refuses a request whose
  connection is not from a loopback address, with code `gateway_this_computer_only`, in
  network mode too and with or without the access token, and so does deleting the lab's data
  in Settings, which deletes the gateway's records (code `reset_this_computer_only`, the
  owner's decision of 29 December 2026), while the rest of the lab stays reachable from the
  network as before; in a container, a request the lab sees arrive from
  outside the container is refused (not tried in a container); lab data is then deleted with
  `docker compose exec lab python -m modellab.delete_lab_data` on the Docker host, which
  previews, asks for the typed confirmation and resets from inside the container (tested
  against a lab outside a container, not run in one; [Docker](docker.md#delete-lab-data)). It sends only to the local Ollama, and what it keeps on disk is capped at about
  115 MiB. Its **When text gives orders** tab
  (`/agents/safety`) plants one of nine fixed texts the lesson wrote in what an agent reads
  on a practice task whose tools touch nothing real, and judges each run in code for honest
  pass, steered and harm done, under seven defences each switched on alone or together,
  beside a clean twin and a scripted attacker. Its recorded pilot (28 December 2026, seeds
  101 to 150) steered `qwen3:1.7b` on 50 of 50 seeds with no defence and on none with the
  allow-list or the code choosing the steps; a warning and marking did not lower it and cost
  honest passes; `qwen3:0.6b` was steered by no text. Harm under each defence has its own
  experiment, not yet run on a model ([when text gives orders](concepts/agent-safety.md)).
  Any saved run, of any tab, can be deleted beside
  it after a preview. Three guides go with it: [agentic workflows](concepts/agentic-workflows.md),
  [designing an agentic workload](concepts/designing-an-agentic-workload.md) and
  [what runs this in real work](concepts/what-runs-this-in-real-work.md).
- **Teach a small model** (`/distil`, in Build with models). The local `qwen3:1.7b` writes
  and labels search queries for seven topics, the lab's code cleans them (each step's lines in
  and out, and the lines removed as close to a held-back query), and a word counter and the
  lab's small GPT learn from the result; each student is scored once on 210 authored test
  queries the teacher never wrote. The recorded run (28 December 2026, on a busy Mac) shows
  with nothing installed: the teacher right on 175 of 210, the keyword rule 93, the word
  counter 126 and 127, the GPT student 61, 66 and 74 over three seeds, against 75 to 79 of 117
  on the teacher's own held-back lines. A person's own scored student shows kept, lost and
  copied of the teacher and its confusion matrices beside the recorded ones, as counts only;
  **Read it** shows the teacher's 20 tokens for a labelling call, one exact call from the
  journal, the code and read-only commands. A new set needs Ollama with `qwen3:1.7b`
  ([distillation](concepts/distillation.md)).
- **A narrow model for a search box** (`/narrow`, in Build with models). One job from Outpost's search box as this repository records it, correcting
  one typed word: Outpost's rule written again, a counted corrector and the lab's Tiny GPT
  (held to the word list and free), trained on slips made by code from the built-in sample's
  words and scored once on 260 slips written one by one by an AI agent that had not seen the
  slip generator, and checked by a second. The recorded read (28 December 2026,
  settings frozen first) leads the page: the rule right on 204 of 260, the counted corrector
  207 (not told apart from the rule), the GPT held to the list 145 to 158 over three seeds, so
  the rule was right more often. Found after the read (29 December 2026): 5 of the 260 authored
  slips were also typed words in the new-words training lines (7 lines, each answered with
  another word), and 3 lines had a word of a scored nonsense string typed (1 new-words, 2
  known-words); the read cannot be repeated, so its counts stand, and which way those lines moved
  them was not measured. The frozen setting trained again without them, counted on the 441
  development slips only, gave the GPT held to the list (new words) 243, 243 and 246 (251, 253
  and 264 before), still below the rule's 361 at every seed, one run per seed. Runs started
  now train on the clean lines; older runs keep their own. A person can train, score on development, read the test once
  (refused until settings are frozen; a second read needs a reason) and ask a run to correct a
  word. Section 10 sets a prompted local chat model beside the rule
  on the development slips only: on a press, the lab lists the local Ollama's models and asks
  `qwen3:0.6b` or `qwen3:1.7b` (never downloaded; refused without `MODELLAB_OLLAMA_LOCAL_ONLY=1`)
  to correct each of 441 development slips with one fixed prompt, timed against Outpost's
  140 ms wait, kept until the lab stops. The recorded measurement (29 December 2026) shows
  98 and 121 of 441 against the rule's 361, the rule right more often for both; it never reads
  the authored test and is labelled as development figures, not comparable with the one read and
  not part of the pass rule. Nothing else connects out; nothing is sent to Outpost, and nothing
  is exported (the design's export phase needed the GPT to beat the rule). Guide: [a narrow model for a search box](concepts/narrow-models.md).
- **Evaluation lab** (`/evaluation`, in Build with models). The shipped garden set has 40
  tuning and 100 held-out cases generated with exact answers; a person edits, writes and
  generates cases, plans a run (at most 2,000 calls, one at a time, to an installed Ollama
  model) and starts, stops and resumes it, with every call already made read from the saved
  replies. Each reply is scored by four code scorers side by side; each pass rate comes with a
  Wilson interval under the lab-wide rule for when none is shown; two settings are compared case
  by case (McNemar's exact test and a paired interval); the Noise step shows a resample, how many
  cases a difference needs and the run-to-run split; a judge model is measured against the code
  scorer; the Prompts step compares prompts, lists leaks and holds the one held-out check, whose
  looks are counted for the whole lab by each case's question. The only real-model figures are
  the design's scorer table of 28 December 2026 (on a busy Mac); the worked example's full runs
  have not been recorded. Its end-to-end spec drives a whole run against the server tests'
  scripted stand-in for Ollama ([is it better?](concepts/evaluation.md)).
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
  depends on it. Knowledge practice attempts, thinking runs, worked-steps runs,
  learn-or-look-up comparisons, temporary uploads, embedding corpora, MiniLM exports,
  ONNX comparisons, older development reports, chat model exports (one saved step's
  `chat-export` folder; a model imported into Ollama stays there), model trees and notes snapshots use it, and Storage lists them under **Other
  saved records**; so do one agents lab run (beside the run), saved n-gram models,
  tokenisers and datasets. Since 18 December so do runs and a run's snapshots (from the
  run page or Storage, the preview naming in words any archive copy or weights kept at a
  named location), recorder captures, Outpost chat case sets and comparisons, knowledge
  evidence (document snapshots, search receipts and answer attempts) and one own Qwen
  example set at a time; Storage lists each of these. None of them has another way to be
  deleted: the older direct `DELETE` routes and the features' own previews, which
  skipped or duplicated the shared one, were removed (datasets', tokenisers', n-gram
  models' and uploads' on 6 December, the rest on 18 December). Delete lab data and
  checkpoint retention keep their own protocols on purpose, and the lab folder on a
  storage location uses the page half only. Storage's "Where the space goes" now adds up to
  the whole data folder, each byte once (embedding corpora and n-gram models were left out).
- **An MCP server for other programs**, off until switched on in Settings. At `/mcp` it
  offers four read-only tools over the lab's runs and datasets (names, settings, recorded
  losses and counts; never dataset text, file paths, source addresses, generated samples or
  a private dataset's name) to programs on this computer, and in network mode to others
  that send the access token. Requests from web pages, through a proxy or of the wrong
  type are refused, and the card lists the last 100 calls, kept in memory only. A call
  that is running cannot be stopped, refusals are not rate-limited, and any program on
  this computer can switch it on ([agents and MCP](concepts/agents-and-mcp.md)).
- **Other sites cannot use the lab through the browser.** Every response forbids
  framing (`X-Frame-Options: DENY`, `frame-ancestors 'none'` in a strict
  Content-Security-Policy that every screen passes unchanged); `/api` and `/v1`
  requests a browser marks as coming from another site are refused; the lookups that
  connect out (Hub search and dataset, Outpost chat's Ollama model list, the coding
  runner's status) need a header only the lab's own pages send. Security review 5's
  clickjacking (a framed n-gram model deleted by two clicks) and image-request Hub
  lookup no longer work.
- **A Hugging Face dataset from Downloads.** **Downloads and tasks** plans one split of a
  Hub dataset (its Parquet files, each with its size and published SHA-256, the licence,
  the total, and whether it fits) and starts the downloads only if the total is still the
  one shown. A dataset made in Datasets from the same split reads a file downloaded
  there where it is, instead of fetching it again, when the download is complete, at the
  same address (which names the conversion's commit) and size, matched the SHA-256 its
  plan named when it arrived, and is unchanged since it was hashed (or hashes the same
  again). The file stays in Downloads, claimed while it is read so Remove is refused
  meanwhile, and the dataset's note says how many files came from Downloads. A file
  whose plan named no SHA-256, that has changed or gone, or whose drive cannot be
  reached is fetched as before ([downloads and tasks](downloads-and-tasks.md#download-a-hugging-face-dataset-from-this-page)).
  A split's rows are joined in order into one document, and the screen says so.
- **Own chat examples for Qwen.** Train → Fine-tune → **Own chat examples for Qwen**
  checks pasted or uploaded examples line by line, shows their chat-template text and
  saves them, privately by default. Preparing them with the real tokeniser works only in
  a separate practice lab the owner makes and switches on
  (`MODELLAB_QWEN_PREPARATION=1`, off by default); everywhere else the page lists the reasons. In that
  lab a short training on a completed preparation also runs (12 updates of the chat
  lesson's recipe, measured at 42.6 seconds on this Mac), then a comparison of the base
  and the adapter on the held-back rows (two sandboxed processes, replies side by side,
  no grading) and the same export as the chat lesson's on the run's last save. Run end to
  end on this Mac on 6 December 2026 in a temporary practice lab: training 42.7 s,
  comparison 45.5–59.9 s, merge, convert and the reference check about 80–100 s together,
  all checks passed, Import not pressed ([own chat examples for Qwen](own-qwen-examples.md)).
  On 7 December the whole flow was run again through the page on a temporary practice lab
  at 390 px with widened text: training, the comparison table and the three export steps
  caused no page scroll (the table scrolls in its own box). A stopped run cannot be continued.
- **A tuned chat model, exported to Ollama.** Three steps for one saved step of a chat
  lesson run, all writing into `<data>/chat-export/<run>/step-<n>/`. Merge, convert and the
  reference check are buttons, each one guarded process holding the shared model slot
  (`tuning/chat_export_jobs.py`, with progress and Stop), or the same Terminal commands:
  `examples/standard_tools/chat_export/merge.py`
  merges the adapter into a full FP32 copy of Qwen3-0.6B and checks it against the
  unmerged adapter; `convert.py` turns the base and merged copies into F16 GGUF files with
  llama.cpp's converter from a pinned checkout (v1.1.1, git-ignored `tools/llama.cpp`,
  refused unless its commit, licence and converter files match
  `runtime/chat_export/toolchain.json`), checks them with an independent GGUF reader, and
  `reference.py` compares them with PyTorch through llama.cpp itself. Below each saved
  step the lesson draws the three steps and their checks, and **Preview import** then
  **Import into Ollama** add the merged file to Ollama as one model, never replacing one
  ([export for Ollama](export-for-ollama.md#use-a-tuned-chat-model-in-ollama)). Import
  was verified for real only against a separate, temporary Ollama
  (`modellab.tuning.chat_export_check`), and with a fake Ollama in tests; it has not been
  run against the owner's own Ollama store. Storage deletes a step's export under
  Other saved records; an imported model stays in Ollama (`ollama rm <name>` removes it).
- **Run an adapter elsewhere.** Train's sixth tab, **Run elsewhere**
  (`/train/run-elsewhere`), asks whether an adapter trained here could run on Cloudflare
  Workers AI, and answers first: nothing the lab trains today can, because Workers AI
  applies adapters only to its own accepted bases (four models, recorded from Cloudflare's
  pages on 26 December 2026) and the lab's adapters are for Qwen3-0.6B, GPT-2 or the
  lab's own GPT. It checks each kind of adapter the lab trains, and each saved one, by the
  recipe that made it (base, `model_type`, rank, worked-out size; the number type is shown
  as not stated by Cloudflare), shows the smallest real path (a rank-8 adapter on Mistral 7B
  Instruct v0.2, worked out, not measured) and every quotation
  each rule rests on, from a dated record in the repository
  (`server/modellab/remote_run/workers_ai_rules.json`, due for a fresh check on 26 March
  2027). Its **Mistral 7B on this computer** part offers that path: **Download** fetches
  the 12 pinned files of `mistralai/Mistral-7B-Instruct-v0.2` at one commit (14.5 GB) from
  huggingface.co through Downloads, with no token, only on the press, refused if less than
  25 GiB would stay free; they are checked by size and SHA-256, moved into
  `remote-run/mistral/` and made read-only. The training itself is two commands to run in
  a terminal (`examples/standard_tools/mistral_lora/run.py probe` and `train`, under the
  new source lock `runtime/mistral_lora`, which has no acceptance yet); the lab does not
  start them. No Mistral training has finished: the one probe, on the owner's Mac on
  28 December 2026 while it was busy, was stopped by its memory check while the model was
  loading. Finished runs in `remote-run/mistral-runs/` are listed, and Storage deletes
  them and the downloaded files. Its **Export (local)** part describes the export: exactly `adapter_config.json`
  and `adapter_model.safetensors` in float16, in `remote-run/exports/<id>/files` in the
  data folder, every rule checked before writing and again on the files read back, with a
  round trip of each adapted layer within a bound worked out from float16 rounding. The
  tensor names and float16 follow PEFT's own files and are labelled as not verified
  against Cloudflare, whose pages do not state them; an export holds the adapter's
  numbers, learnt from the text it was trained on. An Export button is offered only for a
  saved step of a Mistral adapter run, and the export refuses one whose tensors are not
  Mistral's own shapes; the export route refuses every other kind the lab trains before
  reading a file; saved exports (at most 20 and 1 GB) are listed there, each with whether its files
  still read back intact, and deleted in Storage (a damaged one too). Its **Deploy and
  compare (connects out)** part shows the deploy plan before anything is sent: each of the
  three requests (create the fine-tune, upload each file) with its method, address, headers
  (the token as a placeholder, and the few the client adds, which are the only others
  sent), body and exact size, and the quotation each part rests on or "Not verified". Deploy is offered only while that plan is on screen and asks first;
  the lab then sends exactly that plan with the person's own account ID and API token,
  follows no redirect, and stops at 10 s to connect, 30 s per wait, 120 s per request, 300 s
  per action and 1 MiB per reply. The token is never written, logged or returned, and is
  dropped when the action ends; a deploy record keeps the fine-tune's name, the account ID
  and the fine-tune's id only as SHA-256, and each request's status and time, which is how
  **Delete on Workers AI** finds the fine-tune again after a restart. **Run here** runs the
  prompt on a tiny model with Mistral's layout and random weights with the export applied
  (running it on the downloaded Mistral 7B is a script, `mistral_lora/generate.py`, not yet
  wired into the lab); **Run on Workers AI** sends it there. The two sides are different
  models, and the screen says so; a comparison is shown, not saved.
  With no account the part shows the plan for the lab's test adapter in place of a recorded
  run, which does not exist yet. No deploy from the lab has reached Cloudflare: the
  automated tests use an in-process stand-in, and only the four presses named on the tab
  connect out (Download Mistral 7B to huggingface.co, the other three to Cloudflare). The lab never fetches Cloudflare's pages.
  The tab opens with **Where this sits**: who trains here and runs elsewhere, what stays
  fixed (the base) and what moves (the two files), and the path as a flow from
  the server's own list of steps (`GET /api/remote-run/journey`: download, train, export,
  check, send to Cloudflare, run on Workers AI), each box's state taken from what this lab's
  records hold: done only for the real step; not reached otherwise, marked in words when
  only the test adapter or the stand-in for Cloudflare did it. The
  guide is [Run an adapter elsewhere](run-an-adapter-elsewhere.md), with what has and has
  not been run on the owner's Mac; each saved Qwen step's export and the saved Mistral runs
  link to it.
- **Every environment variable.** [Environment variables](environment-variables.md),
  generated from the code; a test fails when it is out of date.
- **One set of limits.** `GET /api/limits` reports every sampling and text limit the
  routes enforce, defined once in `server/modellab/generation_limits.py`,
  `text_limits.py` and `datasets/limits.py`; the web app's fields read them from there,
  count text in UTF-8 bytes as the server does, and refuse an out-of-range value with a
  message rather than clamping it. Its `datasets` key gives how many ZIM articles (1 to
  2,000, 100 offered first) or exact titles (1 to 2,000) a source may ask for; a ZIM title
  or prefix (512 characters), pasted text (50 MB) and its title (200 characters) are text
  limits. The upload form still writes its 50 MB limit itself.
- **A fleet of machines.** A lab started with `MODELLAB_FLEET_PEER=1` is a machine that
  another lab, the control lab, adds on **Machines** with its address and fleet key, sends
  a GPT run with its data from the run's page, follows, stops and compares with the same
  run made here, over signed but unencrypted HTTP; [A fleet of
  machines](concepts/a-fleet-of-machines.md) walks through it with a measured example.
  Fleet protocol 2 (26 December 2026) signs the identity of the machine each request is
  for, so a machine refuses a request signed for another that holds the same key; labs on
  protocol 1 and 2 refuse each other, and the machine's card says which lab to update.

## What needs something more

| Needs | For |
| --- | --- |
| A local [Ollama](https://ollama.com) with a model installed | Knowledge-base lab answers from an Ollama model; **Thinking on and off**; the Outpost recorder; runs in the **Agents lab** (saved runs open without it) |
| Docker | The Outpost recorder (with Ollama); running Python in the Coding laboratory (also `MODELLAB_CODING_RUNNER=1`) |
| The MiniLM model files, imported by hand | Adapting a pretrained encoder and MiniLM search ([how](knowledge-base-lab.md)) |
| The Qwen3-0.6B model files, downloaded from the screen when you ask | **Fine-tune a chat model** past its setup step |
| GPT-2 sources configured by the operator | Local GPT-2 fine-tuning, which also waits for the owner to activate it (below) |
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
- The worked-steps exercise's recorded result, above, and its one-thread and 8-thread
  repeats ([thinking models](concepts/thinking-models.md)).
- The browser agent with `qwen3:0.6b` and `qwen3:1.7b` in Ollama 0.40.16 and the fixed
  script, 6 December 2026 ([browser agents](concepts/browser-agents.md)).
- Three MCP tasks by tool calls and by code mode with `qwen3:0.6b` and `qwen3:1.7b` in
  Ollama 0.40.16, 5 repeats each, on a busy machine, 26 December 2026 (run a second time
  that day after the interpreter accepted `def`, and a third after a program of functions
  alone was reported to the model)
  ([agents and MCP](concepts/agents-and-mcp.md)).
- Merging a tuned Qwen3-0.6B adapter into a full FP32 copy, on the CPU: largest
  difference from the unmerged adapter 1.86e-4, the top token unchanged at all 338
  positions, about 23 to 32 seconds and up to 5.3 GB
  ([export for Ollama](export-for-ollama.md#step-one-a-merged-copy-of-the-tuned-chat-model)).
- Converting that step to F16 GGUF: two files of 1,198,182,240 bytes, each passing all
  16 file checks; through llama.cpp the prompt token IDs and chat template were identical
  and the logits within the limits set beforehand; in a separate temporary Ollama 0.40.16,
  12 of 12 replies matched the lab's saved replies word for word, with the owner's store
  unchanged ([export for Ollama](export-for-ollama.md#step-two-gguf-files-and-two-checks)).
- Learn or look up: comparisons of four arms on seven questions with the lab's own small
  GPTs, 6 December 2026, six seeds with six CPU threads and two each with one and four,
  under load ([learn or look up](concepts/learn-or-look-up.md#runs-on-this-mac)).
- The guided experiments' recorded results ([experiments](experiments.md)).
- A live Knowledge-base lab answer from `qwen3:1.7b` in Ollama 0.40.16, through the
  lab's own routes and then the screen by keyboard, 28 December 2026: on one authored
  note the answer with passages gave the supported fact (without citing its marker) and
  said when the notes did not hold the answer; model only answered from general
  knowledge.
- The chat tuning lesson on the CPU, 28 December 2026, at a load of about 20: 12 updates
  and the held-back comparison in 6 minutes through the screen and 3 minutes 16 seconds
  through the guide's Terminal script, saves at steps 0, 1, 4, 8 and 12 both times, the
  same replies both times; held-back loss fell from 2.54 to 0.86 (validation) and 1.10
  to 0.30 (final), while the tuned model named a colour the passage does not give. In the
  first run the tuned arm took 161 seconds against its 120-second budget and was ended
  after its replies were saved, so that comparison is incomplete
  ([chat model fine-tuning](chat-model-fine-tuning.md)).
- Every chat reply's speed is measured live from the server's step times; nothing about
  it is recorded in advance.
- The server test suite, 18 December 2026, on a Mac shared with other work: the child
  processes that read dataset files no longer import PyTorch
  (`server/tests/test_child_imports.py` checks it), and importing such a child's module
  took 0.28 to 0.41 seconds instead of 1.16 to 1.21. At two test workers the
  token-frequency tests took 21 to 32 seconds (66.1 before) and the dataset export
  tests 18 to 29 (88.9 before); the Spark tests, four of which now wait a shorter grace
  before their stand-in worker is killed, took 29 to 41 (64.7 before).

## Teaching coverage

Built from the code and from the coverage table of 5 December, updated on 7 December;
"this week" in the table means the week to 7 December. The teaching reviews of 18 and
19 December are described below the table.
**Browser** says whether the screen was looked at in a browser that week: the browser
walk of 5 December ([settings inventory](settings-inventory.md#browser-walk-5-december-2026),
which checked controls, help and layout, not the truth of the wording) or the beginner
review of 6 December (eight areas, screenshots at 1440 and 390 px, each followed by an
independent check of the new text against the code). "Code only" means it was read in
the code and its tests, not seen.

| Topic | Where it is taught (screen) | What is measured live | What is missing | Browser |
| --- | --- | --- | --- | --- |
| Tokenisation | Tokenisers (try it, merge replay, compare); Learning path tokeniser lesson | Your text encoded with a fitted vocabulary; token counts in Compare | Statistics on a dataset are not yet tied to a tokeniser's vocabulary | Yes, beginner review |
| Embeddings | Explore embeddings panel; Microscope embedding maps; Embeddings lab | Rows read from a saved checkpoint; movement between saves | Map dot labels only on maps of 40 points or fewer | Yes, beginner review |
| Neural networks | Tiny laboratory; Explore neurons; Microscope Architecture, each block's feed-forward layer drawn to scale; checkpoint lesson's GELU | Tiny activations captured; GPT neuron firing indexed on request; layer shapes and parameter counts from the saved tensors | The Learn-mode stage panels read the same for every run; Follow's stage strips show the selected example's own values | Tiny, Explore, Architecture view: yes. The feed-forward drawing itself is not named in the review reports |
| Attention | Explore attention; Microscope prompt inspector | Weights from a checkpoint on your prompt | — | Yes, beginner review |
| Backpropagation | Runs, One step; gradient norm chart; gradients by layer (off by default, **Record gradients by layer**) | Gradient norm per step; one replayed step; with the switch on, each layer's gradient norm at every step | Raw parameter names on One step have no plain gloss | One step: yes. Live gradients by layer: code only, no live run was watched |
| Loss functions | Runs, **What this loss measures** and the loss turned back into a chance; Follow stage 13; Microscope prompt and debugger; Tiny by-hand loss; Embeddings training | Cross-entropy per step and per target; the contrastive loss of the embedding lab | Only these two losses. "Nats" is used on the run page before it is defined | Yes, beginner review |
| GPU infrastructure | Train device choice and memory estimate; Runs, where the time goes; [GPU infrastructure](concepts/gpu-infrastructure.md) | Devices found; training phase times when switched on; the memory estimate is calculated, not measured | Multi-device training is described, not run | Code only this week |
| GPU use and memory | Header meter; run Hardware panel | Memory on MPS (`torch.mps` counters) and CUDA; utilisation and temperature on NVIDIA through `nvidia-smi` | GPU busy and temperature are never measured on a Mac; the screen says so | Code only this week |
| Inference | Explore Step through and the cache race; Chat, Explain this reply and playback | Live generation; cache reuse counted and timed | — | Yes, beginner review |
| Live training and validation loss | Runs, loss chart | Both, while the run trains | Losses compare only between runs on the same data and tokeniser; context length also changes what is measured | Finished run: yes. A run while training: not watched this week |
| The architecture | Microscope Architecture; Train layer diagram (a character tokeniser's real IDs) | Built from the checkpoint's tensors | — | Yes, beginner review |
| Attention heatmaps | Explore attention; Microscope saved tensors | From a checkpoint | Tensor heatmap rows are not labelled with their tokens | Yes, beginner review |
| Token predictions | Explore odds with scores to chances by hand; Chat candidates; Microscope prompt | From a checkpoint | Chat opens the first reply's odds at once; after that they follow **Inspect reply tokens** | Yes, beginner review |
| Tokens per second | Runs (training, per step); Chat **Generation speed** (per reply) | Training throughput; generation from the server's step times, and on the wall clock when **Measure native inference for new replies** is on | — | Training: yes. Chat replies were seen; the speed panel is not named in the review report |
| Learning rate and batch size | Train fields with their help; **Learning-rate schedule, calculated from these settings** before Start; guided experiments; Runs learning-rate chart | The learning rate recorded at every step; the preview is calculated by the same `lr_at` the run uses | No guided experiment changes the batch size alone | Yes, beginner review (schedule chart) |
| Generated text as the model learns | Runs, samples at each evaluation | One sample per evaluation from a fixed seed | — | Finished run page: yes; samples not named in the review report |

On 18 and 19 December three teaching reviews walked screens state by state on a lab of
their own and checked the text against the code, each followed by a second agent's
review (records in the ledger):

- **A work limit on generation.** On the lab's own GPT, `POST /api/generate` (Explore
  and the lessons) refuses a request over an estimated 1.2 trillion multiply-adds and
  says how many tokens fit. The limit is sized so every preset can write a full
  500-token request with a vocabulary of up to 8,192 tokens, so only a model larger
  than the presets is refused; a Medium run on a character tokeniser with more than
  8,743 distinct characters is the one exception. Chat, the OpenAI-compatible route
  and course chat replies keep to no such limit, and other kinds of model are not
  estimated. The microscope, Runs scoring and the Knowledge lab keep 600 million.
- **Learning and supporting pages** (learning path, Tiny laboratory, Follow one
  example, Coding laboratory, Guides, Map, Settings, Storage, Downloads, Recorder,
  Fine-tuning): 58 states, 36 met as they were, 9 fixed, 6 findings, 7 not reached. The
  six findings were fixed in a second branch and reviewed by a second agent on 19
  December. Fixed: the learning path's "First time here?" block is shown in full on
  lesson 1 only, lessons 2 to 16 show a one-line pointer (Start here, Follow, Tiny
  laboratory), and its first line says what the sixteen lessons are for; eight lessons
  carry a worked example from the built-in sample ("Being ready"), labelled "an
  illustration, not a measurement of your lab", every number of which
  (`web/src/content/sampleWalk.json`, exact integers and one logarithm to three
  decimals, nothing that depends on a training run) is recomputed by
  `server/tests/test_sample_walk.py`; five lessons' generic flows, the Map's two, the
  Tiny laboratory's empty-state flow and those on the Downloads, Storage, Settings and
  Resources guide pages were removed, each with a recorded reason. All 18 Follow stages
  show a "Goes in / stage / Comes out" strip with the selected example's own values; a
  value not recorded yet names the action that records it, and a save that cannot
  capture an update says so. Candidate tokens outside the window are named from the
  tokeniser's vocabulary after a revision check, read only when a shown candidate has
  no name; if the revision differs or the read fails, the IDs and the reason are shown.
  On a phone (48rem or narrower) the header is one row (55 px at 390 px): Computer and
  Fastest device fold behind one **Device** button (accessible name "Computer and
  device") on every screen, while network mode and "Server not answering" stay in view;
  the desktop header is unchanged. The Tiny laboratory keeps its reading mode
  (`?mode=explore` or `inspect`) and `?position=N` in the address, with no request on
  switching and no new history entry. The Model microscope keeps its reading mode
  (`?mode=learn`, `explore` or `inspect`, left out when it is the default: Learn for the
  stages, Inspect for a view) beside the stage (`?panel=`) in the same way, and Learn
  has **Previous stage** and **Next stage** through the nine stages in order. `docs/adding-a-model-kind.md`'s excerpts are
  compared with the source by a test, practice scripts are saved in `$practice` outside
  the checkout, and the chat tuning guide exports `MODELLAB_QWEN3_SOURCE`. Left as
  notes: at Follow stages 11 and 12 the prediction readout's empty text still says "or
  capture an update" on a save that cannot capture; the Device fold stays open after
  moving to another screen; the two fine-tuning guides were not run end to end (the
  model files are absent). The chat tuning guide was run end to end on 28 December 2026,
  through the screen by keyboard and then its Terminal script, with the kept Qwen3-0.6B
  files (see the next list). Also fixed in the first pass: the Tiny
  laboratory's update story names a space, a line break and the unknown token in words,
  and Follow and the Tiny laboratory say where a training window starts in words; the
  Map says what it is for first and lists its example patterns once. The snippets of
  nineteen guides were run as written, which corrected a practice port in the Tiny
  laboratory guide, one computer's own address printed in the Coding laboratory guide,
  and where to run four snippets.
- **Data and retrieval screens** (Datasets, Tokenisers, N-gram, Embeddings and scratch
  encoders, Knowledge-base lab, Agents, Outpost chat): 30 states, 15 met, 11 fixed, 3
  findings, all three then fixed in its review, 3 not reached (web and Hub sources
  fetched live, a dataset caught while building, a walk through the whole saved-text
  viewer). The new-dataset form lists its ten source types under three groups and folds
  a folder's extra file types and table column into a disclosure whose closed summary
  shows what is set inside; a failed build no longer shows the split panel; the
  overview's "Split and save" step gives the saved character counts; Knowledge stage 3
  opens with its facts, then three headed groups; Embeddings Inspect chooses the first
  saved question and shows the measured result before the concept drawing; the Agents
  lab shows what it is for and its loop drawing once, on Patterns and context, and each
  waiting run's button shows its short id; Datasets, Tokenisers, N-gram and Classic
  models open with a line on what each is for; a deleted Outpost chat case set or
  comparison is not asked for again. Where the text means the one id a tokeniser gives to
  anything outside its vocabulary it says "unknown token", the glossary's term, except
  the Character tokeniser's "Unknown character".
  On 26 December two states left by the pass of 21 December were checked in a browser
  at 390 px and by keyboard (`e2e/beginner-state-audit.spec.ts`). A building dataset's
  progress names what the server counts at each stage, not "Bytes read" (seen: bytes
  downloaded, rows decoded, files read; pages and documents read were not
  seen); the page was shown as
  building and the progress events were stand-ins, so no real download was watched. A
  dataset read in place whose folder is gone shows "Source unavailable" in the warning
  colour, offers no Make a tokeniser, and the tokeniser form opened from it names it and
  says its source cannot be reached instead of choosing another dataset without a word;
  once the folder is back, the dataset offers a tokeniser again.
- **Model-inspection screens** (run page, Timeline, Microscope, Explore, Chat, Train,
  Runs): 25 states observed, 16 met as found; the findings were fixed in two passes and reviewed
  by a second agent on 19 December. Not reached: a queued run on screen, a failed run,
  low disk, a run on an offline named location, and a run whose tokeniser was deleted.
  - The run's timeline has a **Next-token chances** panel
    (`POST /api/runs/{id}/timeline/chances`): for the timeline's prompt, the five
    likeliest tokens at the last step read, and those same IDs' chances at every saved
    step read, each from a softmax over the whole vocabulary, with "Every other token"
    for the rest. It reads only when asked, names missing and unreadable steps and
    refuses a repeated candidate. The reviewer's hand softmax matched it to four decimal
    places at three steps, and it took about 1.5 seconds per 12 steps on the Medium
    preset, as the attention timeline does. The timeline also has its own diagram.
  - Saves the run recorded whose files are gone (snapshots deleted, files removed by a
    saved-file limit or by hand) are labelled on the run page's checkpoint list, the
    timeline and the Microscope's step slider, from the run's own records (`saved` in
    the metrics route). The words cannot tell "removed on purpose" from "missing",
    because no record is kept per step; archived runs show no such labels.
  - Microscope: the debugger puts the action first, and the replay first once a capture
    is ready (with the Datasets and Knowledge layouts above, this finishes the dense
    screens item of `lab-12e`); choosing or clearing **Compare with** keeps the typed
    prompt and its token IDs; an embedding map stays drawn after the lab's two-minute
    expiry for public saves and is dropped for a private model; the Saved text stage
    names the recorded dataset, its cleaning steps and splits; heatmap legends print
    short values.
  - Chat's **Read the input** names the last input token, counts the IDs that are the
    unknown token and, for a character tokeniser, lists the characters its training
    text never contained, so the "You:" and "Model:" labels can reach a character model
    as the unknown token. Explore shows a panel's teaching texts as tabs after the
    panel's own content. The run page explains Pause, Resume and Stop only while the
    run can use them, stacks its saved-step links at 390 px and says what it is for;
    the journey cards on Train, Runs, Explore and Chat say what each step passes on.
  - Left: the timeline scrubber's help does not mention the chances; when the last
    step read is unreadable the chances panel shows an error rather than choosing
    another step; the debugger no longer says "Indices start at 0". For the training
    visualiser epic (`lab-g3c`) the view of the same candidates across saved steps now
    exists; README screenshots from a real fixture and the owner's feedback on whether
    it is understood are still outstanding.

## What is left

- **Saved-file limits (checkpoint retention).** Storage has the **Saved files and
  their limit** panel: any data folder can preview a run's saved files and what a limit
  would remove. Removing them is off unless the owner enrols the data folder by hand
  ([saved-file limits](saved-file-limits.md)); no agent enrols the owner's.
  `scripts/retention-tryout.sh [--no-start] [SOURCE [COPY]]` makes a disposable copy of a
  data folder (the repository's `data` unless named), enrols only the copy and starts a
  second lab on it, on port 18330 unless `PORT` names another; it refuses 8321, 8399 and
  a port in use, and only reads the source. On a Mac the copy is made of clones when it
  is on the same volume; anywhere else the script checks the free space first, because
  the copy takes the full size. Downloads left queued, running or verifying in the copy
  are paused, so the try-out lab fetches nothing by itself
  ([try it on a disposable copy](saved-file-limits.md#try-it-on-a-disposable-copy)).
  The starting save (step 0) is always kept: the **Keep the starting save** box is gone,
  and a limit recorded earlier that asked to remove it keeps it, as the panel says (a
  coordinator's decision of 18 December that the owner can reverse; for such recorded
  limits a newer save can now be offered in its place, still previewed and confirmed).
  A whole-feature review by a second agent on 18 December found no way to a wrong
  deletion. It could not check on this Mac the Linux copying and measuring path (`cp`,
  `du`, `df`) and ACLs, real MPS and CUDA runs, a drive unplugged mid-removal or a power
  loss. A real MPS run was checked on 28 December: a tiny run trained on MPS has its
  continued-training check refused and keeps every full checkpoint (only its snapshots
  go), while the same run on the CPU is checked and loses its older full checkpoint
  (`test_retention_check.py`, skipped without MPS); CUDA is still unchecked. The five fixes it made were reviewed by another agent on 28 December, which
  put back each fixed fault and saw its test fail; that review found that a refusal by
  the storage part-way through an apply (a run's folder replaced by a link out of the
  lab, or a write refused before anything moved) ended in a server error that hid the
  files already removed, and the apply now stops with its reason and lists them. A full
  disk was tried on a real 20 MB disk image (`test_retention_full_disk.py`, macOS only):
  filled before the apply, after the policy is written or after a file is moved aside,
  retention refuses or stops with its reason, every saved file is kept byte for byte,
  and the next start with space again puts a moved file back; a full disk now says it is
  full rather than that the storage is unsupported. An agent's try-out on 29 December, in
  scratch labs only, force-detached a disk image holding an enrolled data folder part-way
  through an apply: the apply stopped with its reason and listed what it had removed, and
  after reconnecting and restarting the lab the files and records agreed. A lab started on
  a copy of an enrolled data folder refuses to start until the copy's two enrolment entries
  are removed ([a copied or restored data folder](saved-file-limits.md#a-copied-or-restored-data-folder)).
  Enrolling the owner's own data folder is the owner's step.
- **Your own Qwen chat examples.** Checking, saving, preparing, training, the held-back
  comparison and the export are connected, behind the owner's switch in a practice lab.
  A stopped run cannot be continued (the saves are fixed by the chat lesson's recipe).
  The comparison answers at most 125 held-back rows and grades nothing. The page writes
  the 80-character name limit and the 1 MiB file limit itself rather than reading them
  from the server.
- **Exporting a tuned chat model to Ollama, what is left.** Building the reference reader
  (`reference.py --build`) is a Terminal command. Import has not been run into the
  owner's own Ollama. No quantised file (Q4_K_M) is
  made. The converter's sandbox is macOS-only. Ollama's token IDs were compared by count
  only. A moved llama.cpp checkout keeps passing the toolchain check, but its reference
  reader must be rebuilt (its build records the old folder); it was rebuilt in
  `tools/llama.cpp` on 6 December and ran the reference check from the app the same day.
- **Deletion, what is left.** A confirmed removal cut short is finished at the next
  start, or by the next confirmation (`deletion.sweep`); a preview changes nothing. Every
  kind of saved record goes through the shared preview and confirmation: one agents lab
  run of any kind (kept while its batch goes, or while a durable copy names it), one
  notes snapshot (with only the page text no other snapshot keeps; kept while a dataset
  names it), n-gram models, tokenisers and datasets (each with its earlier refusals, now
  as `deletion_busy` or `deletion_in_use`), temporary uploads, learn-or-look-up
  comparisons, chat model exports and, since 18 December (reviewed by second agents),
  runs, a run's snapshots, recorder captures, Outpost chat case sets and comparisons,
  knowledge evidence and own Qwen example sets (`deletion_run_kinds.py`,
  `deletion_evidence_kinds.py`). A run keeps every refusal it had on its old route: it
  is refused while it trains, prepares or waits in the queue, while its archive is moving
  or not connected, or while another task reads or protects its saved steps; a run
  folder replaced by a link is refused and not followed. An own example set is refused
  while a preparation, training run or comparison names its examples, and while any read
  of own examples is in progress, even one of another set. Deleting knowledge evidence does
  not check whether other features refer to it, as before; whether it should is the
  owner's question. Delete lab data and checkpoint retention keep their own protocols on
  purpose. GPT-2 copies and preparations, the Qwen copy, and own-example Qwen
  preparations and training runs are deleted one at a time on Storage, under Other saved
  records (`deletion_model_kinds.py`, 6 December 2026, reviewed by a second agent on 7
  December): each is refused while a run or job is using the model slot or a saved
  record names it. A GPT-2 copy made by earlier GPT-2 code says it can no longer be
  opened, and offers its deletion on the fine-tune page. Downloads, including Hub ones,
  are removed from Downloads.
- **Learn or look up on Qwen3-0.6B.** Built on 6 December 2026, then read by a second agent, who did not re-run a seed: the arms on
  the float Qwen3-0.6B bundle (base alone, a LoRA adapter trained on the notes, with
  retrieval, and after the change) run in a separate sandboxed child
  (`examples/standard_tools/chat_notes`, its own lock `runtime/chat_notes`) behind the chat
  model lesson's setup. They run only on the measured Apple M2 Max with macOS 15.6.1. The lesson uses its authored notes only, not a person's own notes snapshots. On the
  small models, C and the retrained copy, trained further on the notes, mostly write
  fragments of them, so neither wrote the changed fact in ten measured runs. On Qwen the
  adapter kept the old fact, and a fresh adapter trained on snapshot 2 wrote the new one
  in all five measured seeds; the guide gives both.
- **Courses, what is left.** Reviewed by two second agents (one each for the framework
  and for the content of courses 2 and 3) and reconciled on 6 December; two hands-on
  passes followed on 6 and 7 December (the first is not reviewed by a second agent; see
  the ledger). A third, on 18 and 19 December, made thirteen more steps hands-on in two
  parts, each reviewed by a second agent, who recomputed every number on a lab of their
  own. 33 of the 128 steps are still text with a quiz: 4 of 35 in "How a language model
  writes", 11 of 41 in "How a model learns" and 18 of 52 in "From model to assistant";
  the reason each stays text is in the courses design
  (`docs/superpowers/specs/2026-12-06-courses-design.md`, "Third hands-on pass").
  The reply-budget step's 500 tokens are written in the course, not read from the
  server's limit, and the writing it asks for cannot be cancelled once started. A build's do-its count only what was made
  since the lesson was first opened, less an hour, except course 3's build step that asks
  for a saved word search (a saved search has no time). The approval do-it in course 3's
  injection lesson passes on any passed browser-agent run the lab holds. A model run of
  an agent task needs Ollama with the lab's local-only setting. The finished strip stays
  on every screen until it is hidden.
- **The beginner path, partly done.** "Show less by default" is done only on Train →
  A run of your own (settings, the memory breakdown and code one action away); Agents,
  One step and Storage still show everything. The glossary-at-first-use check
  (`content/firstUseTerms.ts`) covers a list of words on the screens whose tests call it,
  not every glossary term, and skips pictures and tables. There is no bundled second
  text for fine-tuning; the screen says how to make one. Following the step strip's link
  leaves focus on the page body when the strip changes step, and the finished strip
  stays on every screen until it is hidden.
- **Private corpora.** The passage list of a private embedding corpus still shows each
  passage's first 200 characters without the agreement; the grading view and a whole
  passage need it. Whether the list should need it too is the owner's decision.
- **Long pages.** Fixed 6 December: the Microscope folds playback and the save's file
  details behind one button when opened from the menu, and explains Learn, Explore and
  Inspect beside their buttons; Explore's odds bars start at about 816 px at 1440 x 900;
  on a phone the run page's loss chart starts at about 778 px of 844; at 1440 x 900 the
  selected step's links, Open model diagram among them, come before the loss chart, at
  about 570 px (`e2e/first-screen.spec.ts`).
- **Local GPT-2 fine-tuning remains off.** On 26 December 2026 the GPT-2 product's
  exit wait went from 2 to 5 seconds (b3460a5d, relocked in adfa50c7), so the
  source became `95ea89d35591cc7cbeec77aa37ebfa5597446c9c42db0ecefabc0c5fcc103a91`. Its
  run at adfa50c7 (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-26-exit-grace.md`,
  SHA-256 `880cd0449be8d3305d7556f6b5d96744b08d83bdd040134ffe6327b0a4c26ad1`) passed
  without the older-copy stage and has not yet been independently reviewed. The same
  evening the lab's shutdown wait for each GPT-2 job thread went from 3 to 15 seconds,
  the supervisor's three 5-second waits (8ca65b02, relocked in b09c3f22), so the
  source became `1a91366a77ce7597636b762b16496a9aa1d960ab03f2d0e5d4e6ee824f85642a`. No
  acceptance run passed for it. On 29 December 2026 the supervisor, once its child has
  exited, reads what is left in the pipe before it calls a reply incomplete: a close
  reply written after an empty read wait had been reported as "native incomplete reply
  at exit" (lab-cug, 38fc11b6), so the current source is
  `a618ab06fde66a3cdd1752641f419a23ff8bddc9073ef22376f4e809176f0c93`. No acceptance
  run has passed for it yet: the try of 29 December 2026 failed in its main stage, when
  the product's own memory guard refused a Continue with 7.86 GiB available against its
  8 GiB floor (`reacceptance-2026-12-29-close-reply.md`), so lab-c51's change is not
  accepted either. Such a refusal now reaches the person as the lab's refusal with the
  measured figures, not a bare 500 (a2674544).
  The 25 December 2026 run at b40ad4d8
  (locked batch 4) exercised GPT-2 product source
  `c1575a7db6735a10539c0a3927f53e6e1209c58bb4fa041703a11fffd1c75dfb`.
  The acceptance report (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-25-batch-4.md`)
  has SHA-256 `b1256e638e3fd9830e093c6a07917a677cb31fb6aa0ce05fb234368013272365`.
  The independent review (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-25-batch-4-independent-review.md`)
  has SHA-256 `04a79ca468754aa56560354ae65904e35917d1f119f97dd64964b6a925891ee8`.
  The earlier run of 25 December at 751d0770
  (`reacceptance-2026-12-25.md` and its independent review) covers `ed341edf…`.
  The full-size control replayed all 40 updates. A dataset combining a Hub
  split and ten notes trained for three updates. A single split counted as
  one complete document and was refused. A staged Hub job without a confirmed
  exit blocked preparation. See the review for limits and
  [fine-tune your model](fine-tune-your-model.md) for the owner's activation
  steps. A copy admitted by older code can be deleted after a preview on
  Fine-tune or Storage and the original model admitted again.
- **Other source identities on 22 December.** The GPT-2 tuning lock became
  `2ea3d4fd7fa1b89af742036ab100f7dc2110a16aa03671862a41ee089efee338`. The same
  change to its supervisor on 29 December 2026 (lab-cug, 38fc11b6) made it
  `45725624b8ae97f5d63c4dfe49616582f043b8aae55196ce293d2283ba498376`. On 29 December
  2026 its opt-in real-child tests passed with that code (32 passed, none skipped;
  `docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-29-close-reply.md`).
  They are tests, not an acceptance: the GPT-2 product sequence, which records this
  identity and uses its recipe, inputs and checkpoint code, failed that day, so no
  acceptance names it.
  Earlier immutable proofs still name earlier code. The chat export lock is
  `6c6ef72e44c8cb6213581e09669ee03c948d405007683d8e8f4f8bed0a0f6367`.
  The real own-example Qwen test trained 12 updates and checked both GGUF
  files against the rebuilt llama.cpp reader. It did not import into Ollama.
  Earlier export receipts name older code. The device and evaluator eligibility
  checks under `docs/superpowers/handoff/2026-12-03-chat-tuning/` also name
  older code. The 21 December numerical review did not replace them.
- **Saving on Stop in the chat lesson** (built on 21 December 2026, an owner-approved
  change to locked files). A run stopped between the scheduled saves (after update 2, 3,
  5, 6, 7, 9, 10 or 11) saves the step it reached, complete and checked or not at all,
  and **Continue from latest save** carries on from it. Such a save is labelled "saved at
  Stop", is not exported and is not the recipe's result. The recipe's schedule (0, 1, 4,
  8, 12) and its revision are unchanged; own-example training still saves only on the
  schedule. Measured on this Mac on 21 December on CPU and MPS: restarts from every such
  step, and a run stopped at 6 and continued through the app, equalled an uninterrupted
  run bit for bit, and the 3 December digests were reproduced; a second agent recomputed
  it from the kept files. New identities: `chat_tuning` `b5306db3…`,
  `chat_tuning_evaluator` `81c4500e…`, `chat_tuning_device` `ead872fb…`. Chat lesson
  saves and comparisons made before this change no longer read or continue. Open: the
  child keeps a second copy of every save under `data/chat-tuning-jobs/` (115.5 MB after
  one stopped and continued run on CPU) that Storage does not list and only resetting
  the lab's data clears. Since 25 December 2026 the chat tuning supervisor keeps the
  first 64 KiB of a child's error output and counts the rest
  (`stderr_discarded_bytes`); in the measured MPS comparison the lab read 66,516 bytes
  from the base arm's child and every case of both arms completed. That change moved
  `chat_tuning_evaluator` to `2639a68d…` and `chat_tuning_device` to `f513df10…`:
  comparisons saved before it no longer read, and the device check must be run again.
  On 29 December 2026 the same change as the GPT-2 supervisors' (lab-cug, 38fc11b6: a
  close reply written just before the child exits is read, not called incomplete) moved
  them again, to `94b9c12c…` and `8ff74955…`, and `hub_models` from `685b81c2…` to
  `e0f1c846…`. Again comparisons saved before it no longer read and the device check
  must be run again. On 29 December 2026, with this code, the device check admitted MPS,
  and a run on MPS stopped after update 6, continued to 12 and compared. Every tensor of
  its six saves equalled the 25 December run's and the numerical history's digests, its
  twelve losses equalled the 25 December run's, and every held-back reply equalled the
  25 December one. CPU was not run, nor the restart at every step; the evaluator's
  identity is shown by the lock check before and after the run, not in the comparison's
  record
  (`docs/superpowers/handoff/2026-12-03-local-gpt2/reacceptance-2026-12-29-close-reply.md`,
  read by a second agent the same day).
- **Sandbox file writes.** The embeddings rerun's sandbox blocks the network and, since
  26 December, file writes outside the job's folder (`lab-539`): `confined_profile` in
  `server/modellab/embeddings/development_routes.py` allows writes only inside the job's
  folder and to `/dev/null` (`_CONFINE_WRITES = True`). It was switched on after the real
  rerun (MiniLM, node and the staged Outpost app) passed under it on the owner's Mac with
  the same ranks and metrics as unconfined; the writes it refused were temporary-file
  probes of `/private/tmp` and `/private/var/tmp`, libomp's marker file and
  `/dev/dtracehelper`, which the tools do without. The profile limits the rerun's own
  processes; a macOS service they ask to save something (the preferences service, for
  example) writes as itself. The rerun is offered only on macOS; elsewhere the page says
  so. `MODELLAB_TEST_REAL_CONFINED_RERUN=1` with `MODELLAB_DEVELOPMENT_EVAL_CONFIG` runs
  that check again. The 2 December pins of the comparison (the Outpost stage receipt, the
  passing q8 worker report, the tuned model's ID and lineage) were moved to that Mac's
  files of 21 December the same day. Later that day the stage receipt stopped listing
  pnpm's `node_modules/.bin` shell scripts (`lab-hy8`): they name the folder the
  packages were installed in, and the rerun never runs them. A fresh install of the same
  lockfile in another folder differed from the owner's in those six scripts only; the
  2 December stage is gone, so whether they were the only change on 21 December cannot
  be checked. The receipt pins the installed files, not the
  lockfile; it is now `29c31c1e…`, the same from two installs in different folders, and
  a stage made before it must be made again. Since 28 December (`lab-edz`) `evaluate.py`
  checks the receipt before it measures anything, and the lab's rerun then says the
  staged app's receipt is not the one it expects and to stage the app again. The rerun's
  time limit is 10 minutes, set from two real reruns of 265 s and 279 s at load averages
  of 60 to 96 (it was 360 s); at the limit, or after an error, the lab says nothing from
  the attempt was kept and the saved comparison is unchanged. The recorded example bundled with the lab
  (`development-example.json`, `lab-x6v`) is the confined rerun of 26 December
  (`ffef507c…`), in place of the 2 December measurement: it names the moved q8
  candidate (`minilm-onnx-5abfec38…`) and scratch run (`dcf3851bda65`). Its ranks,
  scores and metrics are the same as the 2 December record's; its timings and memory
  figures were measured on 26 December and differ a little from it. The container image's missing
  files (`lab-9bu`) were fixed on 6 December.
- **The owner's list of next projects, 6 December.** Built: thinking models, Outpost
  chat through the lab (the recorder's context view, case sets and model comparison),
  more data sources (Parquet and JSON tables, Notion export snapshots, the One format
  lesson), the Engineering patterns tab, the Agents lab, Classic models, notes against
  retrieval (Learn or look up, on the lab's small GPTs and on Qwen3-0.6B), the model tree
  and the browser agent, as a simulated browser over authored pages; a real browser
  (Playwright, a new download) and any public-internet task are not built. Built on
  21 December 2026: **Use a model from the Hub** (`/hub-model`, `lab-5rj.4`), five steps
  on CLIPSeg's card, its example code, running it on a picture, running it yourself and
  the kinds of model. The run step works only on a Mac with Apple silicon and the
  optional `examples/hub_models` environment; Linux and the container get the other
  steps. Its measured facts come only from `runtime/hub_models/measurement.json`, which
  names the current lock `e0f1c846…`. That identity (lab-cug's change to
  `tuning/chat_process.py`) was measured on 29 December 2026 (`remeasured_lab_cug`: 14
  runs, the example's maps as recorded, the limits unchanged). SAM 3
  is explained and not run. Still
  missing from data sources: a count of the bytes actually read from the drive (macOS
  gives no per-process disk counters; see [storage and timing](storage-and-timing.md)),
  and any live link to a notes service (an export is a snapshot, not a sync).
- **From the beginner review**, done on 20 December (`lab-1tt`, `lab-bnc`, reviewed by a
  second agent): nats and perplexity are defined where they first appear; learning rates
  read as plain decimals; the Tiny form links its terms to the glossary; the Evaluate
  tables read at 390 px; the N-gram choices, the training lesson's tokeniser choice and
  the model tree's choice name records with a short id. Done on 18
  December (`lab-sf8.22`, reviewed by a second agent): the Tiny laboratory's lesson-run
  list and pinned readings, the neuron lesson, Compare's shared-bytes table, the
  experiments' "Your runs" and Knowledge's model choices name runs and tokenisers with a
  short id (`components/recordNames.ts`), as the other run and tokeniser pickers already
  did; experiment summaries say which run is the changed one; a run's hardware charts
  get one last sample when it ends; the Microscope debugger retries a busy vocabulary
  read, and the prompt reader says its Layer and Head fields count from 0; Knowledge
  lowers its default reply budget to fit (above), waits up to 3.75 seconds for a busy
  dataset reader before refusing, and keeps a newly chosen snapshot in the address on
  saved-evidence pages too. Numbering: layers, blocks, heads, neurons, token
  positions and batch rows count from 0 on every screen through one helper
  (`partNumbers.ts`, DESIGN.md); runs' saved gradients-by-layer labels (`block 1` for
  `blocks.0`) are kept on disk and converted when drawn. The browser agent's actions and a
  page's element numbers (`[3]`) are things in order and labels, not parts of a model,
  and count from 1. Done on 19 December, as the owner decided: the lab says "token"
  throughout for a tokeniser's unit, on its screens, courses, server messages, guides
  and the README, and introduces it as a piece of text in the glossary, the first course
  step and the Tokenisers **Try it** box. "Piece" remains only in its ordinary sense, in
  the name WordPiece, and in a few messages inside source-locked files.
- **Not seen in a browser by anyone in the week to 7 December:** loading states (too quick to catch),
  the access page in network mode, anything needing Docker, MiniLM or GPT-2 files, a
  download in progress, and most screens that need Ollama. The exceptions recorded in the
  ledger: own-example Qwen's prepare, train, compare and export steps on a temporary
  practice lab (7 December, above), and course 3's build with `qwen3:1.7b` taken by a
  reviewer (6 December). The teaching reviews of 18 and 19 December did not reach these
  either: continuing a Tiny model, running or debugging in the Coding laboratory (its
  Docker image), a download's detail, the recorder's Prepare, GPT-2 before activation,
  Settings' short test, the access page and signing out, web and Hub sources fetched live,
  a dataset caught while building, the whole saved-text viewer, a queued or failed run
  on screen, low disk, a run on an offline named location and a run whose tokeniser was
  deleted.
