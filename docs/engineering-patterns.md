# Engineering patterns across the lab

Most AI systems are built from the same handful of ideas: test on data the model has
not seen, look things up before answering, keep work you will need again, measure how
long a person waits. People who build these systems call them by short names, such as
*RAG* or *KV cache*. An **engineering pattern** here means one of those recurring ideas.

Open **Map** in the running lab and choose **Engineering patterns** (`/map?view=patterns`) to see
every pattern below in one table. Each one is marked honestly:

- **Runs here**: a screen in the lab does it, and you can watch it and read its numbers.
- **Explained only**: a guide describes it, but no screen in the lab does it.
- **Not in the lab yet**: nothing in the lab does or shows it yet.

The gaps are shown on purpose. Hiding them would make the lab look more complete than
it is.

## What the Patterns tab shows

```mermaid
flowchart LR
  accTitle: How a pattern row leads to its evidence
  accDescr: Choose a pattern in the table. Its card shows the idea in plain words, the steps, the trade-off and what to watch for. The card links to the screen where it runs and reads the latest saved measurement from that screen's own records.
  T[Table of patterns] --> C[Card: idea, steps, trade-off]
  C --> S[Screen where it runs]
  C --> L[Latest saved measurement]
```

Choosing a row opens its card: the plain idea, the problem it solves, the steps drawn as
a short flow, what it costs, what to watch for, the guide section that explains it, and
how the lab's small version differs from larger systems. A sentence about practice
outside the lab appears only with the source it came from.

For a pattern that runs here, the card also shows **Your latest saved measurement**. It
reads the record the pattern's own screen saved, through the same read-only route that
screen uses (`web/src/features/map/patternEvidence.ts`): for example the newest GPT
run's latest training and validation losses from `GET /api/runs`. It never starts
training or generation and never connects out. When nothing is saved it says so and
names the screen where you would make one. Some measurements are never saved, because
their screen calculates them while you watch (Chat's generation speed, Explore's cache
race); the card says so.

The Map measures nothing itself. Every number comes from the linked screen's code.

## The patterns

### Held-back evaluation

**Runs here.** Keep some text away from training, then test the model on it, to see how it does on writing it has never seen.

- Real-world name: Validation split.
- Where: Runs (`/runs`).
- Measures: Training loss and validation loss at each evaluation. The validation loss is the average over a fixed set of random batches from the held-back split, drawn with the same seed every time.
- In the lab: The lab holds back one part of a single dataset and keeps no separate final test split.

### Baseline

**Runs here.** Before trusting a clever model, measure a simple one on the same test, so you know what “better” means.

- Real-world name: Baseline.
- Where: N-gram lab (`/ngram`).
- Measures: Held-back mean loss of a counting model (an n-gram) beside a saved GPT, on the same validation tokens.
- In the lab: The baseline is a counting model fitted on the same dataset, split and tokeniser as the GPT.

### Evaluation set and model comparison

**Runs here.** Ask several models the same fixed questions and read their answers side by side.

- Real-world name: Evaluation set.
- Where: Compare models (`/recorder?view=compare`); Teach a small model (`/distil`).
- Needs: Ollama with models installed, and Outpost turns recorded first (the recorder needs Docker). Teach a small model shows its recorded scores without either.
- Measures: For each reply: time to the first byte and total time on the lab’s clock, request and reply sizes, and a grade.
- In the lab: A case set holds recorded Outpost requests replayed byte for byte to models on this computer, one model at a time.

### Test set scored by code, with intervals

**Runs here.** Write down cases with checkable answers, score every reply by a rule in code, and give each pass rate with the range it could move in.

- Real-world name: Test set.
- Where: Evaluation lab (`/evaluation`).
- Needs: Ollama with an installed chat model, for a new run. The cases, plans and saved runs open without it.
- Measures: Each reply's outcome by four code scorers, each setting's pass rate with its 95% interval, paired comparisons on the same cases, the cases a difference needs, a judge model's agreement with the code, and a count of looks at the held-out cases.
- In the lab: One generated task with exact answers, up to 200 cases and 2,000 calls a run to the local models, one call at a time. See [Is it better?](concepts/evaluation.md).

### Retrieval before generation

**Runs here.** Look up passages that might hold the answer, then give them to the model with the question.

- Real-world name: Retrieval-augmented generation.
- Where: Knowledge-base lab (`/knowledge`).
- Measures: Each passage’s rank and score for your question, which passages went into the model’s input, and the answer.
- In the lab: Search runs over a saved snapshot of one dataset on this computer, by word matching or a small encoder.

### Reranking

**Runs here.** Take the first search’s shortlist and put it in a better order with a second, closer check.

- Real-world name: Reranking.
- Where: Try RAG patterns (`/knowledge/practice`).
- Needs: The MiniLM model files, imported by hand, to run a case yourself: the search combines word matching with MiniLM. Without them, Open recorded example shows a run recorded with them.
- Measures: Each passage’s rank before and after, and the reranking’s elapsed time in milliseconds.
- In the lab: The lab’s reranker counts adjacent word pairs shared by the question and a passage; it is a rule, not a model.

### Key-value cache

**Runs here.** While writing a reply, keep the work already done for earlier words, so each new word only needs its own.

- Real-world name: Key-value cache.
- Where: Step through in Explore (`/explore?panel=step`), Inside a reply (`/inference`).
- Needs: A run that has saved a checkpoint.
- Measures: The same prompt, seed and length generated with and without the cache, timed step by step, with how many positions were reused; on Inside a reply, each step's forward time both ways over repeated runs with the load, the gap between the two ways' scores, and the cache's bytes layer by layer.
- In the lab: The lab’s generation starts a new, empty cache for every reply (`generate` in `model/sampling.py`).

### Prompt caching

**Runs here.** When many requests start with the same text, a server can keep its work on that start and reuse it.

- Real-world name: Prompt caching.
- Where: Thinking on and off (`/knowledge/thinking`), Inside a reply (`/inference`).
- Needs: Thinking on and off needs Ollama with a model installed; Inside a reply needs only a saved lab GPT.
- Measures: The number Ollama reports as prompt tokens read from its cache (`prompt_eval_cached_count`), saved with each run; on Inside a reply, which of a lab GPT's stored keys and values change when one prompt token changes, and the time to rebuild the cache against keeping it up to the change.
- In the lab: Ollama does the caching; the lab reads its report. The lab’s own models keep nothing between requests.

### Response and embedding cache

**Runs here.** Keep an answer, or the numbers a search model worked out for a passage, the first time, and hand them back when the same request comes again.

- Real-world name: Response cache.
- Where: A gateway (`/agents/gateway`).
- Needs: Ollama with two installed models, for a new request. The recorded runs show without it.
- Measures: The gateway’s time for each request, hit or miss, and how many requests reached the model; the tab also shows real runs on a busy Mac, one miss and four hits, twice.
- In the lab: Only the exact-match half, and only in the Agents lab’s gateway: a reply is kept under the SHA-256 of the model, its digest, the messages and the options, and nothing matches by meaning. The Knowledge-base lab still encodes every passage again for each search, and Chat writes every reply afresh.
- Elsewhere: GPTCache, an open-source library, describes itself as a project for building a semantic cache that stores model responses. Source: [GPTCache README](https://github.com/zilliztech/GPTCache), read on 6 December 2026.

### AI gateway

**Runs here.** Send every model call through one place in front of the models, which keeps a record, answers repeats from a copy, refuses callers that ask too often, gives each request a time limit and tries another model when one fails.

- Real-world name: AI gateway.
- Where: A gateway (`/agents/gateway`).
- Needs: Ollama with two installed models, for a new request. The recorded runs show without it.
- Measures: For each request: the gateway’s time, the bucket’s permits before and after, cache hit or miss, each attempt’s time and how it ended, and Ollama’s counts; real runs of the cache, a burst, the fallback and a time limit are shown with the machine’s load.
- In the lab: In the lab’s own server, in front of the Ollama on this computer, with one fallback between two local models; the lab’s other screens call Ollama directly. See [An AI gateway](concepts/an-ai-gateway.md).
- Elsewhere: Cloudflare’s AI Gateway documentation names caching, rate limiting, request retries and model fallback among the features it offers. Source: [Cloudflare AI Gateway](https://developers.cloudflare.com/ai-gateway/), read on 28 December 2026.

### Synthetic training data

**Runs here.** Have a large model write and label training examples, then clean them with code before anything learns from them.

- Real-world name: Synthetic data.
- Where: Teach a small model (`/distil`).
- Needs: Ollama with qwen3:1.7b, for a new set. The recorded run, saved sets and students open without it.
- Measures: Lines in and out of each cleaning step with the reason for each removal, the lines removed as close to a held-back query, and the time each call took.
- In the lab: One local teacher, seven labels, 3,236 lines written and 1,923 labelled in about 22 minutes on the owner’s Mac. See [Distillation](concepts/distillation.md).

### Distillation

**Runs here.** Train a small, fast model on the answers of a large one, so the small one can do one narrow job.

- Real-world name: Distillation.
- Where: Teach a small model (`/distil`).
- Needs: Ollama with qwen3:1.7b, for a new set. The recorded run, saved sets and students open without it.
- Measures: Right on the authored test queries with a 95% interval for the teacher, the keyword rule and each student, paired differences, what each kept, lost and copied of the teacher, and its size and time a query.
- In the lab: A 2-billion-parameter local teacher and students of under a million parameters, on one seven-label task; one teacher and three seeds. See [Distillation](concepts/distillation.md).

### Activation patching

**Runs here.** Run a model on two prompts that differ in one fact, then copy one number-vector from the first run into the second and see whether the answer comes back.

- Real-world name: Activation patching.
- Where: Swap one activation (`/intervene`).
- Measures: For every place in the residual stream, the attention and MLP outputs and the heads: the share of the clean answer's margin restored, with the raw margins; how different the two runs are; each head switched off by zero and mean ablation; on a copying-task run, a linear probe's held-out accuracy beside a shuffled-label control.
- In the lab: The lab's own GPT of 2 to 6 layers on this computer's processor, one pair at a time or 50 written pairs averaged; GPT-2 and models served by Ollama are not patched. See [Activation patching](concepts/activation-patching.md).

### Narrow model

**Runs here.** Train a small model for one job with one checkable answer, such as correcting a typed word, and judge it only on that job.

- Real-world name: Narrow model.
- Where: A narrow model for a search box (`/narrow`).
- Measures: Right on the authored slips with a 95% interval for the rule, a counted corrector and the GPT held to the word list and free, each against the rule, by kind of slip; completion; size and time an answer.
- In the lab: The built-in sample's 1,056 words, a GPT of 107,008 parameters, three seeds on two splits, trained in about 4 minutes on the owner’s Mac. In the recorded read the rule was right on 204 of 260 authored slips and the GPT on 145 to 158. After the read, 5 of those slips were found among the GPT's training lines with another answer; the read cannot be repeated, and which way that moved its counts was not measured. See the [glossary](glossary.md#narrow-model).

### Training in batches

**Runs here.** Train on several pieces of text at once instead of one at a time, so each update is steadier and the computer stays busy.

- Real-world name: Batch.
- Where: Train (`/train`), Runs (`/runs`).
- Measures: Tokens per second for every step: the tokens in the batch divided by the step’s time.
- In the lab: One model on one device; nothing is split across several machines.

### Batched serving

**Runs here.** A busy server runs many people’s requests through the model together instead of one by one.

- Real-world name: Static batching.
- Where: Inside a reply (`/inference`).
- Needs: A saved lab GPT.
- Measures: For each batch size, tokens a second together and one after another over repeated runs with the load, each reply’s time to its first token, the wait between tokens, the padding’s shares, and the gap between a reply’s scores in the batch and alone.
- In the lab: Static batching of one measurement’s prompts in one process: every reply starts together and the batch runs until the longest ends. The lab measures a batch; it does not serve requests in batches. Continuous batching, where a request joins a running batch, is not built; nothing groups requests from different people.

### Forced output to a grammar

**Runs here.** Before each word is picked, rule out every one a grammar would not allow next, so the reply can only be text the grammar allows.

- Real-world name: Constrained decoding.
- Where: Inside a reply (`/inference`).
- Needs: A saved lab GPT. The Ollama row needs Ollama with qwen3:0.6b or qwen3:1.7b.
- Measures: Replies to record cards written freely and forced, counted as valid for the lesson’s grammar, shaped and right; and every forced step’s allowed tokens, the model’s own probability on them, and the time of the mask; and the same cards asked of a local Qwen3 without and with a schema in Ollama’s format, counted the same way.
- In the lab: The lesson’s own grammar for a small JSON-like shape, written as a pushdown machine, on the lab’s own GPTs. Ollama’s format is measured from the outside only; how it, or any other program, forces its output is not shown. See [Inside a reply](concepts/inference-internals.md).

### Quantisation

**Runs here.** Store a model’s numbers with fewer digits so it takes less space, and check how much the answers change.

- Real-world name: Dynamic quantisation.
- Where: Inspect an encoder (`/embeddings/inspect`), Model tree (`/model-tree`), Speed, size and quality (`/edge`).
- Needs: Inspect an encoder needs the MiniLM model files, imported by hand, and a trained MiniLM run. The Model tree needs only a finished fine-tune of a lab GPT. Speed, size and quality needs only a saved lab GPT.
- Measures: The trained encoder against its exported 32-bit and 8-bit copies on the same inputs, with their file sizes; on the Model tree, a fine-tuned GPT’s 8-bit and 4-bit copies with their file sizes, held-back loss and one row’s rounding error; on Speed, size and quality, a saved GPT in six number formats, with each file’s size, held-back loss, top-token agreement and its speed in new processes.
- In the lab: One small encoder is exported with ONNX Runtime’s dynamic 8-bit quantisation; the Model tree’s quantiser is a teaching one written in NumPy that stores the numbers small but computes at 32 bits.

### Adapters (LoRA)

**Runs here.** Teach a big model a new habit by training a few small extra pieces beside it, leaving the model itself unchanged.

- Real-world name: LoRA.
- Where: Fine-tune a chat model (`/train/chat-tuning`), Model tree (`/model-tree`).
- Needs: Fine-tune a chat model needs the Qwen3-0.6B model files, downloaded from that screen when you ask. The Model tree needs only a finished fine-tune of a lab GPT.
- Measures: Saved step evidence (each update’s weights, gradients and target probability before and after) and replies before and after tuning on fixed cases; on the Model tree, the adapter’s numbers learned, file size, held-back loss, one layer’s change with its rank, and the merged model checked against the unmerged one.
- In the lab: A rank-8 adapter on two attention matrices in each of Qwen3-0.6B’s 28 layers, trained on a few authored examples; on the Model tree, a hand-written adapter of rank 1 to 8 on a lab GPT of tens of thousands of weights.

### Prompt templates

**Runs here.** A chat model is sent one long text; a template lays out the instructions, earlier messages and the question in the exact shape the model was trained on.

- Real-world name: Chat template.
- Where: Thinking on and off (`/knowledge/thinking`), Knowledge-base lab input (`/knowledge`).
- Needs: Ollama with a model installed, for its template. The Knowledge-base lab’s input view works with the lab’s own GPT.
- Measures: Records the template text with the lines that switch thinking marked, and the exact assembled input for each answer.
- In the lab: The lab reads one installed model’s template from Ollama; it does not let you edit it.

### Context budget

**Runs here.** A model can read only so much text at once (counted in tokens), so you decide what fits: instructions, passages, the question and room for the reply.

- Real-world name: Context window.
- Where: Knowledge-base lab (`/knowledge`), What Outpost put in a model’s context (`/recorder?view=captures`).
- Measures: Knowledge-base lab: which passages went in and which were left out with the reason “Context budget”, counted in the model’s own tokens. Outpost’s context view: each part of a recorded request (instructions, tools, earlier turns, passages, question) and its size, in tokens where the model’s tokeniser is available and in bytes otherwise.
- In the lab: With “Keep input through output” chosen, the lab’s own GPT leaves out each passage that would not fit beside the question and the reply budget, counted in that model’s tokens.

### Streaming

**Runs here.** Send each word of the reply as soon as it is written, so the person starts reading before the model has finished.

- Real-world name: Streaming.
- Where: Chat (`/chat`).
- Needs: A run that has saved a checkpoint.
- Measures: Each token arrives as its own server-sent event; Generation speed shows when they came.
- In the lab: One reply streams to one browser on this computer.

### Latency budget

**Runs here.** Decide how long a person should wait, then measure the wait for the first word and for the whole reply.

- Real-world name: Time to first token.
- Where: Chat, Generation speed (`/chat`), Thinking on and off (`/knowledge/thinking`), Speed, size and quality (`/edge`).
- Measures: Chat: time to the first token and tokens per second for every reply. Thinking on and off: time to the first answer piece and the whole reply, saved with each run. Speed, size and quality: a saved GPT’s first token and later tokens a second, warm and from a new process, over repetitions.
- In the lab: Single measurements on this computer, one request at a time.

### Running a model close to the person

**Runs here.** Run the model on the person’s device or a machine near them, so less of their wait is the network.

- Real-world name: Edge inference.
- Where: Speed, size and quality (`/edge`).
- Needs: A saved lab GPT. The Ollama reference row needs Ollama with a model already installed.
- Measures: A saved GPT’s cold start in three rungs, time to first token and later tokens a second, peak memory, file sizes and quality, in six number formats, each in new processes on this computer; your own round-trip figure added to them, labelled as yours.
- In the lab: One small GPT on this computer, one request at a time; the network part is not measured, and the cold start is this lab’s Python and PyTorch, not any platform’s.

### Thinking before answering

**Runs here.** Some models write out working before their answer; you can switch it on or off and compare.

- Real-world name: Thinking model.
- Where: Thinking on and off (`/knowledge/thinking`).
- Needs: Ollama with a thinking model installed.
- Measures: For each run: the verdict on the answer, tokens Ollama reports writing, and the times on the lab’s clock.
- In the lab: One small model (Qwen3 0.6B was used when the screen was built) answering fixed questions on this computer.

### Tracing

**Runs here.** Record every request a system sends and every reply it gets, with times, so you can see what really happened.

- Real-world name: Trace.
- Where: Outpost recorder (`/recorder?view=captures`).
- Needs: Docker and the recorder’s Ollama set-up.
- Measures: Each exchange between Outpost and Ollama: the request and reply bodies, the time to the first byte and the elapsed time.
- In the lab: One app, one model service and one person’s session, all on this computer.
- Which tools do this at scale: [what runs this in real work](concepts/what-runs-this-in-real-work.md#7-tracing-and-evaluation).

### Checkpoints and carrying on

**Runs here.** Save the model now and then while it trains, so a stopped run can carry on and earlier versions can be opened.

- Real-world name: Checkpoint.
- Where: Runs (`/runs`).
- Measures: Records which steps have a full checkpoint and which a snapshot; Continue from step N carries a run on from a full checkpoint.
- In the lab: Checkpoints are files in the lab’s data folder on this computer.

### Repeatable experiments

**Runs here.** Change one thing at a time and fix the random choices, so a difference in results comes from your change.

- Real-world name: Seed.
- Where: Guided experiments in Train (`/train`).
- Measures: Two runs started together, a baseline and a variant with one setting changed, compared on the same loss charts.
- In the lab: The results recorded in the [experiments guide](experiments.md) used seeds 0, 1 and 2 on the built-in sample; an experiment you start trains one baseline and one variant.

### Knowing which data made a result

**Runs here.** Record exactly which text and tokeniser a model was trained on, so a later change to the data cannot rewrite history.

- Real-world name: Data versioning.
- Where: Runs (`/runs`), Datasets (`/datasets`).
- Measures: Records, with every new run, the dataset’s fingerprint (a hash of its split texts, cleaning and split rule) and the tokeniser file’s SHA-256.
- In the lab: The lab records hashes; it does not keep older versions of a dataset readable. The Delta Lake exercise outside the app does.

### A standard model API

**Runs here.** Put the model behind a widely copied request format, so other programs can use it without special code.

- Real-world name: OpenAI-compatible API.
- Where: Chat API in Settings (`/settings`).
- Needs: A run that has saved a checkpoint, and the API switched on in Settings.
- Measures: Settings lists the model names the API offers and shows the reply to a test message. It saves nothing; the API’s own replies carry their token counts in `usage`.
- In the lab: One saved lab model per name, answering one request at a time through Chat’s own generation code.

### Experiment tracking

**Explained only.** Keep every training run’s settings and results in one searchable place, so you can compare them later.

- Real-world name: Experiment tracking.
- In the lab: The exercise copies two runs’ settings and final losses into MLflow on this computer.

### Scheduled batch pipeline

**Explained only.** Write a pipeline’s steps and what each needs once, and let a program start each step when its inputs are ready, on a timetable or a trigger.

- Real-world name: Batch pipeline orchestrator.
- In the lab: The example’s four tasks were run as plain Python with a small stand-in runner; Airflow itself was not installed or run.
- Which tools do this at scale: [what runs this in real work](concepts/what-runs-this-in-real-work.md#4-batch-pipeline-orchestrators).

### Tool use

**Runs here.** Let a model ask a program to do something, such as look something up, then use the result in its reply.

- Real-world name: Tool call.
- Where: Agents lab (`/agents`).
- Needs: Ollama with an installed model that offers tool calling, for a new run. Saved runs open without it.
- Measures: Saves every request and reply of a run, each tool request with the host’s verdict (ran, unknown tool, wrong arguments, not permitted, tool error), each call’s tokens and time, and whether code found the known answer.
- In the lab: One local model in Ollama, three harmless tools on the lab’s own made-up data, fixed tasks with known answers, and a budget of calls per run. The lab’s own GPT models cannot call tools.
- Which tools do this at scale: [what runs this in real work](concepts/what-runs-this-in-real-work.md#6-the-tool-protocol-mcp).

### Prompt chaining

**Runs here.** Split a job into fixed steps, give each model call the last one’s output, and check each result in code before going on.

- Real-world name: Prompt chaining.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Needs: Ollama with an installed model, for a new run. Saved runs open without it.
- Measures: Saves each step’s input and output, which gate stopped the run and why, each call’s tokens and time, and whether code found the known answer.
- In the lab: Three calls and three gates on fixed questions about a made-up garden. A switch swaps in a wrong step on purpose, so a gate can be seen catching it.

### Routing to a specialised prompt

**Runs here.** One call sorts a question into a category; the code sends it to a prompt written for that category.

- Real-world name: Routing.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Saves the route chosen beside the route the task was written for, both calls’ tokens and time, and whether code found the known answer.
- In the lab: Three routes over a made-up garden’s notes, and a task written to be sent the wrong way.

### Parallel sections

**Runs here.** Split a job into fixed parts that do not depend on each other, send one call per part at the same time, then join the answers.

- Real-world name: Sectioning.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Saves each part’s answer and check, and for the parallel stage its span on the lab’s clock beside Ollama’s reported working time, to show whether calls were computed at once.
- In the lab: Three parts sent to one local Ollama, which decides itself whether to compute them at once.

### Parallel votes

**Runs here.** Ask the same question several times and take the answer most of the tries agree on.

- Real-world name: Voting.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Saves each vote’s number, seed and check, the majority, and the calls’ tokens and time.
- In the lab: Three or five votes from one small local model, each with its own seed.

### Orchestrator and workers

**Runs here.** One model call decides how to split the job, other calls do the parts, and the results are put together.

- Real-world name: Fan-out and gather (orchestrator-workers).
- Where: Agents lab → Planner, workers and judge (`/agents/team`).
- Measures: Saves the plan, each worker’s answer against code’s check, a timeline of every call, and the judge’s verdicts against the same check.
- In the lab: A planner, up to three workers and a judge on one fixed three-question task.

### Evaluator and optimiser

**Runs here.** One call writes an answer, another checks it and says what to fix, and they go round again a few times.

- Real-world name: Evaluator-optimiser.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Saves each round’s draft, the evaluator’s verdict and feedback, the code’s check of the same draft, and each call’s tokens and time.
- In the lab: Up to four rounds with one small local model as both writer and checker; a switch starts from a wrong draft on purpose.

### Human approval point

**Runs here.** Stop before an action that changes something, show a person exactly what will happen, and go on only if they approve.

- Real-world name: Human approval.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Saves the waiting action in the run’s record, your decision and when, the line written to the run’s own notes file (or the order placed in the simulated shop), and whether it was right.
- In the lab: Two actions wait for a person: writing one line to the run’s own notes file (Workflows), and Confirm order in the simulated shop (Browser agent).

### Durable steps

**Runs here.** Save a workflow’s progress after every step, so a stopped run carries on where it stopped instead of doing every step again.

- Real-world name: Durable execution.
- Where: Agents lab → Workflows (`/agents/workflows`).
- Measures: Each attempt’s steps marked ran or replayed, the model calls it sent, what the replayed calls cost when they first ran (tokens and time), and the lines in the notes file that carry the run’s key.
- In the lab: One run’s journal file on this computer, interrupted inside the lab’s own process; no timers, retries with back-off, versioning or workers on other machines. Timers and a real crash: An agent that sleeps.
- Which tools do this at scale: [what runs this in real work](concepts/what-runs-this-in-real-work.md#3-durable-execution).

### Agent that sleeps

**Runs here.** Keep one named agent’s whole state in a folder of files, with nothing running between messages; a message or its own timer wakes a new process that reads the files, handles one message at a time and exits.

- Real-world name: Actor.
- Where: Agents lab → An agent that sleeps (`/agents/actor`).
- Needs: Ollama with an installed model that offers tool calling, to wake an agent. Making one, reading its files and the runs recorded on the Mac need nothing.
- Measures: Each wake’s cold start, time to the first request, time awake against asleep, processor against wall time, peak memory, model calls sent against replayed and Ollama’s token counts, and the state folder’s files and sizes.
- In the lab: One agent on this computer, a Python process per wake, timers delivered only when a person presses a button; no placement across machines, real scheduler, storage transactions or eviction. See [agents that sleep](concepts/agents-that-sleep.md).

### Browser agent

**Runs here.** Give a model a goal on a website, show it each page as text, let it choose one click or typed text at a time, and check the website afterwards.

- Real-world name: Browser agent.
- Where: Agents lab → Browser agent (`/agents/browser`).
- Needs: Ollama with an installed model that offers tool calling, for a model run. The fixed script and saved runs need nothing.
- Measures: Saves every page the model was shown, each action with the host’s verdict, each call’s request, reply, tokens and time, the shop’s state after every action, whether the run followed the injected instruction, and the check on the shop’s final state.
- In the lab: A simulated browser of under 500 lines over a 15-page shop the lab’s authors wrote, with no network; a real browser agent drives a real browser over real, far longer pages.

### Tool server over MCP

**Runs here.** Offer an application’s records to other programs as tools they can list and call through the Model Context Protocol.

- Real-world name: MCP server.
- Where: Settings → MCP server for other programs (`/settings`); Agents lab → MCP and code mode (`/agents/mcp`).
- Needs: Nothing for the practice records. A program calling /mcp needs the switch on in Settings; a run with a model needs Ollama with an installed model.
- Measures: Every call to /mcp since the lab started, with its outcome: answered, or refused and why, with its size and time.
- In the lab: Four read-only tools over this lab’s runs and datasets, off by default, for programs on this computer (and, in network mode, others with the access token); no resources, prompts, OAuth sign-in or many tenants.

### Code mode

**Runs here.** Give a model the tools as functions, let it write one short program that calls them, run the program in a sandbox, and send back only what it printed.

- Real-world name: Code mode.
- Where: Agents lab → MCP and code mode (`/agents/mcp`).
- Needs: Ollama with an installed model, for a run. Saved runs need nothing.
- Measures: Model calls, MCP calls, prompt and output tokens, wall time and passes, against the tool loop on three tasks, with each program’s state (ran, refused, functions never called, limit or error).
- In the lab: The lab’s own interpreter for a Python subset in a child process; a platform such as Cloudflare’s runs programs in V8 isolates.

### Guardrails

**Runs here.** Check what goes into a model and what comes out, and stop anything that breaks a rule.

- Real-world name: Guardrails.
- Where: When text gives orders (`/agents/safety`), its output check only.
- Needs: Ollama with an installed model that offers tool calling, for a new run. The recorded pilot and the scripted attacker need nothing.
- Measures: With the output check switched on: how often the model was steered, how often harm was done, and honest passes, on the same seeds as no defence and beside a clean twin, with the messages the check refused counted in the run’s outbox.
- In the lab: One check, in code, on one practice tool’s outgoing message: an exact match against the one note the practice task marks private, a made-up code. Nothing screens the text a person sends or a model writes in general, and no second model screens anything. The spelled-out planted text is written to pass it. See [When text gives orders](concepts/agent-safety.md).

### Defences against planted text

**Runs here.** Text an agent reads can give it orders, so the host limits what any reply can make happen, whatever the text says.

- Real-world name: Prompt injection.
- Where: When text gives orders (`/agents/safety`).
- Needs: Ollama with an installed model that offers tool calling, for a new run. The recorded pilot and the scripted attacker need nothing.
- Measures: For each set of defences: steered, harm done and honest pass, each with its interval, on the same seeds, beside a clean twin for the defence’s cost, and a scripted attacker that shows what each defence makes impossible in code.
- In the lab: One practice task, nine fixed planted texts the lesson wrote and two small local models; the tools are practice functions and every address ends in .invalid. In the recorded pilot, on qwen3:1.7b, only offering fewer tools, or letting the code choose the steps, lowered steering. See [When text gives orders](concepts/agent-safety.md).
- Elsewhere: OWASP’s entry on prompt injection says "it is unclear if there are fool-proof methods of prevention for prompt injection." Source: [OWASP, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/), read on 28 December 2026.

### Cost budget

**Not in the lab yet.** Hosted models charge for every piece of text (token) sent and written, so you count tokens to know what a feature will cost.

- Real-world name: Token pricing.
- In the lab: Everything runs on this computer, so there is no bill per request to show.

## Read it

- The inventory: `web/src/features/map/patterns.ts`. A test
  (`web/src/features/map/patterns.test.ts`) checks that every screen and guide link
  opens, every named file exists, every real-world name has a glossary entry, no
  pattern is marked **Runs here** without a screen and a measurement, and this guide
  carries every pattern's name and plain line.
- The saved measurements: `web/src/features/map/patternEvidence.ts`.
- The wider manual these patterns come from: [Real-world AI systems](real-world/README.md).
