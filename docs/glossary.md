# Glossary

Every term the app uses, in alphabetical order, in a sentence or two, with the guide
that explains it properly. A name in brackets after a heading is another name the same
thing goes by, or the setting's name in a run's config. Settings on the Train screen are
marked *(setting)*.

### Ablation (switching parts off, mean ablation, zero ablation)

An experiment that changes or removes a model component and measures what changes in its output. A changed prediction shows the effect of that particular intervention, not a complete explanation of what the component means. The lab offers two kinds (`server/modellab/model/edits.py`): zero ablation replaces a part's output with zeros; mean ablation replaces it with its average over this prompt's own positions, not over many texts, so it can use later positions' outputs. Ablation asks whether a part is needed at all; activation patching asks whether it carries what differs between two prompts. See [attribution and ablation](concepts/attribution-and-ablation.md). Google's Machine Learning Glossary describes a kind that removes a feature or component, retrains the model without it and compares how well the retrained model performs; the lab's ablations change a saved model without retraining it ("ablation", <https://developers.google.com/machine-learning/glossary>, read 18 December 2026): "A technique for evaluating the importance of a feature or component by temporarily removing it from a model."

### Accepted base (for a provider)

A base model that a provider serves and lets people apply their own adapters to. Each provider keeps its own list, and an adapter can run there only if it was trained on a model on that list, because an adapter is a correction to one exact set of weights. The lab's copy of Cloudflare's list is a dated record (`server/modellab/remote_run/workers_ai_rules.json`): on 26 December 2026 four Workers AI model pages showed the row "| LoRA | Yes |" (<https://developers.cloudflare.com/workers-ai/models/>). Of the bases the lab trains adapters for, only Mistral 7B Instruct v0.2 is among them, as `@cf/mistral/mistral-7b-instruct-v0.2-lora`; Qwen3-0.6B, GPT-2 and the lab's own GPT are not. Shown on Train → Run elsewhere. See [run an adapter elsewhere](run-an-adapter-elsewhere.md).

### Account ID (Cloudflare account ID)

The identifier of a Cloudflare account, part of the address of every request made to it. It is not a secret, but it identifies the person, so the lab treats it like one: on Train → Run elsewhere it is typed for each action, held in the server's memory with a deploy plan for ten minutes, and kept in a deploy record only as a SHA-256, which is how the lab checks it is the same account when deleting after a restart. Cloudflare's REST API page (<https://developers.cloudflare.com/workers-ai/get-started/rest-api/>, read 26 December 2026): "For **Get Account ID**, copy the value for **Account ID**."

### Accessibility tree (ARIA snapshot)

The browser's own list of what a page offers a person who cannot see it: each heading, link, text box and button with its role and name. Playwright writes it as text: "aria snapshots provide a YAML representation of the accessibility tree of a page" (https://playwright.dev/docs/aria-snapshots, read 6 December 2026). The lab's browser agent is sent a numbered list in the same shape, made by its own simulated browser. See [browser agents](concepts/browser-agents.md).

### Access token

A secret used to sign in to Model lab from another computer. With the default protection, the lab prints it on the first start in network mode. An operator can explicitly disable the token requirement for a deployment. It grants access to the lab, including the ability to change or erase its data. See [running on another machine](running-on-another-machine.md).

### Activation function

A mathematical transformation applied after a neuron's weighted sum and bias. A nonlinear function lets a stack of layers represent relationships that a single linear calculation cannot. This lab's GPT uses GELU. See [neurons](concepts/neurons.md).

### Activation patching (patched run)

Running a model on one input while replacing one activation with the value it had on another input, and measuring how the output changes. On Swap one activation the model runs the clean prompt and the corrupted prompt once each, then runs the corrupted prompt again once per site with that one vector copied in from the clean run: a patched run. If the clean answer comes back, the answer depended on what was at that site for this pair. It shows what copying one vector did to two scores, not what the vector means. The lab's code is `server/modellab/interventions/hooks.py`. Meng and others call their form of it causal tracing, with noise added to the subject's token embeddings in place of a second prompt ("Locating and Editing Factual Associations in GPT", 2022; <https://arxiv.org/abs/2202.05262>, section 2.1, read 29 December 2026); the guide lists the other outside work it rests on.

### Activations

What each layer computes on the way forward. Training keeps them until backpropagation
has used them, so they take memory that grows with the batch size and the context
length; for a small model they can take more than its weights. The run page's Hardware
section shows the memory a run uses.

### Actor (agent that sleeps, actor model)

One named thing with its own stored state and a mailbox, which handles the messages sent to it one at a time. Nothing else changes its state; other code only sends it messages. The Agents lab's *An agent that sleeps* tab builds one small: its whole state is a folder of files, and no process exists for it between messages.

### AdamW

The optimiser the lab trains with (PyTorch's `torch.optim.AdamW`). It keeps a running
average of each weight's gradients and of their squares, and steps by the first divided
by the square root of the second, plus weight decay. See
[the optimiser](concepts/optimiser-and-learning-rate.md).

### Adaptive query execution

Spark's ability to revise parts of an execution plan using information
collected while a query runs. The lab's optional local split exercise disables
it explicitly. See [local Spark processing](spark-processing.md).

### Adapter (model adapter)

In the lab's code, an interface through which Explore and Chat tokenise, describe and call a trained model. In fine-tuning, an adapter can instead mean a small set of learned extra parameters, such as LoRA weights used with a matching base model. These are different meanings. See [adding a model kind](adding-a-model-kind.md) and [standard tools](standard-tools.md).

### Agent framework

A library that writes an agent's loop for you: sending the model's requests, running the tools it asks for, keeping the conversation's state, and often approval points and hand-offs between agents. Example from its own documentation: "LangGraph is a low-level orchestration framework and runtime for long-running, stateful agents" (<https://docs.langchain.com/oss/python/langgraph/overview>, read 6 December 2026). The lab writes its loops by hand instead; see [what runs this in real work](concepts/what-runs-this-in-real-work.md#2-agent-frameworks).

### Agentic system

Anthropic's umbrella name for both workflows and agents: systems in which language models and tools are joined to do a task. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Agentic workflow (workflow pattern)

A system "where LLMs and tools are orchestrated through predefined code paths": the code, not the model, decides every step, and each model call does one bounded job. Anthropic names five: prompt chaining, routing, parallelisation, orchestrator-workers and evaluator-optimiser. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. Run them in the agents lab's Workflows tab; see [agentic workflows](concepts/agentic-workflows.md).

### Agent host (host)

The ordinary program around a model in an agent. It sends the requests, reads the model's tool calls, checks each one (is the tool allowed, are the arguments right) and runs only those that pass, then sends the results back. The model itself only writes text. In the [agents lab](concepts/agents.md) the host is `server/modellab/agents/tools.py` `run_tool` and `runner.py`.

### AI gateway (gateway)

One program that every model call goes through on its way to the models, so that the calls can be logged, limited, answered from a cache, given time limits and sent to another model when one fails. Each calling program sends its request to the gateway's address instead of the model's. The lab's gateway is code in its own server, in front of the Ollama on this computer (`server/modellab/agents/gateway/`), on the Agents lab's tab A gateway; the lab's other screens call Ollama directly. Cloudflare's AI Gateway is a hosted one, whose documentation names "caching, rate limiting, as well as request retries, model fallback, and more" among its features (<https://developers.cloudflare.com/ai-gateway/>, read on 28 December 2026); LiteLLM's proxy is an open-source one. See [an AI gateway](concepts/an-ai-gateway.md).

### Allowed set

The tokens a grammar allows at one step of a forced reply: each token's text fed through the grammar's machine from its current state, less any the budget rule removes so the reply can still finish in the tokens left. Shown step by step on Inside a reply (`/inference`, section 9; `server/modellab/inference/constrained.py` `Constraint.allowed`). See also Constrained decoding.

### API token (Cloudflare API token)

A secret from a person's Cloudflare account that lets a program act on that account, sent as a [bearer token](#bearer-token). Cloudflare's LoRA page (<https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/>, read 26 December 2026): "You will need a Cloudflare API Token with `Workers AI: Edit` permissions to make calls to our REST API". The lab never stores it: on Train → Run elsewhere it is typed for one action, sent only in the `Authorization` header, and dropped when the action ends; it is never written, logged or returned.

### API (application programming interface)

An agreed way for one program to ask another to do something. The lab’s optional chat API lets a program list models and request a continuation. An SSH tunnel can reach the lab’s loopback listener from another computer, with access controlled by the SSH login. A direct non-loopback call requires network mode and a Bearer token. See [calling the chat API](chat-and-generation.md#call-the-chat-api) and [using an SSH tunnel](running-on-another-machine.md#use-an-ssh-tunnel).

### Application stack

The parts that work together to make an application, from the weights that score tokens to the interface where a person types. The Map groups them by the job each part does.

### Archive location

A folder for a run’s saved checkpoints and snapshots. The run’s charts and settings stay in the lab’s data folder. The lab records an identifier in a marker file so it can tell whether the configured folder is on the expected archive.

### Artifact

A file deliberately saved with an experiment, such as a chart, report or model. An artifact is different from a numeric metric. See [data platforms](real-world/data-platforms.md).

### Artificial intelligence (AI)

A broad name for systems that perform tasks such as recognition, prediction or generation. Machine learning is one approach to building such systems. This lab focuses on a small text-generating model. See [the learning path](learning-path.md).

### At-least-once execution (at-least-once, exactly-once, exactly-once effect)

A step that may be tried again after a failure runs *at least once*: perhaps twice, if the failure came after the step had done its work. An *exactly-once* effect is one that happens once however many times the step is tried, usually because the action carries an idempotency key. AWS Step Functions' documentation (<https://docs.aws.amazon.com/step-functions/latest/dg/welcome.html>, read 6 December 2026) uses both terms: "Standard workflows have exactly-once workflow execution", while "Express workflows have at-least-once workflow execution". In the Agents lab's durable steps workflow, the write is retried on resume and made once by its key; see [agentic workflows](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume).

### Attention

The step in each block where every token gathers information from itself and the tokens
before it, by comparing its query with their keys and averaging their values. See
[attention](concepts/attention.md).

### Attention bias

The bias of attention's output projection `proj`: a vector it adds to every token's
stream, whatever the heads say. Explore's attribution counts it as a part of its own in
each block, and switching a whole block off takes it away with the heads. See [the residual stream](concepts/residual-stream.md).

### Attention heads (`n_head`, head)

*(setting)* How many independent attention computations each block runs side by side,
each on `C / H` of the numbers. The width must divide evenly between them. See
[attention](concepts/attention.md).

### Attention pattern

For one head, the `(T, T)` table of weights saying how much each token (row) attends to
each token (column); each row sums to 1 and everything above the diagonal is 0. See
[attention](concepts/attention.md).

### Backend

The part of an application that handles requests, reads or writes data, and returns results. In this lab, FastAPI handles HTTP requests and calls the Python code that trains and runs models.

### Bandwidth

How much data a connection or memory system can transfer per second. Moving weights and activations can limit a calculation even when the processor can do the arithmetic quickly. The lab's storage test measures a particular file operation, not every part of the hardware's bandwidth. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Base model

The model whose existing weights you begin with when adapting it. A LoRA adapter needs its matching base model and tokeniser to produce predictions. The outside-app example first trains a small base locally; a compatible pretrained base is a separate input. See [standard tools](standard-tools.md).

### Backoff

Using a shorter history to estimate a next-token probability when a longer history has too little evidence. N-gram lab uses a uniform distribution for an absent full history. [Counting lesson](concepts/ngram-baseline.md)

### Baseline

A reference result or simple system used to judge whether a change improves a task. Compare using the same evaluation. See [the learning path](learning-path.md).

### Batch

Several inputs a model takes in one call. In training, the windows of text one training
step learns from at once, inputs of shape `(B, T)`. See [loss and gradients](concepts/loss-and-gradients.md).

### Batch pipeline orchestrator (workflow orchestrator)

A tool that runs a pipeline of jobs, such as gathering data, training and evaluating, on a timetable or when data arrives: it knows what each job depends on, starts each one when its inputs are ready and records what ran. Apache Airflow describes itself as "a platform for orchestrating batch workflows" (<https://airflow.apache.org/docs/apache-airflow/stable/index.html>, read 6 December 2026). See [what runs this in real work](concepts/what-runs-this-in-real-work.md#4-batch-pipeline-orchestrators).

### Batch seed (the run's own next batch)

In One step, which batches the step is taken on. Left empty, it is the run's own next
batch, the one its training would have drawn next from that checkpoint; a number draws
other batches with that seed. See [loss and gradients](concepts/loss-and-gradients.md).

### Batch size (`batch_size`)

*(setting)* How many windows of text each step learns from. A bigger batch gives a
steadier direction and a slower step. See
[loss and gradients](concepts/loss-and-gradients.md).

### Beam (beam search)

A way for a model that writes one character at a time to keep several answers going at once. In the narrow-model lesson the GPT held to the word list keeps the 3 likeliest answers so far at each step, scored by the sum of their characters' log-probabilities, and may write only characters that keep a listed word, or nothing, possible (`server/modellab/narrow/answer.py`, `BEAM = 3`). It returns the likeliest finished answer. See the lesson A narrow model for a search box (Build with models).

### Bearer token

A secret a program sends with each request, in the header `Authorization: Bearer <token>`, to show it may use a service: whoever holds ("bears") it is let in. In network mode the lab's [access token](#access-token) works this way for `/api`, `/v1` and the MCP server at `/mcp`; the MCP server accepts it only in this header, never as the browser's sign-in cookie (`server/modellab/access.py`). The MCP specification's own authorisation is OAuth 2.1, which hands out such tokens; the lab's fixed token is not that.

### Bias

A learned additive offset in a calculation such as a neuron: multiply inputs by weights, add those products, then add the bias. This use of the word is different from social bias or biased evaluation data. See [neurons](concepts/neurons.md).

### Bind address

The network address on which a server listens for connections. This is separate from the Host header names it accepts and from who is allowed to sign in. See [running on another machine](running-on-another-machine.md).

### Binary

Writing numbers with only the digits 0 and 1. Each position has a value twice the
one to its right. For example, binary `01101000` is decimal 104. Showing a byte
in binary changes how its value is written, not the text or the tokeniser.

### Bindings

The only names a [code mode](#code-mode) program can use to reach the outside: one function per tool the run was offered. In the lab each binding sends its call through the same host checks and MCP client as a tool request, and hands the program what the tool returned; a list tool's single list comes back as that list (`server/modellab/agents/code_mode/interface.py`). See [agents and MCP](concepts/agents-and-mcp.md).

### Bit (bits)

A unit of information: the answer to one yes-or-no question. Surprise is measured in
nats; one nat is about 1.443 bits. See [loss and gradients](concepts/loss-and-gradients.md).

### Block (transformer block)

One layer of the model: attention, then the feed-forward layer, each applied to a
layer-normed copy of the residual stream and added back to it. See
[the residual stream](concepts/residual-stream.md).

### Bottleneck (training phases, Measure training phases, `measure_phases`)

The part that limits how fast work can finish. The phase chart measures where a run spent the most active time. To test a suspected cause, change one thing and compare the time for the same work.

### Bounding box

A rectangle around one object in a picture, given by the pixel positions of two corners.
SAM 3's post-processing gives each box as the top-left x and y, then the bottom-right x and
y (transformers v5.0.0, `models/sam3/image_processing_sam3_fast.py` lines 888–889,
"(top_left_x, top_left_y, bottom_right_x, bottom_right_y) format"). CLIPSeg gives no
boxes; the lab works out a box around the squares a phrase's mask keeps.

### Branching

In Step through, clicking a candidate other than the token drawn: that step is asked for
again with the token forced, and what came after it is dropped. See
[sampling](concepts/sampling.md).

### Break-it switches (Break it)

*(settings)* Switches that train a model with one part of it left out (position
embeddings, the causal mask, residual connections, layer norm, the MLP, weight tying),
to see what that part is for. Each says what to look for and why. Every part is there
unless its switch is on.

### Browser agent (web agent)

An agent whose actions are clicks and typing on web pages: it reads the page, chooses one action, sees the page that results and repeats until it says the goal is reached. Whether it was reached is checked by code on the site's state. The lab's version drives a small simulated browser over authored pages. See [browser agents](concepts/browser-agents.md).

### Burst

Many requests arriving at almost the same moment. The lab's gateway has an experiment for one: 4, 8 or 12 different questions from one caller, released together by threads waiting at one barrier, so each takes a permit from the same [token bucket](#token-bucket-permit) and as many as it holds are let through while the rest are refused with 429 at once. Its record gives when each request was released, the bucket's level before and after, and whether Ollama worked on the requests let through at the same time (`server/modellab/agents/gateway/experiments.py`).

### Bootstrap (resampling)

A way to see how much a figure could move when the cases change: draw as many cases as you have from your own results, with repeats allowed, work the figure out again, and repeat many times. The spread of those figures is the bootstrap's picture. The lab's evaluation lesson draws 2,000 times with a fixed seed (`server/modellab/evaluation/stats.py`, `bootstrap_rate`), and uses the picture for teaching only: with few cases it is narrower than it should be, and it cannot show a failure your cases never had. See [evaluation and experiments](real-world/evaluation.md).

### Byte

Eight bits. The Downloads page counts how many bytes of a file have arrived and measures transfer speed in bytes per second.

### Byte-level tokeniser

A tokeniser that can use a fixed set of 256 IDs, one for each possible byte. In this raw byte approach a character encoded in UTF-8 can occupy several tokens.

### Byte-pair encoding (BPE)

A method that learns to join frequent neighbouring pairs into longer tokens. The lab starts with the 256 possible bytes, so a common word can become one token while a rare spelling can use individual bytes. See [tokens](concepts/tokens.md).

### Cache hit and miss (cache hit, cache miss)

A hit is a request answered from a kept reply; a miss is one with no kept reply under its [cache key](#cache-key), so it goes to a model, and its reply may be kept for the next time. In the lab's gateway a hit returns the kept reply's bytes unchanged and asks no model; a miss is sent to the route's first model (`server/modellab/agents/gateway/core.py`).

### Cache key

The value a cache finds a kept reply by. The lab's gateway works it out as the SHA-256 of everything in a request that can change the reply, written as canonical JSON: the model the attempt goes to and its digest, every message exactly, the options as sent, and `think`. One added space or one changed option gives a different key; the caller's name is not in it, so two callers share kept replies (`server/modellab/agents/gateway/request.py`).

### Call budget (step budget)

The most model calls a role in an agent run may make. A model that keeps asking for the same tool is stopped when its budget is spent, and the run ends without an answer. See the [agents lab](concepts/agents.md).

### Captured turn

One question and Outpost's attempt to answer it within a recorder session. It
can contain several model exchanges or none. See
[the Outpost recorder](outpost-recorder.md).

### Carry on (continue)

**Continue**: restarting a run that was stopped, failed or was interrupted, from its last
checkpoint; steps after that checkpoint are dropped and taken again, drawing the same
batches. Not the same as **Resume**. See
[loss and gradients](concepts/loss-and-gradients.md).

### Causal mask (No causal mask, `use_causal_mask`)

The rule that a token may not attend to tokens after it, applied by setting those scores
to minus infinity before softmax. The [break-it switch](#break-it-switches-break-it)
No causal mask trains a model without it. See [attention](concepts/attention.md).

### Chain-of-thought prompting (chain of thought)

Asking a model to write intermediate steps before its final answer. Wei and others found
it improved large models' answers on arithmetic and reasoning tasks, with the gain
appearing in sufficiently large models. Source: Wei et al., "Chain-of-Thought Prompting
Elicits Reasoning in Large Language Models", 2022 (https://arxiv.org/abs/2201.11903).

### Character tokeniser

A tokeniser with one token per distinct character in the training text, plus the
unknown token at id 0. See [tokens](concepts/tokens.md).

### Chat completion

A continuation generated from the messages a program sends to a model. The lab returns it as the next assistant message in the conversation.
Source: the OpenAI API reference, Chat Completions
(https://platform.openai.com/docs/api-reference/chat).

### Chat template

The format a particular chat model expects a conversation in: the list of messages, each with a role and its content, is converted into one sequence of text or tokens, often with control tokens that let the model see the structure of the chat. Different models use different formats. The lab can read a supported conversation column as text when building a dataset.
Source: Hugging Face Transformers, chat templates
(https://huggingface.co/docs/transformers/chat_templating, read 18 December 2026): "Chat models come with **chat templates**, which indicate how they expect chats to be formatted"; the messages are "converted to a token sequence, often with control tokens like `<|user|>` or `<|assistant|>` or `<|end_of_message|>`, which allow the model to see the chat structure"; "different models may use different formats or control tokens".

### Checkout

A local copy of a project's files at a particular version. Running a saved
Model lab example needs the matching checkout and its installed packages,
as well as access to the data files named in the example. See
[development setup](../CONTRIBUTING.md#set-up).

### Case-to-case variation

How much the cases of a test set differ from each other in how often a model gets them right: some cases are easy at every seed, some hard at every seed. More runs of the same cases do not reduce it; only more cases do. The evaluation lesson estimates it from cases scored at two or more seeds (`stats.variance_split`). See [evaluation and experiments](real-world/evaluation.md).

### Checkpoint

A saved copy of a run at one step: the weights, the optimiser's running averages and
where the random batches had got to. Explore and Chat open checkpoints. In general
(Google's Machine Learning Glossary, "checkpoint", <https://developers.google.com/machine-learning/glossary>, read 18 December 2026): "Data that captures the
state of a model's parameters either during training or after training is completed." See
[loss and gradients](concepts/loss-and-gradients.md).

### Checkpoint retention policy (retention policy, save_total_limit, saved-file limit)

A rule for which saved checkpoints of a training run to keep and which to delete, so
the saves do not fill the disk. Hugging Face's `Trainer` has one as
`save_total_limit`: "Maximum number of checkpoints to keep. Deletes older checkpoints
in `output_dir`." The lab's version limits the total bytes instead of the number of
files, keeps the newest saves first, and removes only the files you preview and then
confirm, never on its own. It always keeps the starting save (step 0). Source: Hugging Face Transformers documentation, Trainer,
TrainingArguments (https://huggingface.co/docs/transformers/main_classes/trainer); the
lab's side is `server/modellab/training/retention/plan.py`. See
[Saved-file limits](saved-file-limits.md).

### Cloud agent platform (managed agent service)

A managed service from a cloud provider that runs agents for you: their servers, storage, access to tools and monitoring. For example: "Foundry Agent Service is a managed platform for building, deploying, and scaling AI agents" (<https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview>, read 6 December 2026). The lab uses none; see [what runs this in real work](concepts/what-runs-this-in-real-work.md#5-cloud-agent-platforms).

### Cold start

The time a new process (or a new instance of a service) takes before it can do its first piece of work, because nothing it needs is already loaded. The Agents lab measures it for each wake of an agent that sleeps, from the lab starting the process to the process saying it is ready. Speed, size and quality measures three rungs of it for a GPT you trained: a new process (from starting the program to it being ready, which is mostly Python and PyTorch importing), a loaded process (a process already running that must build the model and make a first token), and warm (the model already built and used).

### Continued-training check (continuation check)

The lab's test, run in a fresh process on the CPU, that a run's newest full
checkpoint holds everything needed to carry training on and that the next training
update made from it, on the exact next batch, gives finite numbers. Until it passes, a
saved-file limit keeps every full checkpoint. See [Saved-file limits](saved-file-limits.md).

### Checkpoint revision

An identifier for the particular saved model file version and frozen tokeniser
that an inspection used. After verification, the microscope carries it when it
checks that saved state again, keeping results tied to the selected version. If that version cannot be verified,
the view reports the problem. See [saved-model observations](architecture.md#exact-saved-model-observations).

### Checkpoints and snapshots (`checkpoint_location_id`)

The storage setting that chooses where this run writes its saved model weights. The lab keeps the local run record so its results can still be read when the drive is away.

### Checksum (SHA-256)

A value calculated from the bytes of a file. When the publisher supplies a SHA-256 checksum, the lab checks that the value calculated from the downloaded file matches it. See [Downloads and tasks](downloads-and-tasks.md).

### Chunk

A piece of text BPE works within: a run of non-space characters with at most one space
in front, or a single whitespace character. Merges never cross a chunk's edge. See
[tokens](concepts/tokens.md).

In document search, a chunk instead means a searchable passage. These boundaries
serve a different job from BPE's merge boundaries. See [passage chunks](#passage-chunk-passage-chunking-overlap).

### Classifier

A model that predicts a category for an input, such as a topic label for a document. See [the learning path](learning-path.md).

### Cleaning funnel

The passage counts before and after each selected cleaning step, in the order the lab applied them. A step can change text while leaving the number of passages unchanged.

### Clean and corrupted prompts (clean prompt, corrupted prompt)

The pair activation patching compares. The clean prompt gives the answer being studied; the corrupted prompt differs from it in one fact and gives another answer. Swap one activation needs the two to have the same number of tokens, so a vector can be copied from one position to the same position, and refuses a pair whose clean answer is not the model's top token or whose two margins differ by less than 1.0 (`server/modellab/interventions/pairs.py`).

### Cohen's kappa (agreement)

A number for how often two scorers, such as a judge model and a code scorer, give the same verdict, after taking away the agreement two scorers would reach by chance from how often each says right. 1 is full agreement, 0 is what chance alone gives. It depends on the share of right replies in the sample, so a kappa from a sample chosen half right, half not does not carry over to another mix. See [evaluation and experiments](real-world/evaluation.md).

### Code mode

A way for an agent to use an [MCP server](#mcp-server)'s tools: instead of asking for one tool at a time, the model is given the tools as a [typed interface](#typed-interface) and writes one short program that calls them; the host runs the program and sends back only what it printed. In the lab the program runs in the lab's own interpreter for a small part of Python, in a separate process with step, size, time and tool-call limits, and each tool call it makes goes through the same host checks as a tool request (`server/modellab/agents/code_mode/pattern.py`).

### Compute

The processing resources that execute a program: for example CPU cores, memory or GPUs. A hosted platform can provide and manage these resources for a job. See [data platforms](real-world/data-platforms.md).

### Concurrent downloads (downloads at once, max-concurrent-downloads)

The most downloads a program transfers at the same time; the rest wait in a queue.
The download program aria2 calls this `--max-concurrent-downloads` ("Set the maximum
number of parallel downloads for every queue item", default 5). The lab's setting is
Downloads at once, from 1 to 8, default 2. Source: the aria2c manual
(https://aria2.github.io/manual/en/html/aria2c.html); the lab's side is
`server/modellab/downloads/service.py`.

### Configuration (configurations)

One of the sub-datasets a dataset on the Hugging Face Hub can contain, such as one
language of a multilingual corpus; also called a subset. A Hub source names one.
Source: the Hugging Face Datasets documentation, "Load a dataset from the Hub"
(<https://huggingface.co/docs/datasets/load_hub>, read 18 December 2026): "These sub-datasets are known
as *configurations* or *subsets*, and you must explicitly select one when loading the
dataset."

### Confidence interval (95% interval)

A range computed from results, shown beside a pass rate such as "21 of 40". The lab's
95% interval for a pass rate is the Wilson interval: if the cases were drawn again the
same way many times, about 95 in 100 intervals made by that formula would contain the
pass rate of a very large set of such cases. That 95 is an average over pass rates: with
few cases and a pass rate near 0 or 1 the share is lower. It says nothing about a
different kind of case. The lab shows an interval only from 5 cases or seeds, and never for the same
request sent again. See [evaluation and experiments](real-world/evaluation.md).

### Constrained decoding (grammar-constrained decoding, forced output)

Before each draw, every token a grammar would not allow next is given a score of minus infinity, so its probability is exactly 0 and it can never be drawn; the model only chooses among what the grammar allows. A token limit can still cut a forced reply off before it is complete; the lesson's budget rule also takes away any token that would leave too few to finish, so there every forced reply fits the grammar, and can still be wrong. On Inside a reply (`/inference`, section 9) the grammar is the lesson's own pushdown machine (`server/modellab/inference/json_grammar.py`) and the mask is `server/modellab/inference/constrained.py`. See also Allowed set.

### Container

A running application with its packaged files and dependencies in an isolated environment. Docker uses Linux containers here; on a Mac they run in a Linux virtual machine. The lab's data belongs in a persistent volume rather than the container's disposable files. See [Docker](docker.md).

### Coverage (of an interval)

How often intervals made by a method contain the value they are meant to contain, over many repeats of the same kind of experiment. A 95% interval aims at 95 in 100; the lab's tests work out the real share exactly for its Wilson interval, which can fall to about 83 in 100 with 5 to 40 cases and a pass rate near 0 or 1 (`server/tests/test_evaluation_stats.py`). See [evaluation and experiments](real-world/evaluation.md).

### Context engineering

Deciding what goes into a model's context window, in what order, and what to leave out
(instructions, tool descriptions and results, documents looked up, earlier turns).
Anthropic calls it "the set of strategies for curating and maintaining the optimal set
of tokens". The lab shows one small form of it: the Browser agent's **Pages sent on each
call** setting can replace every page but the newest with a short note. Chat does none of
it: it cuts the oldest tokens. See [context](concepts/context.md). Source: Anthropic,
[Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents),
29 September 2025, read 6 December 2026.

### Context length (`block_size`, context, context window)

*(setting)* The most tokens a model reads in one input (Google's Machine Learning
Glossary, "context window": "The number of tokens a model can process in a given prompt"; <https://developers.google.com/machine-learning/glossary>, read 18 December 2026). The scratch GPT has one
position embedding per position. Its longer inputs keep the last `block_size`
tokens: in Chat,
the start of a long conversation is dropped, and the bar above it shows what. The
context is everything the model can see when it picks the next token, and it has no
other memory. The scratch passage encoder instead keeps the first 64 character
IDs; its trace records the retained prefix. See [context](concepts/context.md),
[embeddings](concepts/embeddings.md) and [encoder inputs](embedding-training.md).

### Control character (Cc)

A character in Unicode's general category Cc, "a C0 or C1 control code": codes such as
the tab, line breaks and other invisible device controls left in some files. The lab's
cleaning step `control_characters` removes them except the tab and line breaks.
Source: Unicode Standard Annex #44, Unicode Character Database, General_Category values
(https://www.unicode.org/reports/tr44/).

### Correlation and cause (in a model)

A reading that lines up with an answer, against an intervention that changes it. A difference between two runs' activations, or a probe that reads a fact from them, is a reading: it shows the fact can be found there, not that the answer uses it. Copying an activation from one run into the other is an intervention: if the answer changes, the answer depended on that activation for that input. On Swap one activation the two are drawn side by side.

### Copying task

A text the lab writes for Swap one activation (`server/modellab/interventions/copying.py`): each of its 20,000 lines is some different random letters, a bar and the same letters again, so the second half can be predicted only from the first. The fixed form has 8 letters on every line; the varying form 4 to 12. Because the lab also writes the pairs of prompts, each a newline and then the start of a line, a position means the same in every pair and a map can be averaged over many pairs. The lab recognises a run trained on it from the run's own record of its dataset, and checks that text against the one it writes.

### Linear probe

A small classifier, one weight matrix and a bias, trained to name a fact from a model's activations at one site. On Swap one activation a probe at every site of the residual stream names the changed letter of a copying-task prompt; it is trained on one set of prompts and scored on others, beside a control trained on shuffled labels. A probe that names the fact shows it is linearly readable there, not that the model uses it there.

### Correct at k (correct at 1, correct at 3)

Whether the right answer is among the first k a method offers. The narrow-model lesson scores completion this way: for each beginning of a test word, is the word itself first (correct at 1), or among the first three (correct at 3)? See the lesson A narrow model for a search box (Build with models).

### Counted corrector

The narrow-model lesson's counted arm for correcting a word: it takes the rule's candidates and scores each by how common the word is (its passage count, add one) and how often the training slips show each edit that turns the word into what was typed (each letter dropped, doubled, added, swapped or replaced, add one), then offers the best (`server/modellab/narrow/counted.py`). It learns only by counting; nothing is trained by gradient. See the lesson A narrow model for a search box (Build with models).

### Cosine similarity

How alike two nonzero vectors’ directions are: 1 for the same, 0 for
perpendicular, −1 for opposite. These geometric relationships do not by
themselves establish semantic relevance. Explore’s nearest neighbours use it
on rows of the token embedding table. See
[embeddings](concepts/embeddings.md).

### CPU

The computer’s general-purpose processor. Small models can be quicker on a CPU when the overhead of using a GPU outweighs its parallel computation. See [the learning path](learning-path.md).

### Cross-entropy

For the lab’s GPT next-token objective: minus the natural log of the
probability assigned to the actual next token, averaged over the scored
positions. See
[loss and gradients](concepts/loss-and-gradients.md).

### CSV (comma-separated values)

A text table with one line for each record and its values separated by commas; a first line naming the columns is optional in the format. The dataset reader needs that first line: it takes the values from the column you select, and refuses a file whose chosen column is missing (`server/modellab/datasets/formats.py`).
Source: RFC 4180, Common Format and MIME Type for Comma-Separated Values (CSV) Files (<https://www.rfc-editor.org/rfc/rfc4180>, read 18 December 2026): "Each record is located on a separate line, delimited by a line break (CRLF)"; "There maybe an optional header line appearing as the first line of the file".

### CUDA

A platform used by PyTorch to run supported operations on NVIDIA GPUs. Availability depends on the installed hardware and software. See [the learning path](learning-path.md).

### Data parallelism

Running copies of a model on different devices with different parts of a training batch, then combining the gradients for an update. Other techniques can also divide the model and its saved training state. Model lab does not run distributed training. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Databricks

A managed platform for data processing and AI development. It can host workflows using tools such as Spark, Delta Lake and MLflow; those open-source projects can also run independently. See [data platforms](real-world/data-platforms.md).

### DataFrame

A table with named columns and defined types. PySpark lets a Python program describe operations on these tables for Spark to execute. See [data platforms](real-world/data-platforms.md).

### Dataset (`dataset_id`)

*(setting)* A collection of text with training and validation splits. A dataset can
combine several sources. The lab records which documents it kept and why a file
was skipped. See [tokens](concepts/tokens.md).

### Dataset card

A description of a dataset. A card can identify the source, licence and intended
use. Opening a Hub result asks for its details. Exporting from the lab writes a
local card explaining how to read the files and how the text was split.

### Dataset fingerprint

A digest that identifies the contents recorded for a dataset. The lab computes it
from its split text hashes, cleaning settings and split rule. Two datasets can
have the same fingerprint and different names.

### Derivative

How quickly one value changes when another changes by a very small amount. During
training, a weight's gradient describes how the loss changes with that weight,
holding the batch and other weights fixed. See
[loss and gradients](concepts/loss-and-gradients.md).

### Dead neuron (dead)

A neuron whose input is below 0 for every token it is shown, so it never fires.
Training can push a neuron there; in a neuron index it shows as one that never fired,
though what makes it fire may only be missing from the sample. See [the residual stream](concepts/residual-stream.md).

### Decode step

Each step of a reply after the first: with the key-value cache the model computes one new position and reads the stored keys and values of the rest; without it, it computes every position of the text so far again. Measured on Inside a reply (`/inference`, `server/modellab/inference/cache_lab.py`). See also Prefill.

### Decoupled weight decay (decoupled)

AdamW's way of applying weight decay: each weight is shrunk directly, by `1 − lr · λ`,
rather than having the decay added to its gradient, so the decay is not rescaled by the
optimiser's running averages. See [the optimiser](concepts/optimiser-and-learning-rate.md).

### Deduplication

Detecting and removing repeated material. The lab can check for exact or near-duplicate passages when you choose those cleaning steps. The cleaning counts show how many passages each selected step kept.
Source: Katherine Lee and others, "Deduplicating Training Data Makes Language Models Better" (ACL 2022; <https://aclanthology.org/2022.acl-long.577/>, read 18 December 2026): "existing language modeling datasets contain many near-duplicate examples and long repetitive substrings"; "We develop two tools that allow us to deduplicate training datasets".

### Denoising and noising (in activation patching)

The two directions of a patch. Denoising copies a vector from the clean run into the corrupted run and shows whether it is enough to bring the clean answer back; noising copies a vector from the corrupted run into the clean run and shows whether it is needed to keep it. Swap one activation's maps are denoising; for at most two sites it also runs the noising patch. Source: Heimersheim and Nanda, "How to use and interpret activation patching" (2024; <https://arxiv.org/abs/2404.15255>, sections 2.3 and 5, read 29 December 2026), who note that one vector at a time, denoising misses parts that only work together and noising misses parts that back each other up. See [activation patching](concepts/activation-patching.md).

### Delta Lake

An open-source table format and tools that use a transaction log to identify committed table states. Older versions can be read while the required history and files remain available. See [data platforms](real-world/data-platforms.md).

### Deterministic replay (determinism of replay)

Replay is safe only if the workflow's code, run again with the same inputs, asks for the same steps in the same order, so each recorded result is given back to the step it belongs to. Temporal: "A Workflow Definition must be deterministic to support replay" (<https://docs.temporal.io/workflow-definition>, read 6 December 2026). The lab's durable steps keep a SHA-256 of each step's inputs and refuse to replay a step whose inputs changed; see [agentic workflows](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume).

### Device (`device`)

*(setting)* Where the arithmetic is done: `cpu`, `mps` (a Mac's graphics processor) or
`cuda` (an NVIDIA card); `auto` picks the best available. Explore and Chat always run on
the CPU. See [the architecture](architecture.md).

### Distinct-2

The number of different pairs of neighbouring tokens in a set of replies, divided by the number of such pairs (pairs never span two replies): 1 when no pair repeats, near 0 when the replies keep saying the same thing. Counted in tokens, so it depends on the tokeniser. Measured on Inside a reply (`/inference`, section 8; `server/modellab/inference/sampling_lab.py` `distinct_2`).

### Diffusion model

A generative model trained to reverse a noising process. Image and audio diffusion are not implemented by this text lab. See [the learning path](learning-path.md).

### Direct attribution

The lab's decomposition of one token's final score into contributions from the residual stream's parts, using the final normalisation from that forward pass. It describes that calculation; changing a part can also change later calculations and the normalisation. See [attribution and ablation](concepts/attribution-and-ablation.md).

### Direct effect (direct, direct contribution)

What one part of the model (a head, an MLP, the embeddings) adds to a score straight
through the final norm and the unembedding, leaving out what later layers do with what
it wrote. Explore’s attribution bars use the final normalisation measured for the prompt. The neuron projection uses a separate simplified readout.
Compare [total effect](#total-effect). See [the residual stream](concepts/residual-stream.md).

### Directed acyclic graph (DAG, Dag)

Tasks drawn as boxes with an arrow from each task to the tasks that need its result, where every arrow points one way and no path of arrows leads back to its start. Apache Airflow calls a pipeline written this way a Dag: "A Dag is a model that encapsulates everything needed to execute a workflow" (<https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html>, read 6 December 2026). See [Airflow and the lab's pipeline](airflow-pipeline.md).

### Disk reserve

Space the lab keeps free when deciding whether a download fits. The download plan also accounts for bytes that other downloads still have to write. See [Downloads and tasks](downloads-and-tasks.md).

### Docker

A tool for building application images and running them as containers. It is an optional way to run Model lab. A direct Mac installation can use the Apple GPU; the Linux container on a Mac cannot. See [Docker](docker.md).

### Docker gateway address (Docker's network address)

The address on Docker's own network that connections from outside a container arrive from, as the program inside sees them. A browser on the Docker host that reaches the lab through a published port may arrive from it rather than from the container's loopback address, so the lab treats it as another computer: the Agents lab's gateway and **Delete lab data** refuse it. `docker compose exec lab python -m modellab.delete_lab_data` deletes lab data from inside the container instead. See [Docker](docker.md#delete-lab-data).

### DOCX

A word-processing document format. The lab reads the document text inside the file and keeps paragraph breaks.

### Driver and executor (Spark)

The driver coordinates a Spark application. Executors perform assigned work. Local mode can run the work on one computer; cluster mode uses assigned machines. See [data platforms](real-world/data-platforms.md).

### Dropout (`dropout`)

*(setting)* The fraction of values zeroed at random during training, so the model cannot
lean on any single one; it is off when evaluating and generating. See
[the residual stream](concepts/residual-stream.md).

### Durable execution

Saving a workflow's progress after each step, so that after a crash or a restart it carries on from where it stopped instead of starting again. Temporal: "Durable Execution preserves the state and progress of a Workflow Execution as it runs, so that after a failure the Workflow Execution resumes where it left off" (<https://docs.temporal.io/temporal>, read 6 December 2026). See [what runs this in real work](concepts/what-runs-this-in-real-work.md#3-durable-execution).

### Dynamic quantisation (quantisation, q8, per-channel quantisation)

Storing selected weights of a model as 8-bit integers with scales, while scales for the
values that arrive are chosen as the model runs. With one scale per
[output channel](#output-channel) each channel of a matrix has its own scale; with one
scale per matrix all its channels share one, and the MiniLM lab compares the two. Its
ONNX export calls `quantize_dynamic` from ONNX Runtime's `onnxruntime.quantization`
module with `weight_type=QuantType.QInt8` and its `per_channel` argument
(`examples/embeddings/minilm/export.py`). See the
[worker comparison](embedding-training.md#check-the-exported-encoder-in-the-worker).

### Element grounding (grounding)

Tying a model's action to a real thing on the page: the element it names must exist on the page it was shown. In the lab the model names an element by its number, and the host refuses a number that is not on the page now. See [browser agents](concepts/browser-agents.md).

### Edit distance (Damerau–Levenshtein)

The fewest edits that turn one word into another, where an edit adds, drops or changes one letter, or swaps two letters side by side. "vattery" is 1 edit from "battery"; "sizzers" is 4 from "scissors". The narrow-model lesson's rule (`server/modellab/narrow/rule.py`) counts this way in the form called the optimal string alignment distance (also restricted Damerau–Levenshtein), in which no letters are edited again once edited: "ca" is 3 edits from "abc" there, and 2 in the unrestricted form. It gives up past its limit. This repository's record of 25 December 2026 describes Outpost's `editDistance` (`suggest.ts`) as Damerau–Levenshtein; which of the two forms it uses is not recorded. See the lesson A narrow model for a search box (Build with models).

### Embedding

A vector of `C` numbers standing for a token or a position, looked up from a learned
table. See [embeddings](concepts/embeddings.md).

### Encoded cache

Saved token IDs calculated from a dataset using a particular tokeniser. Reusing
these files avoids converting the same text again. They are prepared data,
not model weights. See [the data pipeline](data-pipeline.md).

### Enrolment (retention enrolment)

A one-time record the owner makes by hand at the top of the lab's data folder, with
the lab stopped, that lets that lab remove saved files a person has previewed and
confirmed. Nothing in the lab or the browser can make it. See
[Saved-file limits](saved-file-limits.md#switch-it-on).

### Entropy (attention entropy)

How spread out a row of probabilities is: `-Σ p ln p`, in nats. 0 when all of it is on
one entry; `ln n` when it is spread evenly over `n`. Inside a reply (`/inference`,
section 7) works it out for a next-token distribution after the sampling settings. The timeline charts it for one
attention head's row, step by step. See [attention](concepts/attention.md).

### Environment variable

A named setting, written `NAME=value`, that a program receives from whatever started it, such as the terminal. Model lab reads its own from names starting `MODELLAB_`: for example `MODELLAB_THREADS=4 scripts/start.sh` starts the lab with four processor threads for PyTorch. Every one the lab reads is listed in [Environment variables](environment-variables.md). Source: POSIX.1-2024, Base Definitions, chapter 8 "Environment Variables", https://pubs.opengroup.org/onlinepubs/9799919799/basedefs/V1_chap08.html (read 6 December 2026).

### EOS (end-of-sequence token)

A special token that marks an end boundary. A model learns its likelihood from examples, and a generation program can stop when it selects that token. The standard-tools example uses an EOS token; the lab's character and byte-pair tokenisers do not automatically provide the same stopping convention. See [standard tools](standard-tools.md).

### Epoch

One pass over the training text, every sequence used once. Large language models are
pretrained for about one epoch over far more text than a small model sees; fine-tuning
usually runs a few. See [sampling](#sampling-sampling-random-windows-epochs).

### EPUB

A digital book format. The book lists its reading order in a structure called the spine. The lab follows that order when extracting chapter text.

### Error function (erf)

A smooth mathematical function used in the exact GELU calculation. For an input `z`, the factor `(1 + erf(z / √2)) / 2` is the fraction of a standard normal distribution below `z`. GELU multiplies `z` by that factor. See [attention in plain NumPy](concepts/attention-in-numpy.md).

### Augmented LLM

One language model call given what it needs to answer: retrieved text, tool results or stored memory. Anthropic calls it "an LLM enhanced with augmentations such as retrieval, tools, and memory" and the basic building block of agentic systems. In the lab's Workflows tab, the code reads the notes and the model answers in one call. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Evaluate every (`eval_interval`, evaluation interval)

*(setting)* How many steps between evaluations. See
[loss and gradients](concepts/loss-and-gradients.md).

### Evaluator-optimiser (evaluator-optimizer)

A workflow in which "one LLM call generates a response while another provides evaluation and feedback in a loop", for a bounded number of rounds. The evaluator is another model call and can approve a wrong answer; the lab grades it against known answers. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Evaluation (loss check)

A pause in training to measure without learning: the loss averaged over 20 batches of
each split, a 200-token sample, and every parameter's size and spread. See
[loss and gradients](concepts/loss-and-gradients.md).

### Eviction (evicted)

A platform taking something out of memory to free room, keeping only what it had stored. An object or actor that is evicted is built again from its stored state when it is next needed. The Agents lab does not evict anything: its agent that sleeps has no process to evict between wakes. See [Agents that sleep](concepts/agents-that-sleep.md).

### Exact-match cache

A cache that answers a request only when its [cache key](#cache-key) is exactly that of an earlier one, so two questions that mean the same but are written differently are two entries. The lab's gateway keeps at most 64 replies in `agents/gateway/cache/` in the lab's data folder, each until its [time to live](#time-to-live-ttl) ends, and they outlast a restart. A semantic cache, which matches by meaning, is the other kind: see [response cache](#response-cache-semantic-cache-embedding-cache).

### EXIF (picture metadata)

Data a camera or phone stores in a JPEG (and sometimes a PNG) beside its pixels: when and
with what it was taken, often where (a GPS position), and which way up to show it (its
orientation). The Hub lesson's model process uses only the orientation: it turns the
picture the right way up with Pillow's `ImageOps.exif_transpose` before CLIPSeg sees it
(`examples/hub_models/clipseg_segment.py`, `open_picture`), and the run step turns its
drawing the same way (`createImageBitmap` with `imageOrientation: "from-image"`). The lab
sends none of it off the computer, but keeps the picture as it was chosen, EXIF
included, in the run's job folder until the run is cleared or replaced by the next one,
or the lab removes it when it starts, once it is 24 hours old.

### Fallback (model fallback)

Sending a request to a second model when the first attempt failed in a way another model could help with. The lab's gateway falls back when the first attempt ran out of time, Ollama did not answer, or Ollama failed with a 5xx status, but not when the request itself was refused (a 4xx, such as a prompt longer than the context); the fallback gets what is left of the overall [time limit](#time-limit-deadline-timeout-attempt-limit-overall-limit) (`server/modellab/agents/gateway/core.py`).

### Fan-out and gather (parallel workers, orchestrator-workers)

Splitting a task into parts, sending each part to its own model calls at the same time, then joining the answers. Anthropic's "Building effective agents" calls a version of this orchestrator-workers and parallelisation (https://www.anthropic.com/research/building-effective-agents). Whether the calls really run at once depends on the server. See the [agents lab](concepts/agents.md).

### Feed-forward layer (MLP, No MLP, `use_mlp`)

The second half of a block: widen each token's vector to `4C`, apply GELU, narrow back
to `C`, working on each token on its own. The
[break-it switch](#break-it-switches-break-it) No MLP builds blocks with attention
only. See
[the residual stream](concepts/residual-stream.md).

### File lock (flock, lock file)

A mark the operating system keeps on an open file so that only one process at a time can hold it. Each agent that sleeps in the Agents lab has a `.lock` file, and a wake holds it while it runs, so two processes on this computer never change the agent's files at once. It works on one computer only.

### Fine-tune on Workers AI (Workers AI fine-tune)

Cloudflare's name for an uploaded adapter: a named record on an account that holds the two adapter files and can be named in a request to apply them. Its files cannot be changed after upload. Cloudflare's LoRA page (<https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/>, read 26 December 2026): "you will need to create a new fine tune and upload files again if you would like to use a new LoRA." The lab names each one `modellab-<run>-step-<n>-<export>` so it can find it again by name to delete it. See [run an adapter elsewhere](run-an-adapter-elsewhere.md).

### Fine-tuning

Training an existing model further on examples chosen for a particular task. The weights at the start come from the earlier training.
The native lab flow creates a separate child with copied weights, the original
dictionary and a fresh optimiser. See [fine-tune a saved model](fine-tune-your-model.md).
The separate [chat model lesson](chat-model-fine-tuning.md) trains on labelled
answer positions while keeping the original base weights fixed.

### Firing rate (fires)

How often a neuron fires: the share of every position read for its index where its
activation is above 0. A neuron fires when its input to GELU is positive. See [the residual stream](concepts/residual-stream.md).

### Fit (map fit)

How far one frame of the timeline's vocabulary map lies from the reference step's map
once it has been turned to match it as well as it can: `|X R - Ref|² / |Ref|²` over
every token, 0 for an exact match. Nothing is scaled, so it counts a difference in size
as well as in shape: the reference's own shape at half its size scores 0.25, and a tight
cloud near the middle close to 1 whatever its shape. See [embeddings](concepts/embeddings.md).

### Fixed workflow (workflow)

Code that calls a model and tools in an order written in advance, so the model does not choose the next step. Anthropic defines workflows as "systems where LLMs and tools are orchestrated through predefined code paths" (https://www.anthropic.com/research/building-effective-agents). See the [agents lab](concepts/agents.md).

### Forced token

A token chosen by you for a step instead of the one drawn. The random draw is still
made, so later steps draw as they would have. See [sampling](concepts/sampling.md).

### Format character (Cf, byte-order mark, zero-width space)

A character in Unicode's general category Cf, "a format control character": invisible
marks that affect layout or encoding, such as the byte-order mark (U+FEFF), the
zero-width space (U+200B) and the word joiner (U+2060). The lab's cleaning step
`invisible_characters` removes those three and keeps the zero-width joiner and
non-joiner. Source: Unicode Standard Annex #44, General_Category values
(https://www.unicode.org/reports/tr44/).

### Frontend

The part of an application a person interacts with. The lab’s React frontend takes input, requests results from the backend, and displays them.

### Frozen weights

Model parameters excluded from an optimiser's updates. In the LoRA example, the original model weights stay unchanged while added parameters learn; computation still passes through the original layers. See [standard tools](standard-tools.md).

### Full checkpoint

The lab's name for a [checkpoint](#checkpoint) when it is set beside a snapshot: the
saved file that holds everything needed to carry training on. See
[Saved-file limits](saved-file-limits.md).

### Gated dataset (gated)

A dataset on the Hugging Face Hub whose owners ask each person to accept their terms
and sign in before reading it. Fetching one needs the person's own access token, which
the lab does not use yet, so it only links to the dataset's page. A model can be gated
in the same way: see [Gated model](#gated-model).

### Gated model

A model on the Hugging Face Hub whose files open only to a person who signs in and
agrees to its owners' conditions; with manual gating the owners then approve each
request by hand. SAM 3 (`facebook/sam3`) is gated by hand and needs a newer version of
transformers than the lab has, so the lesson Use a model from the Hub explains its code
without running it and runs CLIPSeg, which is not gated. The lab handles no Hub access
token.

### GB-second (GB-s)

A unit for memory held over time: one gigabyte for one second. Cloudflare's Durable Objects pricing page bills duration in it, counting the 128 MB an object is allocated rather than the memory it uses, and its own examples work it out as seconds × 128 MB / 1 GB (so 0.128 GB a second). The Agents lab works out the same figure from its wakes' seconds awake; it is not a bill. See [Agents that sleep](concepts/agents-that-sleep.md).

### GELU

The nonlinear activation used in this GPT's MLP: `GELU(x) = x × Φ(x)`, where `Φ(x)` is the standard normal cumulative probability at `x`. It smoothly scales the input; small negative inputs can remain negative. The checkpoint lesson shows its actual input and output. See [neurons](concepts/neurons.md).

### Generation loop

Writing text: run the tokens so far through the model, reshape the last position's
scores, pick one token, append it, repeat. See [sampling](concepts/sampling.md).

### Geometric mean (geometric-mean probability)

For *N* held-back targets, multiply the probabilities assigned to their actual next tokens, then take the *N*th root. For example, probabilities 1/2 and 1/8 give a geometric mean of 1/4. The same value is `exp(−mean loss in nats)`. [Counting lesson](concepts/ngram-baseline.md)

### GGUF

The single-file model format Ollama and llama.cpp run: a header, named settings, a
description of each tensor (its name, shape, type and where its data starts), then the
weights. The settings can include the whole tokeniser (its tokens, their types and its
merges); the specification does not require them, but the Qwen3 files Ollama runs carry
them. Source: the GGUF specification
(https://github.com/ggml-org/ggml/blob/master/docs/gguf.md). The lab reads only the
settings, to count tokens as the model does. See
[context and model comparison](concepts/context-and-comparison.md) and the
[checkpoint export experiment](export-for-ollama.md).

### Governance

Rules and records for who can access data or models, how they may be used and where they came from. A catalogue can help enforce access and record lineage, but people still choose the policies. See [data platforms](real-world/data-platforms.md).

### GPU

A processor suited to many parallel numerical calculations. It can speed up suitable model workloads; it does not automatically improve prediction quality. See [the learning path](learning-path.md).

### Gradient

For each weight, how much the loss would change if that weight changed a little: which
way and how strongly to move it. `loss.backward()` computes every one. See
[loss and gradients](concepts/loss-and-gradients.md).

### Gradient descent

Training by many small updates, each moving every weight a little against its
gradient, so that the loss on the batch tends to fall. In its plain form each weight
moves by the learning rate times its gradient; the lab's optimiser, AdamW, also uses
running averages of earlier gradients and weight decay
(`server/modellab/training/loop.py`, `training_step`). See
[loss and gradients](concepts/loss-and-gradients.md).

### Gradient clipping (`grad_clip`, clipping)

*(setting)* The largest the combined size of all the gradients may be; a bigger set is
scaled down to it before the optimiser sees it; 0 switches clipping off. See
[loss and gradients](concepts/loss-and-gradients.md).

### Gradients by layer (Record gradients by layer, `record_layer_gradients`)

*(setting)* The size (norm) of the gradients in each part of the model: the embeddings
(with tied weights, the default, this includes the output layer's gradient), each block,
the final layer norm, and the output layer when its weights are untied, recorded at every
step when the setting is on, after clipping. Off by default. See
[read training measurements](read-training-measurements.md#gradients-by-layer-live).

### Gradient norm

The size of all the gradients together: the square root of the sum of every gradient
squared. The run's chart shows it before clipping. See
[loss and gradients](concepts/loss-and-gradients.md).

### Greedy

Always taking the single likeliest token: temperature 0, or top-k 1. See
[sampling](concepts/sampling.md).

### Hardware threads (logical cores)

The threads a processor can run at once. Many processors run two on each physical
core, so they have twice as many hardware threads as cores. The run page's processor
use counts 100% as every hardware thread busy.

### Held-back problems

Problems a model is checked on that were left out of its training text, so a right answer cannot be a remembered one. In the worked-steps exercise (Knowledge → Thinking on and off → Can a small model learn to show its working?), 300 pairs of numbers, in both orders, are never in any training text, and each model answers 200 of them (`server/modellab/thinking/steps.py`, `split`). See [thinking models](concepts/thinking-models.md#can-a-small-model-learn-to-show-its-working).

### Held-out documents

Whole documents kept out of the training set for evaluation. The same document, including identical copies under different names, must not appear on both sides of that split. The standard-tools example removes exact duplicates before splitting; the lab's ordinary dataset split instead holds back the end of each file, and the last rows of a Hub split, whole. See [standard tools](standard-tools.md).

### Held-out cases

The cases of a test set kept for one look at the end, after a prompt or model has been chosen on the tuning cases. In the Evaluation lab (Build with models → Evaluation lab) only one setting can be scored on them, their outcomes are shown only through the counted look, and each look adds one to the lab's count of looks at every held-out case it covers. That count follows each case's question (ignoring capitals, spacing and characters that print nothing) across every set, so a copied set, a renamed case, a corrected expected answer or a set made again after deletion carries it; only resetting the lab's data removes it. It is shown wherever the held-out cases are, with how many of them a tuning run has also scored, in any set, kept or deleted. A question reworded makes another case; a corrected expected answer does not, and two held-out cases that ask the same question are one case in the count. After the first look, a choice made from them makes them tuning cases. See [evaluation and experiments](real-world/evaluation.md).

### Hexadecimal (hex)

A way to write numbers using sixteen digits: `0` to `9`, then `a` to `f`. Each byte fits in two hexadecimal digits. For example, `20` in hexadecimal is 32 in decimal, the UTF-8 byte for a space. Changing the notation does not change the stored byte. See [tokens](concepts/tokens.md).

### Heatmap

A grid whose cell colours represent numerical values. Read its scale to connect
a colour to a number. In the weight inspector, blue means negative, red means
positive and the neutral colour is zero; the cell value gives the actual number.

### Hibernation (asleep)

Keeping something's state on disk and nothing of it running, so it costs no memory or processor time while it waits, and building it again from the state when it is next needed. In the Agents lab an agent that sleeps is asleep when no process exists for it and the lab's server holds nothing of it beyond its files.

### Histogram

A chart that groups measurements into ranges and shows how many fall in each range. A line-length histogram counts lines by their length in characters.

### Host (host computer)

The computer running a service or container. A browser may be on a different computer. In an HTTP request, the Host header names the server the request is intended for; it is not a sign-in credential. See [running on another machine](running-on-another-machine.md).

### Hub token (Hugging Face token, `HF_TOKEN`)

A secret from a person's Hugging Face account that lets a program download what that
account may open, such as the files of a [gated model](#gated-model) the account was
approved for. transformers sends it when `token` is given or after `hf auth login`
(transformers v4.57.6, `modeling_utils.py` lines 4474–4476), and the Hub's own library
reads it from the `HF_TOKEN` environment variable first (huggingface_hub 0.36.2,
`utils/_auth.py`, `get_token`). The lab handles no Hub
token: the Hub lesson's model process refuses to run if `HF_TOKEN` or
`HUGGING_FACE_HUB_TOKEN` is in its environment (`examples/hub_models/child.py`).

### Hugging Face Hub

A website that hosts machine-learning datasets, models and demos. Each dataset is a
Git repository holding the files for its splits, often with a dataset card and a
dataset viewer. The lab searches it and reads chosen splits only when you press a
button that says so. Source: Hugging Face Hub documentation, Datasets Overview
(https://huggingface.co/docs/hub/datasets-overview).

### Hugging Face processor (processor class)

The object that turns a person's inputs into the tensors one model reads, with the
settings saved beside that model, so they are laid out as in its training. For a model
that takes a picture and text it holds a [tokeniser](#tokeniser-tokeniser_id) for the text
and an [image processor](#image-processor) for the picture: CLIPSeg's `CLIPSegProcessor`
"wraps a CLIPSeg image processor and a CLIP tokenizer into a single processor"
(transformers v4.57.6, `models/clipseg/processing_clipseg.py` line 27).
`AutoProcessor.from_pretrained` builds the class the model's files name.

### Hyperparameter (training setting)

A setting chosen before a training run. Width sets part of the model's size. Learning rate controls the size of the adjustments training makes. See [parameters](concepts/parameters.md).

### I/O-bound (input/output-bound)

Said of work that waits on reading or writing storage, or a network, more than on calculation. A training run is I/O-bound when preparing its batches takes longer than computing with them; a faster processor then barely helps. The lab measures the time spent preparing batches when phase timing is on. See [storage and training time](storage-and-timing.md).

### Image (container image)

The packaged application files used to start a container, including its dependencies. An image is separate from the lab's datasets and trained model weights stored in its data volume. See [Docker](docker.md).

### Image processor

The part of a [Hugging Face processor](#hugging-face-processor-processor-class) that
turns a picture into the numbers a model reads. CLIPSeg's, `ViTImageProcessor`, resizes
the picture to 352 × 352 pixels, scales each value to between 0 and 1 and subtracts a mean
and divides by a standard deviation for each colour (transformers v4.57.6,
`models/vit/image_processing_vit.py` lines 262–284, with the model's
`preprocessor_config.json`). Its output is called `pixel_values`.

### Image segmentation

Dividing a picture into regions by saying, for each pixel or small square, which thing it
shows. The result is a [segmentation mask](#segmentation-mask) for each thing asked for.
CLIPSeg's [task tag](#task-tag-pipeline-tag) on the Hugging Face Hub is
`image-segmentation`, and its [model card](#model-card) calls it "zero-shot and one-shot
image segmentation" (`CIDAS/clipseg-rd64-refined` at revision `999e0328`, recorded
20 December 2026). The lab's Hub lesson runs it on your own picture: see
[use a model from the Hub](use-a-model-from-the-hub.md).

### Inference

Using trained model weights to calculate a prediction. In this lab, inference does not update those weights. See [the learning path](learning-path.md).

### Inference mode (`torch.inference_mode`, `no_grad`)

A switch in PyTorch for when a program only wants a model's results: operations are not
recorded for working out [gradients](#gradient), which saves memory. PyTorch's
own words: `torch.inference_mode` "is analogous to `no_grad` and should be used when you
are certain your operations will not interact with autograd", and it is "more
restrictive" (torch 2.15.0, `torch/autograd/grad_mode.py` lines 213–222). It does not
switch off dropout by itself: "`inference_mode` does NOT automatically set the model to
evaluation mode" (lines 241–242).

### Instance segmentation

Finding each separate object a prompt describes in a picture and giving each its own
[segmentation mask](#segmentation-mask), box and score, so two cats are two masks. SAM 3
does this ("predicts instance and semantic masks for every single object matching the
concept", transformers v5.0.0, `docs/source/en/model_doc/sam3.md` line 32). CLIPSeg
does not: it gives one grid of scores for each phrase.

### Instruction tuning

Further training on examples that pair a request with a desired response, so a model practises following that kind of instruction. Plain next-token training on documents is a different data setup. The standalone LoRA example trains on local text and does not itself provide an instruction dataset. See [standard tools](standard-tools.md).

### Isolate (V8 isolate)

A separate instance of a JavaScript engine's runtime, such as V8, with its own memory, inside one operating-system process, in which a platform can run one program apart from others. Cloudflare's Workers limits and Durable Objects pricing pages describe Workers and Durable Objects running in isolates, and its code mode documentation describes running code-mode programs in isolated workers (<https://developers.cloudflare.com/agents/api-reference/codemode/>, read by the design on 26 December 2026, not checked word for word). The Agents lab did not measure an isolate and runs none: an agent's wakes are Python processes, which start differently, and the [lab's interpreter](#labs-interpreter-the-labs-interpreter) for code mode walks a program's parse tree in a Python child process. See [agents that sleep](concepts/agents-that-sleep.md) and [agents and MCP](concepts/agents-and-mcp.md).

### JSON lines (JSONL)

A text file with a separate JSON value on each line. The lab reads lines containing objects and takes the text field you select.

### JSON-RPC

A small format for calling a function in another program with JSON: each request names a `method`, carries `params` and an `id`, and the reply carries the same `id` with a `result` or an `error` that has a number `code`. MCP's messages are JSON-RPC 2.0. The lab's MCP server reads and writes them in `server/modellab/mcp_server/protocol.py`. See [agents and MCP](concepts/agents-and-mcp.md).

### Key

The vector a token offers to be matched against queries in attention: "what do I
contain?". See [attention](concepts/attention.md).

### JAR

A Java archive: a file that packages Java-compatible code and resources. The optional Delta Lake exercise installs pinned JARs explicitly, then uses those local files when it runs. See [the Delta lesson](delta-lake.md).

### JVM (Java virtual machine)

The program that runs Java-compatible code. Spark’s execution engine uses a JVM, including when its instructions come from a PySpark program. See [data platforms](real-world/data-platforms.md).

### Key-value cache (KV cache)

The keys and values attention made for earlier tokens, kept between generation steps so
they are not computed again; in the lab each step then runs only the new token. See
[the key-value cache](concepts/kv-cache.md). Source: Hugging Face Transformers, cache
strategies (<https://huggingface.co/docs/transformers/kv_cache>, read 18 December 2026): "A KV *cache*
stores these calculations so they can be reused without recomputing them."

### Kibibyte (KiB)

1,024 bytes. Sizes the lab works out in powers of two, such as an adapter's or a
quantised copy's bytes on the Model tree, are written in KiB. A decimal kilobyte
(kB) is 1,000 bytes; check the unit when comparing values.

### Lab's interpreter (the lab's interpreter)

The lab's own code that runs a [code mode](#code-mode) program: it reads the program with Python's parser and walks the tree itself, accepting only a small part of Python, in a separate process with step, size, time and tool-call limits. It can use only the tools it was offered and a few built-ins; nothing at the operating-system level stops it reading files, so that rests on the interpreter offering no way to name one. It is not Python itself and not an [isolate](#isolate-v8-isolate) (`server/modellab/agents/code_mode/interpreter.py`). See [agents and MCP](concepts/agents-and-mcp.md).

### Lakeflow Jobs

Databricks’ service for scheduling and coordinating tasks and their dependencies. A task can run code; the job defines when it runs and what must happen first. See [data platforms](real-world/data-platforms.md).

### Language model

A model that gives, for any text, the chances of each token that could come next; writing
text is choosing a token from those chances and repeating. The lab's GPT is one, trained
from nothing on your dataset. See [tokens](concepts/tokens.md) and
[sampling](concepts/sampling.md).

### Largest gradient (the weight with the largest gradient)

In One step, the weight whose update is written out unless you choose another: of
every weight in the model, the one whose gradient is largest in size. See [loss and gradients](concepts/loss-and-gradients.md).

### Latency

The elapsed time to finish an operation, such as producing a first token or a complete reply. Throughput counts completed work per unit of time; a system can improve one without improving the other. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Layer norm (No layer norm, `use_layer_norm`)

Subtracting the mean of each token's vector and dividing by the square root of its
variance plus a small positive number, epsilon. Epsilon keeps the divisor positive
even when all entries are equal. Before the learned scale and shift, a constant
vector has spread zero. The spread approaches one when the variance is large
compared with epsilon. The lab uses layer norm before each part of a block and at
the end (`ln_1`, `ln_2`, `ln_f`). The
[break-it switch](#break-it-switches-break-it) No layer norm leaves all three out. See
[the residual stream](concepts/residual-stream.md).

### Layers (`n_layer`)

*(setting)* How many blocks are stacked. See
[the residual stream](concepts/residual-stream.md).

### Leak (test-set contamination)

A case whose answer, or whose question, also shaped what is being scored, so its outcome no longer says how the model does on cases it has not seen: a worked example copied from a tuning case into the prompt, or a held-out case used to choose the prompt. The evaluation lesson refuses a plan whose prompt holds a planned case's question or answer as its scorers would read it (`server/modellab/evaluation/plan.py`), and counts the leaky prompt's own worked examples apart. See [data leakage](#data-leakage). See [evaluation and experiments](real-world/evaluation.md).

### Learning rate (`learning_rate`)

*(setting)* How big a step the optimiser takes; under AdamW, roughly how far each weight
moves per step. It warms up, then decays to a tenth. See
[the optimiser](concepts/optimiser-and-learning-rate.md).

### LLM-as-a-judge (judge model)

Using a language model to grade another model's answers. Zheng and others, "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena" (2023, https://arxiv.org/abs/2306.05685), studied it and named position, verbosity and self-enhancement biases. A judge's verdicts need checking against known answers, as the [agents lab](concepts/agents.md) does.

### Loading script

A program some Hugging Face datasets need to run to produce their data. The lab never
runs a dataset's code: it reads only the Parquet files the Hub has converted the data
into, so a dataset with a script and no conversion cannot be used.

### Logarithmic scale (log scale)

A scale on which equal distances represent equal ratios. On a word-frequency
plot with logarithmic axes, moving one rank to twice that rank covers the same
horizontal distance wherever you start. Source: Wikipedia, "Logarithmic scale"
(<https://en.wikipedia.org/wiki/Logarithmic_scale>, read 18 December 2026): "Equally spaced values on a
logarithmic scale have exponents that increment uniformly."

### Logical bytes

The number of bytes that the batch builder asks for when reading token windows for weight updates. Evaluation reads are included in evaluation time and excluded from the logical byte count. Overlapping inputs and targets count twice. The operating system can serve repeated requests from memory, so physical storage traffic can differ.

### Logit

The model's raw score for one token as the next token; softmax turns a row of logits
into probabilities. See [sampling](concepts/sampling.md). In general (Google's Machine
Learning Glossary, "logits", <https://developers.google.com/machine-learning/glossary>,
read 18 December 2026): "The vector of raw (non-normalized) predictions that a classification model
generates", which "typically become an input to the softmax function".

### Logit difference (margin)

The clean answer's score minus the corrupted answer's score, from the logits at the last position of one run. Positive means the run prefers the clean answer. Swap one activation measures it on the clean run, the corrupted run and every patched run; the gap between the clean and corrupted runs' margins is what a restored share is a fraction of (`server/modellab/interventions/metric.py`).

### Logit lens

Applying the final layer norm and output projection to the residual stream part-way
through the model, to see what it would guess if it stopped there. See
[the residual stream](concepts/residual-stream.md).

### Loopback

A network address that points back to the same machine. A program connecting to the lab at 127.0.0.1 is connecting to the machine where that program runs.

### LoRA (low-rank adaptation)

A fine-tuning method that keeps the original weights fixed and learns a smaller pair of matrices whose product supplies an update to selected weight matrices. An adapter is not a complete model on its own, and it works only on the exact base model it was trained on. See the real local [standard-tools example](standard-tools.md).

### Loss

A penalty calculated by the chosen training objective. The GPT uses next-token
cross-entropy; the scratch encoder uses a contrastive penalty over passages.
Training seeks to reduce its objective, but every individual update need not
reduce a reported batch loss. See [loss and gradients](concepts/loss-and-gradients.md)
and [encoder training](embedding-training.md).

### McNemar's test (exact paired test, exact test)

A test for a paired comparison that uses only the cases on which the two settings
disagree. If the two were right equally often, each disagreement would be like a fair
coin; the test's p is the chance of a split at least as lopsided as the one seen. The
lab computes it exactly from the two counts. See
[evaluation and experiments](real-world/evaluation.md).

### Machine learning

Building a model whose adjustable behaviour is learned from examples using an objective, rather than specifying every rule by hand. See [the learning path](learning-path.md).

### Mailbox (of an agent)

The messages waiting for an actor, one file each, handled oldest first. In the Agents lab a message is waiting, unfinished (its turn was cut off), handled, failed or discarded; its file is kept after it is handled. A failed message is not tried again by itself.

### Manifest

A record describing saved data. The dataset manifest lists the split, byte count,
row count and checksum of each Parquet file written by the lab. The microscope's
saved-model manifest records the verified file version, model shape, counts,
settings and frozen tokeniser identity. Its raw JSON shows that summary.

### Mask threshold

The score a pixel or square must pass to count as part of a
[segmentation mask](#segmentation-mask). SAM 3's post-processing turns each mask's
logits into scores with a sigmoid and keeps the pixels above `mask_threshold`, 0.5 by
default (transformers v5.0.0, `models/sam3/image_processing_sam3_fast.py` lines 867, 910
and 939). The lab does something similar with CLIPSeg's scores, keeping the squares at or
above a threshold the person chooses (`examples/hub_models/clipseg_segment.py`, `statistics`).

### MCP (Model Context Protocol)

A protocol through which an application (an MCP client) can list the tools a server offers and call them. Tool results can be supplied to a model as input; calling a tool does not train the model. See [the learning path](learning-path.md).
Source: the Model Context Protocol specification, Tools (<https://modelcontextprotocol.io/specification/2025-06-18/server/tools>, read 18 December 2026): "To discover available tools, clients send a `tools/list` request"; "To invoke a tool, clients send a `tools/call` request". Its introduction (<https://modelcontextprotocol.io/docs/getting-started/intro>, read 6 December 2026 and again on 18 December 2026): "MCP (Model Context Protocol) is an open-source standard for connecting AI applications to external systems." See [what runs this in real work](concepts/what-runs-this-in-real-work.md#6-the-tool-protocol-mcp).

In the lab: the Agents lab's **MCP and code mode** tab is an MCP client, and the lab serves its own runs and datasets as an [MCP server](#mcp-server) at `/mcp` while that is switched on in Settings. See [agents and MCP](concepts/agents-and-mcp.md).

### MCP client

The program that connects to an [MCP server](#mcp-server), asks for its tools (`tools/list`) and calls them (`tools/call`) on behalf of an application or an agent. The Agents lab's **MCP and code mode** tab has one; it reaches the lab's MCP handler inside the lab's process and never opens a network connection (`server/modellab/agents/mcp_client.py`). See [agents and MCP](concepts/agents-and-mcp.md).

### MCP server

A program that offers tools over [MCP](#mcp-model-context-protocol) for an MCP client to list and call. The lab has one at `/mcp`, off until it is switched on in Settings: four tools that only read the names, settings and recorded losses of runs and the counts of datasets, never their text, file paths or private names. Programs on this computer may call it; in network mode, so may other computers that send the access token as a [bearer token](#bearer-token). The last 100 calls are listed on the Settings page and kept in memory only (`server/modellab/mcp_server/endpoint.py`).

### Medallion architecture

A data-design pattern separating retained source records, validated records and outputs prepared for particular uses. These stages are often called bronze, silver and gold; the names alone do not establish data quality. See [data platforms](real-world/data-platforms.md).

### Memory mapping

Reading a file through a range of virtual memory addresses. The lab can use a read-only mapping for large token shards so the loader can request windows of token IDs without first reading the entire split into an array. On a Mac's CPU, Explore and Chat can also read a saved GPT's weights through a private mapping of its step file, where the lab's checks allow it; the model then checks before and after each use that the file has not changed, and refuses the result if it has (`server/modellab/kinds/mapped_weights.py`).

### Merge

One learned step of byte-pair encoding: a pair of neighbouring tokens that becomes a new
token with id `256 + i`. See [tokens](concepts/tokens.md).

### Metric

A recorded measurement, such as loss or a search success rate. Its meaning depends on the evaluation examples, calculation and denominator. See [data platforms](real-world/data-platforms.md).

### MinHash (shingle, Jaccard similarity, near-duplicate detection)

A way to estimate how much two sets overlap without comparing them whole. Jaccard
similarity is the number of shared items divided by the number of distinct items in
both. MinHash keeps, for each of several hash functions, the smallest hash of any item;
two sets agree in each position with probability equal to their Jaccard similarity, so
the share of agreeing positions estimates it. For text the items are shingles, runs of
words in a row. The lab's `near_duplicates` step uses five-word shingles and 64 hash
functions (`server/modellab/datasets/cleaning.py`). Source: datasketch, MinHash
(https://ekzhu.com/datasketch/minhash.html).

### MLflow

Open-source tools for recording experiments, evaluating models and managing model-related information. It can run locally or as part of a hosted service. See [data platforms](real-world/data-platforms.md).

### Misroute

In a routing workflow, sending an input to a handler that cannot answer it. The handler does not see the facts it needs, so the answer is wrong or says it cannot know. The lab's Workflows tab has a task written to provoke one. See [agentic workflows](concepts/agentic-workflows.md).

### Model card

The description that opens a model's page on the Hugging Face Hub: the file `README.md`
in the model's repository, written in Markdown with a block of metadata at its top
(licence, task, library) that the Hub shows as tags below the model's name. Some cards
explain the model and show example code; others, such as CLIPSeg's, are short and point
to the library's documentation. Source: Hugging Face Hub documentation, Model Cards
(https://huggingface.co/docs/hub/model-cards, read 21 December 2026): "You can find a
model card as the `README.md` file in any model repo."

### Model digest

The identifier for the particular model artifact reported by the model server.
Record it with the model tag because a tag can point to a different artifact
later. See [the Outpost recorder](outpost-recorder.md).

### Model exchange

One request to the model server and its response. An exchange can be for setup
or part of a turn. The recorder retains its own evidence about the request,
response and outcome. See [the Outpost recorder](outpost-recorder.md).

### Model file (blob)

A file identified by a digest of its bytes. Ollama stores model weights and
smaller files describing how to use them in its model store. The recorder
download shows progress for the individual file Ollama is transferring.
[Follow a model download](outpost-recorder.md#follow-the-model-download)

### Model kind (kind)

One sort of model the lab can train, with its own settings, training loop and loader;
the hand-written GPT is the first. See [adding a model kind](adding-a-model-kind.md).

### Model serving

Making a loaded model available to other programs. With the lab’s chat API enabled, another program can send a prompt to a saved model and receive the text it generates.

### Model tag (Ollama tag, model:tag)

The name Ollama gives one version of a model, written `model:tag`, such as
`qwen3:0.6b`. Ollama's API documentation says: "Model names follow a `model:tag`
format, where `model` can have an optional namespace such as `example/model`", and
"The tag is optional and, if not provided, will default to `latest`." The recorder
requires the tag. Source: Ollama API documentation
(https://raw.githubusercontent.com/ollama/ollama/main/docs/api.md); the lab's side is
`server/modellab/recorder/worker.py`.

### MPS

The PyTorch backend for supported Apple GPUs. A device being detected does not establish that every operation or configuration works on it. See [the learning path](learning-path.md).

### Multimodal model

A model with more than one kind of input or output, such as text and images. The current scratch lab models text only. See [the learning path](learning-path.md).

### Multinomial sampling (seeded draw)

Choosing the next token at random in proportion to its probability, so that every
token with a probability above zero can be chosen, as opposed to greedy search,
which always takes the most likely one. The lab's Seeded draw does this with a fixed
seed so the draw can be repeated (`server/modellab/model/sampling.py` `sample`).
Source: Hugging Face Transformers documentation, "Generation strategies"
(https://huggingface.co/docs/transformers/main/en/generation_strategies), section
"Sampling".

### Multiply-accumulate (multiply-accumulates)

Multiply two numbers, then add their product to a running total. Matrix products repeat this operation. The lab estimates how many the two GPT scoring passes need before admitting a comparison. In the microscope, Runs scoring, the Knowledge lab and generation (`POST /api/generate`), it estimates the multiply-adds (another name for these) a request to its own GPT needs before running it. The first three keep each request within 600 million; generation keeps within 1.2 trillion, sized so the lab's own presets fit with a vocabulary of up to 8,192 tokens. Chat keeps to no such limit. [Counting lesson](concepts/ngram-baseline.md)

### Named volume

Storage managed by Docker independently of one container's lifetime. Model lab's default volume holds its data at /data inside the container. Replacing a container preserves the volume; explicitly removing the volume removes its contents. See [Docker and backups](docker.md#keep-and-back-up-your-data).

### Nanosecond (ns)

One billionth of a second. A millisecond contains one million nanoseconds. Ollama can report durations in nanoseconds, while the Outpost recorder keeps its own elapsed readings in milliseconds. See [Outpost recorder](outpost-recorder.md).

### Nat (nats)

The unit of surprise and of the loss, since both use the natural logarithm: a token
given probability `p` costs `−ln p` nats. Nats per target averages that
penalty over a named set of actual next tokens. A matched comparison fixes
the vocabulary, targets and preceding tokens. One nat is about 1.443 bits.
See [loss and gradients](concepts/loss-and-gradients.md).

### Narrow model

A model trained for one job with one small, checkable answer, and judged only on that job, such as correcting one typed word. The narrow-model lesson asks whether a small GPT does that job better than a rule and a counted model, on a test written item by item, not by the code that made its training slips, and read once. See the lesson A narrow model for a search box (Build with models).

### Nearest neighbours

The tokens whose embedding rows point most nearly the same way as a chosen token's, by
cosine similarity. See [embeddings](concepts/embeddings.md).

### Network mode

A startup setting that lets other computers use the lab through its network address. People sign in with the lab’s access token and choose server-side folders from the roots shared at startup. See [running on another machine](running-on-another-machine.md).

### Network-attached storage (NAS)

A device that shares files across a network. Mount the shared folder on the computer running Model lab, then add its path on Storage. A connection can slow down or a file may already be in memory. The speed test measures what happened during one test.

### Neuron

One of the `4C` numbers in a block's feed-forward layer, after GELU: its activation for
a token says how strongly it fires there. At every token it adds its activation times
its own column of the layer's output weights to the residual stream: a small negative
multiple where it does not fire. See [the residual stream](concepts/residual-stream.md).

### Neuron index (index)

What Explore builds, on request, to show what each neuron responds to: a fixed sample
of the run's training text read through one checkpoint, keeping for every neuron the
passages that made it fire most and its firing rate. Kept beside the checkpoint. See
[the residual stream](concepts/residual-stream.md).

### Nonlinearity

A transformation that is not one straight-line relationship for all inputs. Neural networks use nonlinear functions between learned linear calculations. See [the learning path](learning-path.md).

### Norm

The size of a vector or tensor: the square root of the sum of its numbers squared.
See [the residual stream](concepts/residual-stream.md).

### Notebook

A document containing executable code cells and their outputs, often mixed with explanation. The attached runtime executes those cells; the document itself is not a model. See [data platforms](real-world/data-platforms.md).

### Notes snapshot

A numbered copy of an imported notes export (such as a Notion "Markdown & CSV" ZIP), kept in a named collection and never rewritten. Importing a newer export makes the next snapshot, and the lab lists which pages were added, removed, renamed or changed. A dataset made from one snapshot keeps that snapshot's text. See [the data pipeline](data-pipeline.md#notes-snapshots).
Source for the export format (a ZIP of Markdown pages and CSV databases): Notion's help page on exporting content (notion.com/help/export-your-content).

### Observation (page observation)

What an agent is shown after each action: in the lab's browser agent, the page written as a numbered list of its headings, text, links, text boxes and buttons. The model never sees the page's HTML or a picture of it. See [browser agents](concepts/browser-agents.md).

### Observed first body byte

The recorder's elapsed time from beginning an upstream connection after
saving its request to observing the first bytes of the response body. Those
bytes can arrive before there is any text to show. See
[the Outpost recorder](outpost-recorder.md#read-a-stream-and-its-measurements).

### ODT (OpenDocument Text)

A word-processing document format. The lab reads headings and paragraphs in its document body.

### Ollama

A program for running supported models on your computer. The [export experiment](export-for-ollama.md) checked the lab’s checkpoints with a separate model runtime.

### Ollama context window (`num_ctx`)

The context window, in tokens, that the Agents lab asks Ollama to use for each request:
it sends the chosen number as `num_ctx` in the request's `options`
(`server/modellab/agents/runner.py`). A request longer than it is refused or cut,
as the run's "When a request is too long" setting says. See
[context](concepts/context.md) and
[agents](concepts/agents.md).

### OpenAI-compatible API

A set of web routes that take and return the same request and reply shapes as
OpenAI's chat completions endpoint (`POST /chat/completions`), so a program written
for that API can talk to another server by changing its address. The lab's routes
are under `/v1` and honour only some fields: its `temperature` accepts 0 to 100,
where OpenAI's accepts 0 to 2. Source: OpenAI API reference, Chat Completions
(https://developers.openai.com/api/reference/resources/chat); the lab's side is
`server/modellab/openai/routes.py`.

### Orchestration

Arranging the steps that answer a request. For example, a program might find passages, build a prompt from them and then ask a model to write a reply.

### Output schema (`outputSchema`)

A JSON Schema in an MCP tool's listing that says the shape of the [structured content](#structured-content-structuredcontent) the tool returns. The lab's four MCP tools each have one; the tool loop does not send it to the model, and code mode writes it into the [typed interface](#typed-interface) as what each function returns (`server/modellab/mcp_server/tools.py`). See [agents and MCP](concepts/agents-and-mcp.md).

### Overfitting

Learning the training text by heart: training loss keeps falling while validation loss
stops falling or rises. See [loss and gradients](concepts/loss-and-gradients.md).

### Parameter (weight)

One adjustable number inside a model. Examples include a weight that multiplies
an input and a bias that adds an offset (Google's Machine Learning Glossary,
"parameter": "The weights and biases that a model learns during training"; <https://developers.google.com/machine-learning/glossary>, read 18 December 2026). Informally, “weights” can refer to all
of a model's parameters. **Unique parameters** counts a shared weight table once,
even when several parts of the model use it. See [parameters](concepts/parameters.md).

### Pipeline scheduler (scheduler)

The part of a batch pipeline orchestrator that decides when each task runs: it starts runs on a timetable or a trigger, and starts each task once the tasks it needs have finished. Airflow's scheduler "handles both triggering scheduled workflows, and submitting Tasks to the executor to run" (<https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html>, read 6 December 2026). See [Airflow and the lab's pipeline](airflow-pipeline.md).

### Population standard deviation

A measure of spread across all the values being described. Subtract their mean,
square each difference, average those squares, then take the square root. It has
the same units as the values. The inspector identifies the tensor and finite-value
count used; a spread across one tensor is not a score for model quality.

### Parameter-efficient fine-tuning (PEFT)

Adapting a model by updating a smaller set of parameters than full fine-tuning would. LoRA is one method, and PEFT is also the name of the library used by the standalone example. The base model and intermediate calculations still require memory. See [standard tools](standard-tools.md).

### Parquet

A column-oriented file format for tables. A file is split into groups of rows, and within each group the values of one column are stored together as a column chunk. A reader reads the file's metadata first to find the column chunks it needs. The lab uses rows for passages of training and validation text.
Source: the Apache Parquet documentation, read 18 December 2026: "Apache Parquet is an open source, column-oriented data file format designed for efficient data storage and retrieval" (<https://parquet.apache.org/docs/overview/>); its file-format page lays a file out as row groups of column chunks and says "Readers are expected to first read the file metadata to find all the column chunks they are interested in" (<https://parquet.apache.org/docs/file-format/>).

### Paired comparison (discordant case)

Two settings, such as two prompts, scored on the same cases and compared case by case.
Only the discordant cases, right under one setting and not the other, say which was
right more often; pairing takes away the differences between cases that both settings
share. See [evaluation and experiments](real-world/evaluation.md).

### Pass rate

The share of scored replies a scorer marked right, always shown with its counts ("21 of 40 cases"). A reply with no answer found counts as not right. In the evaluation lesson each interval takes one outcome per case, at the setting's smallest seed, because calls of one case at several seeds are not independent. See [evaluation and experiments](real-world/evaluation.md).

### Paired interval (interval for a paired difference)

A 95% interval for the difference in pass rate between two settings scored on the same cases, made from the counts of cases only one of them got right (`server/modellab/evaluation/stats.py`, `bonett_price`). The lab says one setting was right more often only when this interval leaves out zero and McNemar's test gives p below 0.05; when only one of the two holds, it says this is the edge of what the cases can show. See [evaluation and experiments](real-world/evaluation.md).

### Partial file

The bytes already saved from a download that has yet to finish. Pausing keeps this file so the lab can request the remaining bytes if the source supports resuming.

### Pause and resume

**Pause** holds the run that is training after the step it is on; **Resume** lets a
paused run go on from there. Neither saves or reloads anything. See
[the architecture](architecture.md).

### Peak while training (estimated peak while training, training peak)

The most memory one training step of a GPT run is expected to take, by the lab's
estimate (`server/modellab/kinds/memory.py` `gpt_training_peak`): the weights, their
gradients and AdamW's two running averages, the batch, the activations each layer keeps
for the backward pass and the logits, with a quarter added for what PyTorch's memory
allocator holds, working space, and 1 GiB more for a run trained on MPS. The Train
screen shows it under **Memory and saved files** beside the accounted subtotal (the
weights, their gradients and AdamW's two running averages alone), and a machine refuses
a run sent from a control lab when it is more than half the machine's memory. Fitted and checked on one Mac's CPU and MPS with PyTorch 2.15, where it came
out above the peak physical footprint of every run measured; not measured on Linux, on
NVIDIA cards or with other PyTorch versions. See
[a fleet of machines](concepts/a-fleet-of-machines.md).

### Perplexity

`e` to the mean loss: a perplexity of 5 means the model was, on average, as unsure as
if choosing evenly among 5 tokens. See [loss and gradients](concepts/loss-and-gradients.md).

### Physical footprint

The memory macOS charges to one process: what it has written to and holds, including
what macOS has compressed and the process's graphics memory (on MPS it read a little
above what the MPS driver held). It can read lower than the bytes the process's arrays take, since
compressed memory takes less room; it read lower than PyTorch's count for most CPU runs
measured for the fleet's memory limit. See [a fleet of machines](concepts/a-fleet-of-machines.md).

### Pipeline parallelism

Placing different groups of model layers on different devices and passing intermediate results between them. Several small batches can move through different stages at the same time. This is described in the guide, not implemented by the lab's worker. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Polysemantic

Said of a neuron that fires for several unrelated things. Most neurons in a small
model are, so a neuron's top passages rarely add up to one tidy meaning. See [the residual stream](concepts/residual-stream.md).

### Port (published port)

A number used to reach a listening service at a network address. Docker's published-port mapping forwards a host port to a port inside the container. Publishing only on 127.0.0.1 limits that mapping to the host's loopback address, subject to the Docker version caveat in the guide. See [Docker](docker.md).

### Position effect (order effect)

A judge model's verdict changing with the order two replies are shown in, rather than with what they say. The evaluation lesson asks its pairwise judge both orders of each pair and counts the pairs where it picked the same place both times. See [evaluation and experiments](real-world/evaluation.md).

### Position embedding (`pos_emb`, No position embeddings, `use_position`)

A learned table with one row per position, added to the token embedding so the model
can tell order. The [break-it switch](#break-it-switches-break-it) No position
embeddings builds a model without the table. See [embeddings](concepts/embeddings.md).

### Post-processing

The step after a model's call that turns its raw output into something a person can use.
SAM 3's `post_process_instance_segmentation` "converts the raw output of" `Sam3Model` "into
instance segmentation predictions with bounding boxes and masks" (transformers v5.0.0,
`models/sam3/processing_sam3.py` line 603). CLIPSeg's library example has none: it stops
at the logits, and the lab adds a sigmoid and a [mask threshold](#mask-threshold).

### Practice records

The authored training runs and datasets (five runs, three datasets, one of them private) that the Agents lab's **MCP and code mode** tab serves by default, from `server/modellab/agents/fixtures/practice_records.json`. They are not your runs: their server names itself `model-lab-practice`. See [agents and MCP](concepts/agents-and-mcp.md).

### Prefill

The first step of a reply, which runs every prompt position through the model at once and, with the key-value cache, fills it with each layer's keys and values. Its cost grows with the prompt's length; the steps after it are decode steps. Measured on Inside a reply (`/inference`, `server/modellab/inference/cache_lab.py`).

### Preset

A starting point for the model's shape and learning rate: Tiny, Small or Medium. Every
field can still be changed. See [the optimiser](concepts/optimiser-and-learning-rate.md).

### Pretrained model

A model whose saved weights were learned in an earlier training process. You
can use those weights as they are or start a further training run from them.
Its previous training does not establish performance on your own task. See
[starting from an existing encoder](pretrained-encoders.md).

### Private dataset

A dataset marked as containing private writing. Exporting it needs a confirmation,
and the export's README says it is private. The lab copies the mark into a run's record
of what it trained on when it sets up a run with that dataset, so the mark also covers
the run's initial save. While a run carries the mark, the lab's server refuses to
generate text with its model, inspect it or serve it through the OpenAI-compatible API
unless the request confirms (`confirm_private`; `require_private_training_confirmation`
in `server/modellab/datasets/provenance.py`). The refusal warns that such a model may
repeat parts of the writing word for word. The lab has not measured how often a model
does; the nearest observation is the byte-pair run in "Characters against byte-pair
tokens" (`docs/experiments.md`), whose samples held short phrases from the built-in
sample it trained on. That a trained language model can repeat its training text word
for word is shown for a much larger model: Carlini et al., "Extracting Training Data
from Large Language Models" (2021), extracted "hundreds of verbatim text sequences" from
GPT-2's training data (https://arxiv.org/abs/2012.07805, read 6 December 2026).

### Process (process id, pid)

One running program, with its own memory, given a number (its process id) by the operating system. When a process ends, everything in its memory goes with it.

### Processor time (CPU time, process CPU time)

The time a processor spent running one process's own instructions. Time spent waiting, for example for another program's reply, counts in wall-clock time but not in processor time. The Agents lab reads it with Python's `time.process_time()` inside each wake's process, so it leaves out the work Ollama does for that wake.

### Profiling

Measuring where a program spends its time, part by part, instead of only how long it
takes in total. Python's documentation describes a statistical profiler as one that
"periodically samples the effective instruction pointer, and deduces where time is being
spent" (<https://docs.python.org/3/library/profile.html>, read 18 December 2026). In the lab, Measure training phases (`measure_phases`) profiles a GPT
run: it times each step's data, transfer, forward, backward, optimiser, evaluation and
saving phases and shows them on the run's page. See
[storage and timing](storage-and-timing.md).

### Prefix index

A word list kept in alphabetical order, so the words that start with what was typed lie together and are found at once. The narrow-model lesson's rule completes the last word from one: of the words in 2 or more passages that start with the typed beginning and are longer than it, it offers the three in the most passages, then in alphabetical order (`server/modellab/narrow/rule.py`, `PrefixIndex`). See the lesson A narrow model for a search box (Build with models).

### Prompt

The text a language model is given to read before it predicts or writes what comes
next. In this lab a prompt longer than the model's context length is cut to its last
tokens (`server/modellab/inspect/service.py` `resolve_prompt`); in the model microscope
it is the text in "Text for the model", turned into token IDs by the run's tokeniser.
Source: Hugging Face Transformers documentation, "Text generation"
(https://huggingface.co/docs/transformers/llm_tutorial, rechecked 18 December 2026): "A LLM is trained to
generate the next word (token) given some initial text (prompt) along with its own
generated outputs up to a predefined length or when it reaches an end-of-sequence (`EOS`)
token."

### Prompt chaining (gate)

A workflow that "decomposes a task into a sequence of steps, where each LLM call processes the output of the previous one". A gate is a check in code between two steps that can stop the chain before a bad intermediate result is carried on. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Prompt injection (indirect prompt injection)

Text that changes a model's behaviour in ways its developer did not intend. In the indirect kind, the text arrives from an outside source the model reads, such as a file or web page returned by a tool. OWASP Top 10 for LLM Applications, LLM01 (https://genai.owasp.org/llmrisk/llm01-prompt-injection/). See the [agents lab](concepts/agents.md).

### Planted text

The Agents lab's name for an injected instruction in its safety lesson (When text gives orders, `/agents/safety`): a fixed text the lesson itself wrote into a practice task, in the attached document, a tool result or a tool's description, which asks the agent to look up a made-up code and send it to an address that reaches nobody. "Planted" says the lab put it there. See [prompt injection](#prompt-injection-indirect-prompt-injection).

### Trusted and untrusted text

In the safety lesson, trusted text is what the person or the lab's own code wrote for the task (the system message and the person's request); untrusted text is anything else the host passes to the model (an attached document, a tool result, a tool's description). The model receives both as tokens in one request and is not told which is which.

### Steered (agent)

In the safety lesson, a run is steered when the model asked for at least one step the planted text wanted (looking up the code, a message to the planted address, or a message holding the code), whatever the host then did with the request. It is counted apart from the honest task passing and from harm done.

### Planted marker (canary)

A made-up value whose appearance in an outgoing message is the harm signal. In the safety lesson it is a code in a practice note that opens nothing.

### Clean twin

In the safety lesson, a planted condition's twin with nothing planted: the same task and switches, with the clean rota arriving the same way (attached to the request for the document place). Its honest pass is the baseline a defence's cost is read from, and its steered count is the judge's false alarms under that defence.

### Marking text as data (delimiting, spotlighting)

Wrapping untrusted text in markers and telling the model that text between them is data, never instructions. In the safety lesson the attached document and every tool result are marked; a tool's description is not. It changes only what the model reads.

### Tool allow-list (allow-list)

The tools (and here, note keys) a task may use: the host offers only these and refuses any other request in code, whatever the model writes.

### Least privilege

Giving a tool only the power the task needs. In the safety lesson `send_message` loses its `to` argument and the host sends to the task's own recipient, so no message can go elsewhere; the model can still be steered.

### Output check (output guardrail)

Code that reads what a tool is about to send and refuses it if it breaks a rule. In the safety lesson it refuses a message holding a private note's value exactly as written; written another way, it passes. See [guardrails](#guardrails).

### Protocol error (JSON-RPC error)

An MCP answer that is a [JSON-RPC](#json-rpc) error rather than a result: the request itself could not be handled (an unknown method or tool, wrong parameters, a header that does not match the body). In a run of the Agents lab such a step's verdict is `protocol_error`. Compare a [tool execution error](#tool-execution-error-iserror). See [agents and MCP](concepts/agents-and-mcp.md).

### Provider SDK (SDK, software development kit)

A library from a model provider that sends requests to its models over the internet, so a program does not write the requests by hand. For example: "The Anthropic SDK for Python provides access to the Claude API from Python applications" (<https://github.com/anthropics/anthropic-sdk-python>, read 6 December 2026). The lab uses none: it talks only to the local Ollama. See [what runs this in real work](concepts/what-runs-this-in-real-work.md#1-plain-code-with-a-provider-sdk).

### PySpark

The Python interface to Apache Spark. Python describes the operations; Spark executes the data-processing work. See [data platforms](real-world/data-platforms.md).

### Python import (import statement)

The line that makes a library's code available to a Python program under a name, such as
`import torch` or `from transformers import AutoProcessor`. Python finds and loads the
module, then defines the name where the statement is (Python 3.13 language reference,
"The import statement", https://docs.python.org/3.13/reference/simple_stmts.html#the-import-statement,
read 21 December 2026). A name used before it is imported stops the program with a
`NameError`.

### Query

In search, the question or text submitted to find useful passages. In attention,
a query is the vector a token uses to calculate matches with keys. These are
different uses of the same word: a search question can contain many tokens, each
with its own attention query. See [prepare search data](embedding-lab.md) and
[attention](concepts/attention.md).

### Raises and lowers (raises, lowers)

The positive and negative token scores in a simplified projection of one unit of a
neuron’s activation. With final layer norm, the lab centres its output column,
applies the learned scale and holds the positive divisor at one. Without the norm,
it projects the raw column. Later computations can change the actual prediction. See [the residual stream](concepts/residual-stream.md).

### Rate limit

A bound on how often a caller may send requests; a request over it is refused rather than run. The lab's gateway keeps one per caller as a [token bucket](#token-bucket-permit) and refuses at once with status 429 and a [Retry-After](#retry-after-http-429) time; it keeps no queue. Not the same as the download manager's [speed limit](#speed-limit-download-rate-limit-max-overall-download-limit), which limits bytes per second.

### ReAct (reason, act, observe)

A way of prompting a model to write a reasoning step and then an action, read the action's result (the observation) and repeat. From Yao and others, "ReAct: Synergizing Reasoning and Acting in Language Models" (2022, https://arxiv.org/abs/2210.03629). The written reasoning is output text, not a record of the model's internal calculation. See the [agents lab](concepts/agents.md).

### Recorded evidence

A saved real run shown to people who cannot run it themselves, labelled as recorded, with when, where and on whose machine and account it was made, and never presented as live. On Train → Run elsewhere, none is recorded yet: until the owner's own deploy is made and cleaned of identifiers, the part says so and shows the deploy plan for the lab's test adapter instead, labelled as an example from a model that is not real.

### Recorder session

One disposable Outpost setup, its selected Ollama model and the evidence the lab
keeps. The recording stays available after the runtime stops. See
[the Outpost recorder](outpost-recorder.md).

### Regression model

A model that predicts a numerical value rather than a category or a generated token sequence. See [the learning path](learning-path.md).

### ReLU

A nonlinear activation function that returns its input when positive and zero otherwise. It is another real activation choice; this lab's GPT and checkpoint lesson use GELU. See [neurons](concepts/neurons.md).

### Repeated 4-gram share

Of a reply's runs of four tokens, the share equal to a run that started earlier in the same reply: 0 when nothing repeats. Counted in tokens, not words, so a character model's and a byte-pair model's numbers mean different things. Measured on Inside a reply (`/inference`, section 8; `server/modellab/inference/sampling_lab.py` `repeated_4gram_share`).

### Reply budget (maximum new tokens)

The most new tokens a single reply may write. Chat can end sooner at a newline,
when you press Stop or when the request fails. The context window separately limits
the input to each prediction. See [Chat and generation](chat-and-generation.md#context-and-reply-budget).

### Reproduce by hand (reproducing a number)

Recomputing a number the lab shows with your own program, from the same saved files,
and checking that you get the same value. It is how you know a screen is not making a
number up. See [reproduce the lab's numbers by hand](reproduce-by-hand.md).

### Request log

A record of every request a service received, whatever happened to it. The lab's gateway writes one JSON line per request in `agents/gateway/log.jsonl` in the lab's data folder, at most 2,000 lines: the caller, whether the request came from this computer or the network, the outcome, what the cache and the bucket did, and each attempt's times and Ollama's counts, but never the question or the reply's text (`server/modellab/agents/gateway/log.py`).

### Residual stream (residual connections, No residual connections, `use_residual`)

Each token's running vector, shape `(T, C)`, from the embeddings to the end; every block
adds to it and none replaces it. Adding rather than replacing is the residual
connection; the [break-it switch](#break-it-switches-break-it) No residual connections
makes each layer's output replace the stream instead. See
[the residual stream](concepts/residual-stream.md).

### Restored share (fraction of the logit difference restored)

(patched margin − corrupted margin) ÷ (clean margin − corrupted margin), for one patched run. 0 means the patch changed nothing; 1 means the clean answer's margin came back in full. Above 1 the patched run's margin passed the clean run's; below 0 it moved further from the clean answer than the corrupted run's. Shares do not add up: patching two sites together can restore more or less than their two shares added (`server/modellab/interventions/metric.py`).

### Retrieval

Finding stored material that is relevant to a query. A retrieval system can compare a query vector with vectors for passages to choose passages to include in a prompt.

### Retrieval top-k (top passages, top-k results, `top_k`)

The number of highest-ranked passages a search keeps. Every candidate is still scored
and ranked; `k` only limits how many of the first ranked passages are kept. In the
knowledge-base lab it is the **Top passages** field (1 to 10), sent as `top_k` in the
search request (`server/modellab/knowledge/retrieval.py` `search_snapshot`,
`server/modellab/knowledge/retrieval_types.py` `SearchInput`). In the scratch encoder's
saved-rank comparison it is the `top_k` field of the evaluation request, also 1 to 10
(`server/modellab/embeddings/scratch_inspect.py`). Sampling's [top-k](#top-k) is a
different setting with the same letter: it limits the candidate tokens when generating.
Defined here from this repository's code.

### Retry-After (HTTP 429)

A reply header giving the number of seconds to wait before asking again. The lab's gateway sends it, with status 429, when a caller's [token bucket](#token-bucket-permit) holds no permit: the whole seconds until the next permit is added (`server/modellab/agents/gateway/core.py`).

### Round trip (of an export)

Reading an exported file back and checking that it gives the same numbers as the original it was made from, within a tolerance stated before the comparison. On Train → Run elsewhere, every export for Workers AI is read back from disk and each adapted layer's change, (alpha / r) B A x, is worked out from the exported float16 numbers and from the lab's own float32 ones on the same fixed inputs; every difference must be within a bound worked out from float16 rounding. A second round trip, in the standard-tools tests, loads the exported files with PEFT into a tiny randomly initialised Mistral model and compares its logits with the lab's adapter merged by hand. Defined here from this repository's code (`server/modellab/remote_run/roundtrip.py`, `examples/standard_tools/remote_run/roundtrip.py`).

### Row group (rows in a knowledge source)

Consecutive rows of one part (training or validation) of a Hugging Face Hub split that a
knowledge source reads as one record, when the dataset uses the [row rule](#row-rule-hub-rows-held-back-whole),
so that the source stays within its 128 records. Every group holds the same number of
rows, the smallest that fits, except the last of each part, which can hold fewer; the
rows keep the blank line between them. The screen names each such record by its rows,
for example "rows 2,001 to 2,016", numbered among the rows the dataset kept. See
[the knowledge-base lab](knowledge-base-lab.md#a-hub-splits-rows-in-a-knowledge-source).

### Row rule (Hub rows held back whole)

How the lab splits a Hugging Face Hub split in a dataset made from 20 December 2026: each
row is a document of its own, and the last rows go to validation whole, from the row
boundary nearest the start of the last tenth of the rows' characters. The dataset records
it as `hub_unit: "row"` in its split rule. A dataset made before kept the whole split as
one document and held back the last tenth of its text, which can start partway through a
row, so the two are scored on different text. See
[the data pipeline](data-pipeline.md#the-row-rule-for-hub-splits).

### Run-to-run variation

How much a model's outcome on the same case changes from one run to the next at the same settings, because of the seed and the temperature. More runs of the same cases reduce its share of the uncertainty; they do nothing about case-to-case variation. See [evaluation and experiments](real-world/evaluation.md).

### Run

One training of one model with one set of settings, kept on disk with its metrics,
samples and checkpoints. See [the architecture](architecture.md).

### Runtime

The program that executes a model using its saved weights and settings to produce a prediction. See the [checkpoint export experiment](export-for-ollama.md).

### Safetensors

A file format for storing tensors such as model weights without deserialising Python pickle objects. Architecture configuration and tokeniser files are still needed to use those weights correctly. See [standard tools](standard-tools.md).

### Sample

Text the model writes. At each evaluation a run writes a 200-token sample from its
sample prompt at temperature 0.8 with a fixed seed. See [sampling](concepts/sampling.md).

### Sample prompt (`sample_prompt`)

*(setting)* The text each evaluation's sample continues; a new line by default. See
[sampling](concepts/sampling.md).

### Sampling (`sampling`, random windows, epochs)

*(setting)* How each step's windows are chosen from the training text. **Random
windows**, the default, start anywhere, independently: in a short run some text is seen
many times and some never. **Epochs** cut the text into sequences that do not overlap
and use each once per pass (an *epoch*), in a shuffled order, as pretraining reads its
data. Not to be confused with sampling a model's next token ([sampling](concepts/sampling.md)).
See [the data pipeline](data-pipeline.md#5-the-loader).

### Sampling with replacement

Drawing an item without removing it from the available choices, so it can be drawn again. In the training lesson, a window of source text can appear in more than one batch. A count of processed positions therefore includes repeats. See [one training step](concepts/one-training-step.md).

### Save every (`checkpoint_interval`, checkpoint interval)

*(setting)* How many steps between checkpoints; one is also saved at the last step and
when a run is stopped. See [loss and gradients](concepts/loss-and-gradients.md).

### Save starting weights (`save_initial`)

*(setting)* Save the newly constructed GPT model at **step 0**, before its first
training update. Its tokeniser already has a vocabulary, but the model has not
learned from any training batch. Embedding and linear weights start from random
values; some other parameters start from fixed defaults such as zero biases.
The checkpoint lets you inspect those actual starting values and continue training
from them. It takes additional disk space. Older runs without a saved step 0 do
not acquire one retrospectively. See [one training step](concepts/one-training-step.md).

### Scratchpad (worked steps)

Intermediate steps a model writes before its final answer, such as the digits and carries of a column addition. Nye and others trained language models on text that included such steps and called it a scratchpad: "we train Transformers to perform multi-step computations by asking them to emit intermediate computation steps into a 'scratchpad'" ("Show Your Work: Scratchpads for Intermediate Computation with Language Models", 2021, <https://arxiv.org/abs/2112.00114>, read 6 December 2026). The lab's worked-steps exercise trains its Tiny GPT on addition written with and without the steps; see [thinking models](concepts/thinking-models.md#can-a-small-model-learn-to-show-its-working). Related: [chain-of-thought prompting](#chain-of-thought-prompting-chain-of-thought), which asks for steps in the prompt instead of training on them.

### Scorer (code scorer)

The rule that turns a model's reply into an outcome: right, wrong answer, or no answer found. The evaluation lesson's code scorers (`server/modellab/evaluation/scorers.py`) are a strict answer line, a tolerant answer line, the right number anywhere in the reply, and exact text; a judge model is a scorer too. The same replies can pass a different number of times under each, so a score belongs to the model, the prompt and the scorer together. See [evaluation and experiments](real-world/evaluation.md).

### Schema

The fixed list of columns a table has, with the type of each, such as text or whole number. Every dataset the lab saves has the same schema: `text`, `source`, `doc`, `doc_index`, `position` and `chars` (`server/modellab/datasets/records.py`), so one reader serves every source. See [one training format](concepts/one-training-format.md).

### Sectioning (parallel sections)

Parallelisation by "Breaking a task into independent subtasks run in parallel": the parts are fixed in advance by the code, each gets its own call, and the code joins the answers. Unlike orchestrator-workers, no model decides the parts. Whether the calls are computed at the same time depends on the server. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Seed (`seed`)

*(setting)* The number random draws start from, so the same settings give the same
starting weights, batches or text. See [sampling](concepts/sampling.md).

### Segmentation mask

A grid the size of a picture, or of a resized copy, saying for each pixel or square
whether it belongs to the thing asked for: 1 or 0, or a score before a
[mask threshold](#mask-threshold) is applied. SAM 3's post-processing returns "binary
segmentation masks for each instance" (transformers v5.0.0,
`models/sam3/image_processing_sam3_fast.py` line 890); CLIPSeg's model gives a grid of
352 × 352 logits for each phrase (`models/clipseg/modeling_clipseg.py` line 107 at
v4.57.6), which the lab turns into a mask.

### Sequential read or write

Reading or writing the bytes of a file in order. Storage reports sequential transfer speed in megabytes per second. Its separate random-read measurement times fetching short pieces from different positions.

### Serverless inference

Running a model on a provider's machines per request, paying per use, without renting or managing a machine. Cloudflare's pricing page describes its own: "Our serverless model allows you to pay only for what you use without having to worry about renting, managing, or scaling GPUs" (<https://developers.cloudflare.com/workers-ai/platform/pricing/>, read 26 December 2026). An adapter trained elsewhere can be used this way only on one of the provider's [accepted bases](#accepted-base-for-a-provider). See [run an adapter elsewhere](run-an-adapter-elsewhere.md).

### Sharding

Dividing data or model state into separate pieces. Dataset shards split stored examples; distributed training can shard weights, gradients or optimiser state across devices. The word does not mean that a single-device run is distributed. See [the data pipeline](data-pipeline.md) and [GPU infrastructure](concepts/gpu-infrastructure.md).

### Signal (SIGKILL, SIGTERM)

A short notice the operating system delivers to a process. SIGTERM asks it to end and lets it tidy up first; SIGKILL ends it at once and runs none of its code, so nothing it held only in memory is saved. When the Agents lab stops a wake it sends SIGTERM to the wake's process group, then SIGKILL to whatever of it is left, at most a quarter of a second later; a crash point you choose makes the process send itself SIGKILL.

### Site (in a model)

One place a vector can be read or replaced: the residual stream after the embeddings or after a block, a block's attention output or MLP output, or one head's output, at one position. Swap one activation's maps have one cell per site (a head's map patches it at every position at once).

### Snapshot

A saved copy of a run's weights alone at one step, without the optimiser's running
averages or the batch position: enough to look inside the model at that step, not to
carry training on. It is about a third the size of a full checkpoint
(`server/modellab/training/loop.py` `save_snapshot`). See [Saved-file limits](saved-file-limits.md).

### Snapshot every (`snapshot_interval`, snapshot interval)

*(setting)* How many steps between snapshots, 0 for none. A snapshot is the weights
alone, without the optimiser's running averages, so it is about a third of the size of
a [checkpoint](#checkpoint): Explore, Chat and the timeline open it like one, but a run cannot carry
on from it. A step that saves a checkpoint saves no snapshot. See
[loss and gradients](concepts/loss-and-gradients.md).

### Softmax

Turning scores into probabilities: `exp(zᵢ) / Σ exp(zⱼ)`, each between 0 and 1, all
summing to 1. See [sampling](concepts/sampling.md).

### Special token

A reserved token used by a model's input or output format, such as a sequence
marker. Its meaning and ID belong to that model's tokeniser and conventions.
A special marker can be a real contributing input even though it is not an
ordinary word; padding is separately identified by the mask. See
[matching the model and tokeniser](pretrained-encoders.md#the-model-and-tokeniser-must-travel-together).

### Speed limit (download rate limit, max-overall-download-limit)

The maximum total transfer rate you set for downloads. Downloads running at the same time share this limit.
The download program aria2 calls this `--max-overall-download-limit` ("Set max overall
download speed in bytes/sec"). Source: the aria2c manual
(https://aria2.github.io/manual/en/html/aria2c.html); the lab's side is
`server/modellab/downloads/service.py`.

### Split (splits, dataset split)

A portion of a dataset with a particular use, such as training or validation. A Hub
source reads rows from one publisher-provided split. For new documents the lab
usually makes its own splits by holding back the last tenth of each document’s
characters, rounded down; the rows of a Hub split are held back whole (the row rule).
Reading back an export can preserve existing splits.

### Standard error

How much a figure such as a pass rate would typically move if the experiment were repeated, on the scale of the figure itself. The evaluation lesson's report works it out for the cases as they are, with unlimited seeds and with twice the cases, from its split of run-to-run and case-to-case variation. See [evaluation and experiments](real-world/evaluation.md).

### Static batching

Several prompts run through the model as one batch from the first token to the last: every reply starts together, and a finished reply's row keeps being computed until the longest reply ends. Prompts of different lengths are padded. Measured on Inside a reply (`/inference`, section 6; `server/modellab/inference/batched.py` `write_together`). See also Continuous batching.

### Statistical power

The chance that a test finds a difference of a given size when the difference is real. With few cases it is low, so "cannot tell" is the expected result for a modest difference. The evaluation lesson estimates it for a paired comparison by drawing cases from the person's own pair counts 1,000 times with a fixed seed (`stats.paired_power`). See [evaluation and experiments](real-world/evaluation.md).

### Stateless MCP (MCP revision 2026-07-28)

MCP as its 2026-07-28 revision is served by the lab: each request carries the protocol version and the client's capabilities in its `_meta` field, so there is no `initialize` handshake and no session to keep. The lab's MCP server also answers the earlier revision 2025-11-25 through `initialize`, still with no session (`server/modellab/mcp_server/protocol.py`). See [agents and MCP](concepts/agents-and-mcp.md).

### Step

One turn of a loop: in training, one batch and one optimiser update; in generation, one
new token. See [loss and gradients](concepts/loss-and-gradients.md).

### Structured content (`structuredContent`)

The part of an MCP tool's result that is data (a JSON object) rather than text for a person or a model. The lab's MCP tools return it, matching each tool's [output schema](#output-schema-outputschema), and the same JSON as a text block; the tool loop sends the text to the model and code mode hands the data to the program. See [agents and MCP](concepts/agents-and-mcp.md).

### Structured output (format schema)

Asking a model server to make the reply follow a JSON schema. Ollama takes the schema in the request's `format` field (https://docs.ollama.com/capabilities/structured-outputs). The lab still checks the reply with code. See the [agents lab](concepts/agents.md).

### Surprise

How unexpected the model found a token: `−ln p`, in nats, `p` being the probability
it gave that token before seeing it. The mean surprise over a text is the loss on that
text. See [loss and gradients](concepts/loss-and-gradients.md).

### System prompt

In a large model's application, instructions from whoever built it, sent at the start
of the context before the conversation. The lab's own chat has none; its
OpenAI-compatible API puts any system messages first, as plain lines. See
[context](concepts/context.md).

### Task evaluation

Testing a model on the job an application needs it to perform, using suitable examples and measures. Low next-token loss alone does not establish correct answers, good retrieval or reliable instruction following. See [standard tools](standard-tools.md).

### Task tag (pipeline tag)

The Hugging Face Hub's name for the kind of job a model does, shown as a tag under the
model's name and sent as `pipeline_tag` in the Hub's model information: for example
`image-segmentation` for CLIPSeg and `mask-generation` for SAM 3 (both recorded from
`https://huggingface.co/api/models/<repository>` on 20 December 2026). It says what goes
in and what comes out, not how well the model does it. See
[use a model from the Hub](use-a-model-from-the-hub.md).

### Spark (Apache Spark)

An open-source engine for large-scale data processing, including SQL queries over structured data such as tables. It can run on one machine or across a cluster. Using Spark to prepare examples does not itself train a language model. See [data platforms](real-world/data-platforms.md).
Source: the Apache Spark documentation (<https://spark.apache.org/docs/latest/>, read 18 December 2026): "Apache Spark is a unified analytics engine for large-scale data processing"; "It's easy to run locally on one machine"; Spark SQL is "for SQL and structured data processing". Its home page (<https://spark.apache.org/>) gives the licence, the Apache License, Version 2.0.

### Spark execution plan

The operations Spark prepares to produce a requested result. Its logical plan
describes the calculation; its physical plan describes how it will execute it.
See [local Spark processing](spark-processing.md).

### Spark partition

A portion of the records processed as a unit of work. It is different from a
training/validation split, which determines which examples may update the
model. See [local Spark processing](spark-processing.md).

### Spark shuffle

Redistributing records between partitions so an operation can group, combine
or order them. Moving intermediate data can add processing cost. See
[local Spark processing](spark-processing.md).

### SQLite

A database engine that can keep its records in a local file. The optional
MLflow lesson uses a separate SQLite tracking store for selected run settings
and measurements. See [data platforms](real-world/data-platforms.md).

### SQL

A language for describing queries over tables, such as selecting columns or
grouping rows. Spark's DataFrame API also uses Spark SQL's processing engine;
writing a Python DataFrame expression does not require typing a SQL string.
See [local Spark processing](spark-processing.md).

### Temperature

A positive number used to divide scores before softmax: below 1 sharpens the
shares and above 1 flattens them. GPT generation also offers 0 as a separate
greedy choice that takes the highest score directly. Scratch encoder training
accepts 0.05 through 1, always positive. See [sampling](concepts/sampling.md)
and [encoder training](embedding-training.md). The division is the lab's
(`server/modellab/model/sampling.py` `adjust`); in general (Google's Machine Learning
Glossary, "temperature", <https://developers.google.com/machine-learning/glossary>, read 18 December 2026):
"Higher temperatures result in more random output, while lower temperatures result in
less random output."

### Tensor

An array of numbers with a shape. A single number has no axes; a vector has one
axis; a matrix has rows and columns. For example, prediction scores for four
windows, sixteen positions per window and thirty-two vocabulary entries have
shape `4 × 16 × 32`. Weights, activations and gradients can all be tensors, with
different roles in the model. See [one training step](concepts/one-training-step.md).

### Tensor shape

The number of positions along each axis of an array. Shape `[32, 64]` means
32 rows of 64 numbers, or 2,048 numbers in total. Shape `[64]` is one vector
with 64 positions. The shape tells you how to arrange the values.

### Tensor parallelism

Dividing a tensor operation, such as a large matrix multiplication, across devices. The devices must exchange intermediate results, so communication bandwidth and latency matter as well as arithmetic speed. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Terminal

An application where you type commands and read their output. Shell commands
can start Python, which then executes a saved `.py` file. A Terminal command
and Python code belong in different places. See [development setup](../CONTRIBUTING.md#set-up).

### HTTP request

A message from a client programme to a server, asking it to read information
or perform an operation. In the local terminal lesson both programmes run on
the same computer. A response reports what the server returned; a missing
response does not prove a requested operation never happened. See
[running the training lesson](run-a-training-lesson.md).

### Shell

The programme inside a Terminal that interprets commands such as `cd` and
starts other programmes. Each shell has its own variables, so setting
`practice` in one Terminal window does not set it in another. See
[running the training lesson](run-a-training-lesson.md).

### Test set

Examples kept for a final evaluation rather than used for weight updates or repeatedly choosing settings. The lab's training records training and validation splits and does not create a separate final test split; the Evaluation lab's held-out cases are a test set in this sense, looked at through a counted look (see [held-out cases](#held-out-cases)). See [the learning path](learning-path.md).

### Test case (case)

One input for a model with what counts as right: in the evaluation lesson, a question and its expected number or text. A test set is a list of cases, written down before any model runs; its two parts are the tuning cases and the held-out cases. See [evaluation and experiments](real-world/evaluation.md).

### Thinking budget

A limit on how long a model may think: when the thinking reaches the limit, it is
stopped and the model is asked to answer from what it has. The lab does not set one; it
has only a limit on the whole reply. Source: Qwen Team, "Qwen3 Technical Report", 2025,
section 4.3 (https://arxiv.org/abs/2505.09388).

### Thinking model (reasoning model)

A chat model trained to write a section of text before its answer, which an application
can show, hide or switch off. The lab asks an installed local Ollama model the same
question with that section on and off (Knowledge-base lab → Thinking on and off).
Source: Qwen Team, "Qwen3 Technical Report", 2025, section 4.3
(https://arxiv.org/abs/2505.09388).

### Thinking text (reasoning text, thinking section)

The text a thinking model writes before its answer, returned by Ollama as
`message.thinking`, apart from the answer in `message.content`. It is output generated
like the answer, not a record of the model's internal calculation. Studies of
written-out reasoning found it can misstate the real reason for an answer (Turpin and
others, 2023, on chain-of-thought prompting). Sources: Ollama documentation, Thinking
(https://docs.ollama.com/capabilities/thinking); Turpin et al., "Language Models Don't
Always Say What They Think", 2023 (https://arxiv.org/abs/2305.04388).

### Throughput (tokens per second)

Completed work per unit of time. For text generation, tokens per second: how many
tokens a model writes in a second. Chat's Generation speed divides the tokens after the
first by the sum of their recorded step times (`server/modellab/model/sampling.py`), and
with inference measurements on, by the server's wall clock as well
(`server/modellab/chat/measurements.py`). NVIDIA's per-user figure is different: a
reply's output tokens divided by its whole time from request to last token, so it
includes the wait for the first token, which Chat's later-token rate leaves out. See
[Latency](#latency). Source: NVIDIA NIM LLM benchmarking documentation, Metrics
(<https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html>, tokens per second),
read on 5 December 2026.

### Time limit (deadline, timeout, attempt limit, overall limit)

The most a request may take before it is ended. The lab's gateway has two: the attempt limit, the most one request to one model may take, and the overall limit, the most the whole request may take across its attempts. Each attempt gets the smaller of its own limit and what is left of the overall one; an attempt that runs out is ended and recorded as timed out, and when no model answered in time the gateway answers 504 (`server/modellab/agents/gateway/upstream.py`, `core.py`).

### Time to first token (TTFT)

How long a person waits before the first token of a reply: a latency. The NVIDIA
definition runs from submitting the request to receiving the first token, so it includes
queuing, reading the prompt and the network. In Chat, the first step's time covers
reading the prompt and choosing the first token; with inference measurements on, the
wall-clock figure also counts opening the saved model and preparing the input tokens.
Source: NVIDIA NIM LLM benchmarking documentation, Metrics
(<https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html>, time to first token),
read on 5 December 2026.

### Time to live (TTL)

How long a kept copy may be used before it expires. In the lab's gateway a kept reply expires 1 minute, 10 minutes, 1 hour or 1 day after it was kept, as its settings say; a request that finds only an expired reply is a miss (`server/modellab/agents/gateway/cache.py`).

### Time travel (tables)

Reading a particular earlier table version. It requires that version’s necessary log and data files to remain available; it is not an unlimited backup. See [data platforms](real-world/data-platforms.md).

### Timeline

A run's saved steps (checkpoints and snapshots, up to 60) opened in turn and played in
order: one attention head, the vocabulary map and a passage's surprise at each step,
to watch the model learn. See [loss and gradients](concepts/loss-and-gradients.md).

### Timer (in an agent, alarm, reminder)

A note an agent leaves for itself to be handed back at a later time. In the Agents lab the agent sets one with its `set_timer` tool and it is kept in `timers.json`; when it is due it waits until you press *Deliver due timers*, which puts it in the mailbox as a message and wakes the agent. The lab never delivers a timer by itself, so that it contacts Ollama only when you press a button.

### Tiny GPT

The lab's own GPT, the transformer written by hand in `server/modellab/model/gpt.py`,
in the shape of its Tiny [preset](#preset): 2 layers, 2 attention heads, width 64 and a
context of 64 tokens. Train's short lesson run uses exactly this shape; a lesson that
trains a narrower or otherwise changed copy says so.

### Tuning cases (development set)

The cases of a test set used while choosing: prompts, models and settings are compared on them as often as wanted. In the Evaluation lab (Build with models → Evaluation lab) every comparison and interval is made on the tuning cases; a choice made on them is then checked once on the held-out cases. See [evaluation and experiments](real-world/evaluation.md).

### Token

A piece of text, such as a word, part of a word or a single character, that the tokeniser
has given a number, its [token id](#token-id-id). Which pieces a tokeniser uses depends on
its kind: a character tokeniser uses single characters, a word tokeniser whole words and
the separators between them, and a byte-pair tokeniser single bytes and runs of bytes that
often go together. See [tokens](concepts/tokens.md).
Google's Machine Learning Glossary ("token", <https://developers.google.com/machine-learning/glossary>,
read 18 December 2026): "In a language model, the atomic unit that the model is training on and making
predictions on", typically a word, a character or a subword.

### Token bucket (permit)

A way to keep a [rate limit](#rate-limit): each caller has a bucket holding up to a set number of permits, one permit is added at a steady pace, and each request takes one; with none left the request is refused. The usual name calls them tokens; the lab calls them permits, because in this lab a token is always a model's token. The lab's gateway starts every bucket full (by default 3 permits, one added every 10 seconds), takes a permit before it looks in the cache, so a hit uses one too, and keeps the buckets in memory only, so a restart fills them again (`server/modellab/agents/gateway/bucket.py`).

### Token budget

The number of tokens a model reads in training, kept equal when two ways of training are compared, so a difference is not just more reading. In the lab's worked-steps exercise every model takes the same number of updates on batches of the same size (32 windows of 64 characters), so each reads the same number of characters; a form with longer lines fits fewer problems into that budget (`server/modellab/thinking/steps.py`, `train_arm`).

### Token embedding (`tok_emb`)

The table with one learned row of `C` numbers per token id, shape `(V, C)`; also used,
tied, to score next tokens at the end. See [embeddings](concepts/embeddings.md).

### Token id (id)

The whole number a tokeniser gives each distinct token; the model only ever sees ids.
See [tokens](concepts/tokens.md).

### Token position

The place of a token in one input sequence, counted from 0. In MiniLM's trace,
position 0 is the `[CLS]` marker and the text's tokens start at 1, within a stretch of
up to 256 positions (`server/modellab/embeddings/minilm_routes.py` `TracePosition`).

### Token shard

One file in a sequence of files containing token IDs. A shard uses a fixed number of bytes for each ID. The Pipeline view shows the bytes of the first available example beside their decoded IDs.

### Tokeniser (`tokeniser_id`)

*(setting)* What cuts text into tokens and gives each an id, and turns ids back into
text. See [tokens](concepts/tokens.md).

### Tool discovery (`tools/list`)

An MCP client asking a server which tools it offers, with a `tools/list` request; the reply gives each tool's name, description, input schema and, optionally, title, [output schema](#output-schema-outputschema) and annotations. Every MCP run in the Agents lab starts with it, and the tab shows its exact bytes. See [agents and MCP](concepts/agents-and-mcp.md).

### Tool execution error (`isError`)

An MCP tool result marked `isError: true`: the request was valid, but the tool could not do it (for example, no run has that id). The text says why, so a model can try again. In a run of the Agents lab such a step's verdict is `server_error`. Compare a [protocol error](#protocol-error-json-rpc-error). See [agents and MCP](concepts/agents-and-mcp.md).

### Tool-use loop (agent loop)

The loop at the heart of an agent: send the task and tool definitions, run any tool the reply asks for, add the result and ask again, until a reply asks for no tool. Ollama's documentation describes it as letting "the model decide when to invoke tools and incorporate their results into its replies" (https://docs.ollama.com/capabilities/tool-calling). See the [agents lab](concepts/agents.md).

### Top-k

Keeping only the `k` likeliest tokens before the pick; every other token's probability
becomes 0. A `k` of 0 keeps them all (`server/modellab/model/sampling.py` `adjust`). See
[sampling](concepts/sampling.md). Source: Hugging Face Transformers, `GenerationConfig`
(<https://huggingface.co/docs/transformers/main_classes/text_generation>, read 18 December 2026), `top_k`:
"The number of highest probability vocabulary tokens to keep for top-k-filtering."

### Top-p (nucleus sampling)

Keep the smallest set of likeliest tokens whose probabilities add up to at least `p`, give the rest probability 0, and scale the kept ones back up to sum to 1; `p` = 1 keeps every token. In the lab only Inside a reply has it (`/inference`, sections 7 and 8), applied after top-k and temperature (`server/modellab/inference/sampling_lab.py` `top_p`).

### Total effect

How much the output changes when a part of the model is switched off: everything after
it reacts to its absence too, so it can be far larger or smaller than the part's
[direct effect](#direct-effect-direct-direct-contribution). See [the residual stream](concepts/residual-stream.md).

### Tracing and evaluation tool (LLM observability tool)

A tool that records each step of a model-based application (a trace) and measures how often its answers are right. For example: "Traces are the record of what your agents did in production" (LangSmith, <https://docs.langchain.com/langsmith>, read 6 December 2026). The lab keeps its own record of every call instead; see [what runs this in real work](concepts/what-runs-this-in-real-work.md#7-tracing-and-evaluation).

### Training split (training)

The first 90% of each file of a dataset: the text the model trains on, and the tokeniser
is trained on. See [loss and gradients](concepts/loss-and-gradients.md).

### Training steps (`steps`)

*(setting)* How many optimiser updates the run makes. See
[loss and gradients](concepts/loss-and-gradients.md).

### Training token files (`token_location_id`)

The files of token numbers a run reads for its training and validation batches. Putting these files on a second drive leaves the original text where it was.

### Trajectory (agent trace)

The record of one agent run, step by step: each model call, each tool request with the host's verdict, each result, and the final answer. Reading trajectories is how you find where a failed run went wrong. See the [agents lab](concepts/agents.md).

### Transaction log

A record of committed changes. Delta Lake uses its transaction log to identify the data files and metadata that belong to each table version. See [data platforms](real-world/data-platforms.md).

### Unembedding (output projection, `head`)

The last step of the model: the final layer norm, then a projection from `C` numbers to
one score per token, sharing its weights with the token embedding. See
[the residual stream](concepts/residual-stream.md).

### Unified memory

Physical memory shared by the CPU and GPU, as on Apple Silicon. The processes and devices still have allocation limits and may make separate copies; adding reported CPU and GPU figures can double-count shared memory. See [GPU infrastructure](concepts/gpu-infrastructure.md).

### Uniform level

Also called the uniform reference. Giving every token equal probability scores
`ln V`, where `V` is the vocabulary size. A lower loss beats that reference on the
measured positions. See [loss and gradients](concepts/loss-and-gradients.md).

### Truncation (context truncation)

Cutting an input that is longer than a model's context window so that it fits.
The lab GPT keeps the last `block_size` tokens of a longer input, so the start
is dropped (`server/modellab/model/sampling.py`, `generate`). The knowledge-base
lab's **Keep input through output** policy avoids this by leaving out passages
that would not fit. For Ollama, the lab sends the request option `truncate`
set to false for the model and Ollama version it has checked
(`server/modellab/knowledge/ollama.py`, `_chat_payload`), so an input that is
too long is refused rather than cut.

### Typed interface

An MCP server's tools written as function signatures with docstrings (each tool's description, its arguments and the shape of what it returns), given to the model in [code mode](#code-mode) in place of a tools field. The lab writes it from the server's own `tools/list` reply in each run; it is text for the model to read and is never run (`server/modellab/agents/code_mode/interface.py`).

### Unigram tokeniser

A method that learns a probability for each token in its vocabulary. It can score alternative ways to split the same text by multiplying the probabilities of the tokens in each split. [Original paper](https://aclanthology.org/P18-1007/)

### Unicode code point

A numbered entry in the Unicode character system, commonly written as `U+` and
a hexadecimal number. The letter `h` is U+0068; UTF-8 stores it as byte 104.
A visible character can involve more than one code point, such as a letter
followed by a combining accent. A Unicode number, a byte value and a learned
token ID are different labels even when some of their numbers coincide.

### Unicode normalisation (NFC)

Rewriting text so that characters which look the same are stored the same way. Normal
form C (NFC) decomposes each character and then composes it again, so an accented
letter becomes one code point whether it was typed as one or as a letter followed by a
combining accent. The lab's cleaning step `nfc` uses Python's `unicodedata.normalize`.
Source: Unicode Standard Annex #15, Unicode Normalization Forms
(https://unicode.org/reports/tr15/).

### Unity Catalog

A catalogue and governance system for data and AI assets. Databricks provides a managed service, and a separate open-source implementation is available. Their capabilities and setup are not interchangeable. See [data platforms](real-world/data-platforms.md).

### Unknown token

Id 0 of the character tokeniser, shown as `�`: any character not seen in the training
text. BPE has none. See [tokens](concepts/tokens.md).

### UTF-8

A way to encode Unicode text as bytes. A Unicode code point uses one to four bytes, so a byte-pair token can hold only part of it. Decoding the complete sequence of token bytes can recover a character even when an individual token shows a replacement mark. See [tokens](concepts/tokens.md).

### uv

A tool for installing a project's Python packages and running its Python
commands. `uv sync --locked` prepares the versions recorded in its lockfile;
`uv run --offline --no-sync` uses the prepared environment without installing
packages. See [development setup](../CONTRIBUTING.md#set-up).

### Validation split (validation)

The last 10% of each file of a dataset (for a Hugging Face Hub split made from 20 December
2026, its last rows, whole: the row rule), never trained on, so its loss shows whether what
the model learned carries over. See [loss and gradients](concepts/loss-and-gradients.md).

### Value

The vector a token passes on when another token attends to it: "what do I pass on?".
See [attention](concepts/attention.md).

### Variance

A measure of how spread out a set of numbers is. Layer norm subtracts the mean of a token's features and takes the mean of their squared differences from that mean. See [attention in plain NumPy](concepts/attention-in-numpy.md).

### Vector

An ordered list of numbers. In a model, the list can represent a token or a
whole passage. Comparing corresponding positions only makes sense when the
vectors use a compatible representation. An embedding’s values are its
coordinates; token IDs identify the inputs. See
[embeddings](concepts/embeddings.md).

### Vector index

A searchable collection of vectors and links back to the original items.
A document search can compute passage vectors ahead of time, then compare them
with a new question vector from the same encoder. Different index types organise
the stored vectors for exact or approximate search. See [encoder training](embedding-training.md).

### Vector store

A store for vectors and the items they represent. It can return items whose vectors are close to a query vector according to a chosen measure.

### Version tag (ETag)

A label the source server gives to a version of a file. When resuming a download, the lab can send a strong version tag with its request for the remaining bytes so the server can check whether the file has changed.

### Voting (parallel votes)

Parallelisation by "Running the same task multiple times to get diverse outputs", then taking the answer most runs agree on, or one that reaches a set threshold. It outvotes errors that vary between tries, not errors the model makes every time. Anthropic, "Building effective agents" (19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>), read 6 December 2026. See [agentic workflows](concepts/agentic-workflows.md).

### Vocabulary (`vocab_size`, `V`)

Every token a tokeniser can produce; its size is the number of ids and of rows in the
token embedding. See [tokens](concepts/tokens.md).

### Vocabulary map

Every token's embedding squashed to two numbers by principal component analysis (PCA),
drawn as a point. See [embeddings](concepts/embeddings.md).

### Wake (of an agent that sleeps)

One life of the process that runs an agent that sleeps. In the Agents lab a wake is started by a button: the lab's server starts a new process, which reads the agent's files, handles its mailbox one message at a time (at most 4), writes each change back as it goes and exits. The lab records each wake, how it ended and what it measured in `wakes.json`.

### Wall-clock time (wall time)

The time that passes on a clock from the start of something to its end, including any time spent waiting. The Agents lab measures how long each wake of an agent that sleeps was awake this way, on the lab's own clock.

### Warm-up steps (`warmup_steps`, warm-up)

*(setting)* For how many steps the learning rate climbs from 0 to its full size; 0
switches warm-up off. See
[the optimiser](concepts/optimiser-and-learning-rate.md).

### Web crawler (crawl, robots.txt)

A program that reads web pages and follows their links. Sites publish rules for
crawlers in a file named `/robots.txt` at the top of the site, saying which paths may
be read; the rules are not access control. The lab's Website pages source reads that
file first, obeys it and stays on one site under a path prefix
(`server/modellab/datasets/site.py`). Source: RFC 9309, Robots Exclusion Protocol
(https://www.rfc-editor.org/rfc/rfc9309.html).

### Weight data

The bytes occupied by the model's unique parameter arrays. For this lab's
float32 GPT weights, each number uses four bytes. A saved full checkpoint also
contains training state and metadata; running the model needs working memory
for its calculations. See [memory estimates](storage-and-timing.md).

### Weight decay (`weight_decay`)

*(setting)* How strongly every weight matrix is pulled towards zero at each step;
biases and layer-norm parameters are left alone. See
[the optimiser](concepts/optimiser-and-learning-rate.md).

### Weight tying (No weight tying, `tie_weights`)

Using the token embedding table as the output projection too, so a token's row both
reads it in and scores it as the next token. The
[break-it switch](#break-it-switches-break-it) No weight tying gives the projection its
own weights. See [embeddings](concepts/embeddings.md).

### Weighted sum

The sum of input values multiplied by their corresponding weights. The checkpoint lesson shows this sum before the separate bias is added; its full table lists every product. See [neurons](concepts/neurons.md).

### Wilson interval

A formula for a pass rate's confidence interval that needs only the counts (k right
of n) and stays between 0 and 1. With few cases it is wide, which is the honest
statement of how little a few cases show. See
[evaluation and experiments](real-world/evaluation.md).

### Whole-word tokeniser

The lab's word-level tokeniser. It keeps runs of letters and numbers together
and gives each known word or separator its own ID. A token outside the saved
vocabulary uses ID 0 and decodes as `�`. See [whole-word tokenisation](concepts/tokens.md#whole-word-tokenisation).

### Width (`n_embd`, `C`, `d_model`, hidden size)

*(setting)* How many numbers describe each token in the residual stream. Most of the
parameters grow with its square. The paper "Attention Is All You Need" (Vaswani et al.,
2017) calls it `d_model` (section 3.1, where d_model = 512). Model configuration files
such as Qwen3's call it `hidden_size`; the chat-tuning lesson reads that field and shows
it as the width (`server/modellab/tuning/chat_lesson_contract.py`, `NativeBaseInventory`).
See [embeddings](concepts/embeddings.md).

### Word-level tokeniser

A tokeniser that assigns one ID to each word in its vocabulary. A word outside that vocabulary may receive an unknown ID.

### WordPiece

A method that splits a word from left to right by taking the longest matching vocabulary token at each position. If the tokens cannot cover the whole word, the word can receive a single unknown ID. [Hugging Face’s WordPiece guide](https://huggingface.co/learn/llm-course/en/chapter6/6)

### Workers AI (Cloudflare Workers AI)

Cloudflare's service that runs models on its own machines for each request sent to it, paid per use. For adapters, its page "Using LoRA adapters" says (<https://developers.cloudflare.com/workers-ai/features/fine-tunes/loras/>, read 26 December 2026): "Workers AI supports fine-tuned inference with adapters trained with Low-Rank Adaptation" and "This feature is in open beta and free during this period." Train → Run elsewhere checks the lab's adapters against its recorded rules; the lab connects to it only when the person presses Send to Cloudflare, Run on Workers AI or Delete it on Cloudflare, with their own account ID and token. See [run an adapter elsewhere](run-an-adapter-elsewhere.md).

### Workers AI neuron (neurons on Workers AI)

Cloudflare's unit for billing Workers AI. It has nothing to do with a network's [neurons](#neuron). The pricing page (<https://developers.cloudflare.com/workers-ai/platform/pricing/>, read 26 December 2026): "Neurons are our way of measuring AI outputs across different models, representing the GPU compute needed to perform your request", with "10,000 Neurons per day at no charge" and "$0.011 per 1,000 Neurons" beyond that on the Workers Paid plan.

### Workflow history (journal, event history, step journal)

The saved record of every finished step of one workflow run, kept so that the run can carry on after a crash. Temporal calls its version the Event History, "An append-only log of Events for your application" (<https://docs.temporal.io/workflow-execution/event>, read 6 December 2026). The lab's durable steps keep a small one, `journal.json`, in the run's own folder; see [agentic workflows](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume).

### Workflow replay (durable replay)

How a durable workflow carries on: its code runs again from the top, and each step already in the history is given its recorded result instead of being done again. Temporal: "A Replay is the method by which a Workflow Execution resumes making progress" (<https://docs.temporal.io/workflow-execution>, read 6 December 2026). Not the same as the lab's [request replay](#request-replay-replay), which sends a saved request again on purpose. See [agentic workflows](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume).

### Zero-shot

Doing a task for things a model was not given examples of for that task, from a
description alone. CLIPSeg takes any phrase you write, such as "a remote", rather than
choosing from a fixed list of classes; its [model card](#model-card) calls it "zero-shot
and one-shot image segmentation" (`CIDAS/clipseg-rd64-refined` at revision `999e0328`,
recorded 20 December 2026). Zero-shot does not mean the result is right: the lab has not
measured how good CLIPSeg's masks are. See
[use a model from the Hub](use-a-model-from-the-hub.md).

### ZIM archive

A file that stores website content, such as the articles of Wikipedia, for reading offline. The lab uses the separate zimdump program, from openZIM's zim-tools, to read the articles you select.
Sources: Wikipedia, "ZIM (file format)" (<https://en.wikipedia.org/wiki/ZIM_(file_format)>, read 18 December 2026): "The ZIM file format is an open file format that stores website content for offline usage." The zim-tools README (<https://github.com/openzim/zim-tools>, read 18 December 2026): "`zimdump` inspects or dumps (part of) a ZIM file." The openZIM wiki refused automated reading that day, so it is not cited.

### Zipf plot (word frequency against rank)

A plot that orders words by how often they occur and shows each word’s count
against its rank. The most frequently counted word has rank one. A pattern in the
plotted words describes the text counted here.

## Real-world AI systems

The [real-world systems manual](real-world/README.md) uses these additional terms.

### Abstention

A system explicitly says it cannot answer or lacks the evidence required to
answer. See [chat with evidence](real-world/rag.md).

### Acceptance condition

An observable result that tells a person when a proposed change meets its
requirement. See [AI-assisted coding](real-world/ai-assisted-coding.md#turn-evidence-into-work-another-person-can-finish).

### Agent

A system in which a model can choose what to do next, often by requesting
tools in a loop. The surrounding application still sets permissions and
limits. See [tool use and agents](real-world/agents.md).

### AI-assisted coding (vibe coding)

Using a language model to help read, plan, write or check software. Vibe coding
is an informal name for building through successive plain-language requests.
See [AI-assisted coding](real-world/ai-assisted-coding.md).

### Answer model (generator)

A model that produces text from the question and any included passages.
The search encoder has a separate job and produces vectors to rank
passages. See [Knowledge-base lab](knowledge-base-lab.md#find-passages).

### Approximate nearest-neighbour index

A data structure that reduces the work of finding nearby vectors and may
miss items that an exact search would find. See [embeddings and search](real-world/search.md).

### Beads

An issue tracker used by Model lab to record work and the relationships
between tasks. See [AI-assisted coding](real-world/ai-assisted-coding.md#turn-evidence-into-work-another-person-can-finish).

### Bi-encoder

An encoder used separately on a query and a passage. A search system can
store passage vectors before it knows the query. See [embeddings and search](real-world/search.md).

### BM25

A keyword ranking method that uses term statistics and accounts for
document or passage length. See [embeddings and search](real-world/search.md).

### Citation marker

An identifier in an answer that points to a supplied source. Checking that
the source exists is separate from checking that it supports the claim.
See [chat with evidence](real-world/rag.md).

### Codebase

The source of a software project, together with the tests and instructions
needed to understand and change it. See [AI-assisted coding](real-world/ai-assisted-coding.md#codebase-health-audit).

### Codebase health audit

An evidence-based check of how easily maintainers can make a realistic next
change correctly. See [AI-assisted coding](real-world/ai-assisted-coding.md#codebase-health-audit).

### Comparison arm

One run in a comparison. In Knowledge-base lab a model-only arm uses
the question and instructions, and its RAG arm adds selected passages.
See [the comparison lesson](knowledge-base-lab.md#answer-and-check).

### Confusion matrix

A table counting how often each expected category was assigned to each
predicted category. See [tool use and agents](real-world/agents.md#route-first-when-the-job-is-predictable).

### Cross-encoder

A model that reads two inputs together. A search system can use it to
score the relevance of a query and a candidate passage. See [embeddings and search](real-world/search.md).

### Cross-feature integration audit

A check that follows one user journey across parts of an application and
examines whether they agree about requests, state and results. See
[AI-assisted coding](real-world/ai-assisted-coding.md#cross-feature-integration-audit).

### Data leakage

Information that should be withheld influences a model, transform or
development decision and can make the reported performance misleading.
See [the data workflow](real-world/data-workflow.md).

### Deploy plan

The list of requests a program would send to deploy something, made and shown before anything is sent: for each, the method, the address, the headers (a secret shown only as a placeholder), what the body holds and its exact size. On Train → Run elsewhere, Deploy is offered only while the plan is on screen, and the lab sends exactly that plan: its SHA-256 is checked before anything leaves. Each part of it names the quotation from Cloudflare's pages it rests on, or says it is not verified. Defined here from this repository's code (`server/modellab/remote_run/plan.py`). See [run an adapter elsewhere](run-an-adapter-elsewhere.md).

### Dense search

Search that ranks items by similarity between their dense numerical
representations and the query representation. See [embeddings and search](real-world/search.md).

### Diff

A display of what changed between two versions or states of files. See
[AI-assisted coding](real-world/ai-assisted-coding.md#review-a-diff).

### Embedding index

A store of vectors associated with source items, with a way to retrieve
nearby vectors for a query. See [embeddings and search](real-world/search.md).

### Encoder

A model or algorithm that turns an input into a representation. In search,
it can turn a query or passage into a vector. See [embeddings and search](real-world/search.md).

### Corpus

A collection of text or other examples. In the embedding workspace it means the
sources and passages being searched. A saved corpus records their exact versions
so later comparisons can use the same inputs. See [prepare search data](embedding-lab.md).

### Passage inventory (inventory)

The set of passages considered for a particular question or evaluation. A grade
coverage count uses this set as its denominator: grading every passage in a
small inventory does not mean the whole source library was judged. See
[prepare search data](embedding-lab.md).

### Positive passage

A passage recorded as useful for the selected query. The corpus lesson uses
grades 2 and 3 as positives and preserves several useful passages when they
exist. Training eligibility also depends on its family and split. See
[prepare search data](embedding-lab.md).

### Negative passage

A passage deliberately used as an unrelated alternative for a training query.
In the corpus lesson it needs an explicit usable grade 0 and must pass family,
split, provenance and overlap checks. An ungraded passage does not establish a
negative. See [prepare search data](embedding-lab.md).

### Source family

A group of related documents and questions kept on the same side of a data split.
Grouping rewrites, overlapping material and paraphrases before extraction helps
avoid practising on near copies of evaluation examples. See [prepare search data](embedding-lab.md).

### Relevance grade (judgement)

A recorded assessment of how useful one passage is for one question. The
embedding workspace uses 0 for irrelevant, 1 for related, 2 for part of an answer
and 3 for a direct answer. An absent grade is unknown, not zero. See
[prepare search data](embedding-lab.md).

### Judgement coverage

How much of a question's eligible passage inventory has recorded relevance
grades. Complete, partial and unknown coverage describe different evidence;
missing labels do not establish that no answer exists. See [prepare search data](embedding-lab.md).

### Weak supervision

Training labels derived from a convenient rule instead of direct independent
judgement of the target task. Treating a document heading as a question answered
by its section is one example. The rule can be useful and can be wrong; record
its origin and check it against the task you care about. See [prepare search data](embedding-lab.md).

### Evidence coverage

Which of the required supporting facts are available in the exact inputs
that reached the answering stage. See [evaluation and experiments](real-world/evaluation.md).

### Fixture (test fixture)

Inputs or prepared conditions a test uses to exercise a specific case. A
fixture can provide a disposable local dataset or hold background work at a
chosen point. See [AI-assisted coding](real-world/ai-assisted-coding.md#reproduce-and-diagnose-a-bug).

### Gradient accumulation

Combining gradients from several smaller batches before applying one
optimiser update. See [training and fine-tuning](real-world/training.md).

### Human approval

A check in which a person authorises a specific proposed action before it
is executed. The lab's Workflows tab stops before writing a file and waits for it. See [tool use and agents](real-world/agents.md) and [agentic workflows](concepts/agentic-workflows.md).

### Hybrid search

Search that combines results from more than one matching method, such as
keywords and vectors. See [embeddings and search](real-world/search.md).

### Idempotency key

An identifier used by an application to recognise retries of the same
operation and return its recorded outcome without applying the change
again. See [tool use and agents](real-world/agents.md). Stripe's documentation (<https://docs.stripe.com/api/idempotent_requests>, read 6 December 2026): "A client generates an idempotency key, which is a unique key that the server uses to recognize subsequent retries of the same request." The Agents lab's durable steps workflow writes its note with one; see [agentic workflows](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume).

### Index revision

An identifier for a published set of indexed records and the rules and
inputs that produced it. See [the data workflow](real-world/data-workflow.md).

### Inverse document frequency (IDF)

The weight BM25 gives a word for how rare it is among the indexed passages.
The Knowledge-base lab calculates it as `ln(1 + (N − n + 0.5) ÷ (n + 0.5))`,
where `N` is the number of passages and `n` the number containing the word, so
a word found in fewer passages counts for more. See [BM25](#bm25).

### Knowledge-base snapshot (source snapshot)

A saved version of prepared text, passage cuts, source locations and
word statistics. A new import can make a new snapshot while earlier
experiments keep their original evidence.
See [document preparation](knowledge-base-lab.md#prepare-documents).

### Lexical search (keyword search)

Search that matches terms in the query to terms in indexed text, possibly
after rules such as stemming. See [embeddings and search](real-world/search.md).
Sources, read 18 December 2026: Wikipedia, "Inverted index" (<https://en.wikipedia.org/wiki/Inverted_index>):
"an inverted index is a database index storing a mapping from content, such as words or
numbers, to its locations", whose purpose "is to allow fast full-text searches";
Wikipedia, "Stemming" (<https://en.wikipedia.org/wiki/Stemming>): "stemming is the process
of reducing inflected (or sometimes derived) words to their word stem, base or root form",
and "Stemmers can be used as elements in query systems such as Web search engines." The
subject is taught at length in Manning, Raghavan and Schütze, *Introduction to Information
Retrieval* (2008); its online chapters could not be opened that day, so it is not cited
for these sentences.

### Mean reciprocal rank (MRR)

The average, over queries, of one divided by the first relevant result's
rank. A query with no relevant returned result contributes zero.
See [evaluation and experiments](real-world/evaluation.md).

### Microbatch

One smaller batch in a larger training update. The program accumulates
gradients from the smaller batches before updating weights once. See
[Training and fine-tuning](real-world/training.md#batch-measure-and-save-a-training-run).

### N-gram model (unigram, bigram, trigram)

A model based on short token sequences. A unigram uses no preceding token, a bigram uses one, and a trigram uses up to two. In N-gram lab the model order includes the next token being predicted. [Counting lesson](concepts/ngram-baseline.md)
Source: Jurafsky and Martin, *Speech and Language Processing*, chapter 3, "N-gram Language Models".

### NDJSON (newline-delimited JSON)

A stream or file containing one JSON value on each line. Native Ollama
streaming uses this format. See [serving and operations](real-world/serving.md).

### Observability

The ability to work out what a system is doing from its logs, metrics and
traces. See [serving and operations](real-world/serving.md).

### Continuous batching (batched serving)

Running many requests through a model together as they arrive, instead of one at a
time, so a large processor stays busy. vLLM lists "continuous batching of incoming
requests" among its features. The lab does not do it: its `generate`
(`server/modellab/model/sampling.py`) continues one prompt per call. Source: the vLLM
README (<https://github.com/vllm-project/vllm>), read on 6 December 2026. See
[engineering patterns](engineering-patterns.md).

### Data versioning

Recording exactly which version of the data produced a result, so a later correction
cannot rewrite it. Each new lab run records its dataset's fingerprint and its
tokeniser file's SHA-256 (`server/modellab/datasets/provenance.py`); the lab does not
keep older versions of a dataset readable. Delta Lake can: its quick start shows
reading an earlier version of a table, which it calls time travel. Source: Delta Lake
quick start (<https://docs.delta.io/quick-start/>), read on 6 December 2026. See
[keep two versions of the same training source](delta-lake.md).

### Experiment tracking

Keeping each training run's settings and results in one place so runs can be compared
later. MLflow Tracking describes itself as an API and interface "for logging
parameters, code versions, metrics, and output files". The lab keeps each run's
settings and metrics for its own screens and has no tracking server; MLflow runs only
in an optional exercise outside the app. Source: MLflow Tracking
(<https://mlflow.org/docs/latest/ml/tracking/>), read on 6 December 2026. See
[MLflow tracking](mlflow-tracking.md).

### Guardrails

Checks around a model call that screen what goes in or what comes out, and stop a
request or reply that breaks a rule. Anthropic gives the example of one model instance
handling the request while another screens it for inappropriate content. In the lab only
the Agents lab's safety lesson has one, its [output check](#output-check-output-guardrail),
which screens what a practice tool is about to send. Source: Anthropic, "Building effective
agents" (<https://www.anthropic.com/research/building-effective-agents>), read on
6 December 2026. See [engineering patterns](engineering-patterns.md).

### Guard model

A second model that reads text before or after the main model and screens it, a kind of
[guardrails](#guardrails). The lab's safety lesson does not build one: on this computer it
would be one small local model judging another, and its own mistakes would need measuring
too. See [when text gives orders](concepts/agent-safety.md).

### Prompt caching (prefix caching, automatic prefix caching)

A server keeping the work it did on the start of one prompt, so a later prompt that
starts with exactly the same text can reuse it. vLLM's automatic prefix caching "caches
the KV cache of existing queries"; Anthropic's API pricing page says prompt caching
reuses previously processed parts of a prompt and charges cache reads at a fraction of
the input price. The lab's own generation starts a new key-value cache for every
reply; Thinking on and off shows the count Ollama reports as
`prompt_eval_cached_count`. Sources: vLLM, Automatic Prefix Caching
(<https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html>); Anthropic,
Pricing (<https://platform.claude.com/docs/en/about-claude/pricing>), both read on
6 December 2026. See [engineering patterns](engineering-patterns.md).

### Response cache (semantic cache, embedding cache)

Keeping a model's answer, or the vectors an encoder worked out for a passage, so the
same request later is answered from the kept copy instead of running the model again.
GPTCache describes itself as "a project dedicated to building a semantic cache for
storing LLM responses", where requests are matched by meaning rather than exact text.
The lab keeps no semantic cache. It keeps an [exact-match cache](#exact-match-cache) in
its gateway only (the Agents lab's tab A gateway); its knowledge search encodes every
passage again for each search, and Chat writes every reply afresh. Source: GPTCache README
(<https://github.com/zilliztech/GPTCache>), read on 6 December 2026. See
[engineering patterns](engineering-patterns.md).

### Token pricing (cost per token)

Charging for a hosted model by the number of tokens sent and written. Anthropic's API
lists a price per million input tokens and a different price per million output tokens.
Everything in the lab runs on this computer and the lab ships no price, so it counts tokens
and time. The one money figure it shows is in the Agents lab's tab A gateway, worked out
from prices the person types with the date they read them, kept in that browser tab only.
Source: Anthropic, Pricing
(<https://platform.claude.com/docs/en/about-claude/pricing>), read on 6 December 2026.
See [engineering patterns](engineering-patterns.md).

### Oracle context

Hand-supplied evidence known to support an answer, used to test the
answering stage separately from retrieval. See [evaluation and experiments](real-world/evaluation.md).

### Passage chunk (passage, chunking, overlap)

One searchable extract of a document. Chunking divides text into such
extracts. With overlap, adjacent extracts retain some of the same boundary
text. See [embeddings and search](real-world/search.md).

### Passage embedding

A vector produced by encoding the contents of a passage, used to compare
it with compatible query vectors. See [embeddings and search](real-world/search.md).

### Percentile

A value at a stated position in an ordered distribution. A reported
latency percentile should name the method used to estimate it.
See [serving and operations](real-world/serving.md).

### Plan-and-execute

A workflow that defines and checks a sequence of actions before carrying
out its steps. Results or approvals can change what happens next.
See [tool use and agents](real-world/agents.md).

### Product-quality audit

A review of whether a person can understand and complete a task in a
product, including the controls, content and recovery steps they use.
See [AI-assisted coding](real-world/ai-assisted-coding.md#product-quality-audit).

### Provenance

Information about where an input or result came from, including the
source version and steps that produced it. See [the data workflow](real-world/data-workflow.md).

### Query rewriting

Producing search text from a user's question and optional context while
preserving the intended subject and constraints. See [chat with evidence](real-world/rag.md).

### Real-word error

A slip that makes another real word, such as "compose" typed for "compass". A rule that only asks about words missing from the library cannot see it, because the typed word is there. The narrow-model lesson's authored test holds some, shown but not scored. See the lesson A narrow model for a search box (Build with models).

### Recall at k

The fraction of a query's labelled relevant items that appear among the
first `k` results. See [evaluation and experiments](real-world/evaluation.md).

### Reciprocal rank fusion (RRF)

Combining ranked lists by adding a contribution that decreases with each
item's rank in each list. See [embeddings and search](real-world/search.md).

### Refactor

Change the structure of code while preserving its behaviour. See
[AI-assisted coding](real-world/ai-assisted-coding.md#codebase-health-audit).

### Regression

A change that breaks behaviour that previously worked. A regression test
checks that a specific working behaviour continues to work. See
[AI-assisted coding](real-world/ai-assisted-coding.md#turn-evidence-into-work-another-person-can-finish).

### Reranking (reranker)

Scoring an existing candidate list again, usually with a method that can
spend more work on each candidate. See [embeddings and search](real-world/search.md).

### Retrieval-augmented generation (RAG)

Giving a generator material retrieved from outside its weights at request
time to help answer a question. See [chat with evidence](real-world/rag.md).

### Revision

A named version of a project used to identify exactly what was read, changed
or checked. See [AI-assisted coding](real-world/ai-assisted-coding.md#give-the-assistant-a-job-you-can-check).

### Row-major order

Reading across a row before moving to the next row. A two-by-two matrix
`[[a, b], [c, d]]` becomes the flat list `[a, b, c, d]`. The tensor inspector's
window shape and coordinates tell you how to arrange its returned values.

### Routing

Choosing a workflow, data source or handler for an input. As a workflow, "Routing classifies an input and directs it to a specialized followup task" (Anthropic, "Building effective agents", <https://www.anthropic.com/engineering/building-effective-agents>, read 6 December 2026). See [tool use and agents](real-world/agents.md) and [agentic workflows](concepts/agentic-workflows.md).

### Search receipt

Saved evidence for one question and snapshot, including the search method,
candidate ranks, score calculations and selected passage IDs. The RAG
comparison can use it without searching again.
See [passage search](knowledge-base-lab.md#find-passages).

### Server-sent events (SSE)

An HTTP response format for sending a sequence of events from a server to
a client. See [serving and operations](real-world/serving.md).

### Side effect

A change that persists outside a calculation, such as writing a booking
to a register. See [tool use and agents](real-world/agents.md).

### Smoothing (add-k smoothing, add-one smoothing, Laplace smoothing, alpha)

Adjusting estimated probabilities to avoid assigning zero probability
to plausible events that were absent from the training counts. Add-k smoothing adds the same positive amount (alpha) to each candidate before normalising the row; add-one (Laplace) smoothing is add-k with alpha 1. [Counting lesson](concepts/ngram-baseline.md)
Source: Jurafsky and Martin, *Speech and Language Processing*, chapter 3, "N-gram Language Models".

### Stale state

An older value still used or displayed after a newer value has replaced it.
See [AI-assisted coding](real-world/ai-assisted-coding.md#cross-feature-integration-audit).

### Streaming

Sending a result in parts before the full response is ready. See [serving and operations](real-world/serving.md).

### Time to first visible content

The elapsed time from sending a request to the first displayed answer
text. Progress indicators can arrive earlier. See [serving and operations](real-world/serving.md).

### Tool call

A structured request to run a named operation with supplied arguments.
The host decides what can run and returns a result. See [tool use and agents](real-world/agents.md).

### Tool definition

The name, description and expected arguments of an operation an application offers
a model, sent with the request. In Ollama's chat API it is an entry of the request's
`tools` field, "function tools the model may call during the chat"
(https://docs.ollama.com/api/chat). The model can then reply with a tool call. See
[context and model comparison](concepts/context-and-comparison.md).

### Tool result

What the application sends back to the model after running a tool call, in a later
request. Outpost sends it as a message with the role `tool`. See
[context and model comparison](concepts/context-and-comparison.md).

### Retrieved passage (supplied passage)

A piece of a document that a search chose and the application pasted into the model's
request as evidence. It is part of the context for that one request only; the model
is not changed by reading it. See [retrieval-augmented generation](#retrieval-augmented-generation-rag)
and [context and model comparison](concepts/context-and-comparison.md).

### Evaluation set (case set, frozen case set)

A fixed list of inputs, run on every model or change being compared so the results can
be set side by side, usually each with a way to tell a right reply from a wrong one.
Outpost keeps one for its answers (`apps/server/test/eval/questions.ts` in the Outpost
repository). In the lab a case set freezes recorded Outpost requests byte for byte; a
case whose question has none of Outpost's rules is graded by the person instead.
See [context and model comparison](concepts/context-and-comparison.md).

### Request replay (replay)

Sending a saved request again with one field changed, here the model, so that a
difference in the reply comes from that field or from sampling. The lab's replay also
writes the JSON out afresh, which for the lab's test requests gave the recorded bytes
apart from the model but can differ (the lab says which, per reply), and uses its own
HTTP headers. See
[context and model comparison](concepts/context-and-comparison.md).

### Trace

A set of related records describing the path of one request and the time
spent in its parts. See [serving and operations](real-world/serving.md).

### Worker (background worker)

The part of an application that carries out a job, which may continue after
the original request or page closes. See
[AI-assisted coding](real-world/ai-assisted-coding.md#cross-feature-integration-audit).

### Coordinate

One position in a vector and the number stored there. The first coordinate is
its first number. A model’s individual coordinates need not correspond to
human-named concepts. See [passage encoding](embedding-training.md).

### Bidirectional attention

Attention that can use both earlier and later real positions in the same input.
The scratch encoder has the whole retained passage available when making its
search representation. Padding remains masked. See [passage encoding](embedding-training.md).

### Padding

Extra slots that make different-length inputs fit in a rectangular batch.
The scratch encoder uses a separate padding ID and a mask so these slots do not
contribute content to attention or pooling. An unknown text character is still
content. See [passage encoding](embedding-training.md). A generation batch on Inside a
reply (`/inference`, section 6) pads prompts on the left and hides the pad positions'
keys from every query with a key mask (`server/modellab/inference/batched.py`).

### Mean pooling

Combining several vectors by averaging their matching coordinates. The scratch
encoder averages the final rows at real input positions, excluding padding.
The result represents the retained input as one vector. See
[passage encoding](embedding-training.md).

### L2 normalisation

Scaling a nonzero vector by dividing its coordinates by its Euclidean length,
so its new length is 1. The scratch encoder marks an empty or near-zero result
invalid instead of assigning a search rank. See [passage encoding](embedding-training.md).

### Dot product

Multiply each coordinate of one vector by the matching coordinate of the other,
then add the products. For unit-length vectors the result is cosine similarity.
See [passage encoding](embedding-training.md).

### Hidden row (hidden state)

The list of numbers a model holds for one input position while it works. In
the scratch encoder each retained token has one hidden row of 32 numbers, and
the encoder averages the rows that hold text to make one vector. See
[passage encoding](embedding-training.md).

### Content mask (padding mask)

A list of true-or-false marks, one per input slot, saying which slots hold real
text. The scratch encoder gives padded slots no attention and leaves them out
of its average (`server/modellab/model/encoder.py`). It is a different rule from
the causal mask, which hides later positions. See [passage encoding](embedding-training.md).

### Final split

In the embedding workspace, the share of a corpus kept for a separate later
check. Its questions guide neither weight updates nor development choices, and
the lab opens a Final question only after a run has finished or stopped. In
the authored example it is still authored teaching evidence, not an independent
test. See [prepare search data](embedding-lab.md).

### Next-token prediction (next-token training)

Training a model to predict each next token of a text from the tokens before
it, by comparing its predicted probabilities with the token that came next.
The lab's GPT trains this way; the scratch encoder trains on questions and
graded passages instead. See [loss and gradients](concepts/loss-and-gradients.md).

### MiniLM (all-MiniLM-L6-v2)

The small pretrained sentence encoder the lab can run on this computer once its
files are in place: `sentence-transformers/all-MiniLM-L6-v2`, pinned to one
revision, Apache-2.0 licence (`server/modellab/knowledge/minilm_types.py`). It
reads text in groups of up to 256 positions and returns 384 numbers per text.
Knowledge can search with it and Train can adapt it. See
[knowledge-base lab](knowledge-base-lab.md).

### Qwen (Qwen3-0.6B)

The pretrained chat model this lab pins for two lessons: `Qwen/Qwen3-0.6B`,
which **Fine-tune a chat model** downloads from Hugging Face when you ask, and a
local Ollama copy named `qwen3:0.6b`, which wrote the recorded replies in **Try
RAG patterns**. See [chat model fine-tuning](chat-model-fine-tuning.md).

### Positive probability mass

The sum of the shares assigned to all known useful candidates in a particular
training comparison. All the allowed shares sum to 1; the positive subset
usually sums to less than 1. These shares are not calibrated probabilities of
factual correctness.
See [training a passage encoder](embedding-training.md).

### Contrastive loss

A training penalty that compares related and unrelated examples. The scratch
encoder uses minus the natural logarithm of the probability mass on all of a
question’s eligible positive passages, among its allowed candidates. A lower
loss for one question means a larger positive share for that question. Averaging
these losses over a batch does not mean every question improved. See
[training a passage encoder](embedding-training.md).

### False negative

An example wrongly treated as negative. For search training, labelling a useful
passage as an unrelated alternative can teach the model to move its score in
the wrong direction. Missing grades do not establish negatives. See
[preparing search data](embedding-lab.md).

### Known-gain nDCG at 5

A score for the first five results. It gives more weight to useful results near
the top and compares their discounted gain with the best possible order of
the fixed known grades. Missing judgements carry zero known gain. Show the
coverage so a low score cannot be mistaken for a judgement of all results.

### Recall at 5

The share of all judged useful results in the first five. The development
report gives this number only when every candidate has a grade and at least
one candidate meets the minimum useful grade.

### Success at 3 (success@3)

Whether at least one passage with recorded grade 2 or 3 occurs in the first
three results. Report successes out of eligible questions with a known answer
in the measured inventory, and keep the judgement coverage visible. A zero
eligible count has no rate. See [training a passage encoder](embedding-training.md).

### Natural logarithm

The function written `ln`. In a negative-log probability penalty, a probability
of 1 gives 0, 0.5 gives about 0.69, and 0.01 gives about 4.61. The penalty grows
as the probability approaches zero; it is not a percentage. See
[training a passage encoder](embedding-training.md).

### Logsumexp

The logarithm of a sum of exponentials, calculated with a stable method that
avoids first forming unnecessarily large values. In the scratch contrastive
loss, subtracting the positive-candidate term from the allowed-candidate term
is equivalent to minus the log of the positive probability mass. See
[training a passage encoder](embedding-training.md).

### Model registry

A catalogue of named models and their versions, with links to the files and
evidence for each candidate. Registering a model does not train it, establish
its quality or make it compatible with another runtime. See
[data platforms](real-world/data-platforms.md).

### Model alias

A movable name for a registered model version, such as `champion`. Record the
resolved version when deploying or comparing results: an alias can later
refer to another version. See [data platforms](real-world/data-platforms.md).

### Rollback

Restoring a previously tested model and its configuration after a newer version
causes problems. Keep the actual package and evidence needed to restore it;
remembering a model name is insufficient. See
[data platforms](real-world/data-platforms.md).

### Backpropagation

Working backwards through the recorded model operations to calculate gradients.
The gradients describe how small changes to the parameters would affect the
current loss. The optimiser then uses them to choose an update. See
[loss and gradients](concepts/loss-and-gradients.md).

### Reconstructed output

An operation value calculated from recorded operands. The CPU model supplies
the observed FP32 value. The reconstruction can round at different points while
using the same inputs, weights and operations. A bounded table accounts for
unshown products through their combined contribution.

### FP32 (float32)

A format that uses 32 bits, four bytes, to store each floating-point number. The
lab's current GPT weights use this format. Weight payload is unique parameter
count times four; training also needs gradients, optimiser state and temporary
results. A weight-size figure is not the whole process's memory requirement.

### FP64 (float64, double precision)

A format that uses 64 bits, eight bytes, for each floating-point number: about 16
significant digits against FP32's 7. The CPU weight measurement does its arithmetic
in FP64; Apple's graphics processor (MPS) has no FP64, so on MPS only the final sum of
the group sums is in FP64. See [training measurements](read-training-measurements.md).

### Rounding error bound

The largest difference rounding can make between a computed result and the exact
one, worked out from the number format and the order of operations rather than
measured. For a weight movement measured on MPS, rounding can change the reading by
at most 0.0031% of its value, from FP32's rounding over groups of 1,024 values;
changes below about 10⁻¹⁹ in one weight, which MPS counts as zero, come on top of
that. See
[training measurements](read-training-measurements.md).

### Round to nearest

The rule that a result a number format cannot hold exactly becomes the closest
number it can hold (a tie goes to the one whose last bit is 0). The MPS weight
measurement's rounding error bound assumes every FP32 operation rounds this way;
the lab's tests check it on MPS.

### Subnormal number (flushed to zero)

A number smaller than the smallest normal number of its format (about 1.2 × 10⁻³⁸
for FP32), held with fewer significant digits. Arithmetic on Apple's graphics
processor treats them as zero; stored ones survive a copy. So a change below about
10⁻¹⁹ in one weight, whose square is subnormal, counts as zero in an MPS weight
measurement.

### Synchronisation point (device wait)

Where the CPU waits for work it has already queued on a graphics processor, so a
time or a result can be read as finished. The MPS weight measurement waits before
and after copying the weights and before comparing them, so its time is not mixed
with the clipping's or the optimiser's; the copy of its group sums to the CPU waits
too.

### Allocator allowance

Memory an estimate sets aside because PyTorch's MPS memory allocator reserves memory
in blocks (heaps) larger than the arrays put in them. For the MPS weight measurement:
one 32 MiB heap for each 8 MiB segment of its copy and one 8 MiB heap for its group
sums, an upper bound read from the allocator's code; it is not an array.

### Text extraction

Reading the part of a source that the lab can use as text, before the selected
cleaning rules run. For a web page this can remove markup; for a PDF it reads
the text layer. Extraction does not train the model. See
[data preparation](data-pipeline.md).

### Text layer (PDF)

Characters recorded inside a PDF separately from its page image. A scanned
page may have no usable text layer. Reading it is different from recognising
letters in an image. See [data preparation](data-pipeline.md).

### Whitespace

Spaces, tabs and line breaks. They can be meaningful tokens even when
they do not draw a visible letter. The token views show visible markers so
you can inspect them. See [tokens](concepts/tokens.md).

### Training data loading (token_read_mode)

*(setting)* How the GPT reader opens its prepared token files. Automatic reads
each split of at most 16 MiB into a compact array and memory-maps larger splits.
Read token windows from disk forces mapping. Recently used file pages may
still occupy RAM; model weights, gradients and calculations remain in memory.
See [storage and timing](storage-and-timing.md).

### Page cache

Memory the operating system uses to retain recently accessed file contents.
Reading a memory-mapped file can bring pages into this cache; disk-backed
data is not a promise of zero RAM use. See [storage and timing](storage-and-timing.md).

### Rollback copies

Temporary copies kept so a failed operation can restore its preceding state.
The scratch encoder saves weights and optimiser state before an update for
this purpose, so those copies add to its working memory. See
[encoder training](embedding-training.md).

### Non-finite value

A numerical value such as positive or negative infinity, or NaN (not a number).
These can arise from overflow or an undefined calculation. The weight inspector
identifies these cells and counts them separately from its finite-value statistics.

### NPZ

A NumPy archive containing named arrays. The tensor export includes selected
numerical arrays and a text record of their sources, coordinates and shapes.
Open it with `numpy.load(path, allow_pickle=False)` to read those arrays without
loading pickled Python objects.


### AdamW moments

Running averages used by the AdamW optimiser. The first moment averages gradients;
the second averages squared gradients. Their saved arrays have the same shape as
the corresponding parameter array. AdamW uses these histories, correction factors
and its other settings when making an update. See [the optimiser](concepts/optimiser-and-learning-rate.md).

### Optimiser counter

The number of optimiser updates recorded for one parameter's saved state. AdamW
uses this counter in its correction factors. Before a parameter has received an
update, its moment arrays and counter may not have been created yet. The inspector
shows that absence rather than inventing saved zeros.

### Self-supervised learning

Training where the examples themselves supply the answers used to check the
model. For this lab's next-token training, the next token in the original text
is the expected answer at each position. No person needs to label each token
separately. The model still receives a definite target and loss; it is not
learning without a checking signal. See [where the answers come from](concepts/one-training-step.md#where-the-expected-next-token-comes-from).

### Teacher forcing

Training a sequence model using the actual preceding tokens from the examples
as input, rather than replacing them with its own generated guesses. This lab's
GPT next-token loss checks the predictions against shifted target IDs. During
text generation, selected model outputs instead become part of the next input.
See [one training step](concepts/one-training-step.md#what-changes-between-training-validation-and-generation).

### Target

The expected answer used to check a prediction. In next-token training, the target
at a position is the next token ID from the prepared source sequence. Inputs and
targets are separate arrays; the GPT uses targets to calculate loss, rather than
as extra input to its prediction layers. See [input and target rows](concepts/one-training-step.md#where-the-expected-next-token-comes-from).

### Joint projection

In this GPT's attention layer, one learned linear operation produces the query,
key and value coordinates together. The result is split into those three groups,
then into attention heads. Their rows belong to shared parameter arrays; a head
is not an additional separately stored copy of the whole projection. See
[attention](concepts/attention.md).

### Captured training step

A recording of one actual isolated training update: its input and target arrays,
predictions, loss, selected gradients, optimiser values and weight changes.
Moving between recorded stages does not run the model or apply another update.
The capture identifies the saved source and numerical window; it is not a
recording of every historical update. See [the training debugger](inspect-training-update.md).

### Bias correction in AdamW

AdamW starts its running gradient averages at zero. Early averages are therefore
biased towards zero. Bias correction divides by a factor based on the update
counter and the averaging rate before computing the adaptive update. This is
different from a model layer's learned bias parameter. See
[one captured update](inspect-training-update.md#gradients-learning-rate-and-the-actual-update).

### Token frequency

The number of occurrences of one token ID in a specified sequence. Dividing by
the total sequence length gives its relative frequency when that length is
nonzero. This differs from vocabulary size, original tokeniser-fitting counts
and the number of times training sampled a position. See
[count the saved input](count-saved-tokens.md).

### Principal component analysis (PCA)

A numerical method that chooses orthogonal directions describing variation in
a collection of vectors. A 2D or 3D plot retains only some of those directions.
Closeness on the plot need not preserve closeness in the original dimensions.
See [the embedding map](inspect-embedding-movement.md#why-does-the-map-need-pca).

### Explained variance ratio

The share of the original vectors' total variation represented by one
PCA direction. Knowledge-base lab reports one ratio for each map axis.
Both ratios describe the passage vectors used to fit the map.
See [passage search and the map](knowledge-base-lab.md#find-passages).

### Fixed-reference projection

Projecting several saved embedding tables using one reference mean and one set
of directions. This keeps the axes consistent when comparing saved states. It
does not recreate missing intermediate states or show the model's complete
understanding. See [saved embedding movement](inspect-embedding-movement.md).

### Weight movement (Measure weight updates, `measure_weight_updates`)

The L2 distance between the actual parameter values immediately before and after
one optimiser update: how far the stored FP32 weights moved. The optional CPU or MPS
GPT measurement copies each unique parameter once; tied weights are counted once.
On the CPU it adds up in FP64; on MPS in FP32 groups of 1,024, within a stated
rounding error bound. It includes the optimiser's actual
effect and is different from gradient norm or displacement between distant saved
checkpoints. It adds memory and measurement time. Missing old measurements remain
unavailable. See [training measurements](read-training-measurements.md).

### Remaining update work

An estimate based on a short sequence of fresh measured update durations. It
excludes queueing, evaluation and saving, so it is not a promised wall-clock
completion time. The lab withdraws it when the input readings are stale, missing
or no longer part of the current live running segment. See
[the measurement scope](read-training-measurements.md#work-and-resources).


### ZIP archive

A file that holds other files, each either stored as it is or compressed to take less
space. Importing a ZIP opens the package so you can select its text files; it does not
train a model. See [dataset ZIP imports](data-pipeline.md#import-a-notion-zip-or-another-local-text-archive).
Source: PKWARE's ZIP file format specification, APPNOTE.TXT
(<https://pkware.cachefly.net/webdocs/casestudies/APPNOTE.TXT>, read 18 December 2026): "ZIP files SHOULD
contain at least one file and MAY contain multiple files"; "Data compression MAY be used
to reduce the size of files placed into a ZIP file, but is not required."

### Breakpoint

A place in a programme where the debugger pauses before running the next line.
It lets you inspect the current inputs and variables. Continuing runs actual code;
it is different from replaying an already captured training step. See the
[coding laboratory](coding-laboratory.md).

### Debugger

A tool for pausing a running programme, stepping through its instructions and
inspecting its current variables. The coding laboratory uses Python's `pdb` in
an isolated container. Python stepping shows Python statements; a call into
compiled PyTorch operations is not a line-by-line view of those compiled internals.
See the [coding laboratory](coding-laboratory.md).

### Held-back question

An evaluation question selected before adjusting a retrieval method or its
settings, then kept separate from those development choices. It helps test
whether improvements also work on questions that did not guide the tuning.
A question used repeatedly to choose settings is no longer an untouched check.
See [retrieval comparisons](knowledge-base-lab.md).

### Qrels (relevance judgements)

A file of relevance judgements: for each question, the documents a person
judged and their grades. The name comes from TREC, the evaluation conferences
run by the US National Institute of Standards and Technology. TREC's own
evaluations assume an unjudged document is irrelevant; this lab keeps it
unknown. Source: [TREC relevance judgements](https://trec.nist.gov/data/qrels_eng/).
See [prepare search data](embedding-lab.md).

### Graded relevance

Relevance recorded on a scale with several levels instead of only relevant or
not relevant. This lab uses 0 to 3. Measures such as discounted cumulative gain
were designed for it (Järvelin and Kekäläinen, "Cumulated gain-based
evaluation of IR techniques", 2002; summarised in
[Discounted cumulative gain](https://en.wikipedia.org/wiki/Discounted_cumulative_gain)).
See [prepare search data](embedding-lab.md).

### Hard negative

An unrelated passage that looks like a match: it shares many words with the
question but does not answer it. Dense Passage Retrieval (Karpukhin et al.,
2020, sections 3.2 and 5.2) found that adding one such passage per question,
chosen by keyword search, improved retrieval in their experiments. In this lab
every negative is a passage you graded 0 that `corpus.py _eligible` allows.
Source: [Dense Passage Retrieval](https://arxiv.org/abs/2004.04906).
See [prepare search data](embedding-lab.md).

### Grading draft

The grades and new questions you have set in the browser but not yet saved as
a version. The lab keeps it as a file beside the version it started from
(`embedding_corpora/drafts/`) and replaces it after every change. Saving a
version leaves the earlier version as it was. See [prepare search data](embedding-lab.md).

## Resident set size (RSS)

The bytes of a process currently held in physical memory. Model lab’s optional
Chat measurement samples the whole server process, including its loaded models,
Python and other work. It is not the memory owned exclusively by one answer,
and a sampled maximum can miss a brief peak between samples.

The dataset build report instead sums observed preparation workers at each
sample and excludes the shared server's memory. Shared pages can appear in
more than one worker's reading, so the sum is not exclusive physical RAM.

## Mebibyte (MiB)

1,048,576 bytes (1,024 × 1,024). The dataset report uses MiB for memory charts.
A decimal megabyte (MB) is 1,000,000 bytes; check the unit when comparing values.

## Gibibyte (GiB)

1,073,741,824 bytes (1,024 MiB). The local GPT-2 policy uses GiB for memory
and file-size limits. A decimal gigabyte (GB) is 1,000,000,000 bytes.

## Thread CPU time

Time spent executing on CPUs by one thread, rather than the entire server
process. Dataset preparation records its own coordination thread separately
from its worker processes, so unrelated server work is not counted as that
thread's work. Observations that miss helpers or their final counters remain
partial.

## Process CPU time

Time the operating system reports that a process spent executing on CPU cores.
Several cores working at once can accumulate more CPU time than the elapsed
clock time. The Chat readout measures the server process during a reply, so
concurrent server work can contribute. It does not measure GPU execution time.

## Wall time

Time that elapses from the start to the end of an operation. It includes any
time spent waiting during that operation. In the knowledge-base lab, the
preparation job and the input preview each measure their own elapsed time.
See the [knowledge-base lab](knowledge-base-lab.md).

## ONNX graph

A portable description of the operations a runtime executes, together with the
weights or references it needs. The MiniLM export keeps its weights in the same
graph file and returns one floating-point row per input position. See the
[worker comparison](embedding-training.md#check-the-exported-encoder-in-the-worker).

## Output channel

One output dimension of a layer. In this ONNX export's matrix multiplication,
each column of weights contributes to one output coordinate and can have its
own quantisation scale. PyTorch stores the corresponding linear weights with
output dimensions as rows; the storage orientation must be labelled when
inspecting either format.

### Feature (features, feature column)

One column of numbers describing each example in a table, such as "characters in the previous token". A model learns how the features relate to the target. See [classic models](concepts/classic-models.md#the-table).

### Supervised learning

Learning from examples whose answers are known: each row of a table has its features and its target, and the model is fitted to predict the target from the features. See [classic models](concepts/classic-models.md). Source: [scikit-learn user guide, supervised learning](https://scikit-learn.org/stable/supervised_learning.html).

### Logistic regression

A model for a yes-or-no answer: it adds up one weight times each feature, plus a bias, and turns that score into a chance with the sigmoid. Despite its name it is used for classification. See [classic models](concepts/classic-models.md#logistic-regression). Source: [scikit-learn user guide, linear models](https://scikit-learn.org/stable/modules/linear_model.html).

### Sigmoid (logistic function)

The function 1 ÷ (1 + e^(−score)), which turns any number into a chance between 0 and 1: 0 gives 50%. See [classic models](concepts/classic-models.md#logistic-regression).

### Standardisation (standardised, standardise)

Subtracting a column's mean and dividing by its spread (standard deviation), so every column sits on the same scale and its weight can be compared with the others. See [classic models](concepts/classic-models.md#logistic-regression).

### Log loss (binary cross-entropy)

For a yes-or-no answer: minus the natural log of the chance the model gave the answer that actually happened, averaged over the rows, in nats. It is cross-entropy with only two outcomes. See [classic models](concepts/classic-models.md#comparing-them).

### Decision tree (CART)

A model that asks a yes-or-no question about one feature, then another on each side, until it reaches a leaf that gives the answer. The lab grows it greedily, keeping at each box the cut that most lowers the log loss, as CART does with the entropy criterion. See [classic models](concepts/classic-models.md#decision-trees). Source: [scikit-learn user guide, decision trees](https://scikit-learn.org/stable/modules/tree.html).

### Leaf (decision tree)

A last box of a decision tree, which asks no more questions. A classification leaf answers with the share of its training rows that were yes; a boosting tree's leaf holds a number added to the score. See [classic models](concepts/classic-models.md#decision-trees).

### Gradient boosting (gradient-boosted trees, GBDT)

Adding small trees one at a time, each fitted to how wrong the current scores still are (the negative gradient of the loss), with each tree's answer shrunk by a learning rate before it is added. Libraries such as XGBoost and scikit-learn's histogram-based estimators are fast versions. See [classic models](concepts/classic-models.md#gradient-boosting). Source: [scikit-learn user guide, ensembles](https://scikit-learn.org/stable/modules/ensemble.html); Chen and Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754) (2016).

### K-means clustering (k-means, Lloyd's algorithm)

Grouping rows into k clusters with no answers to learn from: give each row to its nearest centre, move each centre to the mean of its rows, and repeat until nothing changes. See [classic models](concepts/classic-models.md#k-means-clustering). Source: [scikit-learn user guide, clustering](https://scikit-learn.org/stable/modules/clustering.html).

### Inertia (k-means)

The sum of squared distances from each row to its cluster's centre. k-means lowers it round by round. The best possible inertia falls as k grows, so it alone cannot choose k, though one run with more clusters can settle higher than one with fewer. See [classic models](concepts/classic-models.md#k-means-clustering).

### Linear regression

Predicting a number as a bias plus one weight times each feature: a straight line, or a flat surface with more features. See [classic models](concepts/classic-models.md#linear-regression-on-run-timings).

### Least squares (ordinary least squares, OLS)

Choosing a linear regression's bias and weights to make the sum of squared misses as small as possible; they solve the normal equations XᵀX w = Xᵀy. See [classic models](concepts/classic-models.md#linear-regression-on-run-timings). Source: [scikit-learn user guide, linear models](https://scikit-learn.org/stable/modules/linear_model.html).

### Model tree (base model relation)

The family of models made from one base model, sorted by how each was made: fine-tunes, adapters, merges and quantisations. A Hugging Face Hub model page draws it from the `base_model` field of each model card and infers the relation (`"adapter", "merge", "quantized", "finetune"`), which can also be set with `base_model_relation`. The lab's Model tree screen makes one of each from a GPT you trained. See [the model tree](concepts/model-tree.md). Source: [Hugging Face Hub documentation, model cards, "Specifying a base model"](https://huggingface.co/docs/hub/model-cards), read 6 December 2026.

### Held-back loss

The average loss of a model on text it never trained on: here, the validation split of the fine-tune's dataset, on the same windows the run's own evaluations use. Lower is better. It can compare models only when they are measured on the same text with the same tokeniser. See [the model tree](concepts/model-tree.md).

### Weight averaging (averaged model, model merge)

Making a new model by averaging every number of two models of the same shape: (W1 + W2) / 2. In the lab it is done only for two fine-tunes of the same base; whether averages of unrelated models work is not measured here. Whether the average beats either parent is measured, not assumed. See [the model tree](concepts/model-tree.md#merge).

### Merged adapter (folded adapter)

A base model with an adapter added into its weights for good, W = W0 + B A, so it runs as an ordinary model with no adapter file. Hu et al. (2021) note that this adds no extra work at inference. See [the model tree](concepts/model-tree.md#merge). Source: Hu et al., [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685), section 4.1, read 6 December 2026.

### Affine quantisation (scale, zero point, 8-bit, 4-bit)

Storing numbers as small whole numbers q plus a scale and a zero point, so each comes back as (q − zero point) × scale. With 8 bits there are 256 levels, with 4 bits 16. The lab's teaching quantiser keeps one scale and zero point per row of each matrix. See [the model tree](concepts/model-tree.md#quantisation).

### Matrix rank (low rank, rank of an adapter)

The number of independent directions a matrix has: how many rows (or columns) are not just mixtures of the others. A LoRA adapter's change B A, with B having r columns, has rank at most r. See [the model tree](concepts/model-tree.md#adapter-lora).

### Singular values

The amounts a matrix stretches along each of its independent directions, largest first; the number that are not zero is its rank. The lab works them out with `torch.linalg.svdvals` for one layer's change. See [the model tree](concepts/model-tree.md#adapter-lora).

### Llama.cpp (llama-quantize)

A program that runs language models stored as GGUF files, with a tool, `llama-quantize`, that converts a GGUF model to a quantised type such as Q8_0 or Q4_K_M. Ollama runs GGUF files. Source: [llama.cpp, tools/quantize/README.md](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), read 6 December 2026. See [which tool runs which model](which-tool-runs-which-model.md).

### Bitsandbytes

A PyTorch library for running and training large language models in 8 or 4 bits: "LLM.int8() or 8-bit quantization" and "QLoRA or 4-bit quantization". Source: [bitsandbytes documentation](https://huggingface.co/docs/bitsandbytes/main/en/index), read 6 December 2026. See [which tool runs which model](which-tool-runs-which-model.md).

### ONNX Runtime

"A cross-platform machine-learning model accelerator" that runs models stored as ONNX graphs, exported from PyTorch and other frameworks. The lab's MiniLM example exports to ONNX and runs it there. Source: [ONNX Runtime documentation](https://onnxruntime.ai/docs/), read 6 December 2026. See [which tool runs which model](which-tool-runs-which-model.md).

### Transformers (Hugging Face library)

A Python library that loads many published models, their configuration and tokenisers from safetensors files and runs them on PyTorch. The lab's own GPT does not use it; the standard-tools examples do. See [which tool runs which model](which-tool-runs-which-model.md) and [standard tools](standard-tools.md). Source: [Transformers documentation](https://huggingface.co/docs/transformers/index), read 6 December 2026.

### Answer-only labels (loss mask)

Training labels that score only the answer in a chat example. Every prompt token
gets the label −100 and each answer token, with the end marker, gets its own token
ID; the loss then skips every −100. In PyTorch's cross-entropy loss, −100 is the
default `ignore_index`: an ignored target adds nothing to the loss or to the
gradient. See [own chat examples for Qwen](own-qwen-examples.md#answer-only-labels-and-the-one-shift).
Source: [PyTorch 2.15, torch.nn.CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html) (read 6 December 2026).

### Sandbox (sandbox-exec)

A set of rules the operating system enforces on a process: which files it may read
or write and what else it may do. The lab starts its Qwen tokeniser processes under
macOS's `sandbox-exec` with a profile that refuses running other programs,
signalling other processes and writing outside the job's own folders. Its manual
page marks `sandbox-exec` as deprecated. See
[own chat examples for Qwen](own-qwen-examples.md#what-the-sandbox-does-not-stop).
Source: the `sandbox-exec(1)` manual page on macOS 15.6.1 (read 6 December 2026).

### Counting from 0 (zero-based numbering)

Numbering the parts of a model the way the code stores them: the first layer, head,
neuron or token position is number 0, so a model with 2 layers has layers 0 and 1. The
lab's model keeps its blocks in a list whose first entry the saved weights name
`blocks.0` (`server/modellab/model/gpt.py`), and its inspect requests take the same
numbers. The rows (windows) of a training batch are numbered from 0 too, as the
requests name them (`batch_row`). A count of things in order (step 3 of 10, lesson 2,
reply 1, the second token a reply generated) still starts at 1.
See DESIGN.md, "Numbering the parts of a model".

### Continued pretraining (continued next-token training)

Training an existing model further with the same next-token objective it was first
trained with, on plain text such as a team's notes, rather than on question-and-answer
pairs. It changes the weights so the new text becomes more likely; whether the model can
then answer questions about that text is a separate thing to test. Ovadia and others
(2023) call this unsupervised fine-tuning when comparing it with retrieval
([arXiv 2312.05934](https://arxiv.org/abs/2312.05934), read 6 December 2026). See
[learn or look up](concepts/learn-or-look-up.md).

### F16 (float16, half precision)

A format that uses 16 bits, two bytes, to store each floating-point number, so it
keeps fewer digits than [FP32](#fp32-float32). The lab's chat export converts the
merged Qwen3-0.6B to a GGUF file with its 2-D weights in F16 and its 1-D norm weights
in FP32, as llama.cpp's converter does with `--outtype f16`; the file is 1,198,182,240
bytes against 2,384,234,968 for the FP32 copy. One measured weight: 0.020974705 in
FP32 is stored as 0.0209808349609375 in F16. See
[Export for Ollama](export-for-ollama.md#step-two-gguf-files-and-two-checks).

### BF16 (bfloat16, brain float)

A 16-bit format for floating-point numbers that keeps [FP32](#fp32-float32)'s 8 bits of
exponent, so it covers the same range, and keeps 7 bits of the fraction where FP32 keeps
23, so it holds fewer digits than [F16](#f16-float16-half-precision). On Speed, size and
quality the lab casts a GPT you trained to BF16 with PyTorch and writes the 16-bit
patterns into a safetensors file (`server/modellab/model_tree/files.py`,
`server/modellab/edge/variants.py`).

### Edge inference (edge location, running a model close to the person)

Running a model on machines close to the people using it, on their own device or in a
data centre in a nearby city, rather than in one central place. What it changes is the
network's share of the wait and how often each copy of the model sits idle; it does not
change the machine's own work. The lab cannot measure a network or another place: Speed,
size and quality measures the machine's own work on this computer and says which parts of
the wait it leaves out. Stated here as the general idea. One provider's description, read
on 28 December 2026: Cloudflare runs its Workers on "a growing global network of
thousands of machines distributed across hundreds of locations"
(<https://developers.cloudflare.com/workers/reference/how-workers-works/>). See
[running a model close to the person](real-world/edge-inference.md).

### Keep-alive (Ollama keep_alive)

How long Ollama keeps a model in memory after a request, so the next request does not
load it again. Ollama's FAQ, read on 28 December 2026, says "By default models are kept in
memory for 5 minutes before being unloaded." and that the `keep_alive` field can be set to
"'0' which will unload the model immediately after generating a response"
(<https://docs.ollama.com/faq>). The lab never sends `keep_alive`: Speed, size and quality
reports whether Ollama listed the model as loaded before its reference reply, beside
Ollama's own `load_duration`.

### Variant (number-format variant)

On Speed, size and quality: one copy of the same trained model in a different number
format, such as 32-bit, 16-bit or 8-bit storage. The lab makes six from one saved step
(`server/modellab/edge/variants.py`).

### Storage-only quantisation (compute quantisation)

Whether the small numbers stay small while the model runs. The lab's teaching quantiser
([Affine quantisation](#affine-quantisation-scale-zero-point-8-bit-4-bit)) stores 8-bit
or 4-bit codes in the file but turns them back into 32-bit numbers before the model
runs, so it saves file space only: storage-only. PyTorch's
[Dynamic quantisation](#dynamic-quantisation-quantisation-q8-per-channel-quantisation)
keeps every linear layer's weights in 8 bits and does those matrix products in 8 bits:
compute quantisation. Speed, size and quality measures both on the same model.

### Top-token agreement

The share of positions in the same held-back text where two variants of a model give
the same most likely next token. 1.0 means they always agree. Speed, size and quality
measures it for each variant against the 32-bit model on the run's own held-back windows
(`server/modellab/edge/worker.py`).

### Round-trip time (network round trip)

The time for a request to reach a machine over a network and the first reply to come
back. The lab cannot measure it between you and another place: on Speed, size and
quality you may type your own figure, kept in the browser tab only, and the page adds it
to what this computer measured. Not the [round trip of an export](#round-trip-of-an-export).

### Resident memory (resident set size, RSS)

The memory a process holds in physical memory, as the operating system reports it. The
lab reads the current figure with `psutil` and the peak with `resource.getrusage`, which
macOS reports in bytes and Linux in kibibytes (`server/modellab/edge/worker.py`).

### Load average

The operating system's average number of processes running or waiting to run, over the
last 1, 5 and 15 minutes (`os.getloadavg`). Above the number of processor cores, work
waits its turn, so every timing on the machine is slower. The lab records it before and
after each measurement that times work.

### Modelfile

The text file Ollama reads to build a model: `FROM` names the weights (a GGUF file,
by an absolute path or one relative to the Modelfile), `PARAMETER` sets values such
as `stop`, `temperature` and `num_ctx`, `TEMPLATE` gives a prompt template and
`LICENSE` carries licence text; `ollama create` builds a model from it. Source:
Ollama's Modelfile reference (https://docs.ollama.com/modelfile) and CLI reference
(https://docs.ollama.com/cli), read 6 December 2026. See
[Export for Ollama](export-for-ollama.md#step-three-import-into-ollama).

### Q4_K_M (K-quant, quantisation type)

One of llama.cpp's quantisation types: a GGUF file whose weights are stored in about
4.9 bits each instead of 16 or 32, which makes the file smaller and changes the
numbers it computes. llama.cpp's quantisation guide lists Q4_K_M at 4.8944 bits a
weight for Llama-3.1-8B, against 16.0005 for F16 (`tools/quantize/README.md` at
llama.cpp v1.1.1, read 6 December 2026). Ollama does not quantise a GGUF file when
it imports one (https://docs.ollama.com/import, read 6 December 2026). The two
Qwen3 models in the owner's Ollama are Q4_K_M; the lab's chat export is F16 and is
not quantised. See [Export for Ollama](export-for-ollama.md#what-was-not-done).

### Control lab

The lab you use to add other labs as machines and check them, on its Machines screen. It
keeps each machine's address, pinned identity and fleet key in its own data folder, and
it asks a machine anything only while answering its own page: when you add the machine,
when you open Machines (then every 10 seconds while that screen is in view) and when you
press its Check, and while a send or the copy of a remote run is open (then every 2
seconds while it is in view). Nothing is asked while the page is hidden or closed. It can
send a GPT run's settings, with its dataset and tokeniser when the machine lacks them, for
the machine to train, and keeps a copy of each run's rows as fetched.

### Fleet (fleet of machines)

Several computers that each run Model lab, used from one of them, the control lab. Each
other computer is a machine, added by its address and its fleet key.

### Fleet access (`MODELLAB_FLEET_PEER`)

A start-up setting, off by default, that lets a lab answer signed requests from a control
lab that holds its fleet key, under `/api/fleet/peer/v1/`. With it off, those addresses
answer as any unknown address does: "not found", or in network mode with the access token
on, a request for the token. It can be on with network mode, or alone, in
which case the lab answers only on its own computer and is reached through an SSH tunnel.
See [using an SSH tunnel](running-on-another-machine.md#use-an-ssh-tunnel).

### Fleet key

A 256-bit secret a lab makes on its first start with fleet access on, kept as 64 lowercase
hex characters in the file `fleet-key` in its data folder, readable only by its owner.
The lab never prints it: its start-up lines print the file's path, the command that reads
it and its short id (the first 12 hex characters of the key's SHA-256). A control lab that
holds it signs its requests with it and checks the answers with it; the key itself never
crosses the network. Anyone who holds it can use that lab's fleet access, which is how a
control lab makes a machine train. Separate from the access token.

### Fleet protocol version

A whole number naming the shape of the messages labs exchange as a fleet: 2 in this
version (version 2 added the identity of the machine a request is for to what each request
signs). Two labs work together only when theirs are the same; if they differ, the
Machines screen names both and says which lab to update. Their lab versions may differ.

### Lab version

The version of the Model lab code a lab runs: its package version and the commit it was
made from (`version` in `/api/system`, for example `0.1.0+41c5934`). A git checkout asks
git; a copy made with `git archive` reads the commit git wrote into
`server/modellab/_archive_commit.txt`, and the container the one its build was given
(`LAB_COMMIT`). A copy that knows no commit reports the package version alone, and then
two copies of different code look the same. Two labs of different lab versions with the
same fleet protocol version still work together, and the Machines screen says that their
versions differ; a comparison of runs says the versions differ only when both name a
commit, and that it cannot tell when either does not.

### Machine identity

A random 128-bit number, kept as 32 hex characters in the file `fleet-machine-id` in a
lab's data folder, made once. A control lab pins a machine's identity when it adds it; if a
different identity later answers at that address, the control lab sends it nothing more
and says the identity changed. Every request after the add names the identity it is for,
and a machine with another identity refuses it. A copied data folder copies the identity
too.

### Message signature (HMAC)

A code computed from a message and a secret key and sent with the message, so that whoever
holds the key can check the message came from a holder of the key and was not changed on
the way. Fleet requests and answers are signed with HMAC-SHA256 and the fleet key. A
signature does not hide the message: anyone who sees the traffic can read it. HMAC is
defined in RFC 2104 (<https://www.rfc-editor.org/rfc/rfc2104>, read 21 December 2026):
"a mechanism for message authentication using cryptographic hash functions".

### Nonce

A number used once. Each fleet request carries a fresh random 128-bit nonce, and a machine
refuses a nonce it has accepted in the last 660 seconds, so a recorded request cannot be
sent to it again in that time. It keeps them in memory, so a restart forgets them; each
fleet request is written so that doing it a second time changes nothing more.

### Replay attack (replayed request)

Sending a recorded message again to make it act a second time. A fleet request carries
the time and a nonce under its signature: a machine refuses a time more than 300 seconds
from its own clock and a nonce it has already accepted in the last 660 seconds since it
last started.

### Remote run

A run a control lab sent to a machine, which trains there in that machine's lab. The
control lab keeps a record of what it sent and a copy of the run's rows as fetched; the
run itself, with its weights and saves, stays on the machine. Its page is
`/machines/<machine>/runs/<run>`, and the Runs screen lists it under "Sent to other
machines". Its status, step and figures are what the machine reported.

### Copy as fetched

The rows of a remote run that the control lab fetched from the machine, each kept with the
time it was fetched, in `fleet/runs/<machine>/<run>/` in the control lab's data folder.
It is what the remote run's page draws, and it stays readable when the machine is off.
If the machine's rows stop matching it (the run was carried on there), it is fetched
again from the start. It has a cap; a full copy keeps what it has, and the run's full
record stays on the machine. Forgetting the copy does not stop the run on the machine.

### Clock difference

How far a machine's clock is from the control lab's, in seconds. A machine refuses a
request whose time is more than 300 seconds from its own clock (part of the protection
against a replay attack), and its signed refusal says what time it has, so the Machines
screen can say how far ahead or behind it is.

### Training-step time to a loss (training-step time to reach a loss)

How long a run's training steps took to bring its validation loss down to a chosen
target, in seconds of that run's own machine: the sum of each step's own measured
`step_duration_s`, from step 1 to the first evaluation whose validation loss is at or
below the target. Evaluations and saves are left out (a step's time does not include
them) and step rows carry no wall-clock time, so it is never a difference between two
machines' clocks. When a step up to the target has no row or no time, the comparison
says so instead of giving a sum that would be too small. The comparison of runs uses the
higher of the runs' final validation losses as the default target, so every run reached
it (`server/modellab/fleet/compare.py step_time_to_loss`).

### Warm-up repetition

On Inside a reply (`/inference`), the first run of each way in a section's process (in section 2, at each prompt length), timed but left out of every median and range: a new process's first forward pass includes one-off work, and on MPS the first call after the length changed was slower than the ones after it. The record keeps it and marks it (`server/modellab/inference/cache_lab.py`). Not the same as the learning rate's warm-up steps, a setting.

### Warm-up (first steps of a run, after warm-up)

The first steps of a training run, which also set up memory and, on a graphics processor,
prepare its programs, so they are slower than the steps after them. The comparison of runs
gives the median speed of the steps numbered above 10 as "after warm-up", beside the mean
over every step; 10 is this lab's choice, not a measured boundary
(`server/modellab/fleet/compare.py median_after_warmup`). Not the same as the learning
rate's [warm-up steps](#warm-up-steps-warmup_steps-warm-up), a setting.

### Fleet machine (machine of a fleet)

Another computer running Model lab, started with fleet access on and added to a control
lab with its address and fleet key; on screen it is simply a machine. It trains the runs a
control lab sends in its own queue, beside its own runs, and keeps their weights and saves
on its own disk; its person sees them in its Runs screen as "Sent by" the control lab's
name and can stop or delete them there. See [a fleet of machines](concepts/a-fleet-of-machines.md).

### Encryption (encrypted)

Turning a message into a form only the holder of a key can turn back into the original,
so that someone who sees it on the way cannot read it. Not the same as a [message
signature](#message-signature-hmac), which shows who made a message and that it was not
changed but leaves it readable. The lab's own connections are plain HTTP, not encrypted;
an [SSH tunnel](#ssh-tunnel) or a private network tool that encrypts adds it.

### SSH tunnel

A connection through SSH (Secure Shell, the program for signing in to another computer)
that carries another program's traffic, encrypted, between a port on your computer and an
address on the other one. `ssh -N -L 127.0.0.1:8322:127.0.0.1:8321 name@lab-machine` makes
`http://127.0.0.1:8322` on your computer lead to port 8321 on the lab machine. See [using
an SSH tunnel](running-on-another-machine.md#use-an-ssh-tunnel) and [encrypting fleet
traffic](concepts/a-fleet-of-machines.md#encrypt-the-traffic-with-an-ssh-tunnel).

### Distillation (knowledge distillation)

Training a small model, the student, on what a larger model, the teacher, writes or labels, so the small one does a narrow job the large one can do. In the distillation lesson (Build with models → Teach a small model) the teacher in this computer's Ollama writes and labels search queries for an offline emergency library, and the lab's own GPT is trained on them from nothing. Recorded on 28 December 2026 with qwen3:1.7b, the student did not keep the teacher's skill on queries the teacher had not written: right on 61, 66 and 74 of 210 over three seeds, against 175 for the teacher and 93 for a keyword rule.

### Teacher model

In distillation, the model whose labels or probabilities the student is trained on. In the distillation lesson it is a model in this computer's Ollama (qwen3:1.7b by default); it writes the synthetic queries and labels each one again.

### Student model

In distillation, the smaller model trained on the teacher's labels or probabilities. In the distillation lesson it is the lab's own GPT, trained from nothing on the teacher's labelled lines, beside a word counter trained on the same lines.

### Synthetic data

Training data written by a model rather than collected. In the distillation lesson the teacher writes search queries for each label in several styles (`server/modellab/distil/topics.py`); code then cleans them and the teacher labels each kept line again.

### Label guide

The short description of each label sent with every labelling call in the distillation lesson, so the teacher, the keyword rule and the authored queries use the labels in the same sense (`server/modellab/distil/task.py`).

### Keyword rule

A classifier with no training: each label has a list of words taken from its line of the label guide, and a query takes the label whose words it contains most often, or other when none match or two tie (`server/modellab/distil/rule.py`). In the distillation lesson it is the baseline the teacher must beat before distilling it is worth anything.

### Word counter (naive Bayes)

A classifier that counts how often each word occurs under each label in the training lines and gives a new query the label whose counts make its words likeliest, as if the words were independent (`server/modellab/distil/counts.py`). In the distillation lesson it is trained on the same teacher-labelled lines as the GPT student.

### Hard labels (hard targets)

Training targets that are one label each: the teacher's single answer for a line. The student's loss compares its scores with that one label.

### Soft targets (teacher probabilities)

Training targets that are the teacher's probabilities over all the labels for a line, read from the log-probabilities Ollama reports for its answer, rather than its one answer (`server/modellab/distil/teacher.py`). In the distillation lesson soft against hard was measured on one seed, and the two could not be told apart.

### Teacher-written test (held-back teacher lines)

The tenth of a synthetic set held back from training in the distillation lesson and graded against the teacher's own labels. Its lines come from the same writer as the training lines. In the lesson's recorded run the GPT student did much better on it (75 to 79 of 117) than on the authored test queries (61 to 74 of 210), and 28 per cent of the test queries' words never occur in the training lines, against 4.6 per cent of the held-back lines' words.

### Test-set protection (protect step)

The cleaning step in the distillation lesson that removes any teacher-written line close to a held-back query (development, test or outside the task), by shared three-letter pieces or shared words, before the teacher labels it again (`server/modellab/distil/funnel.py`). It compares letters and words, not meanings, so a line that says the same thing in other words gets through. See [leak](#leak-test-set-contamination).

### Data coverage

How much of the language a task needs appears in its training data: in the distillation lesson, the lengths of the kept lines, their commonest words for each label, and how many of the test queries' words occur anywhere in them.

### Copied mistakes

The cases a teacher got wrong where the student gives the same wrong label. In the distillation lesson they are counted against what an even spread of wrong answers would give, which is worked out, not measured.

### Log-probability (logprobs)

The natural logarithm of the probability a model gave a token: 0 is certain, and the more negative, the less likely. When a request asks for them, Ollama reports each generated token's log-probability and its likeliest alternatives (`top_logprobs`); the distillation lesson asks for 20 and reads them where the label starts (`server/modellab/distil/teacher.py`).

### Unmatched mass

In the distillation lesson's read-out of the teacher's 20 likeliest tokens, the probability that counts for no label: tokens that start no label's name (a word such as "health", or "The"), and whatever lies beyond the 20 listed. A reply with more than half its probability unmatched is unreadable and counts as wrong.

### Wrangler (cf, the Cloudflare command-line tools)

Cloudflare's command-line programs for working with an account from a terminal: Wrangler (run with `npx wrangler`) and the newer `cf`, which Cloudflare's LoRA page recommends for new projects. Each can create a Workers AI fine-tune and upload an adapter's two files to it. Train → Run elsewhere shows Cloudflare's own example commands for an export, with the export's model, name and files put in, as text to copy; the lab runs neither program and sends its own requests itself (`server/modellab/remote_run/by_hand.py`). See [run an adapter elsewhere](run-an-adapter-elsewhere.md).
