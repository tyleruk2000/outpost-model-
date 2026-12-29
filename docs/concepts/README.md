# Concept guides

One guide per idea, in the order the ideas build on each other: the path text takes
into a model, how the model learns, and then how it writes. Each guide has the idea in
plain words, the arithmetic with tensor shapes in this code's own names, where to **see
it** in the app, where to **read it** in the code, and the misunderstandings people
commonly have.

| # | Guide | In one line | See it | Read it |
| --- | --- | --- | --- | --- |
| 1 | [Tokens](tokens.md) | Text cut into tokens, each given a number. | Tokenisers; Explore, Tokens | `tokenisers/char.py`, `tokenisers/bpe.py` |
| 2 | [Embeddings](embeddings.md) | Each id looked up as a vector, plus one for its position. | Explore, Embeddings | `model/gpt.py` |
| 3 | [Attention](attention.md) | Each token gathers from the tokens before it. | Explore, Attention | `model/gpt.py` |
| 4 | [The residual stream](residual-stream.md) | Blocks add to a running vector; the logit lens reads it early. | Explore, Layers | `model/gpt.py` |
| 5 | [Loss and gradients](loss-and-gradients.md) | How wrong the guesses were, and which way to move every weight. | Runs | `training/loop.py`, `model/gpt.py` |
| 6 | [The optimiser and learning rate](optimiser-and-learning-rate.md) | How a gradient becomes a step, and how big. | Runs; Train | `training/schedule.py`, `training/loop.py` |
| 7 | [Sampling](sampling.md) | How a trained model writes: temperature, top-k, one random pick. | Explore, Next-token odds and Step through; Chat | `model/sampling.py` |
| 8 | [The key-value cache](kv-cache.md) | Keeping earlier keys and values so each step runs one token. | Explore, Step through | `model/sampling.py`, `model/gpt.py` |
| 9 | [Context](context.md) | Everything the model can see, re-sent each time; what does not fit is dropped. | Chat | `chat/routes.py`, `model/sampling.py` |
| 10 | [Following one token](following-one-token.md) | Follow a saved checkpoint’s real calculations in order. | Explore → Walkthrough | `inspect/trace.py`, `model/gpt.py` |
| 11 | [Neurons, layers and the MLP](neurons.md) | Multiply one input vector by a neuron’s weights and apply GELU. | Learning path; Explore → Neurons | `inspect/neuron_lesson.py`, `model/gpt.py` |
| 12 | [One training step](one-training-step.md) | Follow one batch through loss, gradients and a weight update. | Runs → One step | `training/one_step.py`, `training/loop.py` |
| 13 | [Attribution and ablation](attribution-and-ablation.md) | Split up a score or recompute after switching a component off. | Explore → Which parts made the answer | `inspect/attribution.py`, `model/edits.py` |
| 14 | [Surprise](surprise.md) | Read the probability the model gave each actual next token. | Explore → Surprise | `inspect/surprise.py` |
| 15 | [GPU infrastructure](gpu-infrastructure.md) | Relate arrays and processor work to memory, bandwidth and timing. | Runs → Hardware and Where the time goes | `hardware.py`, `training/timing.py` |
| 16 | [Thinking models](thinking-models.md) | Text a model writes before its answer: switched on and off, counted and timed. | Knowledge-base lab → Thinking on and off | `thinking/runs.py`, `thinking/template.py` |
| 17 | [Context and model comparison](context-and-comparison.md) | What Outpost puts in a model's context, counted per part; the same request replayed to other local models. | Outpost recorder → What was in the context; Compare models | `outpost_chat/context.py`, `outpost_chat/replay.py` |
| 18 | [One training format](one-training-format.md) | Every source becomes rows of the same six columns before training. | Datasets → One format for every source | `datasets/extract.py`, `datasets/formats.py`, `datasets/one_format.py` |
| 19 | [Agents](agents.md) | A model in a loop with tools: patterns, failures, the context of each call, a planner, workers and a judge. | Agents lab | `agents/runner.py`, `agents/tools.py`, `agents/team.py` |
| 20 | [Agentic workflows](agentic-workflows.md) | Code paths around a model: chaining with gates, routing, sections, votes, evaluator and optimiser, approval; when each beats one call or an agent. | Agents lab → Workflows | `agents/workflows.py` |
| 21 | [Designing an agentic workload](designing-an-agentic-workload.md) | Scope, evaluation set, tools, context, guardrails, approval, budgets, tracing and retries, with sources. | Agents lab | `agents/tools.py`, `agents/workflows.py` |
| 22 | [What runs this in real work](what-runs-this-in-real-work.md) | From each thing built by hand in the Agents lab to the kind of tool that does it at scale: provider SDKs, agent frameworks, durable execution, batch orchestrators, cloud platforms, MCP, tracing. | Agents lab | `agents/runner.py`, `agents/tools.py` |
| 23 | [Classic models](classic-models.md) | Logistic regression, decision trees, gradient boosting, k-means and least squares on your own data, beside the count model and a GPT. | Classic models | `classic/table.py`, `classic/tree.py`, `classic/boosting.py` |
| 24 | [Browser agents](browser-agents.md) | A goal, the page as text, one action at a time, the host's checks, an approval point and an outcome checked on the site, in a simulated browser over an authored shop. | Agents lab → Browser agent | `agents/browser.py`, `agents/browser_runs.py` |
| 25 | [Learn or look up](learn-or-look-up.md) | The same questions answered by a model trained on notes and by retrieval; what happens when a note changes. | Knowledge-base lab → Learn or look up | `learn_lookup/runs.py`, `learn_lookup/arms.py` |
| 26 | [A fleet of machines](a-fleet-of-machines.md) | Send a run to another computer running the lab, follow it, compare it with the same run here; what the signed messages protect. | Machines; a run's page → Run these settings on another machine | `fleet/protocol.py`, `fleet/send.py`, `fleet/compare.py` |
| 27 | [Agents that sleep](agents-that-sleep.md) | One agent as a folder of files with no process between messages, woken by a message or its own timer, carrying on after a real process kill without repeating a call or a change; measured on the Mac. | Agents lab → An agent that sleeps | `agents/actor_turn.py`, `agents/actor_host.py` |
| 28 | [Agents and MCP](agents-and-mcp.md) | The lab as an MCP server for other programs, an MCP client in the Agents lab, and the same tasks by tool calls and by code mode in the lab's own interpreter, measured on two small models. | Settings → MCP server; Agents lab → MCP and code mode | `mcp_server/protocol.py`, `agents/code_mode/interpreter.py` |
| 29 | [An AI gateway](an-ai-gateway.md) | One place in front of the local models: a request log, an exact-match cache, a rate limit per caller, time limits and a fallback, with what each did to latency and to the calls that reached the model, measured on a busy Mac. | Agents lab → A gateway | `agents/gateway/core.py`, `agents/gateway/cache.py` |
| 30 | [When text gives orders](agent-safety.md) | Planted text in what an agent reads, a code judge that counts honest pass, steered and harm done apart, and which defences hold in code; measured on two small models. | Agents lab → When text gives orders | `agents/safety/practice_tools.py`, `agents/safety/judge.py` |
| 31 | [Distillation](distillation.md) | A large local model writes and labels queries, code cleans them and protects the held-back ones, and two small students learn from the result; scored once on authored queries the teacher never wrote, measured on the Mac. | Build with models → Teach a small model | `distil/topics.py`, `distil/teacher.py`, `distil/train.py` |
| 32 | [Activation patching](activation-patching.md) | Copy one activation from a prompt's run into a run of a prompt that differs in one fact, and measure how much of the first answer comes back; beside how different the runs are, a linear probe and switching parts off; measured on the lab's copying task and on a model trained on the built-in sample. | Look closer → Swap one activation | `interventions/hooks.py`, `interventions/metric.py`, `interventions/copying.py` |
| 33 | [Inside a reply](inference-internals.md) | What the key-value cache, batching, the sampling settings and a JSON grammar each change about the work of a reply and the words that come out, measured on two Small GPTs on a busy Mac, with the same record cards asked of a local Qwen3 from the outside. | Look closer → Inside a reply | `inference/cache_lab.py`, `inference/batched.py`, `inference/constrained.py` |
| 34 | [Is it better? Scoring a model on a test set](evaluation.md) | A test set with a part kept unseen, four code scorers side by side, a pass rate with its interval and the rule for when none is shown, two settings compared case by case, how many cases a difference needs, and a model as a judge. | Build with models → Evaluation lab | `evaluation/stats.py`, `evaluation/scorers.py`, `evaluation/looks.py` |
| 35 | [A narrow model for a search box](narrow-models.md) | One typed word corrected by a rule, a counted corrector and the Tiny GPT, scored once on slips written by hand, with completion, costs beside Outpost's 140 ms wait, and a prompted local model on the development slips; measured on the Mac. | Build with models → A narrow model for a search box | `narrow/rule.py`, `narrow/counted.py`, `narrow/evaluate.py` |

Paths are under `server/modellab/`. The app itself carries shorter versions of the same
explanations, in each screen's "What you are looking at" panel, with the code beside
them.

For what the size shown in **Train** counts, begin with [What are parameters?](parameters.md).

Start with the [Learning path](http://127.0.0.1:8321/learn) or follow the
[walkthrough](../walkthrough.md) with the app open. Use the
[glossary](../glossary.md) to look up new terms.
