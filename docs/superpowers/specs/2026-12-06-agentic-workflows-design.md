# Agentic workflows

Proposed and decided 6 December 2026, under the owner's delegation ("I trust you to make
most decisions"). Extends the Agents lab (`docs/superpowers/specs/2026-12-05-agents-lab-design.md`,
epic `lab-lsz`). The owner asked for "agentic workflows" as the term is used in practice, and
for guides on the common patterns.

## Decision: a Workflows tab in the Agents lab, not a new lab

A third tab, **Workflows** (`/agents/workflows`), beside **Patterns and context** and
**Planner, workers and judge**. Reasons:

- The source the field cites most for these names, Anthropic's "Building effective agents"
  (Erik S. and Barry Zhang, 19 December 2024, read 6 December 2026 at
  <https://www.anthropic.com/engineering/building-effective-agents>), defines workflows and
  agents against each other: "Workflows are systems where LLMs and tools are orchestrated
  through predefined code paths", while agents "dynamically direct their own processes and
  tool usage". The lesson is the comparison, so both belong on one screen and one task.
- Everything a workflow needs already exists and is reviewed: the budgeted model call that
  saves both sides byte for byte (`runner.py` `Run.call`), the fixed safe tools and the
  host's checks (`tools.py`), tasks with known answers checked by code (`tasks.py`), repeat
  runs with seeds, Stop, the data reset's wait for `agents-*` threads, and the context
  inspector. A second lab would copy all of it.
- Orchestrator-workers is already built as `/agents/team`. The Workflows tab links to it and
  explains the one difference from sectioning (who decides the parts), instead of building it
  twice.

## What the person sees and does

1. **Workflows or agents?** A drawing of the line between them, the augmented LLM (one call
   given what it needs), and the source's advice to start simple.
2. **Choose a workflow**: one call with the facts (the baseline), prompt chaining, routing,
   parallel sections, parallel votes, evaluator and optimiser, a human approval point, and a
   card that links to the planner, workers and judge for orchestrator-workers.
3. **Choose a task** from those that workflow can run; each has a known answer and a rule in
   code. Some tasks are designed to provoke the pattern's failure (a question that a router is
   likely to send the wrong way). Where a failure cannot be provoked reliably with a small
   model, the screen offers **Break a step on purpose**: the lab replaces one intermediate
   output with an authored wrong one, says so on the step, and the person watches whether the
   gate or the evaluator catches it.
4. **Run it** with the shared settings (repeats, calls per role, context window, overflow) and
   the workflow's own (votes, rounds).
5. **The run as a diagram**: the workflow's real steps drawn in SVG; the person's run flows
   through it (each step marked done, stopped by a gate, skipped, waiting, failed). Choosing
   a step shows its exact input and output, its tokens (Ollama's counts) and time (the lab's
   clock), the gate's verdict, and **Inspect context** for any model call in it. A list of the
   same steps is the text alternative.
6. **Parallel, measured**: for sections and votes, the stage's span on the lab's clock against
   the sum of Ollama's own working time. The agents lab measured that Ollama on this Mac
   computed three simultaneous requests one after another; the screen says "sent together"
   and only says "computed at the same time" when the numbers show it.
7. **Approval**: the approval workflow stops before a tool that writes one line to the run's
   own `notes.txt`. The exact tool and line wait on the screen with **Approve and write** and
   **Reject**. The pending state is in the run's saved record, so it survives a reload or a
   server restart. Rejecting writes nothing.
8. **Compare on this task**: passes out of runs, model calls, tokens and time for every
   workflow, every agent pattern and the team on the same task id, from the person's runs.

## What they learn, with real-world names

Workflow against agent; the augmented LLM; prompt chaining and gates; routing and misroutes;
parallelisation by sectioning and by voting; orchestrator-workers; evaluator-optimiser and a
judge that approves a wrong answer; human-in-the-loop approval for a side effect; evaluation as
a pass rate over repeats against known answers; the cost of each pattern against one call.

## What is real and measured

Tokens are Ollama's `prompt_eval_count` and `eval_count`; working time is Ollama's
`prompt_eval_duration` plus `eval_duration`; wall time is the lab's clock. Passed or failed is
the task's rule in code. A route is right or wrong against the route the task was written for.
The evaluator's verdict each round is compared with the code's check of that round's answer.
Nothing is pre-recorded: the screen shows the person's runs. Not measured: money, memory,
anything inside the model.

## How it is done in real work, and where the lab's version differs

Real systems use larger hosted models, many tools, model routers and queues for human review.
The lab uses one or two small local models (`qwen3:0.6b`, `qwen3:1.7b`), the agents lab's three
read-only tools over authored data, and a side effect that only writes a line inside the run's
own folder. Parallel calls go to one local Ollama, which decides whether to compute them at
once. The lab has not measured any hosted model. Sources opened for the guides, each read
6 December 2026: Anthropic (above); OpenAI, "A practical guide to building agents" (PDF at
<https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>);
OWASP LLM01:2025 Prompt Injection (<https://genai.owasp.org/llmrisk/llm01-prompt-injection/>);
Model Context Protocol tools specification 2025-06-18
(<https://modelcontextprotocol.io/specification/2025-06-18/server/tools>); ReAct
(<https://arxiv.org/abs/2210.03629>, already cited by the agents guide).

## What exists already

The Agents lab (above), `docs/concepts/agents.md`, `docs/real-world/agents.md`, the Map's
Engineering patterns tab (`web/src/features/map/patterns.ts`).

## What will be built

- Server `server/modellab/agents/workflows.py` and `workflows.json`: the workflows above as
  functions on the existing `Run`; batches of kind `workflow` through the existing
  `AgentsLab.start`; `POST /api/agents/runs/{id}/approval`. Tests with a scripted fake Ollama;
  a real-Ollama test opt-in with `MODELLAB_TEST_REAL_OLLAMA=1`.
- Web `web/src/features/agents/WorkflowsTab.tsx` and friends; control entries in
  `controls/agents.ts`; Vitest for loading, empty, error, the diagram, approval and the
  comparison; an e2e spec.
- Guides `docs/concepts/agentic-workflows.md` and `docs/concepts/designing-an-agentic-workload.md`;
  glossary terms; Engineering patterns rows marked "Runs here"; learning path, Map, README,
  current state.

## Out of scope

Hosted models; tools with effects outside the run's folder; shell, network or browser tools;
MCP servers (explained in the guide, not run); a model router choosing between hosted model
sizes (explained, not run: the lab has two small local models only); any claim about hiring.
