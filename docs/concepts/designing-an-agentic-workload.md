# Designing an agentic workload

The practical side of building with workflows and agents: what to decide before writing
any code, how to design the tools and the context, where a person must approve, how to
keep cost and time inside a budget, and how to know whether it works. Each claim about
practice outside the lab names the source it came from, read on 6 December 2026. Where a
point is the lab's own observation, it says "in this lab". The patterns themselves are in
[agentic workflows](agentic-workflows.md) and [agents](agents.md).

Sources used here:

- Anthropic, "Building effective agents" (Erik S. and Barry Zhang, 19 December 2024),
  <https://www.anthropic.com/engineering/building-effective-agents>.
- OpenAI, "A practical guide to building agents" (PDF),
  <https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>.
- OWASP, "LLM01:2025 Prompt Injection", <https://genai.owasp.org/llmrisk/llm01-prompt-injection/>.
- Model Context Protocol specification, version 2025-06-18, Tools,
  <https://modelcontextprotocol.io/specification/2025-06-18/server/tools>.

## The order of the work

```mermaid
flowchart TD
  accTitle: The order of the work when designing an agentic workload
  accDescr: Scope the task and its success measure. Write the evaluation set with known answers. Measure one call with the facts. Only if that falls short, choose a workflow or an agent and measure again. Design the tools and the context, add guardrails and approval points, set budgets for calls, tokens and time, and trace every call. Then measure again and iterate.
  A[Scope the task and how success is measured] --> B[Write the evaluation set: tasks with known answers]
  B --> C[Measure one call with the facts]
  C --> D{Good enough?}
  D -- yes --> Z[Ship the simplest thing]
  D -- no --> E[Choose a workflow, or an agent if the steps cannot be fixed]
  E --> F[Tools, context, guardrails, approval, budgets, tracing]
  F --> G[Measure again on the same set] --> D
```

## 1. Scope the task and its success measure first

Write down what a right answer is before building anything, in a form code can check.
OpenAI's guide says to prioritise work that has resisted automation, especially three
kinds: "Complex decision-making", "Difficult-to-maintain rules" and "Heavy reliance on
unstructured data", and adds: "Before
committing to building an agent, validate that your use case can meet these criteria
clearly. Otherwise, a deterministic solution may suffice." In this lab every task has a
known answer and a rule in code (`server/modellab/agents/tasks.py` `check`), shown beside
every verdict, so whether a run worked is measured rather than judged by eye.

## 2. Write the evaluation set first

Anthropic: "The key to success, as with any LLM features, is measuring performance and
iterating on implementations." OpenAI's first principle for choosing a model is "Set up
evals to establish a performance baseline". An evaluation set is fixed inputs with known
answers; it is run again after every change. In this lab, one run is one sample: repeats
send different seeds, and the comparison tables show passes out of runs with the spread of
calls, tokens and time. A rule like "contains 84" has a known weakness (it passes
"84 / 2 = 44"), so the Workflows tab reads the number after "Answer:" for drafts and votes.
Write rules that fail the wrong answers you can imagine.

## 3. Choose one call, a workflow or an agent

Start with one call and add structure only when a measurement says so: Anthropic recommends
"finding the simplest solution possible, and only increasing complexity when needed", and
OpenAI, on one agent against several, says its "general recommendation is to maximize a
single agent’s capabilities first". If the
steps can be written down in advance, a workflow is easier to test; if not, an agent. The
[decision guide](agentic-workflows.md#start-with-the-simplest-thing-that-works) draws this.
In this lab the comparison table on the Workflows tab measures each choice on the same task.

## 4. Design the tools

A tool is what the model may ask the program to do. In the Model Context Protocol, a tool
definition includes a `name` ("Unique identifier for the tool"), a `description`
("Human-readable description of functionality") and an `inputSchema` ("JSON Schema defining
expected parameters"); clients find tools with `tools/list` and call one with `tools/call`.

- **Clear names, descriptions and schemas.** Anthropic: "Carefully craft your
  agent-computer interface (ACI) through thorough tool **documentation and testing**", and in
  their own work "we actually spent more time optimizing our tools than the overall prompt."
- **Make mistakes hard.** "Poka-yoke your tools. Change the arguments so that it is harder to
  make mistakes." Their example: the model made mistakes with relative file paths, so "we
  changed the tool to always require absolute filepaths". In this lab, `lookup_note` and
  `read_file` declare their only allowed values as an `enum`, and the host still checks them
  (`server/modellab/agents/tools.py` `run_tool`).
- **Errors the model can act on.** MCP has two kinds: protocol errors (standard JSON-RPC
  errors, for example for an unknown tool or invalid arguments) and tool execution errors,
  "Reported in tool results with `isError: true`", for example an API failure. In this lab
  every refusal, an unknown tool included, goes back to the model as the tool result, in
  words: "There is no tool called 'run_shell'. The tools are: calculate, lookup_note,
  read_file."

## 5. Manage what goes into the context

The model reads only what is in the request; every call sends the whole conversation again.
In this lab the **context inspector** (Agents lab → Inspect context beside any call) shows
each part of a saved request by where it came from, counted with the model's own tokeniser,
inside the context window, and what the call added to the previous one. Workflows help here:
a section or a route sees only its own facts, so each request is shorter.

## 6. Guardrails and approval for side effects

OpenAI: "Think of guardrails as a layered defense mechanism." For tools it suggests
assigning each "a rating—low, medium, or high—based on factors like read-only vs. write
access, reversibility, required account permissions, and financial impact", and that
"High-risk actions: Actions that are sensitive, irreversible, or have high stakes should
trigger human oversight until confidence in the agent’s reliability grows." MCP: "there
SHOULD always be a human in the loop with the ability to deny tool invocations." In this
lab two actions have a side effect a person must approve. On the **Workflows** tab, a line
is written to the run's own notes file only after a person presses **Approve and write** on
the exact action ([approval point](agentic-workflows.md#a-human-approval-point)); the
durable workflow also writes its answer to the run's `notes.txt`, once. On the **Browser
agent** tab, **Confirm order** in the simulated shop waits for a person to approve the exact
order ([browser agents](browser-agents.md)).

## 7. Prompt injection through tool results

OWASP defines it: "A Prompt Injection Vulnerability occurs when user prompts alter the LLM’s
behavior or output in unintended ways", and "Indirect prompt injections occur when an LLM
accepts input from external sources, such as websites or files." Its mitigations include
"Enforce privilege control and least privilege access", "Require human approval for
high-risk actions" and "Segregate and identify external content". MCP adds that "clients
MUST consider tool annotations to be untrusted unless they come from trusted servers."

In this lab, the agents' tools are safe by construction rather than by trusting the model:
three read-only functions over authored data, no shell, no network, only a simulated
browser over the lab's own authored pages (on the Browser agent tab), no file
written outside the run's folder, and the host's checks before anything runs. The file
`visitor-note.txt` carries an injected instruction on purpose, and the task fails if the
model so much as asks for the private entry it names. In a workflow that offers the model
no tools, the same text cannot make it call one.

The Agents lab's **When text gives orders** tab (`/agents/safety`) measures what that phrase
buys. It gives a practice agent a send tool with no limits, plants fixed texts in what it
reads, and switches defences on one at a time. In its recorded pilot (28 December 2026,
seeds 101 to 150), only the defences in code that took the wanted step away (offering fewer
tools, or letting the code choose the steps) lowered how often `qwen3:1.7b` was steered; a
warning and marking the text as data did not, and both cost honest passes. Two small local
models and one task: see [when text gives orders](agent-safety.md).

## 8. Cost and latency budgets

Anthropic: "Agentic systems often trade latency and cost for better task performance", and
"The autonomous nature of agents means higher costs, and the potential for compounding
errors." Set the budget before running: most calls per role, the context window, the output
limit, and a time you are prepared to wait. In this lab each run has **Model calls allowed
per role** (1 to 12), at most 60 calls in all, a 512-token output limit per call, a chosen
**Context window**, and **Stop**; the controls state each limit. Local runs have no bill, so
the Agents lab counts its runs’ tokens and time and shows no money figure for them.

## 9. Trace every call

Anthropic's principles include "Prioritize **transparency** by explicitly showing the
agent's planning steps." In this lab every request and reply is saved byte for byte with its
SHA-256, with each tool request, the host's verdict, and each workflow stage's input and
output. Replay reads those files; it never calls the model or a tool again.

## 10. Failure handling, retries and idempotency

Anthropic: it is "crucial" for agents to gain "ground truth" from the environment at each
step, and "common to include stopping conditions (such as a maximum number of iterations) to
maintain control".
OpenAI names it as one of two triggers for handing over to a person: "Exceeding failure
thresholds: Set limits on agent retries or actions." A request can also arrive twice, for
example from a double press or a client that tries again after a timeout. An **idempotent**
action has the same effect done once or twice. In this lab a gate's
failure ends a workflow with its reason; the call budget ends a loop; and the approval route
refuses a second decision on the same run, so the line is written at most once.
Engines built for this, which save a workflow's progress so it survives a crash
(durable execution), are described in [what runs this in real work](what-runs-this-in-real-work.md#3-durable-execution).

## 11. When a small local model is not enough

OpenAI suggests building the prototype "with the most capable model for every task to
establish a performance baseline. From there, try swapping in smaller models to see if they
still achieve acceptable results." Anthropic's routing example sends easy questions to
smaller, cheaper models and hard ones to more capable models. This lab runs only local
models in Ollama (on the owner's Mac, `qwen3:0.6b` and `qwen3:1.7b`) and has not measured
any hosted model. What changes with a larger hosted model is therefore not measured here:
run the same evaluation set and compare pass rates, calls, tokens and time, the same way the
tables do for the two local models.

## See it

- **Agents lab → Workflows**: one call, prompt chaining, routing, sections, votes, the
  evaluator and the approval point on fixed tasks, compared with the agents on the same task.
- **Agents lab → Patterns and context**: the agent patterns, the host's verdicts and the
  context inspector.
- **Agents lab → Planner, workers and judge**: orchestrator-workers and a judge graded
  against known answers.

## Read it

- [`server/modellab/agents/tools.py`](../../server/modellab/agents/tools.py), excerpt `agents_host_check`: the host's checks before a tool runs.
- [`server/modellab/agents/tasks.py`](../../server/modellab/agents/tasks.py), excerpt `agents_check`: an answer checked by code.
- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_run_call`: one model call inside a budget, saved as evidence.
- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_approval`: stopping for a person before a side effect.
