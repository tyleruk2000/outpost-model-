# What runs this in real work

In the Agents lab you build things by hand: a loop that calls a model and runs the tools it
asks for, workflows whose steps are fixed in code, a run that waits for your approval, and a
saved record of every request and reply. Outside the lab, people use ready-made tools for
each of these jobs. This guide is a map from each thing you build by hand here to the kind of
tool that does it at larger scale, in seven layers.

For each layer it says what problem the layer solves, where the lab shows that problem and
its hand-built answer, a few tools that do it, each described in one sentence taken from the
tool's own documentation, and what the lab does **not** show.

Read this first: **the lab runs only local models in Ollama on this computer.** It has not
run or measured any hosted model or any of the tools named below, unless a section says so.
The tools are examples, listed in no order; this guide makes no claim about which is best or
most used. Every documentation page was opened on 6 December 2026, and the [sources](#sources)
list each address. Product names change: two of the cloud platforms below had new names on
the day they were read, and one framework said it is no longer maintained, so it is left out.

## The map

```mermaid
flowchart TD
  accTitle: The seven layers, from one model call to watching a whole system
  accDescr: At the bottom, plain code sends one request to a model through a provider SDK. An agent framework adds the loop, the tools and the state around those calls. Durable execution keeps a long workflow's progress so it survives a crash. A batch pipeline orchestrator runs scheduled data and training jobs, a different job from answering one request. A cloud agent platform runs agents as a managed service. The Model Context Protocol connects an application to outside tools and data. Tracing and evaluation tools record every step and measure whether answers are right. Each layer is matched with the screen in the lab where the same problem is solved by hand.
  A["1. Plain code and a provider SDK<br/>Lab: one budgeted call, saved byte for byte"] --> B["2. Agent framework<br/>Lab: tool loop, ReAct, plan and execute, team"]
  B --> C["3. Durable execution<br/>Lab: approval wait and the step journal"]
  D["4. Batch pipeline orchestrator<br/>Lab: dataset, tokeniser, train, evaluate"]
  B --> E["5. Cloud agent platform<br/>Lab: everything runs on this computer"]
  B --> F["6. Tool protocol, MCP<br/>Lab: an MCP server at /mcp and a client in the Agents lab"]
  B --> G["7. Tracing and evaluation<br/>Lab: saved calls, context view, pass rates"]
```

Layer 4 stands apart on purpose: it schedules batch jobs such as training, which is not the
job of answering one person's request while they wait ([below](#4-batch-pipeline-orchestrators)).

## 1. Plain code with a provider SDK

**The problem.** A program needs to send text to a language model and get a reply. A model
offered as a service (a *provider*, such as Anthropic or OpenAI) is reached over the
internet through its API: a documented way for programs to send requests. A **provider SDK**
(software development kit) is a library that makes those requests for you.

**Where the lab shows it.** Every model call in the [Agents lab](http://127.0.0.1:8321/agents)
goes through `Run.call` in `server/modellab/agents/runner.py`: one request to the local Ollama
over HTTP, inside a call budget, with the exact bytes sent and received saved to the run's
folder. The lab writes the request itself with a general HTTP library (`httpx`); it uses no
provider SDK, because it talks only to Ollama on this computer.

**Tools, in their own words.**

- Anthropic Python SDK: "The Anthropic SDK for Python provides access to the Claude API from
  Python applications."
- OpenAI Python library: "The OpenAI Python library provides convenient access to the OpenAI
  REST API from any Python 3.10+ application."

Much real work is this layer alone: ordinary code that calls a model and checks the reply,
with no framework. Anthropic's "Building effective agents" (read 6 December 2026) suggests
"developers start by using LLM APIs directly". The lab's workflows are written this way.

**What the lab does not show.** No hosted model, no API key, no network request beyond the
local Ollama, and no money spent. What a hosted model would score on the lab's tasks is not
measured.

## 2. Agent frameworks

**The problem.** An agent is a loop: the model asks for a tool, the code runs it, the result
goes back, and so on until the model answers. Writing that loop, keeping its state, adding
approval points and passing work between several agents is the same work every time. An
**agent framework** is a library that does it.

**Where the lab shows it.** The [Patterns and context](http://127.0.0.1:8321/agents) tab runs
four agent patterns written by hand (the tool-use loop, ReAct, plan then execute, and a fixed
workflow), and [Planner, workers and judge](http://127.0.0.1:8321/agents/team) runs a team.
The code is `server/modellab/agents/runner.py` and `team.py`: each loop is a few dozen lines.

**Tools, in their own words.**

- LangGraph: "LangGraph is a low-level orchestration framework and runtime for long-running,
  stateful agents." Its overview adds: "LangGraph focuses on orchestration capabilities such
  as durable execution, streaming, and human-in-the-loop."
- OpenAI Agents SDK: "The OpenAI Agents SDK enables you to build agentic AI apps in a
  lightweight, easy-to-use package with very few abstractions."
- Claude Agent SDK: its overview says it "gives you the same tools, agent loop, and context
  management that power Claude Code".

Others whose documentation was read: LlamaIndex Workflows ("A workflow is an event-driven,
step-based way to control the execution flow of an application."), Pydantic AI and CrewAI.

**What the lab does not show.** No framework is installed or run. The lab's loops are short
on purpose so every step can be read; a framework hides some of those steps behind its own
code, and what it adds (or costs) is not measured here.

## 3. Durable execution

**The problem.** A workflow with several model calls and an action that changes something
(sends an email, writes a record) can be stopped part-way: the server restarts, a machine
fails, a person takes a day to approve. Starting again from the top repeats every model call
and, worse, can repeat the action. **Durable execution** saves the workflow's progress after
each step so that it carries on from where it stopped. Temporal's documentation: "Durable
Execution preserves the state and progress of a Workflow Execution as it runs, so that after
a failure the Workflow Execution resumes where it left off."

**Where the lab shows it.** The **Durable steps** workflow on the
[Workflows](http://127.0.0.1:8321/agents/workflows?workflow=durable) tab builds the idea by
hand: a journal in the run's folder after every model call, an interruption at a point you
choose, a resume that replays journalled calls instead of sending them, and a write made once
by an idempotency key ([how it works](agentic-workflows.md#durable-steps-a-journal-and-resume)).
The approval workflow also saves its waiting action in the run's record, so the wait survives
a reload or a restart.

**Tools, in their own words.**

- Temporal: "Temporal is a scalable and reliable runtime for durable function executions",
  which it calls Workflow Executions.
- AWS Step Functions: "With AWS Step Functions, you can create workflows, also called State
  machines, to build distributed applications". Its documentation separates two kinds:
  "Standard workflows have exactly-once workflow execution and can run for up to one year",
  while "Express workflows have at-least-once workflow execution and can run for up to five
  minutes."
- Restate: "Restate is a durable runtime for AI agents, workflows, and backend services."

Also read: Inngest ("Inngest is the platform for building durable workflows and agents that
survive failures"). Some agent frameworks offer it too: LangGraph's line is quoted above, and
LlamaIndex's documentation shows "how to checkpoint workflow context and resume a run after a
restart."

**What the lab does not show.** None of these engines is run here. What a real engine adds
that the lab does not have, from Temporal's documentation: persisted timers ("Timers in
Temporal are persisted, meaning that even if your Worker or Temporal Service is down when the
time period completes", the timer still fires), retries with back-off ("The default Retry
Policy uses exponential backoff"), rules for changing workflow code while runs are under way
(versioning), and many worker processes on many machines ("A Worker Process is responsible
for polling a Task Queue, dequeueing a Task, executing your code in response to a Task").

## 4. Batch pipeline orchestrators

**The problem.** Some work is a pipeline of jobs that runs on a timetable or when new data
arrives: gather a dataset, clean it, train a model, evaluate it, publish a report. Each job
depends on earlier ones, can fail and need re-running, and runs for minutes or hours with no
person waiting. A **batch pipeline orchestrator** keeps the list of jobs and what each
depends on, starts each one when its inputs are ready, and records what ran.

**Where the lab shows it.** The lab's own training pipeline: build a dataset on
[Datasets](http://127.0.0.1:8321/datasets), fit a tokeniser on
[Tokenisers](http://127.0.0.1:8321/tokenisers), train on [Train](http://127.0.0.1:8321/train),
and compare held-back loss on [Runs](http://127.0.0.1:8321/runs). In the lab a person presses
each button in turn; an orchestrator would start each step itself. The [Airflow example](../airflow-pipeline.md)
writes these four steps as plain Python tasks and as an Airflow Dag.

**Tools, in their own words.**

- Apache Airflow: its documentation (version 3.4.0) calls it "an open-source platform for
  developing, scheduling, and monitoring workflows", "such as traditional time based or
  event-triggered batch-oriented data pipelines, machine learning, model training, and agentic
  or LLM-based workloads". It also says: "Airflow is a platform for orchestrating batch
  workflows."
- Dagster: "Dagster is a data orchestrator built for data engineers, with integrated lineage,
  observability," and the sentence goes on to its programming model and testing.
- Prefect: "Prefect is an open-source orchestration engine that turns your Python functions
  into production-grade data pipelines with minimal friction."

**Why this is not what runs an agent loop.** Airflow describes a workflow as a **Dag**: "A Dag
is a model that encapsulates everything needed to execute a workflow", and "A Dag specifies
the dependencies between tasks, which defines the order in which to execute the tasks." Dag
stands for directed acyclic graph: arrows from each task to the tasks that need it, with no
way round in a circle. Its scheduler "handles both triggering scheduled workflows, and
submitting Tasks to the executor to run." So the tasks and their order are written before a
run, and runs are started by a timetable or an event. An agent's loop is different: the model
decides at run time how many times to go round, and a person usually waits for the answer.
Airflow's documentation calls it a platform for batch workflows, and its list of the
workflows it runs now includes "agentic or LLM-based workloads": a task in a Dag can call a
model or run an agent, as plain code (layer 1) would. The Dag around it is still written
before the run and started by a timetable or an event.

**What the lab does not show.** No orchestrator is installed or run here: the Airflow
example's plain Python tasks were run, Airflow itself was not, so nothing about any
orchestrator's speed or behaviour is measured.

## 5. Cloud agent platforms

**The problem.** Running agents for many people needs servers, storage for each
conversation, access control for tools, monitoring and scaling. A **cloud agent platform** is
a managed service from a cloud provider that does this for you.

**Where the lab shows it.** It does not, except in miniature: the lab is its own host. It
runs the loop, checks every tool request (`server/modellab/agents/tools.py`), stores each run
in its data folder, and serves one person on one computer.

**Tools, in their own words.**

- Amazon Bedrock AgentCore: "Amazon Bedrock AgentCore is an agentic platform for building,
  deploying, and operating highly effective agents securely at scale using any framework and
  foundation model."
- Microsoft Foundry Agent Service (the page read was titled "What is Microsoft Foundry Agent
  Service?"): "Foundry Agent Service is a managed platform for building, deploying, and
  scaling AI agents."
- Google's agent platform: the Vertex AI Agent Engine page now carries the title "Gemini
  Enterprise Agent Platform", and says "Bringing AI agents into production requires a
  high-performance runtime and a systematic approach to continuous improvement."

Amazon Bedrock Agents is left out: its own page says "You can no longer sign up for Amazon
Bedrock Agents (now Amazon Bedrock Agents Classic)."

**What the lab does not show.** No cloud service is contacted; the lab connects out only to
the local Ollama, and only when you press a button. Nothing about these platforms' cost,
limits or behaviour is measured here.

## 6. The tool protocol: MCP

**The problem.** Every application that gives a model tools has to describe them, call them
and return their results. Without a shared protocol, each tool is wired into each application
by hand. "MCP (Model Context Protocol) is an open-source standard for connecting AI
applications to external systems." Its specification (version 2026-07-28, the version its
documentation linked to on the day of reading) says "The protocol
uses JSON-RPC 2.0 messages" between hosts ("LLM applications that initiate connections"),
clients ("Connectors within the host application") and servers ("Services that provide
context and capabilities").

**Where the lab shows it.** The lab's three garden tools (`calculate`, `lookup_note`,
`read_file`) are written into each request's tools field by the host, and the host runs them
itself after its checks (`server/modellab/agents/tools.py`): the job MCP standardises, done by
hand. **Agents lab → MCP and code mode** (`/agents/mcp`) does it over MCP: an MCP client in the
lab lists a server's tools with `tools/list`, turns them into the model's tools field (or into
a typed interface for code mode) and sends each call as `tools/call`
(`server/modellab/agents/mcp_client.py`). The server is either the authored practice records or
this lab's own MCP server, which serves four read-only tools over its runs and datasets at
`/mcp` while it is switched on in Settings (`server/modellab/mcp_server/`). See
[agents and MCP](agents-and-mcp.md).

**What the lab does not show.** The Agents tab's client talks only to the lab's own handler,
inside the lab's process; it never opens a connection to another MCP server. The lab's server
offers tools only (no resources, prompts or sign-in through OAuth), and every tool only reads.
The Datasets screen has a separate MCP client, used only to read text from an Outpost library.
The lab offers no shell, network or browser tools.

## 7. Tracing and evaluation

**The problem.** When an agent gives a wrong answer, you need to see each step it took: what
went into each call, what came out, how long it took. That record is a **trace**.
OpenTelemetry's documentation: "Traces give us the big picture of what happens when a request
is made to an application", and "A span represents a unit of work or operation." Then you
need to know how often the system is right, over many runs, against known answers: that is
**evaluation**.

**Where the lab shows it.** Every run in the Agents lab is a trace kept by hand: each request
and reply saved byte for byte with its SHA-256, each tool request with the host's verdict,
each workflow step's input and output, and **Inspect context** for any call. The
[Workflows](http://127.0.0.1:8321/agents/workflows) tab's comparison and the agents'
evaluation table count passes over your runs against answers checked by code.

**Tools, in their own words.**

- LangSmith: "Traces are the record of what your agents did in production."
- Langfuse: "Langfuse is an open-source AI engineering platform" that "helps teams
  collaboratively debug, analyze, and iterate on their AI agent applications."
- Arize Phoenix: "Phoenix helps you understand and improve AI applications by giving you a
  workflow for debugging and iteration."

Also read: Braintrust, which its page calls an observability agent ("It investigates traces and logs to find issues and opportunities, so
you can understand and improve your agents."). OpenTelemetry's conventions for generative AI
had moved to a separate repository on the day of reading, and were not read, so this guide
says nothing about them.

**What the lab does not show.** No tracing service is run; the lab's record lives in its data
folder and is read on its own screens. A handful of runs on a few tasks is not a benchmark.

## Common misunderstandings

- **"An orchestrator's Dag is an agent's loop."** Airflow's documentation lists "agentic or
  LLM-based workloads" among the batch workflows it runs, so a Dag task can call a model or
  run an agent. The Dag itself is fixed before the run and started by a timetable or an
  event; the loop inside an agent is decided by the model as it runs.
- **"You need a framework to build an agent."** The lab's agents are plain code around one
  call function, and Anthropic's article suggests starting with the API directly.
- **"Durable means the model's answer is saved, so it is right."** Durable execution keeps
  progress; it does not check the answer. That is evaluation's job.
- **"MCP makes a tool safe."** A protocol describes how tools are called; checking what a
  tool may do is still the host's job, as in the lab's `tools.py`.

## See it

- **Agents lab → Patterns and context**: the agent loop written by hand (layers 1 and 2).
- **Agents lab → Workflows**: fixed code paths, durable steps interrupted and resumed from a
  journal (layer 3), and the comparison table (layer 7).
- **Agents lab → Planner, workers and judge**: several agents and a judge graded by code.
- **Agents lab → MCP and code mode**: an MCP client listing and calling a server's tools, and
  the lab's own MCP server, switched on in Settings (layer 6).
- **Datasets, Tokenisers, Train, Runs**: the batch pipeline, run by hand (layer 4).

## Read it

- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_run_call`: one model call inside a budget, saved as evidence (layers 1 and 7).
- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_tool_loop`: the loop an agent framework would write for you (layer 2).
- [`server/modellab/agents/tools.py`](../../server/modellab/agents/tools.py), excerpt `agents_host_check`: the host's checks before a tool runs (layer 6).
- [`server/modellab/agents/durable.py`](../../server/modellab/agents/durable.py), excerpt `durable_call`: a step replayed from the journal (layer 3).
- [`server/modellab/agents/durable.py`](../../server/modellab/agents/durable.py), excerpt `durable_effect`: a write made once with an idempotency key (layer 3).

Related guides: [agentic workflows](agentic-workflows.md) and
[designing an agentic workload](designing-an-agentic-workload.md).

## Sources

Each page was opened on 6 December 2026, and opened again by a second agent the same day to
check every quotation against it. Quotations are exact; where a sentence was longer than the
part needed, the quotation stops and the rest is described.

- Anthropic Python SDK, <https://github.com/anthropics/anthropic-sdk-python>.
- OpenAI Python library, <https://github.com/openai/openai-python>.
- Anthropic, "Building effective agents", <https://www.anthropic.com/engineering/building-effective-agents>.
- LangGraph overview, <https://docs.langchain.com/oss/python/langgraph/overview>.
- OpenAI Agents SDK, <https://openai.github.io/openai-agents-python/>.
- Claude Agent SDK overview, <https://code.claude.com/docs/en/agent-sdk/overview>.
- LlamaIndex Workflows, <https://developers.llamaindex.ai/python/framework/module_guides/workflow/>.
- Pydantic AI, <https://pydantic.dev/docs/ai/overview/>; CrewAI, <https://docs.crewai.com/>.
- Temporal: <https://docs.temporal.io/temporal>, <https://docs.temporal.io/workflow-execution>,
  <https://docs.temporal.io/workflow-definition>, <https://docs.temporal.io/activities>, <https://docs.temporal.io/workflow-execution/timers-delays>,
  <https://docs.temporal.io/encyclopedia/retry-policies>, <https://docs.temporal.io/workers>.
- AWS Step Functions, <https://docs.aws.amazon.com/step-functions/latest/dg/welcome.html>.
- Restate, <https://docs.restate.dev/>; Inngest, <https://www.inngest.com/docs>.
- Apache Airflow 3.4.0: <https://airflow.apache.org/docs/apache-airflow/stable/index.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html>.
- Dagster, <https://dagster.io/docs>; Prefect, <https://www.prefect.io/docs>.
- Amazon Bedrock AgentCore, <https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html>;
  Amazon Bedrock Agents, <https://docs.aws.amazon.com/bedrock/latest/userguide/agents.html>.
- Microsoft Foundry Agent Service, <https://learn.microsoft.com/en-us/azure/ai-foundry/agents/overview>
  (its page now gives <https://learn.microsoft.com/en-us/azure/foundry/agents/overview> as its address).
- Google, <https://docs.cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/overview>.
- Model Context Protocol, <https://modelcontextprotocol.io/docs/getting-started/intro> and
  <https://modelcontextprotocol.io/specification/2026-07-28>.
- LangSmith, <https://docs.langchain.com/langsmith>; Langfuse, <https://langfuse.com/docs>;
  Arize Phoenix, <https://arize.com/docs/phoenix>; Braintrust, <https://docs.braintrust.dev/>.
- OpenTelemetry traces, <https://opentelemetry.io/docs/concepts/signals/traces/>.
- Left out: AutoGen, whose page (<https://microsoft.github.io/autogen/stable/>) says "This
  project has been archived and is no longer actively maintained by Microsoft."
