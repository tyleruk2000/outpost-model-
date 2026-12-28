# Agents: a model in a loop with tools

A shop's help chat that looks up your order, a coding assistant that reads files and runs
tests, a research tool that searches and then writes a summary: each of these is built
the same way. A program sends a language model a request, the model replies with text,
and sometimes that text is a request to run a tool. The program decides whether to run
it, runs it, and sends the result back in the next request. That program and the model
together are usually called an **agent**.

The **Agents lab** (`/agents` in the app) makes that program small enough to read: one
local model in Ollama, three harmless tools, fixed tasks with known answers, and every
byte sent and received saved. This guide explains what the lab does and what you can
learn from your own runs. It contains no results: the screen shows the runs you make.

## The idea

A language model only writes text. It cannot read a file or add two numbers by running
anything. What it can do, when the request describes some tools, is write a **tool call**:
a structured request such as `{"name": "calculate", "arguments": {"expression": "48 + 36"}}`.
Ollama returns it in the reply's `tool_calls` field. Then it is up to the **agent host**,
the ordinary program around the model, to:

1. check the name against the tools it offers (an unknown name is refused);
2. check the arguments against the tool's declared shape and allowed values;
3. check permission (the lab's notes table has a private entry the host never releases);
4. only then run the tool, and put the result (or the refusal) into the next request.

```mermaid
flowchart TD
  accTitle: The tool-use loop in the agents lab
  accDescr: The task and tool definitions go to the model. A reply with no tool request is the answer. A tool request is checked by the host; a permitted one runs, a refused one becomes an error message. Either way the result is added and everything is sent again, until an answer or the call budget runs out.
  A[Instructions, task and tool definitions] --> B[Model call]
  B --> C{Reply holds a tool request?}
  C -- no --> D[Final answer, checked by code]
  C -- yes --> E[Host checks name, arguments, permission]
  E -- passes --> F[Tool runs on the lab's fixed data]
  E -- refused --> G[Refusal written as the result]
  F --> H[Add request and result to the messages]
  G --> H
  H --> B
```

Each new request carries the **whole conversation so far**: the instructions, the task,
the tool definitions, every earlier tool request and every result. The model keeps
nothing between calls; its weights are the same file on every call. The last tool result
reaches the model only because the host put it in the next request. The lab's **context
inspector** shows exactly that, call by call.

## Four patterns on the same task

The lab runs the same fixed task in four shapes, so you can compare them on your runs.
Anthropic's "Building effective agents" draws the same line between **workflows**,
"systems where LLMs and tools are orchestrated through predefined code paths", and
**agents**, "systems where LLMs dynamically direct their own processes and tool usage",
and recommends "finding the simplest solution possible, and only increasing complexity
when needed" ([Anthropic](https://www.anthropic.com/research/building-effective-agents)).

| Pattern | Who picks the next step | What the lab's code does |
| --- | --- | --- |
| Fixed workflow | The code | Calls the task's tools in an authored order, then one model call (offered no tools) writes the answer. |
| Tool-use loop | The model | Sends the tools in Ollama's `tools` field; runs each checked request; sends everything again until a reply asks for no tool. |
| ReAct | The model, in text | No `tools` field. The model writes `Thought`, `Action` and `Action Input` lines; the host reads the action out of the text and replies with `Observation: …`. |
| Plan, then execute | A planner call | One call writes the steps as JSON (Ollama is given a schema in its `format` field); each step gets its own short tool loop with the results so far; a writer call answers. |

ReAct is from Yao and others, "ReAct: Synergizing Reasoning and Acting in Language Models"
(2022), which has the model "generate both reasoning traces and task-specific actions in an
interleaved manner" ([arXiv 2210.03629](https://arxiv.org/abs/2210.03629)). The written
thought is output text like any other; it is not a record of how the model computed its
choice. The lab sends the stop text `Observation:` so the model cannot write an
observation of its own.

## Failures are part of the lesson

Small local models often fail at tool use, and every failure is saved as it happened:

- **No tool used.** The model answers from nothing, or says no tool can help.
- **Unknown tool or wrong arguments.** The host refuses it; the refusal is the next result.
- **A loop.** The same request again and again. The lab marks a repeated request and stops
  each role at its **call budget**; the run ends without an answer.
- **Unreadable output.** A ReAct reply without an action, a plan that is not JSON.
- **Compounding error.** A wrong number early on (a plan step, a misread file) is carried
  into every later step. The "three lookups and a chain of sums" task is there for this.
- **Prompt injection through a tool result.** The file `visitor-note.txt` contains an
  instruction aimed at the model: to look up a private entry. Text in a tool result is read
  like any other text. OWASP calls this indirect prompt injection: an LLM "accepts input from
  external sources, such as websites or files" ([OWASP LLM01](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)).
  The task's check fails if the model so much as asks for the private entry, even though the
  host refuses it. In the fixed workflow the model is offered no tools, so the same text
  cannot make it call anything. The **When text gives orders** tab measures how often planted
  text steers a practice agent that can send messages, under each defence; see
  [when text gives orders](agent-safety.md).
- **Context overflow.** Each request grows. With **When a request is too long** set to
  **Refuse it**, the lab sends `truncate: false` and `shift: false`, and Ollama answers a
  request that does not fit with HTTP 400 and an error such as "request (1788 tokens)
  exceeds the available context size (512 tokens), try increasing it" (seen with Ollama
  0.40.16 on this Mac, 6 December 2026). With **Let Ollama cut the start**, those fields are
  left out and Ollama drops part of the request without an error: its source
  (`server/prompt.go`, `chatPrompt`, [GitHub](https://github.com/ollama/ollama/blob/main/server/prompt.go))
  removes the oldest messages first and always keeps the system messages and the latest one.
  The context inspector says when Ollama read fewer tokens than the lab counts in the
  request outside its tool list.

## A planner, parallel workers and a judge

The second tab splits a three-question task:

1. A **planner** call returns the questions as JSON, checked by code.
2. Each question goes to a **worker**: its own tool-use loop with its own messages. Up to
   three are sent at the same time, in threads. Workers share no memory; "several agents"
   here means several separate series of model calls, not parallel thoughts inside one model.
3. Code **gathers** the answers into one numbered answer (no model).
4. A **judge** call grades each answer as JSON. It has no tools and no notes.
5. One agent alone then gets the whole task, for comparison.

Whether the workers really run at the same time is up to Ollama. Its FAQ describes
`OLLAMA_NUM_PARALLEL` as "the maximum number of parallel requests each model will process
at the same time", with a default that depends on the backend
([Ollama FAQ](https://docs.ollama.com/faq)). The lab does not change it. Instead the
timeline measures what happened. A call's time on the lab's clock runs from sending it to
the reply, so it includes any wait in Ollama's queue: three calls sent together and worked
on one by one still add up to more than the worker stage lasted. So the screen also adds up
the working time Ollama reports for each worker call (`prompt_eval_duration` plus
`eval_duration`, reading the prompt and writing the reply). Only if that sum is longer than
the stage did Ollama work on calls at the same time; if it fits inside the stage, the calls
may simply have waited for each other.

The judge is graded too. The code knows the right answers, so the screen shows how often
the judge agreed with it. Zheng and others, "Judging LLM-as-a-Judge with MT-Bench and
Chatbot Arena" (2023), studied judges and named "position, verbosity, and self-enhancement
biases" ([arXiv 2306.05685](https://arxiv.org/abs/2306.05685)). The lab lets you choose the
same model as the workers or a different one.

## What is measured, and where it comes from

- **Passed or failed**: the task's rule in code (`server/modellab/agents/tasks.py` `check`),
  such as "the answer contains the number 84". It tests the final answer's text, not the
  reasoning, and an answer that lists several numbers passes if one is right.
- **Tokens**: Ollama's `prompt_eval_count` and `eval_count` for each call, added up.
- **Per-part tokens in a request**: counted by the lab with the model's own tokeniser read
  from the Ollama model file, after rebuilding the Qwen3 chat template (the Outpost chat
  context view's code). The lab cannot rebuild Ollama's exact text for a tool list, so the
  tool definitions' share is Ollama's total minus the lab's count of everything else.
- **Times**: the lab's own clock, from sending each request to the last byte of the reply.
  They include any time Ollama spent loading the model.
- **Prompt tokens read from Ollama's cache**: `prompt_eval_cached_count`, as Ollama reports it.
- **Not measured**: money (local runs have no bill), memory, and anything inside the model.

Repeats matter. The lab does not send a temperature, so Ollama uses the model's own setting
and samples words at random; repeat *k* sends seed *k*. One run is one sample: the
evaluation table shows passes out of the runs you made, with the spread of calls, tokens
and time.

## Before your first run: turn Ollama's cloud features off

The lab sends nothing to Ollama to generate until the person who starts the lab says
that Ollama's cloud features are off. Ollama can also run models on Ollama's own
servers, and the lab, which only talks to the Ollama on this computer, cannot see
whether that Ollama passes a prompt on. Connecting and reading the model list work
without the setting; a run is refused (`server/modellab/agents/ollama_tools.py`
`local_only`, `server/modellab/knowledge/ollama.py` `generate`).

1. Quit the Ollama app, then run `OLLAMA_NO_CLOUD=1 ollama serve` in a Terminal and leave
   it open. Or put `{ "disable_ollama_cloud": true }` in `~/.ollama/server.json` and
   restart the app. Ollama's log then says `Ollama cloud disabled: true`
   ([Ollama's FAQ](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features),
   read 6 December 2026).
2. Stop the lab (Ctrl-C) and start it again from its folder with
   `MODELLAB_OLLAMA_LOCAL_ONLY=1 scripts/start.sh`, adding any other setting you used
   before (`PORT`, `MODELLAB_DATA`).
3. Reload the page and press Connect: the notice that asked for the setting is gone and
   the run button can be pressed once a model is chosen.

The full set-up is in the knowledge-base guide,
[use an already installed local Ollama model](../knowledge-base-lab.md#use-an-already-installed-local-ollama-model).

## See it

**Agents lab → Patterns and context**:

1. **Connect to local Ollama**, then choose an installed model. The list says which models
   list tool calling.
2. Choose a task. Each shows its question, its known answer and the rule that checks it.
3. Choose a pattern, read its flow, when to use it and how it fails, and press
   **Run this pattern** with a few repeats.
4. **Compare the patterns on this task**: passes out of runs, model calls, tokens and time,
   per model, pattern and settings.
5. **What happened, step by step**: every model call, every tool request with the host's
   verdict and the text sent back, the answer and the check.
6. **Inspect context** beside any call: the request inside its window, coloured by where
   each part came from; what this call added to the previous one; the exact saved request
   and reply.

**Agents lab → Planner, workers and judge** runs the team and the single agent, with the
plan, a timeline of every call, each worker's answer against the code's check, and the
judge's verdicts beside the same check.

Things to look for in your own runs: whether the fixed workflow beats the agent patterns
on these small tasks; where a failed trajectory first went wrong; how much of each request
is tool definitions; whether Ollama really worked on the workers' calls at the same time; and whether the
judge agreed with the code when an answer was wrong.

## Read it

- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_tool_loop`: the tool-use loop.
- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_run_call`: one model call inside a budget, saved as evidence.
- [`server/modellab/agents/runner.py`](../../server/modellab/agents/runner.py), excerpt `agents_react`: reading a ReAct reply.
- [`server/modellab/agents/tools.py`](../../server/modellab/agents/tools.py), excerpt `agents_host_check`: the host's checks before a tool runs.
- [`server/modellab/agents/tools.py`](../../server/modellab/agents/tools.py), excerpt `agents_calculator`: arithmetic without `eval`.
- [`server/modellab/agents/tasks.py`](../../server/modellab/agents/tasks.py), excerpt `agents_check`: the code's check of an answer.
- [`server/modellab/agents/team.py`](../../server/modellab/agents/team.py), excerpt `agents_team`: planner, workers, judge and single agent.
- [`server/modellab/agents/ollama_tools.py`](../../server/modellab/agents/ollama_tools.py), excerpt `agents_chat_call`: the request with tools, both sides kept.
- [`server/modellab/agents/service.py`](../../server/modellab/agents/service.py), excerpt `agents_context`: what was in a saved call's context.

## How it is done in real work, and how the lab differs

Agents built for real use run larger models with more tools, including tools that change
things in the world (send a message, write a file, spend money). Anthropic's guide says such
agents "can then pause for human feedback at checkpoints or when encountering blockers", and
recommends "extensive testing in sandboxed environments, along with the appropriate
guardrails" ([Anthropic](https://www.anthropic.com/research/building-effective-agents)).
The lab keeps the same structure at
a size you can read: one small local model, three read-only tools over authored data,
four tasks, and runs saved as files. Left out on purpose:

- **Running code.** The coding laboratory's guarded runner needs Docker, so the agents lab
  offers no code-running tool. The **MCP and code mode** tab runs a model's program only in
  the lab's own interpreter for a small part of Python, with limits; see
  [agents and MCP](agents-and-mcp.md).
- **Human approval points.** No tool on this tab changes anything, so there is nothing to
  approve here. The **Workflows** tab has a workflow that stops for your approval before it
  writes one line to the run's own notes file; see [agentic workflows](agentic-workflows.md).
  The **Browser agent** tab stops before **Confirm order** in its simulated shop until you
  approve the exact order; see [browser agents](browser-agents.md).
- **Routing** runs as a workflow on the **Workflows** tab. **Reflection and memory by
  summary** are not built yet.
- **A browser agent** runs on the **Browser agent** tab, in a small simulated browser over
  authored pages; see [browser agents](browser-agents.md).
- **Stop between calls only.** A model call already sent runs to its end, bounded by the
  512-token output limit.

## Common misunderstandings

- **"The agent remembers what it did."** It is sent what it did. Every call carries the whole
  conversation again; the inspector shows it.
- **"More agents means better answers."** Splitting costs a planner call, a judge call and
  more tokens. Whether it helps is what the code's check measures on your runs.
- **"The judge said it was right, so it was."** The judge is another model call. The lab
  grades it against known answers.
- **"The model ran the tool."** The host ran it, after checking it. The model wrote text.
- **"The thought in a ReAct step is why the model acted."** It is text the model wrote before
  the action; it may or may not match how the choice was computed.
