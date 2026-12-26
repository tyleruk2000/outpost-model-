# Agentic workflows: code paths around a model

"Agentic workflows" names a family of ways to build with language models in which the
**code** decides the steps and the model does one bounded job at each. This guide explains
each common pattern, when to use it, how it fails, what it costs and how to evaluate it,
and where to run it in the lab: the **Workflows** tab of the Agents lab
(`/agents/workflows`). It contains no results: the screen shows the runs you make.

The names come from Anthropic's "Building effective agents" by Erik S. and Barry Zhang
(19 December 2024, <https://www.anthropic.com/engineering/building-effective-agents>, read
6 December 2026). The page itself notes that "Much of the tooling landscape described in
this post has changed since December 2024"; the patterns are what this guide uses. Every
quotation below is from that article unless another source is named.

## Workflows and agents

The article calls both **agentic systems** and draws one line through them:

- "Workflows are systems where LLMs and tools are orchestrated through predefined code paths."
- Agents are systems where "LLMs dynamically direct their own processes and tool usage,
  maintaining control over how they accomplish tasks."

The question to ask of any design is: **who decides the next step, the code or the model?**

```mermaid
flowchart LR
  accTitle: A workflow and an agent side by side
  accDescr: In a workflow the code runs step one, step two and step three in an order fixed before the run, and calls the model for one job at a time. In an agent the model chooses the next step, the host runs the tool it asked for, and the result goes back to the model, until it answers.
  subgraph WF["Workflow: the code decides"]
    W1[Step 1] --> W2[Step 2] --> W3[Step 3]
  end
  subgraph AG["Agent: the model decides"]
    A1[Model chooses a tool] --> A2[Host runs it]
    A2 -- result --> A1
  end
```

The lab has both, on the same tasks: the agents on **Patterns and context** and
**Planner, workers and judge**, the workflows on **Workflows**. The
[agents guide](agents.md) explains the agent side.

## The building block: the augmented LLM

"The basic building block of agentic systems is an LLM enhanced with augmentations such as
retrieval, tools, and memory." In the lab's Workflows tab, the code reads the notes and
files a task needs (retrieval done by code) and one model call answers. That is the first
workflow, **One call with the facts**, and every other workflow is measured against it.

## Start with the simplest thing that works

The article's advice: "we recommend finding the simplest solution possible, and only
increasing complexity when needed", because "Agentic systems often trade latency and cost
for better task performance". When more is needed, "workflows offer predictability and
consistency for well-defined tasks", and "agents are the better option when flexibility and
model-driven decision-making are needed at scale". For many applications, "optimizing
single LLM calls with retrieval and in-context examples is usually enough." And: "you should
consider adding complexity *only* when it demonstrably improves outcomes."

```mermaid
flowchart TD
  accTitle: Choosing between one call, a workflow and an agent
  accDescr: Start with one model call given the facts it needs. Measure its pass rate on a fixed set of tasks with known answers. If it is good enough, stop. If not, and the steps can be written down in advance, try a workflow and measure again. Only if the steps cannot be known in advance, try an agent, with a step budget, and measure again.
  S[One call with the facts it needs] --> M1{Pass rate good enough on your tasks?}
  M1 -- yes --> D[Stop: ship the simplest thing]
  M1 -- no --> Q{Can the steps be written down in advance?}
  Q -- yes --> W[A workflow: chaining, routing, parallel, evaluator] --> M2{Measurably better?}
  Q -- no --> A[An agent, with a budget and stopping conditions] --> M2
  M2 -- yes --> D2[Keep it]
  M2 -- no --> S
```

"Good enough" and "measurably better" mean a pass rate over repeats on tasks with known
answers, not one run. The comparison table at the bottom of the Workflows tab puts one
call, each workflow, each agent pattern and the team side by side on the same task.

## Prompt chaining

"Prompt chaining decomposes a task into a sequence of steps, where each LLM call processes
the output of the previous one." The article adds that you can add "programmatic checks"
(its drawing labels one a gate) "on any intermediate steps to ensure that the process is
still on track."

```mermaid
flowchart TD
  accTitle: Prompt chaining in the lab
  accDescr: The code reads the facts. Call 1 lists the numbers. Gate 1 checks each number appears in the facts. Call 2 writes the arithmetic. Gate 2 checks it uses only those numbers and the calculator works it out. Call 3 writes the answer. Gate 3 checks it keeps the result. A gate that fails stops the chain.
  F[Code reads the facts] --> C1[Call 1: list the numbers] --> G1{Gate 1: in the facts?}
  G1 -- no --> X[Stopped]
  G1 -- yes --> C2[Call 2: write the arithmetic] --> G2{Gate 2: only those numbers? Calculator works it out}
  G2 -- no --> X
  G2 -- yes --> C3[Call 3: write the answer] --> G3{Gate 3: keeps the result?}
  G3 -- no --> X
  G3 -- yes --> A[Answer, checked by code]
```

- **Use it** when, in the article's words, "the task can be easily and cleanly decomposed
  into fixed subtasks"; "The main goal is to trade off latency for higher accuracy, by making
  each LLM call an easier task."
- **Avoid it** when the steps are not known in advance, or when one call already passes.
- **How it fails.** A wrong intermediate result is carried into every later step unless a
  gate stops it, and a gate stops only what it was written to check: in the lab, a wrong
  expression made only of numbers from the facts passes Gate 2. A gate can also stop a right
  step: Gate 2 refuses any number call 1 did not list, so `(48 + 36) / 2`, which gives the
  right 42, is stopped because 2 was not listed. **Break a step on purpose**
  swaps in a wrong list of numbers so you can watch Gate 1 stop it.
- **Cost.** Three calls instead of one.
- **Evaluate it** by its pass rate over repeats, and by which gate stopped each failed run.

## Routing

"Routing classifies an input and directs it to a specialized followup task." The article
notes that "Without this workflow, optimizing for one kind of input can hurt performance on
other inputs."

```mermaid
flowchart TD
  accTitle: Routing in the lab
  accDescr: Call 1 chooses one of three routes. The code sends the question to that route's prompt, which reads only that route's notes. The other two routes are not used.
  Q[Question] --> R[Call 1: choose a route]
  R --> P[Plants and water]
  R --> S[The seed order]
  R --> T[The watering rota]
  P --> A[Answer, checked by code]
  S --> A
  T --> A
```

- **Use it** when "there are distinct categories that are better handled separately" and the
  classification can be done accurately. The article's examples include sending different
  kinds of customer service query to different processes, and easy questions to smaller,
  cheaper models.
- **Avoid it** when the categories overlap, or one prompt with all the facts already passes.
- **How it fails.** A **misroute**: the question goes to a route whose notes cannot answer
  it. Nothing downstream catches it. The task "A question that sounds like the rota" is
  written to provoke one: its words are about the rota; its answer is in the greenhouse notes.
- **Cost.** Two calls. A misroute spends both and still fails.
- **Evaluate it** with two numbers: how often the route was right (the lab compares it with
  the route the task was written for) and the pass rate.

## Parallelisation: sectioning and voting

"LLMs can sometimes work simultaneously on a task and have their outputs aggregated
programmatically." Two forms: "**Sectioning**: Breaking a task into independent subtasks
run in parallel" and "**Voting:** Running the same task multiple times to get diverse
outputs."

```mermaid
flowchart TD
  accTitle: Sectioning and voting in the lab
  accDescr: Sectioning: the code splits the three-question task into its three parts, sends one call per part at the same time, and joins the answers. Voting: the same call is sent three or five times with different seeds, and the code takes the number more than half of them give.
  T[Three questions] --> S1[Section 1] & S2[Section 2] & S3[Section 3]
  S1 & S2 & S3 --> J[Code joins the answers]
  Q[One question] --> V1[Vote 1] & V2[Vote 2] & V3[Vote 3]
  V1 & V2 & V3 --> M[Code takes the majority]
```

- **Use it** when "the divided subtasks can be parallelized for speed" (sectioning), or
  "when multiple perspectives or attempts are needed for higher confidence results" (voting).
- **Avoid it** when one part needs another's result (sectioning), or when the model makes
  the same mistake every time: votes that agree on a wrong answer give a confident wrong
  answer (voting).
- **Parallel is measured, not assumed.** The lab sends up to three calls at once from
  threads. Whether the one local Ollama computes them at the same time is its own setting
  (`OLLAMA_NUM_PARALLEL`). The screen compares three numbers for the same calls: the stage's
  span on the lab's clock, each call's time added up, and Ollama's own reported working time
  added up. Each call's working time falls inside its own request, and every request falls
  inside the span, so when the working times added up are longer than the span, some calls
  must have been computed at once. When they fit inside the span, these numbers do not show
  it either way, and the screen says only that the calls were sent together.
- **Cost.** One call per section, or per vote.
- **Evaluate it.** Sections: each part checked on its own, then the whole. Votes: the
  majority's pass rate against the single votes' pass rate, from the same runs.

## Orchestrator-workers

"In the orchestrator-workers workflow, a central LLM dynamically breaks down tasks,
delegates them to worker LLMs, and synthesizes their results." The difference from
parallelisation (sectioning is one form), in the article's words: "subtasks aren't pre-defined, but determined by the
orchestrator based on the specific input." It is "well-suited for complex tasks where you
can't predict the subtasks needed". In the lab this runs on the **Planner, workers and
judge** tab: a planner call writes the questions, workers answer them, code gathers, and a
judge is graded against the known answers. Run sections and the team on the same
three-question task and compare them in the Workflows tab's table: the planner's extra call
is the price of not knowing the parts in advance.

## Evaluator-optimiser

"In the evaluator-optimizer workflow, one LLM call generates a response while another
provides evaluation and feedback in a loop."

```mermaid
flowchart TD
  accTitle: Evaluator and optimiser in the lab
  accDescr: The code reads the facts. A generator writes a draft. An evaluator approves it or gives feedback. If not approved, the generator writes again with the feedback, up to the rounds allowed. The code checks every draft against the known answer, so each verdict is graded.
  F[Code reads the facts] --> G[Generator writes a draft] --> E{Evaluator approves?}
  E -- no, with feedback --> G
  E -- yes --> A[Answer]
  E -. code checks every draft .-> K[Verdict graded against the known answer]
```

- **Use it** when there are "clear evaluation criteria" and "iterative refinement provides
  measurable value".
- **Avoid it** when the evaluator is no better at checking than the generator is at
  answering.
- **How it fails.** The evaluator approves a wrong draft, which ends the loop with it; or
  rejects a right one and spends every round. **Break a step on purpose** makes the first
  draft a wrong one written by the lab, to test the evaluator itself.
- **Cost.** Two calls per round, up to **Rounds at most**.
- **Evaluate it.** The code knows the answer and the evaluator does not, so the lab puts
  each verdict beside the code's check and counts wrong approvals.

## A human approval point

The article says agents "can then pause for human feedback at checkpoints or when
encountering blockers." OWASP's LLM01:2025 lists "Require human approval for high-risk
actions" among its mitigations (<https://genai.owasp.org/llmrisk/llm01-prompt-injection/>,
read 6 December 2026).

```mermaid
flowchart TD
  accTitle: The approval point in the lab
  accDescr: The code reads the facts, one call writes a line, a gate checks it is one short line, and the run stops and waits. If you approve, the code writes the line to the run's own notes file, once. If you reject, nothing is written.
  F[Code reads the facts] --> L[Call 1: write the line] --> G{Gate: one short line?}
  G -- yes --> W[Waiting for you, saved in the run's record]
  W -- approve --> N[Code writes notes.txt, once]
  W -- reject --> X[Nothing written]
```

The pending action is saved in the run's record, so it survives a reload or a restart. The
model is never offered the writing tool; only the approval route writes, and a second
decision is refused, so the line is written at most once.

## Durable steps: a journal and resume

A workflow can be stopped part-way: the server restarts, a machine fails, a person takes a
day to approve. Starting again from the top sends every model call again and, worse, can do
an action twice. Real systems use **durable execution**. Temporal's documentation (read
6 December 2026, <https://docs.temporal.io/temporal>): "Durable Execution preserves the state
and progress of a Workflow Execution as it runs, so that after a failure the Workflow
Execution resumes where it left off."

The lab's **Durable steps** workflow is a small illustration built by hand on the prompt
chain:

1. **The journal** (a *workflow history*). After each model call finishes, the code adds one
   entry to `journal.json` in the run's own folder: the step's name (`extract`, `formula`,
   `write`), a SHA-256 of its exact inputs, its output, and the tokens and time it cost. The
   whole file is written to a new name and renamed into place, so it is never half written.
2. **The write, once.** The last step writes the answer to the run's `notes.txt`. Before
   writing, the code records an **idempotency key** for it (the run's id and the step's
   name) in the journal. The write reads the file first and adds nothing if a line already
   carries that key. Then the journal records the write as done.
3. **Interrupt here.** You choose a point: after any of the three calls, after the key is
   recorded, or after the write but before the journal knows. When the run reaches it, the
   workflow raises an exception that ends its thread, and the run's state in memory is
   dropped. This is done inside the lab's own process; it does not kill a separate process.
   If the lab itself is closed or killed during a durable run, the run's record is left
   saying it is running. When the lab starts again it shows that run as left running by a
   lab that stopped, with Resume, and the resume carries on from the journal in the same way.
   A call that had been sent but not journalled when the lab stopped is sent again.
4. **Resume** (*replay*). A new thread reads the saved record and the journal and runs the
   same code from the top. The code's own steps (reading the fixed facts, the gates, the
   calculator) run again: they change nothing and give the same answer each time. A model
   call already in the journal is **not sent**: its saved output is used. The drawing marks
   each step "Replayed from the journal" or "Ran", and the screen adds up what the replayed
   calls cost when they first ran.
5. **Determinism.** Replay is safe only if the code asks for the same steps with the same
   inputs. Temporal: "A Workflow Definition must be deterministic to support replay." Before
   replaying a step, the lab works out its inputs again and compares their SHA-256 with the
   journal's. If they differ (the facts or the code changed), it does **not** replay the
   step and does not run it either: the resume stops there and says why.
6. **What the journal checks.** Each entry carries a SHA-256 of itself, but anyone can work
   one out again, so the seal only finds accidental damage. The lab also checks each entry's
   fields, that the journal names this run, and that the write's key is this run's own. A
   journal copied from another run is refused before anything runs, unless someone also
   rewrites its run id and seals and it holds no write; then its calls are replayed only
   where their inputs' SHA-256 match this run's (the same model asked the same thing). Two
   resumes of the same run cannot both start: the second is refused.
7. **Resume without the journal.** On a copy of the run, the chain starts again with no
   journal and no key check: every call is sent again, and the write is done again. The
   copy writes to its own `scratch-notes.txt`, which starts with what the original's notes
   held, so the repeat shows there and the real run's notes are never touched. If the
   interruption came before the write, the copy writes the line once; only the calls repeat.

```mermaid
flowchart LR
  accTitle: An interrupted durable run, resumed from its journal
  accDescr: On the first attempt, call 1 and call 2 run and each is saved in the journal, then the run is interrupted. On resume the code starts from the top: calls 1 and 2 are replayed from the journal without being sent; call 3 runs; the key is recorded; the write checks the notes file for the key and writes the line once.
  subgraph A1["Attempt 1"]
    C1[Call 1, journalled] --> C2[Call 2, journalled] --> X[Interrupted]
  end
  subgraph A2["Attempt 2: resume"]
    R1[Call 1 replayed] --> R2[Call 2 replayed] --> C3[Call 3 runs] --> K[Key recorded] --> W[Write once]
  end
  X -. journal on disk .-> R1
```

**At least once against exactly once.** A step that may be tried again after a failure runs at
least once: twice if the failure came after it did its work. Temporal recommends such steps
be idempotent, "so retries can be processed without duplicate side effects"
(<https://docs.temporal.io/activities>). AWS Step Functions describes its two kinds in these
terms: "Standard workflows have exactly-once workflow execution", while "Express workflows
have at-least-once workflow execution"
(<https://docs.aws.amazon.com/step-functions/latest/dg/welcome.html>). The lab's write is
tried again on resume and made once by its key.

**What a real engine adds.** The lab's journal is a small file for one run on one computer.
From Temporal's documentation: timers that survive a restart ("Timers in Temporal are
persisted"), retries with back-off ("The default Retry Policy uses exponential backoff"),
versioning for changing workflow code while runs are under way, and workers on many
machines. None of these is in the lab's durable steps workflow. Which engines do this is in
[what runs this in real work](what-runs-this-in-real-work.md#3-durable-execution). Timers
kept on disk across a restart, and a real process killed and carried on from a journal, are
in [agents that sleep](agents-that-sleep.md).

## What is measured

- **Passed or failed**: the task's rule in code. For votes and the evaluator's drafts the lab
  also reads the number after "Answer:", because "contains 84" would pass "84 / 2 = 44".
- **Tokens**: Ollama's `prompt_eval_count` and `eval_count` for each call, added up.
- **Time**: the lab's clock from sending each request to the last byte of its reply; for
  parallel stages, also Ollama's `prompt_eval_duration` plus `eval_duration`.
- **Route right or wrong**, and **each evaluator verdict against the code's check**.
- **Not measured**: money, memory, anything inside the model.

## See it

**Agents lab → Workflows**:

1. **Connect to local Ollama** and choose an installed model.
2. Read **Workflows or agents?**, then choose a workflow. Its drawing shows its real steps;
   beside it, the source's words, what the lab's code does, when to use it and how it fails.
3. Choose a task and press **Run this workflow** with a few repeats.
4. **The run, step by step**: the drawing with this run's outcome in each box. Choose a box
   for its exact input and output, its tokens and time, and **Inspect context** for any call.
5. **Compare on this task**: one call, workflows, agent patterns and the team, from your runs.
6. **Durable steps**: choose **Interrupt here**, run it, then press **Resume**, and read which
   steps were replayed, what that saved, and the line in `notes.txt` read back with its key.
   Then try **Resume without the journal, on a copy** on a run interrupted after the write.

## Read it

- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_chain`: prompt chaining with a gate after each call.
- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_route`: routing to one specialised prompt.
- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_parallel`: sections and votes, sent together.
- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_evaluator`: a generator and an evaluator in a loop, graded by code.
- [`server/modellab/agents/workflows.py`](../../server/modellab/agents/workflows.py), excerpt `workflows_approval`: stopping for a person before a side effect.
- [`server/modellab/agents/durable.py`](../../server/modellab/agents/durable.py), excerpt `durable_call`: a model call replayed from the journal, or sent and journalled.
- [`server/modellab/agents/durable.py`](../../server/modellab/agents/durable.py), excerpt `durable_effect`: the write made once with an idempotency key.
- [`server/modellab/agents/durable.py`](../../server/modellab/agents/durable.py), excerpt `durable_journal`: the journal in the run's own folder.
- [`server/modellab/agents/service.py`](../../server/modellab/agents/service.py), excerpt `durable_resume`: resume from the journal, or a copy without it.
- [`server/modellab/agents/team.py`](../../server/modellab/agents/team.py), excerpt `agents_team`: orchestrator-workers as a planner, workers and a judge.

## How it is done in real work, and how the lab differs

The sources describe systems the lab does not have. The article's routing example sends
"easy/common questions to smaller, cost-efficient models" and hard ones to more capable
hosted models, and OpenAI's practical guide to building agents describes guardrails and
handing an agent's work to a person (see [designing an agentic workload](designing-an-agentic-workload.md)).
The lab uses one or two small local models, the agents lab's three
read-only tools over a made-up garden's notes, and a side effect that only writes one line
inside the run's own folder. It has not measured any hosted model. Practical advice on
designing a whole system is in [designing an agentic workload](designing-an-agentic-workload.md).
Which kinds of tool do these jobs at scale (provider SDKs, agent frameworks, durable
execution, batch orchestrators such as Airflow, cloud agent platforms, MCP, tracing), each
described from its own documentation, is in [what runs this in real work](what-runs-this-in-real-work.md).

## Common misunderstandings

- **"Agentic means autonomous."** In the article's terms, a workflow is agentic too; the code
  still decides every step.
- **"More steps means better answers."** Each step costs calls and can add its own mistake.
  The table measures whether it helped.
- **"Parallel means faster."** Sending calls together saves time only if the server
  computes them at once; otherwise they wait their turn. The screen measures which.
- **"The evaluator approved it, so it is right."** The evaluator is another model call; the
  lab grades it against known answers.
- **"A gate makes a chain safe."** A gate catches only what it checks.

## Explain it in an interview

Two sentences per pattern and its trade-off, from what the lab shows. No industry figures.

- **Workflow against agent.** In a workflow the code fixes the steps and calls the model for
  one job at a time; in an agent the model chooses the next step and the tools. The
  article's words: workflows offer "predictability and consistency for well-defined tasks";
  agents suit tasks whose steps cannot be predicted, at the price of "higher costs, and the
  potential for compounding errors".
- **Augmented LLM.** One model call given what it needs, such as retrieved text or tool
  results. Start here and measure; add structure only if a measured pass rate says so.
- **Prompt chaining.** Split a task into fixed steps, each call fed the last one's output,
  with checks in code between steps. Each call gets an easier job and a bad intermediate
  result can be stopped, but every step adds latency and a gate catches only what it checks.
- **Routing.** One call classifies the input, and the code sends it to a prompt specialised
  for that category. Each prompt can be tuned for its category, but a misroute fails
  silently, so measure route accuracy separately from answer accuracy.
- **Sectioning.** Fixed independent parts, one call each, joined by code. Each call sees less
  and parts can run at once, but only if the server really computes them at once, and the
  parts must be known in advance.
- **Voting.** The same call several times, taking the majority. It can outvote errors that
  vary from try to try, not ones the model makes every time, and it multiplies the cost.
- **Orchestrator-workers.** A model call decides the parts at run time, workers answer them,
  and the results are combined. It handles inputs whose parts cannot be predicted, at the
  cost of a planning call that can itself be wrong.
- **Evaluator-optimiser.** A generator and an evaluator in a bounded loop. It helps when
  criteria are clear and the evaluator is reliable; an evaluator from the same model can
  approve a wrong answer, so grade it against known answers.
- **Human approval point.** Stop before a side effect and wait for a person to approve the
  exact action. Nothing with a side effect happens without that approval, but it costs the
  person's time, and an approval given without reading the action checks nothing.

## Sources

- Anthropic, "Building effective agents", Erik S. and Barry Zhang, 19 December 2024,
  <https://www.anthropic.com/engineering/building-effective-agents>, read 6 December 2026:
  the definitions, the patterns, when to use each, the advice to start simple.
- OWASP, "LLM01:2025 Prompt Injection", <https://genai.owasp.org/llmrisk/llm01-prompt-injection/>,
  read 6 December 2026: human approval for high-risk actions.
- OpenAI, "A practical guide to building agents" (PDF),
  <https://cdn.openai.com/business-guides-and-resources/a-practical-guide-to-building-agents.pdf>,
  read 6 December 2026: guardrails and handing work to a person.
