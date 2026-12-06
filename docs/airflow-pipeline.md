# Airflow and the lab's pipeline

**Build a dataset → fit a tokeniser → train a Tiny model → evaluate on held-back text**

In the lab you do these four steps by pressing buttons: on
[Datasets](http://127.0.0.1:8321/datasets), [Tokenisers](http://127.0.0.1:8321/tokenisers),
[Train](http://127.0.0.1:8321/train) and [Runs](http://127.0.0.1:8321/runs). In real work,
steps like these are often run by a **batch pipeline orchestrator**: a program that knows
each step and what it needs, starts each one when its inputs are ready, on a timetable or
when someone triggers it, and records what ran. Apache Airflow is one. This guide explains
the ideas with the [Airflow example](../examples/data_tools/airflow/README.md), which writes
the lab's pipeline as plain Python and as an Airflow Dag.

What Airflow's documentation (version 3.4.0, read 6 December 2026) says it is: "an
open-source platform for developing, scheduling, and monitoring workflows", "such as
traditional time based or event-triggered batch-oriented data pipelines, machine learning,
model training, and agentic or LLM-based workloads". And: "Airflow is a platform for
orchestrating batch workflows." So a Dag task can call a model or run an agent; the Dag
around it is still a batch workflow, written before the run.

## What a Dag is

A pipeline is a set of **tasks** (each one a piece of work, such as "fit a tokeniser") and
the **dependencies** between them (fitting the tokeniser needs the dataset first). Drawn
as boxes and arrows, with an arrow from each task to the tasks that need its result, it is
a **directed acyclic graph**: directed because every arrow points one way, acyclic because
no path of arrows leads back to where it started. Airflow calls one a **Dag**: "A Dag is a
model that encapsulates everything needed to execute a workflow", and "A Dag specifies the
dependencies between tasks, which defines the order in which to execute the tasks."

```mermaid
flowchart LR
  accTitle: The lab's pipeline as a directed acyclic graph
  accDescr: Build the dataset first. Fitting the tokeniser needs the dataset. Training the Tiny model needs the dataset and the tokeniser. Evaluating needs the dataset, the tokeniser and the trained model. No arrow leads back to an earlier task.
  D[build_dataset] --> T[fit_tokeniser]
  D --> M[train_tiny]
  T --> M
  D --> E[evaluate]
  T --> E
  M --> E
```

In the example, [`pipeline.py`](../examples/data_tools/airflow/pipeline.py) holds the four
tasks as ordinary functions that call the lab's own code (its sample text, character
tokeniser, GPT with the Tiny preset's shape, training step and loss estimate), and the
graph as a dictionary, `UPSTREAM`: each task and the tasks it needs. Each task returns a
small dictionary of paths and numbers, which the next task receives.

## What a scheduler does

Something has to decide when each task runs. Airflow's architecture overview says its
**scheduler** "handles both triggering scheduled workflows, and submitting Tasks to the
executor to run." The example's test has a tiny stand-in, `run_in_order`: it repeatedly
starts every task whose upstream tasks have all finished, and refuses a graph with a cycle.
A real scheduler also starts runs on a timetable, retries failed tasks and keeps a record
of every run; the stand-in does none of that.

In the Dag file, [`dags/modellab_pipeline.py`](../examples/data_tools/airflow/dags/modellab_pipeline.py),
the same four functions are wired together with Airflow's TaskFlow API. Its tutorial
imports `dag` and `task` from `airflow.sdk` and says: "The function's return value is passed
to the downstream task — no manual use of `XComs` required." So passing one task's result to
another is what makes the second depend on the first. The Dag uses `schedule=None`; Airflow's
page on schedules describes `None` as "Don’t schedule, use for exclusively “externally
triggered” Dags", so a run starts only when someone triggers it. To run it every day, its
preset `@daily` is described as "Run once a day at midnight (24:00)".

## Why this suits scheduled batch work

The lab's pipeline is batch work: it reads a whole dataset, takes seconds to hours, and
nobody waits on the screen for each step. An orchestrator fits that: steps that can fail
and be re-run on their own, a record of every run, and runs started by a timetable or by
new data arriving.

## How it differs from the workflows in the Agents lab

The [Agents lab's Workflows tab](http://127.0.0.1:8321/agents/workflows) also runs fixed
steps in order, but for a different job: answering one question while a person waits.

- **When it starts.** A Dag run is started by its schedule or a trigger; an agent's workflow
  runs when a person sends a request.
- **Its shape.** A Dag has no cycles, and its tasks are written before a run. An agent's loop
  goes round until the model answers, a number of times the model decides
  ([agents](concepts/agents.md)).
- **What it runs.** A Dag task in this example trains a model for seconds or more. A step in
  the Agents lab is one model call or a few lines of code.

Both can save progress so a stopped run need not start again: the Agents lab's
[durable steps](concepts/agentic-workflows.md#durable-steps-a-journal-and-resume) show the
idea for a request-time workflow. Which kinds of tool do each job is in
[what runs this in real work](concepts/what-runs-this-in-real-work.md#4-batch-pipeline-orchestrators).

## What was run, and what was not

On 6 December 2026, on an Apple Silicon Mac with the lab's environment (Python 3.15.2,
PyTorch 2.15.0):

- **Run:** the plain Python pipeline, end to end on the lab's sample text (17,801 characters
  to train on, 1,978 held back, 57 token ids, 40 updates; loss 2.62 on the training text and
  2.67 on the held-back text, in 0.9 seconds), and the example's tests, which run the four
  tasks in dependency order on authored text.
- **Checked again** the same day by a second agent, on the same Mac and environment: the
  plain Python pipeline gave the same characters, token ids and losses (first batch 4.07,
  last 2.70; 2.62 and 2.67), in 1.0 seconds; the example's tests: 2 passed, 1 skipped (the
  Dag test, Airflow not installed). The Dag file was read against the 3.4.0 TaskFlow
  tutorial (same imports, the same `@dag` arguments, return values passed between tasks).
- **Not run:** Airflow. It was not installed on that machine, and nothing was downloaded to
  install it. The Dag file was not loaded, no scheduler ran, and the test that loads the Dag
  file was skipped with its reason. Airflow 3.4.0's PyPI page gives its Python requirement as
  ">=3.11, !=3.15", and the lab's environment there was Python 3.15, which it excludes.

To install Airflow yourself, follow the example's README: `uv sync` in its folder
**downloads** Airflow, PyTorch and their dependencies. Apache Airflow is licensed under
Apache-2.0.

## Sources

Each page was opened on 6 December 2026.

- Apache Airflow 3.4.0 documentation: <https://airflow.apache.org/docs/apache-airflow/stable/index.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/tutorial/taskflow.html>,
  <https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/cron.html>.
- Apache Airflow on PyPI (version 3.4.0, released 6 November 2026, licence Apache-2.0,
  Python ">=3.11, !=3.15"): <https://pypi.org/project/apache-airflow/>.
