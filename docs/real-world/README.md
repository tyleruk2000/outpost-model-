# Real-world AI systems

A person asks a community tool library, “Can I use the PX-17 sander outside
after rain?” One system might find the manual. Another might give a short
answer and show the exact passage. A third might check whether the sander
is available on Saturday. Each needs different inputs, records and tests.
This manual follows those jobs from a file on disk to a reply on screen.

The Morrow tool library, the PX-17 and its records are made up for this
manual. Small tables labelled **computed example** use those records or
explicitly stated numbers. Record your own results when you change a
setting or use a model.

```mermaid
flowchart TD
  accTitle: Jobs a system can do for one person
  accDescr: Finding a manual uses search. Explaining a rule combines search with generation. Checking a current loan or taking an action uses application data or a tool.
  A[Person asks a question] --> B{What would answer it}
  B --> C[Find a manual]
  B --> D[Explain a rule with evidence]
  B --> E[Check the current inventory]
  C --> F[Return the matching passages]
  D --> G[Find passages and write a cited answer]
  E --> H[Read a live record with a tool]
```

## Read in order or start with a job

| Chapter | What you will follow |
| --- | --- |
| [1. A system from end to end](system-overview.md) | Trace one chat turn and tell which component knows what. |
| [2. From documents to model inputs](data-workflow.md) | Plan the records, split related examples together and build repeatable inputs. |
| [3. Training and fine-tuning](training.md) | Count a baseline, change batches, save a run and adapt a model with LoRA. |
| [4. Embeddings and search](search.md) | Build passages, compare vectors, fuse ranked lists and rerank a shortlist. |
| [5. Chat with evidence](rag.md) | Rewrite a follow-up, pack sources, cite claims and handle missing evidence. |
| [6. Tool use and agents](agents.md) | Route a request, run a bounded tool loop and put approvals before actions. |
| [7. Evaluation and experiments](evaluation.md) | Write labelled cases and locate a failure at the stage that caused it. |
| [8. Serving and operations](serving.md) | Read a stream, manage busy workers and trace a slow request. |
| [9. Build a small end-to-end project](first-project.md) | Put search, citations and an optional local model together in small increments. |

## Where an exercise runs

- **Try in this lab** opens a current Model lab screen. Use a saved model
  checkpoint where an exercise asks for one. The links follow your current
  instance when opened through Guides.
- **Run outside the lab** points to code you can run separately, a small
  program to copy, or a documented feature in a separate local Outpost
  installation.
- **Planned lab** names a tracked future exercise. Recorder work is under
  construction at the time of writing. No route is needed to do the manual's
  exercises.

Model lab can fetch a dataset or other asset when you choose a remote source.
Use local examples if you want to work offline. In this manual, Outpost and
Ollama inference stay offline, and Ollama is the only model runtime in the
Outpost setup. Install software and fetch any model needed for the exercises
as an explicit preparation step.

To run a Python example, copy the code block into a plain-text file in
a folder you can write to. Use the filename from the exercise if it
gives one, or call the file `example.py`. Open a terminal in that folder
and run `python3 example.py`, substituting your filename. Copy any
arguments from the example's terminal command. The small examples need
Python 3 and its standard library. Blocks marked `sh` are terminal
commands. The HTTP examples also need `curl` where shown and the
local service named in the exercise. The separate standard-tools exercise has its own package
setup. The Ollama examples need an installed runtime and compatible
weights prepared in advance.

If you have never saved a checkpoint, make one with the
[Model lab walkthrough](../walkthrough.md) before trying the exercises in
Train, Runs or Explore. Use the [glossary](../glossary.md) for individual terms.

External technical references were checked on 30 November 2026. Links into
Outpost's source use revision `2ff2e7f1`, so you can follow the implementation
described here. [Outpost's AI guide](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md)
