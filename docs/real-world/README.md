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

## Start with a result you can repeat

**See a model work.** Start with the [Model lab walkthrough](../walkthrough.md).
A token is a piece of text with a numeric ID. Training adjusts the model's
weights, the numbers it uses to predict the next token. A checkpoint saves
those weights. The program that runs the saved model uses them to turn an
input into a continuation.

**Find a manual first.** Run the [manual finder](first-project.md#build-and-inspect-the-manual-finder)
with Python 3. It works without a trained model. Then follow
[Embeddings and search](search.md), [Chat with evidence](rag.md) and
[Evaluation and experiments](evaluation.md) to see how you could add
ranking, a cited draft and repeatable checks.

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
| [10. AI-assisted coding](ai-assisted-coding.md) | Plan and verify changes, and audit integration, codebase health and product quality. |
| [11. Data platforms and open-source tools](data-platforms.md) | Place Spark, Delta Lake, MLflow and managed Databricks features in a real data-to-model workflow. |
| [12. Running a model close to the person](edge-inference.md) | Measure a cold start, the first token and quality in fewer bits on a GPT you trained, and see which parts of the wait one computer cannot measure. |

## Where an exercise runs

- **Try in this lab** opens a current Model lab screen. Use a saved model
  checkpoint where an exercise asks for one. The links follow your current
  instance when opened through Guides.
- **Run outside the lab** points to code you can run separately, a small
  program to copy, or a documented feature in a separate local Outpost
  installation.
- **Planned lab** names a tracked future exercise. The [Outpost recorder](../outpost-recorder.md) is available for the local document, serving and tool investigations when its images and Ollama model are installed.

Model lab can fetch a dataset or other asset when you choose a remote source.
Use local examples to work offline. In these exercises, Ollama runs chat
for a local Outpost installation. For search by meaning, Outpost can use
its built-in encoder. If you choose a separate embedding server for these
exercises, use local Ollama for that too. Prepare software and needed model
files in advance, then run the exercises offline.
[Outpost's embedding options](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/search-by-meaning.md#choosing-where-the-model-runs)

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

The [glossary](../glossary.md) explains unfamiliar terms.

External technical references were checked on 30 November 2026. Links into
Outpost's source use revision `2ff2e7f1`, so you can follow the implementation
described here. [Outpost's AI guide](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md)
