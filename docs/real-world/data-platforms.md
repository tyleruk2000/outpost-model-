# Where Spark, Delta Lake, MLflow and Databricks fit

Imagine your document collection grows from a few manuals to millions of
records. You still need to answer the same questions: what arrived, what
changed during preparation, which exact examples trained a model, and whether
its results improved. A data platform gives a team tools to organise that work.

Start with the jobs, then attach the product names. The diagram below is an
application design, not a claim that every component is installed in Model lab.

```mermaid
flowchart TD
  accTitle: Different tools own different jobs
  accDescr: Source records are prepared by a data-processing job, saved as a versioned dataset, used by model training and measured by evaluation. Experiment tracking records the inputs, settings and results. Serving uses a selected model to answer requests.
  S["Source files and records"] --> P["Prepare records with Spark"]
  P --> D["Save a dataset version: Delta Lake can do this"]
  D --> T["Train or adapt a model: a model library"]
  T --> E["Evaluate on held-back examples"]
  D -.-> R["Record the experiment: MLflow can do this"]
  T -.-> R
  E -.-> R
  E --> C["Choose a model and serve it"]
```

Databricks provides a managed environment spanning data preparation, model
development, evaluation and operation. It can host work using these open-source
tools. Spark, Delta Lake and MLflow can also run independently. Choosing a
platform does not remove the need to decide what your model should do or how
you will test it. [Databricks lifecycle](https://docs.databricks.com/aws/en/machine-learning/concepts/ml-lifecycle)

## 1. Prepare records: why Spark exists

A **DataFrame** is a table with named columns and defined column types. For a
text task, one row might contain a document ID, its text, its source and its
split. **Apache Spark** executes data-processing operations on such tables.
**PySpark** is its Python interface. It can run locally or across a cluster.
[Spark overview](https://spark.apache.org/docs/4.1.4/)

```mermaid
flowchart TD
  accTitle: A table of documents becomes prepared records
  accDescr: Read rows, check required fields, clean permitted text, establish splits and save the result. Each stage has a different reason and leaves evidence for the next stage.
  R["Read source rows"] --> C["Check fields"]
  C --> N["Clean text"]
  N --> S["Choose splits"]
  S --> W["Save records"]
```

In Model lab, the ordinary dataset pipeline already extracts text, applies
your cleaning choices and saves training and validation records. For newly
prepared documents, it uses the last tenth of each document's characters for
validation. A portable import can retain saved split boundaries. This teaches a clear local split;
real projects may instead split whole document families, people or time
periods to prevent closely related examples crossing the boundary. The
[corpus lesson](../embedding-lab.md) demonstrates family separation.

The optional **Apache Spark (local)** choice works at the split stage. The
lab retains extraction and ordered cleaning; Spark calculates the two text
sections; the lab saves its ordinary records. It supports the built-in sample,
pasted text and supported uploads within the stated size limits. This is one
processing stage; the existing Python route remains available.

### What runs where?

```mermaid
flowchart TD
  accTitle: Writing Python is different from doing the table work
  accDescr: A PySpark program describes table operations. A driver coordinates their execution. Local mode runs worker threads in a JVM on this computer; a cluster runs executors on assigned machines. The browser displays results rather than executing the data job.
  P["Your Python script: describe table operations"] --> D["Spark driver: coordinate the work"]
  D --> L["Local mode: JVM worker threads on this computer"]
  D -.-> C["Cluster mode: executors on assigned machines"]
  L --> O["Saved output and job measurements"]
  C --> O
  O --> B["Browser: inspect the result"]
```

The **Java virtual machine (JVM)** is the program that runs Java-compatible code. Spark's main
execution engine runs there, so this Python workflow also needs a compatible
Java installation. The **driver** coordinates the job; **executors** carry out
assigned work. These are software roles, not GPU device drivers.

Reading and filtering a table can be divided among workers; some operations
must exchange records between them. Dividing work also adds overhead. A small
dataset can finish faster with a simple local program. Increasing the number
of machines does not automatically make every stage faster. Start with a
measured bottleneck and a repeatable result. [Spark cluster execution](https://spark.apache.org/docs/4.1.4/cluster-overview.html)

**Try now:** open [Datasets](http://127.0.0.1:8321/datasets), inspect a saved
dataset's Pipeline and View data tabs, and find where its source text became
training and validation text. See the [data pipeline guide](../data-pipeline.md)
for its current rules. The [optional Spark lesson](../spark-processing.md)
shows setup, the browser choice, its measured receipt and the complete
Terminal counterpart. Small inputs do not imply a speedup from Spark.

## 2. Keep dataset versions: why Delta Lake exists

Suppose a manual incorrectly says a filter should be changed every 30 days.
You correct it to 60 days. A model trained yesterday still used the old text.
The question “which dataset?” needs an exact version, not just a folder name.

**Delta Lake** adds a transaction log to a table's data files. The log records
which files make up each committed table version. Supported readers can read
a selected version, including an older version while its required history
and files remain available. This is often called **time travel**. It is not
an unlimited backup. [Delta Lake versioned reads](https://docs.delta.io/quick-start/)

```mermaid
flowchart TD
  accTitle: Changing the current table does not change a recorded training input
  accDescr: Version zero contains the old instruction. A correction creates version one. Run A records version zero, while a later Run B records version one. Compare both runs with the same evaluation questions.
  V0["Version 0: change after 30 days"] --> V1["Version 1: corrected to 60 days"]
  V0 --> A["Run A: records version 0"]
  V1 --> B["Run B: records version 1"]
  A --> E["Compare on the same held-back questions"]
  B --> E
```

Model lab already records dataset fingerprints and saved run provenance.
A fingerprint identifies particular content; a Delta table version identifies
a committed table state. In the [optional Delta exercise](../delta-lake.md),
write and correct a real local table, read both versions, then upload either
JSONL snapshot as a new dataset. Keep its receipt to identify the table version;
the lab's ordinary importer copies text and does not store a special Delta
version field. An existing model does not follow whatever the table calls latest.

## 3. Organise data quality: the bronze, silver and gold pattern

A common pattern separates retained source records from checked records and
outputs prepared for a particular use. These layers are often called bronze,
silver and gold. The names describe stages of refinement, not model sizes or
training quality. It is a design pattern, not a requirement to create three
copies of every small file. [Medallion pattern](https://docs.databricks.com/aws/en/lakehouse/medallion)

```mermaid
flowchart LR
  accTitle: Keep the original, the checked records and the task-ready output distinct
  accDescr: An illustrative document pipeline retains source files, creates validated records and produces a frozen training or search input. Error records remain inspectable instead of silently disappearing.
  B["Bronze: retained source documents"] --> S["Silver: validated text with source IDs"]
  S --> G["Gold: fixed training examples or search passages"]
  S --> Q["Rejected records: reason retained"]
```

**Why keep the source?** You can revisit an extraction mistake. **Why record
rejections?** A missing category of examples can distort training. **Why freeze
the task input?** Two runs need comparable evidence. For text training, decide
the held-back groups before transformations that could leak related examples
between splits. Layer names do not prevent leakage by themselves.

## 4. Record an experiment: why MLflow exists

Training creates more than a model file. You chose inputs, settings and code;
the run produced measurements and saved outputs. **MLflow** provides tools for
recording and comparing this information. It is open source and can run on
your own machine. A local tracking service can use a SQLite database and a
browser interface. [Self-hosting MLflow](https://mlflow.org/docs/latest/self-hosting/index.html)

```mermaid
flowchart TD
  accTitle: An experiment record connects choices to measured results
  accDescr: A training run has a data identity, code identity and settings. Its measurements and saved outputs belong to that run. A tracking record joins these facts so two runs can be compared without guessing which files were used.
  D["Data identity"] --> R["One recorded run"]
  C["Code and settings"] --> R
  R --> M["Metrics: measured loss or retrieval results"]
  R --> A["Artifacts: deliberately saved files"]
  M --> V["Compare compatible experiments"]
  A --> V
```

Here, **parameters** in a tracking interface often means settings such as a
learning rate or batch size. That differs from a neural model's millions of
learned weights, also called parameters. Read the field's meaning before
comparing it. A **metric** is a measurement; an **artifact** is a saved output
file. Logging a number records it; it does not establish that the evaluation
was fair or that the number represents accuracy.

Model lab's Runs screen already records its own settings, measurements and
checkpoints. The [optional local MLflow lesson](../mlflow-tracking.md) copies
selected settings and final losses from completed public practice runs into a
separate tracking store. Its comparison shows a real pair with one changed
setting. Model lab retains the original models and full curves. The tracking
copy contains no prompts, source text or model weights. Use
[Runs](http://127.0.0.1:8321/runs) and the [evaluation chapter](evaluation.md)
to identify the inputs and denominator behind a comparison.

## 5. Follow the training path or the search path

```mermaid
flowchart TD
  accTitle: The same prepared documents can support different model jobs
  accDescr: Prepared documents can become token sequences for changing model weights, or passages encoded into a search index. At question time retrieval supplies evidence to a chat model. Refreshing an index is a different operation from training a model.
  D["Prepared, versioned documents"] --> T["Tokenise examples → train or adapt weights"]
  D --> P["Make passages → encode vectors → build index"]
  Q["New question"] --> QV["Encode this question with the matching encoder"]
  P --> E["Search the saved index for useful evidence"]
  QV --> E
  E --> C["Chat model writes an answer from its input"]
  T -.-> C
```

Adding a document to search does not train the chat model. Training an encoder
changes the calculation used to compare text; its passage vectors then need
rebuilding with those new weights. Training a chat model changes how it
predicts text. These choices have different datasets and tests. Follow
[encoder training](../embedding-training.md) and [chat with evidence](rag.md)
for those separate calculations.

## 6. What the managed platform adds

| Job | Local/open-source route | Managed-platform role |
| --- | --- | --- |
| Prepare tables | Spark/PySpark | Databricks notebooks and compute provide a shared place to write and execute the work. |
| Keep table states and control access | Delta Lake plus separately configured access controls | Managed Unity Catalog governs access to registered data and model assets. |
| Track experiments | MLflow | Host shared tracking, evaluation and model lifecycle services. |
| Schedule repeated work | An explicit script and a scheduler | Lakeflow Jobs schedules tasks, dependencies and conditional steps. |
| Serve a chosen model | A compatible local runtime | Model Serving operates endpoints that applications can call. |

A notebook is a document containing executable code cells and their results.
Compute is the processing resource that actually runs them. A hosted notebook
does not make every Python calculation a Spark job.
[Databricks notebooks](https://docs.databricks.com/aws/en/notebooks/) ·
[Compute](https://docs.databricks.com/aws/en/compute/)

For repeatable work, [Lakeflow Jobs](https://docs.databricks.com/aws/en/jobs/)
can coordinate preparation, checks and training. For online use,
[Model Serving](https://docs.databricks.com/aws/en/machine-learning/model-serving/)
exposes a model through an API. Monitoring then checks failures, response
time and measured answer quality; a deployed model still needs evaluation
as its real inputs change.

[Managed Unity Catalog](https://docs.databricks.com/aws/en/data-governance/unity-catalog/)
handles governance in Databricks. There is also a separate
[open-source Unity Catalog project](https://github.com/unitycatalog/unitycatalog).
Its availability does not mean every managed platform feature is included
when you install the open-source project.

Databricks' hosted MLflow builds on its open-source counterpart. Shared
operation still needs decisions about access, evaluation and model promotion.
[Managed MLflow](https://docs.databricks.com/aws/en/mlflow/)

Commercial compute is usage-based, with costs depending on the service,
cloud and location. Check [current pricing](https://www.databricks.com/product/pricing).
There
is also a hosted Free Edition with limits; free hosted access is different
from running open-source tools locally. Use the current official terms rather
than assuming a local exercise grants a production service.
[Free Edition limitations](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations)

Nothing in this chapter asks you to create an account, upload data or change
Outpost. In the lab workflow, preparation and evaluation happen separately;
only a tested, compatible model artifact would later be considered for the
offline application. The remaining export and integration work must establish
that compatibility before claiming a model works there.

## 7. Choose a version, test it and deliver it

A completed training run is a candidate. A **model registry** keeps named
models and their numbered versions so a team can identify the candidate it
tested. MLflow's open-source registry supports versions, tags and aliases.
An **alias** is a movable name: `champion` could point to version 3 today and
version 4 later. Record the resolved version in a deployment receipt so that
the name changing does not erase which model actually ran.
[MLflow model registry](https://mlflow.org/docs/latest/registry/)

```mermaid
flowchart TD
  accTitle: A model reaches an application through measured checks
  accDescr: Register a candidate and prepare a package for the target runtime. Test that exact package in an isolated application, then verify the transferred files. Retain the previous package and configuration before switching. Monitor the result and roll back if checks fail.
  subgraph P["Prepare and test"]
    direction LR
    R["1. Register candidate version"] --> F["2. Package for the runtime"] --> T["3. Test that exact package"]
  end
  subgraph D["Deliver and select"]
    direction LR
    V["4. Transfer and verify hashes"] --> K["5. Keep previous package and settings"] --> O["6. Select the tested package"]
  end
  P --> D
  D --> M{"Monitor: checks pass?"}
  M -->|No| B["Roll back to the previous tested version"]
  M -->|Yes| M
```

| Stage | Why do it? | What evidence would you keep? |
| --- | --- | --- |
| Register | Give this candidate a stable identity. | Version, training run, data identity and evaluation recipe. |
| Package | Supply the files and architecture the destination can load. | Weights, matching tokeniser, settings, licences and runtime version. |
| Test in isolation | Check the application with that exact package before changing the working system. | Package hashes, fixed questions, retrieved passages, actual replies and failures. |
| Verify delivery | Confirm the copied files are the ones tested. | File hashes and the destination's load and inference checks. |
| Monitor | Discover whether behaviour changed on real requests. | Measured latency, errors and reviewed answer quality, with a defined sampling policy. |
| Roll back | Restore a known tested version when the new one fails. | The previous package and the exact configuration that used it. |

**Where does this run?** Training and evaluation can run on a development
machine. A registry runs as a service or local development installation.
Application checks run in a separate test environment. The destination runs
inference using its own runtime. Databricks can manage registry and deployment
workflows; using it for training does not require your eventual application to
call a hosted model endpoint.
[Models in Unity Catalog](https://docs.databricks.com/aws/en/machine-learning/manage-model-lifecycle/)

**For offline Outpost:** its chat runtime is Ollama. A generic PyTorch checkpoint
or an MLflow registration is not proof that Ollama can run that model. The
architecture and exported format must be supported, with the correct tokeniser
and chat template, and the actual package must pass a local test. A search
encoder has a different delivery contract: its reader and vector calculation
must match, and changing the encoder requires rebuilding the passage index.
These are compatibility checks for the remaining export work, not a claim that
the current lab exports already pass them. The live Outpost instance remains
unchanged.

**Try now:** open a particular run in [Runs](http://127.0.0.1:8321/runs),
choose a saved step and use that row's Chat link for a language model or
Inspect link for an encoder. Check that the destination shows the same run
and step. Inspect that candidate's available evidence and compare this local
record with the registry diagram.
Registration and offline deployment are separate steps, not buttons promised
by this exercise.

## Check your understanding

1. A document changed. Which dataset version did yesterday's model use?
2. A Spark job finished. Did it prepare records, or did it actually change weights?
3. A run's loss fell. Which held-back examples were measured, and did they stay fixed?
4. A new manual is searchable. Was the chat model trained, or was an index refreshed?

Answer by locating recorded evidence, not by choosing a product name. Start
with a [repeatable local project](first-project.md), then use additional tools
when their particular job is clear. External references checked 30 November 2026.
