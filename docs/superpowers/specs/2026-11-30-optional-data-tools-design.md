# Optional open-source data tools

## Intent and scope

The owner requested optional Spark data processing, useful open-source tools
associated with Databricks, and explanations of managed features. This extends
the connected learning programme. The existing Python workflow stays the
default. No paid account, cloud compute or Outpost change is required.

These are controller implementation choices under the owner's instruction to
proceed and leave necessary questions until last. They are not a claim that
the owner selected package versions or internal interfaces.

## Approaches

An independent Spark notebook would teach the tool but would not provide the
requested dataset option. Replacing the whole dataset pipeline would make an
optional tool mandatory and disturb source readers and stateful cleaning.
Use a separate optional runtime at one deterministic transformation boundary:
the lab extracts and cleans text, Spark computes each document's training and
validation split, and the ordinary writer saves the resulting records.

The first supported inputs are the built-in sample, pasted text and supported
uploads. Reject other source types before gathering when Spark is requested.
Linked, remote, portable-import and very large sources retain the ordinary
path. Explain the initial scope in the form; never silently substitute Python.

## Data flow and teaching

Show source → extraction → ordered cleaning → selected split processor →
saved records → tokenisation. Label what each process actually does and why.
Spark is a data-processing engine, not a tokeniser or a model trainer in this
exercise. Local Spark starts a JVM and uses multiple local workers; it does
not distribute work to other machines. Show measured duration and counts,
not a promised speedup for small files.

The split retains the first `len(text) - int(len(text) * 0.1)` Python Unicode
code points for training and the rest for validation. Preserve original
document order, text, separators, record locations, hashes and fingerprints.
Keep source provenance and privacy in the ordinary lab manifest. Record actual
engine/version separately from content identity. Begin with maximum 1,000
documents, 4 MiB UTF-8 per document and 16 MiB total cleaned UTF-8; these bounds
must pass actual runtime measurements before being offered in the app.

Use the existing background task, retry, cancel and publication flow. Limit
Spark to one supervised local job at a time. A failed optional build remains
failed with clear recovery; it cannot publish partial records as ready.

## Optional runtime

Keep Python packages in `examples/data_tools/spark/` with its own Python 3.13
lock. Candidate PySpark 4.1.4 and Java 21 require an actual compatibility test.
Do not change Homebrew, the core lock or the global Java selection. Installation
is an explicit host-terminal action. Opening a page does not install or fetch.
Runtime starts use fixed local settings, local dependencies, loopback only,
no Spark UI, and private warehouse/spill directories. Scrub external Spark,
Java, Hadoop, proxy and remote filesystem configuration before launching.
The supervisor owns and reaps the entire JVM process group on cancellation,
timeout or shutdown. Text travels through bounded private files, not logs.

The first independent increment is a real local transform and a complete
CLI lesson. The later server/UI increment is required to finish `lab-4gh.4`.
Do not advertise the choice as available until that increment is tested.

## Delta Lake and MLflow

`lab-4gh.5` adds a separate Delta Lake exercise with a checked-in fixture,
two actual table versions, history and `versionAsOf` reads. Explicit setup
fetches pinned compatible JARs; running the exercise uses only verified local
files. Reusing a specific version for training makes a new immutable dataset;
an existing run never follows a moving latest table. Do not overwrite an
earlier exercise directory.

`lab-4gh.6` adds local MLflow experiment recording using an explicit absolute
SQLite location and local artifacts. Begin with measured authored runs and
allowlisted numeric metrics/settings. Do not export prompts, private source
text, source names/paths, model weights or credentials. No autologging,
telemetry, remote tracking URI inheritance or background export. A separate
loopback UI allows inspecting the same recorded results. The app's existing
run store remains authoritative; re-export identity must be defined.

## Hosted platform explanation

`lab-4gh.7` maps these local tools to managed notebooks, compute, jobs,
experiment tracking, governance, deployment and monitoring. Distinguish open
source projects from hosted services and any separately open-source variants.
Describe paid features and link official documentation; avoid stale prices
or a claim that every hosted option requires payment. No credentials or cloud
resources are provisioned. No personal context is included in product docs.

## Verification and manual use

Every runnable lesson names its application, working directory, exact file,
setup, commands, input, output, interpretation and cleanup. Use authored
disposable files. Test real Spark Unicode/order/hash parity and failure and
cancellation paths, then drive the real dataset API and UI through a ready
build. Verify the default workflow without optional packages. Test desktop,
390 px, both themes, keyboard and unavailable-runtime recovery. Delta and
MLflow require their own actual write/read exercises, not mocked receipts.
Use current official compatibility sources and preserve their versioned links.
