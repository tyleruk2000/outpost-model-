# Optional local MLflow lesson implementation report

## Scope and runtime

Implemented the optional project under `examples/data_tools/mlflow/` only. Its
independent lock pins MLflow, MLflow Skinny and MLflow Tracing to `3.18.0`.
The installed trial was Apple Silicon macOS, Python `3.13.5`, SQLite `3.54.1`,
SQLAlchemy `2.1.9` and Uvicorn `0.55.0`. `uv` locked 93 packages across its
platform markers and installed 89 on this Mac. The installed `.venv` was
about 514 MiB. MLflow's installed distribution and its tagged `LICENSE.txt`
identify Apache 2.0. SQLAlchemy's installed metadata reports MIT. The lock
records all transitive versions and wheel hashes. Source: [MLflow 3.18.0](https://github.com/mlflow/mlflow/releases/tag/v3.18.0)
· [tagged licence](https://github.com/mlflow/mlflow/blob/v3.18.0/LICENSE.txt).

Explicit setup used `UV_CACHE_DIR=/private/tmp/modellab-mlflow-uv uv sync
--python /opt/homebrew/opt/python@3.13/bin/python3.13` in the lesson folder.
The default restricted attempt was denied DNS access to PyPI. The authorised
setup installed the packages, and `uv sync --locked --offline --python
/opt/homebrew/opt/python@3.13/bin/python3.13` checked the existing environment.
The runtime commands invoke the installed interpreter directly. They request
no package resolution or installation. No core dependencies or product files
were edited by this implementer.

## Design refinements and boundaries

- The existing single-run API may recover an interrupted external placement
  operation. With controller approval the recorder uses the existing bounded
  `/api/runs?read_only=true` catalogue and extracts the requested IDs only.
  The catalogue response stays in the process, and the full response and
  unrelated rows never enter the receipt or tracking store. The two reads
  enforce a 4 MiB response bound and a five-second total budget per request.
  It reads the canonical practice identity on both sides of that selection.
- GPT status, actual and configured steps, typed fixed settings, explicit
  `config.trained_on.dataset_private == false`, and agreeing provenance and
  input-evidence identities are required. The source's hardware-summary
  device is used if present. A chosen `auto` device is never substituted.
  Missing losses remain absent, and the recorder requires at least one.
- `local_store.py` holds the shared restrictive environment, local SQLite URI,
  artifact root, versioned marker and directory lease. Its SQLite admission
  checks the local Default experiment root and the migration table without
  adopting another database. The tracker and viewer hold the same lease.
  The caller selects a separate tracking folder outside the practice tree.
- Only `MlflowClient` creates the fixed lesson experiment and run records. Its
  source/run identity tags are committed with the initial RUNNING record.
  After logging, the recorder verifies actual parameters, metric history and
  tags with the MLflow client. A write or verification error makes the record
  FAILED when possible. An interrupted RUNNING record or failed, deleted or
  edited copy is refused on reuse. Identical completed evidence reuses IDs.
- A pristine upstream MLflow 3.18.0 home page queried Assistant provider and
  config endpoints automatically. The pinned handlers can load the user's
  shared Assistant configuration, and the pinned Uvicorn startup lifespan
  reaps shared temporary sessions or Docker resources and checks job
  executors. With controller approval `server_entry.py` uses the installed
  upstream MLflow tracking application and its CLI-equivalent backend,
  registry, artifact and safety options, but stops the Assistant endpoints
  before their original handlers. The two automatic capability reads return
  the disabled state. Assistant actions are refused; jobs, AI gateway,
  artifact proxy and telemetry are off. The inspected upstream lifespan has
  no tracking database setup or cleanup. The recognised DB already contains
  migrations, and ordinary tracking still works through the upstream API.
  The launcher binds only `127.0.0.1` and reaps the owned group on shutdown.
  No edits to installed third-party files or user settings were made.

## Real acceptance receipts

Used the completed disposable pair from the manual training lesson, copied to
`/private/tmp/Model lab MLflow acceptance sz9_pua8/practice lab`. Its matching
frozen Model lab ran on `127.0.0.1:18381`. Neither run was restarted or trained
again. The actual viewer ran on `127.0.0.1:18500`. A macOS process policy allowed
loopback and denied outbound connections. The independent IPv4 network probe
returned `EPERM` on an outside address. The recording and viewing commands
also inherited unusable remote/proxy settings during acceptance, including
telemetry enabled in the parent. Both commands used their own explicit local
configuration.

| Role | Model lab run | MLflow run | Update | Training loss | Validation loss |
| --- | --- | --- | --- | --- | --- |
| Baseline | `3dbbd774245c` | `060c59f2fda446118fff882a2da0539e` | 24 | 2.97643119096756 | 2.995197355747223 |
| Variant | `5049aae064e4` | `26c9329c7c194a69b3682077cc28070f` | 24 | 3.007468354701996 | 3.0290579557418824 |

SQLite, `MlflowClient` and the original live run API agreed. SQLite had two
FINISHED records, 38 parameter rows, four metrics at update 24 and 10 tags.
The only parameter change was `use_mlp`, True for the baseline and False for
the variant. Both runs show the same dataset fingerprint and tokeniser digest.
In addition to the four requested opaque identity tags per run, MLflow adds
the supplied `mlflow.runName` tag and stores the built-in user `unknown`, source
type `UNKNOWN`, empty source and entry-point fields, and times for making the
tracking copy. Model lab retains original timings. The artifact root was empty,
`MlflowClient.list_artifacts` returned empty, and no extra default `mlruns`
folder appeared. The original and repeat receipts were byte-identical, and an
independent second SQLite/API inspection still found exactly the same values.
Deleting a separate marked tracking copy left the two source runs Finished at
update 24 and all six checked source files byte-identical.

## Browser and process checks

The Browser plugin was unavailable. Existing repository Playwright Chromium
opened MLflow at 1,440 × 960. The checked route was **Model training → Model lab
practice runs → Runs → select both records → Compare → Parameters → Show diff
only**. The switch worked by keyboard. Recorded API values matched exactly.
All 19 rendered parameters were compared to the source values. The table
rounded the baseline/variant training losses to `2.976`/`3.007` and validation
losses to `2.995`/`3.029`. No non-loopback browser request and no page exceptions
occurred. The stock UI made one unauthenticated `users/current` request that
returned 404 and emitted AG Grid deprecation and WebGL performance warnings.
The tracking actions passed despite those upstream messages. The browser
telemetry endpoint returned `disable_ui_telemetry: true`. The Assistant UI's
stock panel can still appear, and its endpoint reported no provider and no
editable settings. The lesson explains that it can be closed.

Ctrl-C returned 130 and Uvicorn logged its server process exit. `lsof` then
found no listener on 18500. The temporary Model lab process on 18381 was also
stopped after confirming its owned PID. No other service was stopped. The
controller's `docs/mlflow-tracking.md` draft matched the observed commands,
labels and data boundaries when read. A mobile browser, Linux and other
browsers were outside this verification. Full core gates and independent
review are controller-owned.

## Evidence files

- `/private/tmp/modellab-mlflow-lesson.sha256.tsv` and `/private/tmp/modellab-mlflow-lesson.diff` hold the eight owned source files. The whitespace check reported no errors. All Python scripts compile and the README's four literal shell blocks parse.
- `/private/tmp/Model lab MLflow acceptance sz9_pua8/receipt.json` and `repeat.json` hold the identical receipts. `post-repeat-evidence.json` equals the first independent inspection.
- `/private/tmp/modellab-mlflow-actual-evidence.json` holds exact parameters, metrics, tags and identifiers cross-checked by `/private/tmp/modellab-mlflow-actual.py`.
- `/private/tmp/modellab-mlflow-cleanup-evidence.json` holds the deletion check.
- `/private/tmp/modellab-mlflow-browser.cjs`, `/private/tmp/modellab-mlflow-browser.log` and `/private/tmp/modellab-mlflow-comparison.png` hold the Chromium interaction and its desktop capture.
- `/private/tmp/modellab-mlflow-server.log` holds the final viewer's startup, loopback requests and shutdown.

## Focused gate

Final gate from the lesson folder:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  .venv/bin/python -E -s -m unittest discover -s tests -v
```

Nine tests passed in 34.428 s. `/private/tmp/modellab-mlflow-tests.log` has the
full final output. The Assistant regression first failed against the ordinary
MLflow server because it reported editable Assistant settings. A separate test
assertion was corrected when the pinned MLflow health endpoint intentionally
bypassed Host validation. The final test uses an actual tracking request for
that check and verifies that an unexpected Host receives 403. A real SQLite
trigger test confirms a blocked write leaves a FAILED record and a retry
cannot add another row.

## Correction round 1

The recorder now finds the lesson experiment by its fixed artifact location
using paginated `search_experiments(ViewType.ALL)`. It detects active and
soft-deleted copies under other names. It also rejects another experiment
claiming that location or the lesson name at a different location. The
recorder can create an experiment only after this scan finds neither its
identity nor a conflict. A renamed or deleted lesson gives a recovery message
before any record is created. Restoring the original active experiment and
its name reuses the exact previous receipt. The README describes that recovery.

The README and the linked product guide now give the prerequisites in order.
Terminal lesson step 2 prepares the built-in sample and writes `lesson.json`.
Manual requests step 1 uses that file to prepare `paired-run.json`. Manual
requests step 4 submits the pair. The estimate and ordinary single-run steps
are optional. Only the prerequisite paragraphs changed in `docs/mlflow-tracking.md`.

### Focused regressions

From `examples/data_tools/mlflow/` the red command was:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  .venv/bin/python -E -s -m unittest discover -s tests -k experiment -v
```

It failed both new tests against the previous recorder. `MlflowClient` renamed
an actual SQLite experiment and the recorder accepted identical evidence as a
new run in a second experiment with ID `2`. Another test added a second actual
experiment with the same artifact root and the previous recorder incorrectly
accepted another run. The changed assertions cover the original, renamed,
soft-deleted, restored and conflicting states. A first post-fix full run
exposed a case-sensitive test expectation for the wording `Conflicting`. The
assertion now compares case independently. The production check already refused
that conflict with exit `2`. Final command:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  .venv/bin/python -E -s -m unittest discover -s tests -v
```

Final output was `Ran 11 tests in 50.251s` and `OK`. Red and green logs are
`/private/tmp/modellab-mlflow-round1-red.log` and
`/private/tmp/modellab-mlflow-round1-tests.log`.

### Fresh walkthrough and rename acceptance

In `/private/tmp/Model lab MLflow fresh walkthrough ybnlg1kl`, I extracted the
existing literal shell blocks and the manual guide's Python programme. Terminal
1 started the matching frozen disposable lab on port 18321:

```sh
/usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  env -u VIRTUAL_ENV -u UV_PROJECT_ENVIRONMENT \
  UV_CACHE_DIR=/private/tmp/modellab-mlflow-uv \
  PYTHONPATH=/private/tmp/modellab-manual2-guide-hzvvuc59/server \
  /bin/sh "$walkthrough_dir/terminal1.sh"
```

The initial verification attempt without `PYTHONPATH` loaded the frozen
virtual environment's older editable checkout, which returned `404` on the
saved dataset page. I inspected the actual editable path, stopped that
verification process and started the correct source against a separate fresh
folder. The guide blocks stayed literal. On this attempt Terminal 2 ran the
following sequence in one shell so the `practice` variable was shared:

```sh
printf '%s\n' "$practice_dir" | \
  /usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  /bin/sh -eu -c '. ./terminal2-prepare.sh; . ./terminal2-requests.sh; . ./terminal2-pair.sh > pair-response.json'
```

The first block wrote `lesson.json` with dataset `c8dd987bc18b` and tokeniser
`0a627ca88177`. The second wrote `paired-run.json` using that exact dataset
and tokeniser. The third submitted experiment `539edcee102d` and returned
run IDs `5af5ace5f80d` and `b92f6beeebff`. Neither optional block ran. Next, in
the optional lesson folder, I piped the folder and two returned IDs to the
literal README recording block with outbound denial:

```sh
printf '%s\n' "$practice_dir" "$baseline" "$variant" | \
  /usr/bin/sandbox-exec -f /private/tmp/modellab-spark-loopback.sb \
  env TMPDIR="$walkthrough_dir" /bin/sh -eu "$walkthrough_dir/terminal2-record.sh"
```

The live lab and SQLite agreed on both runs, and each had 19 parameters and two
recorded metrics at update 24. Baseline `use_mlp=True` had training loss
`2.97643119096756` and validation loss `2.995197355747223`. Variant
`use_mlp=False` had training loss `3.007468354701996` and validation loss
`3.0290579557418824`. The response, receipt and independent exact evidence are
`pair-response.json`, `receipt.json` and `verified.json` in the walkthrough
folder. An additional real `MlflowClient.rename_experiment` against this store
reproduced the active rename with the freshly trained runs. Re-export returned
exit `2`, with SQLite still holding one lesson experiment plus Default and only
the original two runs. After restoring the old name, the receipt was
byte-identical. See `rename-verified.json` in the walkthrough folder. Ctrl-C
closed the temporary lab after acceptance.

### Correction freeze

- `/private/tmp/modellab-mlflow-round1-correction.diff` SHA-256 `6aed385a0239bfd3f228fc50f93b49da8fdd2890c478211cc9dc3b9a6e77532a`. It applies cleanly to the frozen before-files.
- `/private/tmp/modellab-mlflow-round1-full.diff` SHA-256 `b91c015053772c6e5178d42b71f6f77e0b735de1fedb5c2550af6557ebe2491b`. It holds all eight lesson files plus the product guide.
- `/private/tmp/modellab-mlflow-round1.sha256.tsv` SHA-256 `ab2fe95bd69c8d73b939f5e6f721fd00a9652dbef2a1d324ebbad212f8cc372a`. Checks confirmed four changed source paths, valid guide anchors, intact shell blocks, Python syntax and no diff whitespace errors. The original screenshot is still the matching browser evidence for the viewer.
