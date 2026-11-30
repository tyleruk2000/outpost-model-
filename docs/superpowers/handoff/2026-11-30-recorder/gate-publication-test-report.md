# Publication and dataset deletion test race

Status DONE. The only repository edit is `server/tests/test_dataset_builds.py` at lines 431–437. There is no production change or commit.

## Exact lifetime

- The failing full-gate case was `test_deletion_during_run_publication[False-True]` in `/private/tmp/modellab-handoff-gates-f4he5_tr/server.log`. The test expected the baseline run ID immediately after waiting for that one run, and got “A task is using dataset 'another training dataset'.”
- `TrainingWorker.create_runs` enters `using_dataset` before `_create_runs` (including the existing `_recorded` publication barrier). Its `ExitStack` exits before the POST finishes. This is the lease the existing concurrent-publication DELETE is meant to catch.
- `TrainingWorker._train` closes that run's token sources and publishes its terminal status before it enters queue hand-over. A request can therefore observe the baseline as finished while the same thread is reopening the queued variant's train or validation token source. Each `encoded.token_source` holds a fresh `using_dataset` lease even when opening cached shards. A live reader or a registered encoding job takes priority over saved references in `store.delete_dataset` and correctly yields the active-task 409.
- The queued variant's `prepare_inputs` returns and both leases exit before `_launch` starts it. An encoding job, if needed, retires from `_jobs` before it wakes the input caller. Observing all returned runs as finished therefore proves that the relevant input leases and encoding jobs have finished, and that the token sources were closed.

## Change and verification

Keep the barrier-time DELETE and both winner branches intact. In the successful publication branch, wait for every returned run and assert each finished before making one saved-reference DELETE. Assert 409, `dataset_in_use`, and that the same message names every saved run.

The temporary pytest plugin `/private/tmp/modellab-publication-race.sTZgWd/publication_race_probe.py` holds the real queued variant in `encoded._open_or_encode` on its first input lookup while `using_dataset` owns the reader. It confirms active reader count 1 under the lock, then holds that reader until either the test's post-baseline DELETE completes (original case) or the test starts waiting for the variant (corrected case). It only selects the paired, publish-first case. Event waits and joining the held thread were bounded at 10 seconds. The production lease and DELETE handling were exercised as written.

- RED on the original test, using the command below with `--basetemp=…/red`. 1 failed in 1.20 seconds, with the identical active-task error after observing the finished baseline and the held variant reader. Output `/private/tmp/modellab-publication-race.sTZgWd/red.log`.
- GREEN after the edit, using the identical probe with `--basetemp=…/green`. 1 passed in 1.62 seconds, again observing the finished baseline and held reader before waiting for the variant. Output `/private/tmp/modellab-publication-race.sTZgWd/green.log`.
- Focused matrix through normal pytest/xdist settings. All four cases passed in 3.78 seconds. Output `/private/tmp/modellab-publication-race.sTZgWd/focused.log`.
- `git diff --check -- server/tests/test_dataset_builds.py` passed. Both probe sessions and the focused pytest session returned final exit codes, and the held hand-over thread was joined. No test process I launched is still running. A separate shell-wide process listing was denied by the local execution environment.

Run from `server/`:

```sh
PYTHONPATH=/private/tmp/modellab-publication-race.sTZgWd MODELLAB_THREADS=1 .venv/bin/python -m pytest -n 0 -p publication_race_probe -s -q --basetemp=/private/tmp/modellab-publication-race.sTZgWd/green 'tests/test_dataset_builds.py::test_deletion_during_run_publication[False-True]'
.venv/bin/python -m pytest -q --basetemp=/private/tmp/modellab-publication-race.sTZgWd/focused tests/test_dataset_builds.py::test_deletion_during_run_publication
```

I used the existing virtual environment because `uv` could not lock its cache in the local execution environment. The full gate and independent review belong to the controller. I did not launch a broad suite.

## Independent review

review_publication_test approved: both publication outcomes and the concurrent
deletion checks remain intact. Every returned run must finish; one 409
dataset_in_use response must then name all saved runs. A leaked lease or missing
reference still fails. No findings. Fresh full gates remain required.
