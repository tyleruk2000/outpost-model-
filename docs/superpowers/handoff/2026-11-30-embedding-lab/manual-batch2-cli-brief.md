# Manual learning Batch 2A: one complete terminal lifecycle

This implements the independently testable command-line half of Batch 2 in
`docs/superpowers/plans/2026-11-30-playground-reproduction.md`. Batch 1 is
reviewed and live at `48cfd37`. Do not call the whole Batch 2 complete until
the corresponding page disclosures and learner guides are integrated.

Own only `examples/lab_lifecycle.py` and
`server/tests/test_lifecycle_example.py`, plus a temporary implementation
report. The controller owns learner docs and app links. No core behaviour,
optional Spark code, existing dataset or running owner app changes.

Use Python's standard library and the exact normal API, with required
`--port`, `--data-dir` and `--evidence` arguments. The port selects a numeric
IPv4 loopback listener. Disable proxy use and reject redirects; no arbitrary
host, external URL, credential or network-mode connection. Before any POST,
read `/api/system`, require `network` false and its canonical `data_dir` to
match the supplied folder. Require initially empty dataset, tokeniser and run
catalogues, and a new evidence destination within that private practice root.
This is a fresh-practice lesson, not an importer into an existing lab. Never
reset or delete an existing catalogue to satisfy those checks.

Create an explicitly selected built-in sample dataset, wait for actual Ready,
inspect its saved split and preparation evidence, and fit a saved Character
tokeniser. Run the separate editable tokeniser lesson to show that temporary
fitting is distinct from saving the dataset's tokeniser. Admit one actual
24-update training lesson. Retain and print every returned ID. Wait for the
real run, require full saved updates 0, 12 and 24, then request its comparison
for the exact prompt `Water`. Save the full recorded comparison and input
identity in the evidence. Explain that its numerical results belong to this
run, with no hard-coded “improved” verdict.

Use a 120-second overall deadline with each HTTP wait bounded by remaining
time. Validate statuses and response shapes before using an ID or result.
On rejected/failed/unfinished work, print the exact failed stage and any
known run ID; do not emit a complete success file. A lost admission response
is uncertain: do not automatically repeat the POST. Existing owned results
remain available in the practice server. Refuse an existing evidence file,
linked path or destination that changes during work. No cleanup command may
remove another folder. Any export extension must be explicit; omit it from
this first command if it would complicate the coherent lesson.

The actual invocation is from a checkout root in Terminal 2:

```sh
python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"
```

Terminal 1 starts an independently prepared lab using a newly created folder,
the same port and the installed core environment. Tests must launch a real
loopback app on fresh disposable data, identify that folder before mutation,
and clean only owned fixtures. Verify the exact published command, paths with
spaces and apostrophes, the three saved steps and the comparison's actual
retained IDs. Negative tests cover nonempty or mismatched data, network mode,
missing checkpoint, timeout and failed/lost receipt without retry admission.
Read current routes rather than guessing response fields from this prose.

Use the existing test-first workflow and report RED/GREEN, actual CLI stdout,
result identity, runtime commands, owned hashes and a scoped diff. No commit,
no subagents and no full repository gate; the controller reviews and runs the
combined gate. The later UI half supplies the complete Terminal 1/2 teaching
instructions, source links and exact output-to-screen mapping.
