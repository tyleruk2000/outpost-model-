# Large dataset memory gate

## Diagnosis

The frozen integration gate at `/private/tmp/modellab-core-spark-minilm-ly2pm8np` failed at the whole-read positive control. The log records streamed build peak growth of 20,463,616 bytes and streamed build plus encoding peak growth of 28,131,328 bytes. Both satisfy the existing 32,000,000-byte ceiling. The builds had identical fingerprints. The whole read reported zero growth, so the control failed its requirement to exceed that ceiling. The same frozen test passed alone in 6.82 s. Full integration log (local evidence: `/private/tmp/modellab-core-spark-minilm-gate.log`) · Isolated repeat (local evidence: `/private/tmp/modellab-core-memory-recheck.log`)

The two test files were byte-identical between the failed frozen candidate and HEAD `8f50c1331876cfe1b1ed473f1b148da1e831ca6a` before the correction. Their initial SHA-256 values were `8f40aab41948791050ba39ecfb81c3cf7c6fbc2b39f29713cab33cc9f88698c9` for `dataset_children.py` and `7ab2b71b015ce4ae052e92d5dad31dc7847db5a096347734ddab554f5e44e918` for `test_large_datasets.py`. The [29 November macOS baseline](../2026-11-29-deeper-look/macos-baseline-failures.md) already lists this failure.

Linux can reset the process's resident-memory high-water mark with `/proc/self/clear_refs`. On macOS this test falls back to `ru_maxrss`, which is the lifetime peak. Its old whole-read reference subtracted the previous peak after build and encoding from the lifetime peak after the whole read. When an earlier peak stays higher than the whole-read peak, that subtraction gives zero. The historical full log records only deltas, so it leaves the particular preceding allocation unknown.

Two unmodified-order diagnostic executions on the frozen candidate gave 82,804,736 and 82,509,824 bytes for the whole-read delta. Fresh warmed processes in the same diagnostic runs measured 90,701,824 and 93,339,648 bytes and saved the same fingerprint. A separate controlled run inserted and freed a page-touched 160 MiB mapping before the whole-read baseline. Resident memory returned to 297,156,608 bytes but the lifetime peak stayed at 464,928,768 bytes. Whole reading raised resident memory to 370,147,328 bytes. The original high-water computation still returned zero. A fresh warmed whole-read process in that same run measured 89,997,312 bytes and produced the identical fingerprint. The mapping was a diagnostic control to isolate the high-water effect. Normal diagnostic runs (local evidence: `/private/tmp/modellab-memory-probe-candidate.log`) · Controlled prior-peak run (local evidence: `/private/tmp/modellab-memory-probe-prior-peak.log`)

## Correction

The existing streamed build and its encoder still run together and report two measurements against a single warmed baseline. The whole-read control now runs in a separately spawned, equivalently warmed process. Both children build the same deterministic synthetic corpus with the same scaled settings and create ordinary records through the existing dataset reader. The test still requires identical output fingerprints, streamed build and streamed build-plus-encoding each under 32,000,000 bytes, and the whole-read control above 32,000,000 bytes. Neither production code nor the previous Linux measurement mechanism changed.

This patch changes only the existing measurement helper and the memory test, plus the module docstring that describes the measurement. Two-file patch (local evidence: `/private/tmp/modellab-memory-gate.diff`)

| Path | SHA-256 |
| --- | --- |
| `server/tests/dataset_children.py` | `49e105026c94e9f5f9215538c2735cbed33f0b749899efef687d2cdce8c206d9` |
| `server/tests/test_large_datasets.py` | `6d7e7bf65aebbe4a09ddfb959beab3712a549fcbf83d3f49e6a173986a652389` |
| `/private/tmp/modellab-memory-gate.diff` | `f66ba959095330517b15216ba2a57c814b80ac9697cec67fd40789ce5cf3f317` |

## Verification

The focused repository command passed all nine tests in 10.08 s with two pytest workers. Focused test output (local evidence: `/private/tmp/modellab-memory-gate-verify.log`)

```sh
env PYTHONPATH="$PWD/server" UV_NO_SYNC=1 UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache MODELLAB_THREADS=1 \
  uv run --project server pytest -c server/pyproject.toml -n 2 --dist=loadfile \
  server/tests/test_large_datasets.py -q --basetemp=/private/tmp/modellab-memory-gate-verify
```

Two direct replays of the corrected helper returned these measured bytes. Both methods retained the full gate's original fingerprint, `ede0b628fd7128cde68592cb34c2002b9498d88eafa82b456d94d9ea2e02763c`. Measured replays (local evidence: `/private/tmp/modellab-memory-gate-measurements.log`)

| Replay | Streamed build | Streamed build and encoding | Whole read |
| --- | ---: | ---: | ---: |
| 1 | 19,382,272 | 25,837,568 | 91,815,936 |
| 2 | 17,465,344 | 22,872,064 | 88,211,456 |

```sh
env PYTHONPATH="$PWD/server:$PWD/server/tests" MODELLAB_THREADS=1 \
  server/.venv/bin/python /private/tmp/modellab-memory-probe/run-fixed.py
git diff --check -- server/tests/dataset_children.py server/tests/test_large_datasets.py
git apply --check --reverse /private/tmp/modellab-memory-gate.diff
```

The focused execution was on macOS arm64 with Python 3.15.2 and disposable files in `/private/tmp`. Linux runtime and the full integration rerun remain for the controller. No commit was made.
