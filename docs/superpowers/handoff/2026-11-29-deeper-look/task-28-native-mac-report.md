# Native Mac verification — 30 November 2026

Real stock `/bin/bash` 3.2.57 (arm64) ran `scripts/start.sh` through dependency
sync, the production web build and server startup. Python 3.15.2 and Torch
2.15.0 were retained. The disposable server used a free loopback port, private
data and one CPU thread. Startup took 2.905 seconds with installed dependencies.

The first harness attempt supplied `MODELLAB_NETWORK=off`; the script correctly
refused this unsupported value. The harness was corrected to `0`; no application
change was needed. The restricted execution environment hid MPS, so the approved
native execution was used; `/api/system` reported CPU and MPS available.

## Actual training

One pasted document containing 300 authored garden-record lines (48,979
characters), split using the lab's last-10%-of-document rule. The BPE request of
512 produced an actual vocabulary of 382. This repeated fixture is a runtime
check, not evidence of generalisation or document-disjoint validation.

Both runs used GPT Tiny: two layers, two heads, width 64, context 64, batch 4,
100 updates, seed 123, zero dropout, warm-up 10, evaluation and checkpoint every
100, no intermediate snapshots. CPU ran first; MPS second in the same process.

| Measurement | CPU | Apple GPU (MPS) |
| --- | ---: | ---: |
| Request through observed completion | 1.513 s | 5.268 s |
| Recorded worker-session duration | 0.486 s | 5.189 s |
| Finite recorded training losses | 100 | 100 |
| First training loss | 5.970818 | 5.970818 |
| Last training loss | 0.412766 | 0.412766 |
| Final held-back evaluation loss | 0.935216 | 0.935216 |
| Saved step-100 checkpoint | 1,583,069 bytes | 1,583,197 bytes |

Recorded session device matched the requested device. The independent hardware
sampler produced three MPS rows, including actual allocated memory of 2,454,016
bytes at step 36. GPU utilisation and temperature were correctly unavailable.
Detailed phase collection was disabled, so its empty response is expected.
Checksums were captured for both real checkpoint files before fixture cleanup.
A single short pair does not establish the one-million-parameter Auto threshold
or a crossover point. Keep that policy a heuristic, not a measured guarantee.

An open events stream did not prevent SIGTERM shutdown: the process group ended
in 0.169 seconds. The private server was stopped and its private data removed.
The owner's data and live Outpost were untouched. NVIDIA/CUDA, Windows, physical
phone gestures and a real NAS were not exercised by this check.

Evidence: `/private/tmp/modellab-native-mac-4r8y9hkr/evidence.json` and
`startup.log`, with `environment.txt` recording the unchanged interpreter and
Torch versions after the run; harness `/private/tmp/modellab-native-mac-check.py`.
