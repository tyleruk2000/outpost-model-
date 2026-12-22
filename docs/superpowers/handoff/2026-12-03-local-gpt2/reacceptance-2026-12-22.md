# Local GPT-2 and chat export checks, 22 December 2026

This is a measurement of a7f710da on the owner's Mac. The test used the worktree's
own installation, including its Python 3.13 example environment, rebuilt web
pages and guarded children. The GPT-2 inputs were authored random models.
These results say nothing about their quality. The isolated lab used loopback
port 8397. The owner's lab has no new approval or activation from this run.

## Identities

| Item | SHA-256 |
|---|---|
| GPT-2 product | 8d1176b40f31cd4924d9db96164564dc509ebc9d49ae511e61b94e704f9ffb45 |
| GPT-2 tuning | 2ea3d4fd7fa1b89af742036ab100f7dc2110a16aa03671862a41ee089efee338 |
| Chat export | 6c6ef72e44c8cb6213581e09669ee03c948d405007683d8e8f4f8bed0a0f6367 |
| Runtime | 39a9ed0a39d7cdfb5958d1a80c5fe2cab7ecff856e3aab5bed8053a757e568e3 |
| Policy | 630f9100b647de084c1af70ceb086f9ea29cc89401e35f97aeac7cc593f9d9fe |
| Guard | 5e12bed3048870445df22fbc2ca009884dfa822088a69f04cb824a73981e02fa |

## GPT-2

The 124M one-update trial took 92 seconds. The main stage ran from 10:11:53 to
10:29:57 UTC. Every GPT-2 stage began below load 8, with the highest one-minute
reading 4.43. The two input folders matched the previously recorded inventories
before and after. All source locks checked unchanged.

| Check | Observation |
|---|---|
| Stop and Continue | On both model sizes the four saves through update 3 agreed with the uninterrupted run in all named tensors and metadata apart from run identity. |
| Control 6a228369b587 | All 40 updates replayed with the same losses and states. Gradients were clipped at updates 2, 3, 5, 24, 29, 33, 35 and 37. Norms recovered from moments differed from the predicted post-clip norms by at most 2.37 × 10⁻⁷. |
| First AdamW update | The largest absolute difference across the seven runs was below 1.50 × 10⁻⁸. |
| Deadline and working space | The paused attempt reached the 900-second limit at step 0. A sparse pad took the apparent working size over 1 GiB. This demonstrated the working-file check only. |
| Changed base and publication | The changed model was refused. The runner staged an interrupted publication with the server stopped. It checked both an incomplete step and a recoverable step, then finished the save. |
| Continuation e9e4ea4ff96e | All 41 states agreed with the control apart from run identity. The forced-exit run retained the same two initial states. |
| Supervision | All 115 main workspace launches had exit receipts. One was the deliberate forced exit. The other 114 exited zero. All 115 profiles passed inspection. No attributed exec or signal refusal was observed in the sandbox log. |
| Resource samples | Peak child RSS in receipts was 2,483,519,488 bytes. The least available memory sampled with a child alive was 11,834,654,720 bytes. Samples cannot show every instant. |
| Earlier copy | An owned development copy made by 672f2ad3 was recognised as older. The scenario exercised deletion, readmission and the busy and referenced-file refusals. The 7 December input was unchanged. |
| Browser | The committed Chromium spec passed once with no retries in 35.3 seconds, through a saved comparison. Stop and Continue were API checks. |

The run did not induce real memory exhaustion or a power cut. It did not show
a comparison's resource refusal or a real child returning an unconfirmed
probe. No earlier acceptance or immutable proof is transferred to a changed lock.

## Hub rows and prior jobs

The upstream service was the repository's local HTTP fixture. The actual
lab built two datasets from Parquet with 18 rows for training and two held
back. For GPT-2 each split counts as one complete document. The single split
was refused. Chromium showed why at 390 and 1280 px with zero horizontal
overflow or console errors. Prepare stayed disabled even with consent and
became available for the mixed dataset. The API gave a general refusal.

For the split with ten notes, a staged Hub launch marker without a receipt
caused the ownership check to refuse and the API job failed without a new
native launch. Adding a confirmed exit receipt to that folder allowed preparation
of 2,078 training and 450 held-back targets. Run 8c130c386ad1 reached step 3.
The folder states were staged. No Hub model child was killed.

Two earlier setup attempts did not reach GPT-2. First the in-process client
name failed the loopback check. Then the script ran again when Python spawned
a Parquet reader and the second app interrupted dataset creation. The setup
now uses a real loopback connection and an import-safe entry point.
Both failures are retained. No application code or acceptance criterion changed.

## Chat export

The lab verified a disposable copy of the nine Qwen files at upstream revision
c1899de289a04d12100db370d81485cdf75e47ca. The CPU reference reader was built
from a clean local clone of llama.cpp at 1579b02545274244eb159d204218d8dfab37baf0
with this installation's reference_logits.c. The real own-examples test passed
once in 219.47 seconds. The adapter trained for 12 updates. All three held-back
rows had lower reference negative log likelihood with the adapter. Neither
arm matched a reference literally. Merge parity held over 338 positions with
no change to the top token. Each F16 GGUF file was 1,198,182,240 bytes and
passed 16 of 16 checks. The reference reader agreed on prompt IDs, template
and top tokens over 338 positions per file. Maximum absolute logit differences
were 0.038929 for the base and 0.036804 for the merged model, rounded to six
decimal places. All three export children recorded confirmed zero exits.
The test did not import into Ollama or run the Ollama check.

## Evidence and reproduction

The git-ignored folder is .evidence/gpt2-acceptance-2026-12-22 in the
worktree agent-a8078bf9732e69b50. MEASUREMENTS.sha256 lists 24,820 files.
Its SHA-256 is afc11c1419a27b3a2846f4ac004ce748bebf4325a4a45e3ce843757eb2c1a1ea.
It covers the scripts, raw workspace archives, logs, audit outputs, replay,
browser results and Qwen experiment, excluding Git metadata and symbolic
links. The review and this report have separate identities.

Use workspaces.txt to map a temporary path to its basename in workspaces/.
All seven workspaces were copied after their servers exited. The five copies of
the standard weights matching the authored file use APFS clones. The archived
files and temporary originals were checked against the same per-workspace
SHA-256 listings before the temporary duplicates were discarded. File contents
are preserved. The archives have new inodes and cannot serve as the live labs.

To reproduce, use a fresh evidence folder, the scripts from this run with paths
and the expected commit set to the installation, and the same two authored
bundles. Check the locks, inventories and machine conditions with preflight.sh
and conditions.sh. Build the web app and record its exit code. Run sequence.sh,
audit.sh and archive.sh in order. The additional entry points are hub-run.py
through stage.sh with the development bundle, and qwen.sh. Each stage must
start below load 8. The Qwen test needs enough disk for the verified copy, both
FP32 models and both conversions as well as the product's free space checks.
Do not use a previous result folder for another attempt.
