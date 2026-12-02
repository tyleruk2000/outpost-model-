# MiniLM ONNX export and unchanged worker verification

2 December 2026 · `lab-lf3.4` · Phase 4D

A selected saved MiniLM update can be written as FP32 and dynamic q8 ONNX and checked in a private copy of the unchanged Outpost worker. The lab keeps the two graph files, their parent and input identities, the worker output, a separately run intermediate diagnostic, a same-ID PyTorch comparison, and the fixed public ranking evidence. Opening a saved report is an explicit read-only action. The graph files stay in the lab data folder. No adoption in a running Outpost installation was attempted.

## Reproducible identities

| Input or tool | Verified identity |
| --- | --- |
| Public development pair bundle | `pair_3a53f65b2a1f1cd23c0e2db69e940765668bd22bea35a90b49b9710cad708659` |
| Canonical projected selection SHA-256 | `9a1de78fb1bd0faee0562ab9d315b404d5832a60064dbec3a0fc1b60712f904f` |
| Frozen 14 input controls and 32-candidate, one-question rank fixture SHA-256 | `21127d994f91374e19041e4f56c8bbb29af1adb6f4cfb8ffc66c821676676518` |
| Independently verified A3 tuned parent lineage SHA-256 | `6706de1b136aade3fc9288b89b8e6f241f0e00482e71d4c579b0dd745b2f927f` |
| Tuned parent checkpoint SHA-256 | `81000af98b361c0282674dbaac4e0049e8c3c6ab0d5a4f748866ebf107d28ad1` |
| Original tuned model weights SHA-256 | `45935e076a75c246ce8d5603a2ae7fddb3d809130272b0c4a30c1557152865ed` |
| Shipping Xenova q8 revision and graph SHA-256 | `751bff37182d3f1213fa05d7196b954e230abad9`, `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |
| Unchanged worker source checkout | `ddee6baf25e923bf90b41a313a6de29c37dd9138` |
| Node 26.13.1 arm64 executable SHA-256 | `d46c780e48aa829a1c349f90f223acbd5306551d2350d8fd67491ffd16099f13` |
| Host wheel manifest SHA-256 | `e9d6218cc43bea7b940de7ea279e193d172113233d41043a67ca17e438483039` |

The optional export env is a physical private copy of Python 3.13.5 with five extra pinned packages installed offline from the checked ten-wheel closure. All 34 installed dependency versions were compatible and the SHA-recorded installed files for all ten pins matched. The original optional reader tree remained at 22,135 entries with SHA-256 `6d5a9c5d10c5fff996b220a5d65df9992fee73ff8700b0f147b8b393013ad856`. The tool manifest records the exact binary wheels and their licence metadata. The private worker fixture copied the 19-package Node closure, WASM files and source licences. The worker and Python export children verify the OS network-denial boundary before model work. Python inference requested the CPU provider. The worker ran one WASM thread and one stretch per inference.

## Measured graphs and outcomes

The two development arms used the same A3 float ONNX graph at SHA-256 `96e15980d5e19e010be09e230a5bbc39a1a2d9a8760465018f9c5fb58029285f`. The different q8 recipes have separate graphs, candidate identities and reports.

| Arm | Bytes | Smallest FP32 to q8 cosine | Largest coordinate drift | Cases below limit | Top-3 IDs shared | Pairwise order reversals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 ONNX | 90,364,149 | — | — | — | — | — |
| Dynamic q8 per matrix | 58,600,639 | 0.8610868 | 0.0788471 | 29 of 47 | 3 of 3 | 46 |
| Dynamic q8 per output channel | 58,704,499 | 0.9820890 | 0.0327960 | 0 of 47 | 3 of 3 | 28 |
| Shipping q8 reference | 22,972,370 | — | — | — | — | — |

Both q8 graphs contain 36 integer MatMul operations using 10,616,832 int8 weight bytes. The measured 30,522 × 384 word embedding table alone still uses 46,881,792 FP32 bytes. The per-matrix q8 file contains 47,794,176 FP32 initializer bytes overall. The remaining graph bytes include other parameters, operation descriptions and quantisation constants. The smaller file size says how the weights are stored. The measured cosine and rankings show what changed for these inputs.

- Per matrix candidate `minilm-onnx-74450a5dedf64d308cda5ddff9c6ff90a1845d7381c224245c2a55bc5ad55b75`, graph SHA-256 `a9d2d0b23d901c34cde83cedbebe7abd5e0ad1a6fb44ce41606a1732328624d2`, report SHA-256 `c8284a16d02c7c2b50605a5d60ee6063534b2ab1205bac51cbc6df3c263671a0`. Empty, repeated-word and Unicode boundary cases exposed real drift. Kept the failed compatibility verdict.
- Per output channel candidate `minilm-onnx-4f387c37375252c740bfb7b573deaa3d1e1bdfaa04bb5c4654f2272964baeab3`, graph SHA-256 `9852504c6f289256aeacccca7f26bb5f18a90fb05fdadbfd2ce305bf3db4d4bf`, report SHA-256 `a7aca0804242646847af1da4629e1b4d2a1fb982a78dcc09f77434ac459ad1b8`. The separate recipe was recorded at SHA-256 `c4192fd410b7d463e1eac61f63449894f10026eaf233701e697c2bb2ac077a8d` before running its graphs. Controls and tolerances stayed byte-identical. This arm passed all frozen numerical checks on this host.
- The trained PyTorch model and FP32 worker used identical word piece IDs and masks across all 47 fixture/ranking texts. Maximum token-state absolute error was `4.8279762e-6` across the 14 full token controls and maximum final-coordinate absolute error was `3.7997961e-7` across all 47. Both were inside the frozen float limits. The exact-Rust and JS tokenisers disagreed on Greek final sigma and the supplementary-CJK control as already documented in the reader study. Keeping identical worker IDs isolated the arithmetic comparison.
- The separate diagnostic matched the unchanged worker's final vector exactly in every retained comparison arm. The complete short and multistretch records retain IDs, token rows, each stretch's vector, content weights and the chosen coordinate's measured mean. The shipping warm median in its separate 14-control process was 10.64 ms with 248 ms worker load, 545,328 KiB process peak and maximum unit-norm error `6.35e-9`. The full per-channel comparison had worker-load reports 312 ms float, 150 ms tuned q8 and 114 ms shipping q8. Warm medians across 47 texts on this machine were 55.972, 56.826 and 58.536 ms. Peak RSS is cumulative within the comparison process and includes preceding arms and diagnostics. These elapsed values describe the measured run and machine.

The app shows the graph and weight sizes, real fate of each frozen numerical control, the measured passage and its grade, full-vector cosine and rank margin, and the unchanged top-three count alongside pairwise reversals. It uses a source question from the public task-screen documentation inventory. There is no new retrieval-quality conclusion for other queries or collections. The standalone A3 reports predate the stronger native-check manifest binding. They remain byte-identical. The ordinary app tests exercise publication and reopening under the newer manifest.

## Reproducibility and review corrections

- [Executable local setup and comparison commands](../../../examples/embeddings/minilm/README.md#export-to-onnx-and-check-the-unchanged-worker) use separately configured tool paths. All execution for real evidence used existing model assets in disposable roots. No model files were acquired. The original Outpost source and running service were untouched.
- `node --test runtime/embeddings/*.test.mjs` checks fixed boundary construction, q8 pooling and vector-reply shape and identity, and refuses changed, partial and symlinked inputs. The optional `tests/test_onnx_export.py` checks opset, external data and the actual dynamic q8 contract without a pretrained model. The `onnxruntime` export path also exercised native masked padding and 2/256-position output shape. The initial isolated invocation lacked the core source path and the first exporter left the constant output dimensions symbolic. The entry point now sets its two fixed source paths. The exporter supplies checked constant metadata and reruns native shape and value checks.
- The standard app API test trained a real saved step and invoked both Python and the unchanged worker through the normal explicit export path. Before the latest review corrections the real API passed in 62.73 seconds. The app-created per-channel update-one candidate passed 47/47 with minimum cosine 0.9826563. It reloaded the same report with the export interpreter unavailable and refused a partial evidence set. The review tightened this further by binding `native-checks.json` into the candidate digest and giving read-only reopening its own request flag. The latest exact API rerun passed in 66.33 seconds, including refusing a lookup before any export, re-opening with the interpreter missing, and refusing both changed native-check bytes and a missing evidence member. The explicit read never starts an export even if the tools become available.
- The first real Chromium pass covered both recipes, their different outcomes, readable desktop/mobile numbers, the actual question and passage and ordinary TypeScript/React state transitions for one real step. It passed in 1.6 minutes with clean shutdown. The final browser run passed in 1.7 minutes. It also checked that the saved failed report opened after setup became unavailable, with `reuse_only: true` in the real API request. The service shut down cleanly. The latest 390/1,440-pixel light/dark captures are in `/private/tmp/modellab-minilm-4d-browser-final`.
- Updated the older isolated source to release base `3e11678dee41c4dff7327c12aa388996018b545f`. The only nontrivial merge was preserving the managed host reservation and lifecycle in `optional.py` and its two pre-existing retention tests. The final scoped core/Guide gate gave 44 passes and one deliberately opt-in case. Both optional and Node focused groups passed five tests each. MiniLM and Guides web tests passed 27 in four files plus typecheck.
