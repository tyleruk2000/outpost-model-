# MiniLM export readiness

2 December 2026 · `lab-lf3.4` · read-only prerequisite audit

The approved Phase 4D follows the B/C training and inspection integration.
This audit does not implement export or establish numerical compatibility.
The sibling Outpost checkout and running Outpost were not changed.

## Available local reference

The three files under the sibling checkout's
`apps/server/models/all-MiniLM-L6-v2` match its `NOTICE.txt` for Xenova revision
`751bff37182d3f1213fa05d7196b954e230abad9`:

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `onnx/model_quantized.onnx` | 22,972,370 | `afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1` |
| `tokenizer.json` | 711,661 | `da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0` |
| `tokenizer_config.json` | 366 | `9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3` |

Installed sibling packages report `@huggingface/tokenizers` 0.2.0, Apache-2.0,
and `onnxruntime-web` 1.31.1, MIT. Node reports 26.13.1. These are presence and
identity observations; package closure and actual offline execution still need
verification in a lab-owned copy.

| Source/runtime file | SHA-256 |
| --- | --- |
| `embed.worker.ts` | `67361f92e93a4af450e93f3b5cdafc6f469212b945b97f5455b851149246e078` |
| `stretches.ts` | `e3b0faa1f1a9133b7c863242d83d382e1ae4979abceb0c913c197e17c4901d6f` |
| `embed-types.ts` | `95d36b27f41099de82a5284487683863d0214c024e4a5b34a05d83fce8ea8671` |
| `built-in-model.ts` | `31e1feeb3d9013ce7c09d346068c41ce0322ff025a50e248868ae8372af992ca` |
| `ort-wasm-simd-threaded.mjs` | `30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3` |
| `ort-wasm-simd-threaded.wasm` | `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d` |

## Contract and next steps

The unchanged worker takes explicit model files/hashes and local WASM paths,
then emits 384-dimensional Float32 vectors. It supplies int64 IDs and an
all-one attention mask, plus zero token types when the graph requests them.
It averages token hidden rows, including the opening and closing markers,
and normalises. For long text it combines normalised stretch vectors weighted
by content length, then normalises again. Accumulation is into Float32 arrays.
The JS cutoff is 50,000 UTF-16 units. The Python diagnostic must preserve and
explain rounding and tokeniser differences rather than silently changing this
contract. The worker's source and package licences must accompany copied code.

The existing optional Python 3.13 reader environment has Torch 2.15.0,
Transformers 4.57.6, Tokenizers 0.22.2 and NumPy 2.5.5. It has no installed
ONNX, ONNX Runtime or ONNX Script. Keep the reviewed reader environment frozen;
export needs its separately resolved, pinned tool environment before actual
graph and quantisation checks. No dependency was installed by this audit.

Next: finish B/C's reviewed tuned checkpoint; stage and verify a lab-owned
unchanged-worker baseline; freeze development inputs and numerical thresholds;
implement actual FP32/q8 export and the separately labelled diagnostic under
the [existing plan](../plans/2026-11-30-connected-later-labs.md#phase-4d--export-and-verify-the-real-outpost-worker-contract).
Do not substitute a Python-only result for the worker acceptance or close the
ticket on this audit.
