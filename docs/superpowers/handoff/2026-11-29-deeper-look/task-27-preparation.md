# Task 27 preparation — no export implemented

Read-only preparation while Task 35 is being built. The time-boxed experiment and
its verification tests still begin after Task 35's review. Ollama and Docker command
line tools exist on this Mac; their running services have not been checked. The
existing server environment must not be changed for an experiment.

## Local facts to preserve

The lab's GPT has learned token and position tables, biased QKV and projection
layers, biased layer normalisation and a four-times-width feed-forward part. Its
character tokeniser reserves ID 0 for unknown characters. Its byte-pair tokeniser
starts with all 256 bytes, and merges only within ` ?\S+|\s` chunks. Reproducing
weights alone cannot establish compatible tokenisation or deployment.

The acceptance check must compare twenty fixed prompts, including whitespace,
punctuation and unseen Unicode, using the actual runtime tokeniser and next-token
distributions. A byte-pair fixture must contain real learned merges. Do not infer
Ollama compatibility from a GGUF file merely being writable or loadable. Keep the
two-fix-attempt limit per tokeniser type and record exact failures if it cannot
match. The successful-export UI is conditional on demonstrated support.

## Primary sources checked on 29 November 2026

- [llama.cpp converter entry point](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py): current conversion implementations live in the `conversion` package.
- [GPT-2 conversion implementation](https://github.com/ggml-org/llama.cpp/blob/master/conversion/gpt2.py): defines GPT-2 metadata and the Conv1D tensor transposes used for Hugging Face weights. The lab uses Linear layers, so check each shape rather than copying transposes blindly.
- [GPT-2 runtime graph](https://github.com/ggml-org/llama.cpp/blob/master/src/models/gpt2.cpp): lists tensor names, dimensions, normalisation and feed-forward operations. This is a reference for the experiment, not verification of a lab export.
- [llama-cpp-python API](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/): exposes tokenisation and evaluation for direct numerical comparison. Record the actual package/runtime versions used by the eventual experiment; the latest documentation is not a pinned test environment.

No claim about supported lab tokenisers is made by this preparation.

A further source check of [llama.cpp's tokeniser](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp)
found that its GPT-2 pre-tokeniser separates contractions, letters, numbers and
punctuation; the named whitespace mode has different behaviour too. These are
not the lab's chunk rule. Treat this as a test risk, not a concluded runtime
failure: the experiment still needs actual files, versions and observed tokens.
