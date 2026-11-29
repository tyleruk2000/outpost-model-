# Task 23 — Python examples and attention in NumPy

Status: reviewed by Codex, second pass.

The second pass over `6cf3c7e` found that the smoke tests could pass on the training log alone, the supported checkpoint settings needed evidence, and the attention example used different indices from Explore. The fix review cleared the findings.

## What a reader can run

Run `cd server` and then `uv run python ../examples/<name>.py` with any of the eight filenames in the examples README. Each uses the bundled text and a temporary dataset. The attention example now identifies layer 1, head 1 and token 3, matching Explore. The logit lens labels its two stages “Embeddings” and “After block 1”.

`attention_numpy.export_weights(path)` returns the checkpoint’s arrays and head count. It requires one block with positions, causal masking, residuals, layer norms and an MLP. A refused checkpoint names the disabled setting or `n_layer`. The array forward pass takes a list of token IDs and returns one vocabulary row per position. Both tied and untied output projections work, and a nonzero training dropout setting is supported in evaluation mode. Checkpoints predating the switches default to the complete block.

## Checks and measurements

- In a clean local clone of `dc65228`, a new `server/.venv` was installed from the existing package cache. The imported GPT resolved inside that clone. All eight documented commands succeeded without arguments or prior data. With the candidate patch applied to that checkout the same commands took 1.71–4.14 seconds apiece. No network was used.
- Before the corrections, eight new assertions failed. The first head and first block had label 0, and all six unsupported configurations reported the same generic error. The final focused run of `uv run pytest tests/test_examples.py -q` passed all 18 cases. The script cases still use fresh interpreters with a 30-second timeout.
- The training example took 40 steps on the fixed seed and reported 15,616 parameters. Sampling produced 60 further characters under each of its three settings. For “water”, the printed row was `[0.35471, 0.33460, 0.31069, 0, 0]`. The attention row, both stages’ ranked characters and probabilities, and the five printed NumPy logits are checked against PyTorch using the same trained weights.
- The one-step example shifted its 32 targets by one character and reduced loss on the same batch from 4.0238 to 3.7718. The BPE example learned 32 merges and decoded its five tokens back to “the water”. The scoring example printed the probability and negative log probability of each of the ten targets in “Keep water.” The mean was 3.0368 nats.
- The largest absolute NumPy difference across the seven positions and 57 possible tokens in “the cat” was `9.536743e-7`, against a tolerance of `1e-4`. An additional three-head check with nonzero biases gave a maximum of `2.24e-8` for an untied projection and for a legacy configuration without switch fields. Following the guide, changing “The ” to “The.” with fixed weights changed the last head row, left the first three rows identical and gave the first row `[1, 0, 0, 0]`.

The Python changes cover the attention, NumPy and logit-lens examples, the NumPy guide and the example tests. The Explore and Compare changes are described below. The measured scripts and numerical comparisons were run on Linux CPU. In a 390 × 844 browser in both themes, the controller reached Explore from the main landmark by keyboard. Layer 1 heads 1 and 2 showed 100% self-attention for the first token. The API returned zero for masked future tokens. The revised keyboard readout labels those cells “masked”. The controller also opened the all-block logit lens and generated “e” using Next token. The full-project results are recorded below.

The re-review found that constructing six unused random models in the rejection tests advanced the caller’s CPU random generator. Each invalid configuration now uses an empty weight dictionary because the export validates settings before reading tensors. A direct run of all six assertions compared the CPU generator state before and after and found it unchanged.

## Attention in Explore

- Explore and Compare use the built-in GPT run’s recorded `use_causal_mask` setting. Older GPT runs with the field omitted keep the mask. Explore shows weights for later tokens when the mask is off, including in the per-head scale. For other model kinds it displays the reported weights without applying GPT’s mask rule. The overlay, full-map legend and keyboard readout identify masked cells, and the strongest-cell summary omits them.
- In the local API, `/api/runs` and `/api/runs/{id}` agreed on two CPU checkpoints. For `The` at its first token, the first head returned `[1.0, 0.0, 0.0]` with the setting omitted and `[0.3308, 0.3392, 0.3300]` with `use_causal_mask: false`. Chromium opened the head with Enter at 390 × 844 and 1280 × 900. ArrowRight read `T → h: masked` on the legacy run and `T → h: 34%` on the unmasked run. Both pages fit the viewport width and logged no browser errors.
- The seven regression cases failed first. All 43 focused web tests, 41 server inspection and switch tests, and the web typecheck and production build passed. The full web suite passed 743 tests and reported duplicate React keys in a Surprise comparison test.

## Second-pass commit verification

The isolated commit gate passed. `cd server && uv run pytest` passed 1,347 tests in 170.11 s (176.243 s wall). In `web`, `pnpm test` passed 740 tests in 109.19 s, followed by a passing typecheck and production build without a chunk-size warning (114.968 s combined). `pnpm --dir e2e exec playwright test --trace off` passed 3 tests in 23.8 s.

The checks used local Linux CPU models. Accelerators, third-party checkpoints, physical phones and other browser engines were untested. The checks used local execution. Remote model serving was not verified against the live service.
