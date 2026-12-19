# Reproduce the lab's numbers by hand

Most numbers the lab shows come from a calculation on files saved on your
computer: the training text, the tokeniser and the model's weights. (The rest,
such as timings, measure one moment; the last section lists them.) If you can
redo that calculation yourself, in a separate program, and get the same number,
you know the screen is not making it up. You also learn exactly how the number
was made, because you had to write each step.

This guide shows, screen by screen, what you can recompute, how, and one worked
example with real numbers. It also lists what you cannot recompute, and why.

```mermaid
flowchart LR
    F[Saved files: text, tokeniser, weights] --> L[The lab's server]
    F --> P[Your own Python program]
    L --> S[Number on the screen]
    P --> T[Number in Terminal]
    S --- C{Same?}
    T --- C
```

There are two ways to check a number:

- **Reproduce this in Python.** Many panels have this disclosure under them. It
  writes a short program for exactly what the panel shows now: the same run,
  saved step, prompt, token and settings. Its own steps tell you how to save it
  and run it in Terminal. The program reads the saved files directly; the lab's
  server does not need to be running.
- **A by-hand program.** For the Model microscope, Follow one example and the
  Outpost recorder, the folder
  [examples/reproduce_by_hand](../examples/reproduce_by_hand/saved_gpt.py) holds
  programs that use only PyTorch and Python's standard library, not the lab's own
  code. [saved_gpt.py](../examples/reproduce_by_hand/saved_gpt.py) loads the
  saved weights and writes the model's forward pass out line by line.

## Where these worked examples come from

All numbers below were measured on 6 December 2026 on a private copy of the lab,
filled with authored text. Your own runs will print different numbers, because
they learned from different text with different random starts. The method is
the same.

| What | Setting |
| --- | --- |
| Training text | A short Little Red Hen story repeated 30 times: 6,129 characters in the training split |
| Tokeniser | Character tokeniser: 30 entries, one ID per character |
| Model | The lab's GPT: 2 blocks, 2 attention heads, 32 numbers per token, context 64 tokens |
| Training | 120 updates of 4 windows, seed 7101, on the CPU; full checkpoints at 0, 30, 60, 90 and 120 |
| Prompt in Explore | "The red hen found": 17 token IDs, `[6, 15, 12, 2, 23, 12, 11, 2, 15, 12, 20, 2, 13, 21, 26, 20, 11]` |
| Chosen token | Token 6 on the screen, "d" (position 6: screens and programs both count from 0) |

Two habits make comparing easier. Screens and programs both count layers, heads and
tokens from 0, as the server does; the Explore table below was recorded before the
screens changed to that (see its note). Screens round: a program prints `0.6312` where
the screen shows 63%.

## Run a by-hand program

You need the lab's Python environment (see
[the README](../README.md)) and the lab's data folder: **Storage** shows it as
**Lab data folder**. From the root of your Model lab checkout:

```sh
cd server
IFS= read -r data
```

Paste the data folder on the next line and press Enter. Then run a program, for
example the microscope one, with the run ID, saved step, token IDs, position,
layer and head you are looking at:

```sh
uv run --offline --no-sync python ../examples/reproduce_by_hand/microscope.py "$data" a38237659c13 120 6,15,12,2,23,12,11,2,15,12,20,2,13,21,26,20,11 6 1 0
```

The run ID is on the run's page. Each program's first lines say what it takes.

## Explore

Each panel's **Reproduce this in Python** program was opened from the screen,
saved as a file and run in a new Python process. Its output was compared with
the numbers the panel received from the server, and for the starred rows also
with the text drawn on the page.

These were recorded when Explore counted token positions, layers, heads and blocks from 1.
Since 6 December 2026 it counts them from 0, as the code does, so each of those numbers
is now one less on screen (token 7 is token 6, layer 1 head 1 is layer 0 head 0, block 1
is block 0); neuron numbers already counted from 0.

| Panel | Program | Worked example: what the screen and the program both gave |
| --- | --- | --- |
| Tokens \* | `tokens` | 17 of 64 tokens; chosen token 7 has ID 11, "d" |
| Embeddings | `embeddings` | Row 11 of the token table starts 0.0482, -0.0986, -0.0388; adding position row 6 gives 0.0495, -0.0865, -0.043 |
| Embeddings, nearest tokens | `neighbours` | Nearest to "d": "n" at similarity 0.6701, then "t" at 0.5692 |
| Embeddings, vocabulary map | `vocab_map` | "d" sits at (0.3617, -0.0238) |
| Attention \* | `attention_row` | Layer 1, head 1: "d" looks most at "T", 55% (0.5489), then "r", 34% |
| Layers (logit lens) | `logit_lens` | After the embeddings alone the best guess is "d" at 0.4496; after block 1 it is a space at 0.5896 |
| Neurons | `neuron` | In layer 1, neuron 93 is the most active at "d": 0.6037 |
| Next-token odds \* | `odds`, or `ablation` with parts switched off | A space is 63.1% likely. With layer 1 head 2 and layer 2's MLP switched off, 68.3% |
| Which parts made the answer | `attribution` | For a space: the largest push up is layer 1's MLP, +2.16; the score adds up to 3.8386 |
| Surprise \* | `surprise` | Opening of the validation text: mean 1.71 nats (2.47 bits), perplexity 5.55; a uniform guess would cost ln 30 = 3.40 |
| Walkthrough | `trace_step` | The first operation, token lookup, gives the same 32 numbers as the Embeddings row above |
| Step through \* | `generate` | With two parts switched off, seed 0, temperature 1: the same 20 token IDs, starting 2, 25, 2, 8 (" t a") |
| Compare A and B | `attention_grid`, `logit_lens`, `odds` | At step 90 a space is 67.5% likely; at step 30, 34.2% |

## Runs and Learning path

| Screen | Program | Worked example |
| --- | --- | --- |
| Run, loss chart \* | `loss_curve` | At step 120: sampled training loss 1.716, validation loss 1.677 |
| Run, samples \* | `saved_sample` | The 200-character sample saved at step 120, and the same text written again from the saved weights |
| Timeline, attention \* | `timeline` | Step 0, "e" in "The": 33.6% to "h", entropy 1.0986 nats, about ln 3: the untrained head spreads its attention almost evenly over the 3 tokens |
| Timeline, vocabulary map | `timeline_map` | Step 0 turned to match step 120: fit 0.98, the two axes show 21.1% of the spread |
| Timeline, surprise and sample | `surprise`, `saved_sample` | As in Explore and the run page, at the timeline's step |
| One step | `one_step` | From fresh weights with batch seed 1: loss 3.4158, gradient size 2.7081, loss after the update 3.2093 |
| Learning path, neuron calculation \* | `neuron_calculation` | Layer 0, neuron 0 at the prompt's last token, the "d" of "found" (position 16 counting from 0): weighted sum 0.198465 plus bias 0.0201801 gives 0.218645; GELU gives 0.128244 |

All 20 kinds of program the server can write (`GET /api/snippets` lists them)
ran and matched. The starred rows, 10 of them, were also read from the page.

## Model microscope

`microscope.py` recomputes one number of each kind from the step-120 checkpoint
file, the training token file and the prompt's IDs.

| View | What you can reproduce | Worked example: screen, then program |
| --- | --- | --- |
| Saved tensors: a cell | Any value of any saved tensor | `tok_emb.weight`, row 0, column 0: -0.15338049829006195, both |
| Saved tensors: statistics | Minimum, maximum, mean, population standard deviation | Minimum -0.21288368105888367 and maximum 0.207088902592659, both. Standard deviation 0.09532380071669679 and 0.09532380071669681: the last digit differs because the sums are added in a different order |
| Saved tensors: an embedding row | A token's row of the token table | Row 6 ("T") starts -0.135651, 0.049066, -0.112287, both |
| Prompt inspector: attention | One head's weights from one position | Layer index 1, head index 0, from position 6 to position 0: 8.4619%, both |
| Prompt inspector: target loss | The chance of the real next token and its loss | At position 6 the next token is a space: chance 0.63122, loss −ln(0.63122) = 0.4601 nats, both |
| Token frequencies | How often an ID occurs in the training split | ID 2, a space: 1,242 of 6,129, which is 20.3%, both |

## Follow one example

`follow_one_example.py` takes the same passage (training text from token 0, 24
inputs) and the same saved full checkpoint (step 90). It makes one update to a
copy in memory, as **Capture one isolated update** does. It refuses a run
trained with dropout, because that update switches off randomly drawn numbers
that the program does not draw.

| Stage | Screen | Program |
| --- | --- | --- |
| 7. Look up a token vector | Row 6, feature 0: -0.13330581784248352 | -0.13330581784248352 |
| 8. Add position information | -0.13330581784248352 + 0.004989625886082649 = -0.12831619381904602 | -0.12831619381904602 |
| 9. Pass through model layers | Selected features leaving block 0 (the first) at position 0, starting -0.07295, -0.03374, -0.02481 (from the server's record of the capture) | -0.07294696, -0.03373701, -0.02480617 |
| 10. Mix and transform | Query times key -9.08; divided by √16, -2.27; neuron 0: 0.457 before GELU, 0.309 after | -9.076, -2.269; 0.457, 0.309 |
| 11 and 12. Scores and chances | Target "h", ID 15: score 3.06, chance 38.7% | 3.0570, 0.3872 |
| 13. Prediction error | Position 0 loss 0.949 nats; batch mean 1.91 nats | 0.9488; 1.9149 |
| 14. Gradients | Norm before clipping 2.5238, scale 0.39622 | 2.52385, 0.39622 |
| 15. AdamW update | Decay term -8.9e-6, adaptive term -1.5e-4, learning rate for update 91 | -8.94e-6, -1.476e-4, 0.000670744599133412 |
| 16. Numbers that changed | Largest change in the 8 cells: 0.00049484 | 0.00049484 |
| 17. Same input again | Mean loss after the update 1.89; chance of "h" 41.1% | 1.8934; 0.4107 |

Stages 1 to 3 name files and identities rather than calculate. Stages 4 and 5
show token IDs: the inputs and targets are the training token file's IDs 0 to 23
and 1 to 24, which the program reads directly. Stage 6 shows the saved model's
size: 28,480 stored adjustable numbers and 113,920 bytes for step 90. That is
every saved tensor's number of values added up, leaving out `head.weight`
because it is the token table again, then times 4 bytes, one 32-bit number each. The check needs PyTorch: from `server/`,
start `uv run --offline --no-sync python` and paste these lines:

```python
import torch
saved = torch.load("<lab data>/runs/<run id>/checkpoints/step_90.pt", map_location="cpu", weights_only=True)["model"]
count = sum(tensor.numel() for name, tensor in saved.items() if name != "head.weight")
print(count, 4 * count)  # 28480 113920
```

Stage 18 writes new text with the saved weights; the `generate` program does the same from a prompt, but this check did
not compare it with stage 18.

## Coding laboratory

The numbers on the screen are what the bundled
[tiny_model.py](../examples/coding-laboratory/tiny_model.py) printed when it
was recorded. Running it again on this computer printed exactly the same three
lines:

```text
Loss before the update: 1.3975082635879517
Largest embedding change: 0.007225997745990753
Most likely next character: ' ' chances: [0.2470528483390808, 0.24817843735218048, 0.24854378402233124, 0.25622501969337463]
```

To check it yourself from the checkout root:
`cd server && uv run --offline --no-sync python ../examples/coding-laboratory/tiny_model.py`.

## Outpost recorder

`recorder_exchange.py` reads one saved exchange: the `manifest.json` and the
request and response files of a capture. The check used an authored capture, the
same one the lab's own recorder test writes: its response holds a reply line and a closing line
with 65,536 spaces between them, which is why it is so large for a short
reply. The screen and the program agreed on every number:

| Screen | Value | Where the program gets it |
| --- | --- | --- |
| Request body size | 109 bytes | The length of the saved request file |
| Response body size | 65,655 bytes | The length of the saved response file |
| Prompt tokens (`prompt_eval_count`) | 12 | The response line that carries this field, which the recorder also reads (`server/modellab/recorder/protocol.py`) |
| Generated tokens (`eval_count`) | 3 | The same line |
| Visible reply | 16:30 | The `content` of every streamed line, joined |

## What you cannot reproduce, and why

| Number | Why not | What you can do instead |
| --- | --- | --- |
| Most points of the loss chart's faint update-batch line | Each point is the loss of the batch one update trained on, recorded as it trained. Recomputing it needs the weights just before that update, and the lab saves only some steps | For an update that starts from a saved full checkpoint, **One step** from that checkpoint with the run's own batch gives it exactly. Measured: from step 90, 1.7505247592926025, the recorded loss of update 91 |
| Recorder clock and Ollama durations | They measure how long something took once, on that computer at that moment | Read them back from `manifest.json`; a new run gives new times |
| Speed and timing on run pages | The same: measurements of one moment | Compare them with each other, not with a recomputation |
| A sample written at a temperature above 0, without its seed | The draw is random | Keep the seed and settings: the `generate` and `saved_sample` programs then reproduce the text exactly |
| One step or Follow's update from a snapshot | A snapshot holds the weights but not AdamW's running averages, which an update needs | Choose a saved full checkpoint |
| The last digit of some long numbers | Adding the same numbers in a different order can change the last digit | Compare to the precision the screen shows |

### Screens not checked here

These need model files that were not on this computer on 6 December 2026 (the
default folders inside the lab data folder, `minilm-assets`, `gpt2-assets` and
`chat-tuning-assets`, and the MiniLM Python environment in
`examples/embeddings/minilm/.venv`, were absent). Each has an end-to-end check that uses the
real files once they are prepared:

| Screen | Command, from the checkout root, once the files are prepared |
| --- | --- |
| MiniLM search and adaptation (Embeddings, Knowledge-base lab) | `MODELLAB_MINILM_TEST_INPUT=<folder holding bundle.jsonl> pnpm --dir e2e exec playwright test minilm-adaptation.spec.ts --trace off` |
| GPT-2 fine-tuning | `MODELLAB_GPT2_BROWSER_ACCEPTANCE=1 MODELLAB_GPT2_ACCEPTANCE_WORKSPACE=<prepared workspace> pnpm --dir e2e exec playwright test gpt2-acceptance.spec.ts --trace off` |
| Qwen chat tuning | `MODELLAB_QWEN_E2E=1 pnpm --dir e2e exec playwright test chat-tuning.spec.ts --trace off` |

The Outpost recorder with a live Ollama model was not run either; the check
above used an authored capture.

## How this stays true

Two test files rerun these checks whenever the lab's tests run:

- `server/tests/test_snippets.py` asks for every kind of **Reproduce this in
  Python** program, runs each in a separate Python, and compares what it prints
  with the route its panel calls. Some of its requests are shaped exactly as the
  screens send them.
- `server/tests/test_reproduce_by_hand.py` runs the three by-hand programs on a
  freshly trained model and compares them with the routes the Model microscope,
  Follow one example and the Outpost recorder call. It also reruns the Coding
  laboratory's program against its recorded output.

If a change to the lab made a screen and its program disagree, one of these
tests would fail.

See also: [the glossary](glossary.md) for every term, including
[full checkpoint](glossary.md#full-checkpoint), [loss](glossary.md#loss),
[nats](glossary.md#nat-nats) and [AdamW](glossary.md#adamw);
[Follow one example](follow-one-example.md); and
[Inspect a saved model's numbers](inspect-model-numbers.md).
