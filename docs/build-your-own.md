# Build your own language model

Start with text and end with a model that learns to predict its next token. Each
exercise takes its inputs as arguments, so you can check a piece in isolation before
you connect it to the rest. All twelve use the server's Python environment and run on
a CPU. Follow the built model in [Explore](http://127.0.0.1:8321/explore) or
start an app run in [Train](http://127.0.0.1:8321/train).
[Set-up instructions](../CONTRIBUTING.md#set-up)

## Work on one piece

Open the first exercise in the table. Read its function's docstring, then open
`test_exercise.py` beside it. Work through one of the small examples by hand before
you replace `raise NotImplementedError`. If you get stuck, read the first hint in
`HINTS.md`. Each hints file also points to the code that the lab runs.

From the repository root, run one folder at a time.

```bash
cd server
uv run pytest ../exercises/01_char_tokeniser
```

Change the folder name to check a later exercise. To try the same tests against the
reference answers, set the environment variable for that command.

```bash
EXERCISE_SOLUTIONS=lab uv run pytest ../exercises/04_one_attention_head
```

## Follow the model

| Exercise | What to build | Where to see it in the lab | Concept guide |
| --- | --- | --- | --- |
| [1. Character tokeniser](../exercises/01_char_tokeniser/exercise.py) | Give each known character an ID, reserve an unknown ID and decode a list of IDs. | Tokenisers → Try it | [Tokens](concepts/tokens.md) |
| [2. One byte-pair merge](../exercises/02_bpe_merge_step/exercise.py) | Count neighbouring pairs in one sequence and replace occurrences of the most frequent qualifying pair. | Tokenisers → Merge replay | [Tokens](concepts/tokens.md) |
| [3. Embeddings](../exercises/03_embeddings/exercise.py) | Add each token's learned row to the row for its position. | Explore → Embeddings | [Embeddings](concepts/embeddings.md) |
| [4. One attention head](../exercises/04_one_attention_head/exercise.py) | Score the match between queries and keys, turn scores into weights and mix the values. | Explore → Attention | [Attention](concepts/attention.md) |
| [5. Causal mask](../exercises/05_causal_mask/exercise.py) | Set the scores for future tokens to minus infinity so their attention weights are zero. | Explore → Attention, open one head | [Attention](concepts/attention.md) |
| [6. Multi-head attention](../exercises/06_multi_head_attention/exercise.py) | Divide queries, keys and values between heads, then join and project their results. | Explore → Walkthrough, follow the heads | [Attention](concepts/attention.md) |
| [7. MLP](../exercises/07_mlp/exercise.py) | Widen each token's vector, apply GELU and project back to the model width. | Learning path → one neuron; Explore → Walkthrough | [Neurons](concepts/neurons.md) |
| [8. Block](../exercises/08_block/exercise.py) | Normalise the stream before each branch and add each branch's result back. | Explore → Layers | [Residual stream](concepts/residual-stream.md) |
| [9. Full model](../exercises/09_full_model/exercise.py) | Carry embeddings through the blocks, then score every possible next token at every position. | Explore → Walkthrough | [Residual stream](concepts/residual-stream.md) |
| [10. Loss](../exercises/10_loss/exercise.py) | Compare each prediction with the actual next ID and average over the batch and positions. | Runs → Loss | [Loss and gradients](concepts/loss-and-gradients.md) |
| [11. Training step](../exercises/11_training_step/exercise.py) | Clear the previous gradients, compute new ones and let the optimiser update the weights. | Runs → One step | [One training step](concepts/one-training-step.md) |
| [12. Sampling](../exercises/12_sampling/exercise.py) | Adjust the scores for temperature and top-k, then pick an ID from the resulting probabilities. | Explore → Step through | [Sampling](concepts/sampling.md) |

## How the reference answers work

The lab answers use the character tokeniser, BPE pair operations, embedding lookups,
attention scores, causal mask, MLP, loss, gradient calculation and sampler from the running lab. Four
exercises let you plug a function you wrote into the next piece. The reference for
one head accepts your mask, multi-head attention calls your head, a block calls your
two branches, and the full model calls your embeddings, blocks and readout. The GPT
processes all heads together and also handles the model’s architectural switches
and cached keys. The exercise tests compare the assembled model’s scores, loss and
gradients with the GPT using identical weights. [Reference answers](../exercises/solutions.py)

## Train with your answers

From `server/`, run the whole exercise suite and the training script.

```bash
uv run pytest ../exercises
uv run python ../exercises/train_model.py
```

The script reads the bundled sample text with your character tokeniser, then applies
your pair-merge step once to that sequence of character IDs. The winning pair gets
one extra vocabulary entry. This combines the first two exercises in a small model.
The lab's full BPE tokeniser starts from bytes and learns a sequence of merges within
text chunks. [Assembly script](../exercises/train_model.py) · [Lab BPE code](../server/modellab/tokenisers/bpe.py)

The script takes batches of eight 16-token windows. The token one place ahead is the
target at each position. The model uses the lab's weight tables and projections, and
your functions connect them into two blocks with two masked heads each. Each printed
loss measures the batch **before** the corresponding update. Different steps draw
different windows, so one step can score worse than the last.

After twenty updates, the model starts from the first six tokens of the sample and
your sampler chooses another 32. The script expands the merged ID into its two
character IDs before decoding the result. To try the full route while some exercises
are still unfinished, run the same script with the lab answers.

```bash
EXERCISE_SOLUTIONS=lab uv run python ../exercises/train_model.py
```

## Repeat the workflow with standard tools

The exercises expose the sums and let you change individual pieces. The
[standalone training guide](standard-tools.md) uses maintained libraries for
the same stages, with a real byte-level tokeniser, a saved GPT-2 and a second
program reopening the files. You can map the exercises on target IDs, the
loss and weight updates to what those libraries call inside a training step.
The separate adaptation example freezes that GPT’s weights while training
a LoRA adapter on different documents.
