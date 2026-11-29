# Walkthrough: from an empty lab to chatting with your own model

This walks through the six screens in the order a first model is made, saying at each
step what to do, what you will see, and why it is so. Have the lab open beside it
(`scripts/start.sh`, then <http://127.0.0.1:8321>; see the [README](../README.md#install-and-first-run)).

The screenshots come from a real run: the Small preset trained for 600 steps on
Outpost's guides with a character tokeniser, on a CPU. Your first run, Tiny on the
built-in sample, will look the same with different numbers.

Every screen has a **What you are looking at** panel, which explains it down to the
arithmetic, and a **Where this happens in the code** panel, which shows the source that
does it. Open them as you go; the [concept guides](concepts/README.md) are the long
versions.

## 1. Datasets: the text to learn from

**Do.** On **Datasets**, choose **New dataset**, give it a name, choose **Use the
built-in sample**, and **Make dataset**. (Or name a folder: every Markdown, plain text, HTML
and PDF file under it is read. See [using Outpost's guides](../README.md#training-on-outposts-guides).)

**See.** The dataset's files and their sizes, a bar showing the split between training
and validation, and the start of the text. The sample is about 20,000 characters; the
Outpost guides about 1.1 million, from 80 files.

![A dataset: its files and the split between training and validation](screenshots/datasets.png)

**Why.** Each file is cut in two: the first 90% goes to **training**, the text the model
learns from, and the last 10% to **validation**, text it never trains on. Loss on the
training text always falls with enough steps, even if the model only memorises it; loss
on the validation text falls only while it learns something that carries over. The text
is kept exactly as written, Markdown marks and all, because they are part of what the
model will learn to write. Your folder is only ever read: the lab copies the text into
its own data folder.

## 2. Tokenisers: cutting the text into numbered pieces

**Do.** On **Tokenisers**, choose **New tokeniser**, pick your dataset, choose
**Character**, and **Make tokeniser**. It is ready at once. (A **Byte-pair** tokeniser
trains in the background; on 1 MB of text, 768 merges take a minute or two.)

**See.** The vocabulary: every token with its id. For the sample, 57 tokens in all: the
56 distinct characters of its training text, and id 0 for the unknown token `�`. Type
into **Try it** to see any text as tokens; a character the training text never had is
marked unknown.

For a byte-pair tokeniser there is also **Merge replay**: move the slider and watch the
vocabulary being built, from single bytes to frequent pairs (`" a"`, `" t"`, `"he"`) to
whole words (`" the"`, `" and"`).

![A byte-pair tokeniser after 40 merges, with the merge replay](screenshots/tokenisers-bpe.png)

**Why.** A model works only with numbers, so text has to become a list of ids before it
can learn anything. The character tokeniser is the simplest that works, and the right
first choice: its vocabulary is tiny, so a small model learns its tokens quickly. Byte-
pair encoding gives shorter sequences at the price of more ids to learn. See
[tokens](concepts/tokens.md).

## 3. Train: the model's settings

**Do.** On **Train**, pick your dataset and tokeniser, press **Tiny**, and leave the rest
as it is (500 steps). Press **Start training**.

**See.** The settings in five groups: what to learn from, the model, training,
evaluations and checkpoints, and where it runs. Beside every field is what it does and
what goes wrong if it is too low or too high. **What this will train** counts the
parameters (Tiny on the sample: about 108,000) and estimates the time.

![The Train screen with the Small preset](screenshots/train.png)

**Why.** The presets are starting points sized for a CPU: Tiny (2 layers, 2 heads, width
64, context 64), Small (4, 4, 128, 128; about 0.8 M parameters) and Medium (6, 6, 288,
256; about 6 M), each roughly ten times the work of the one before. How long they take
depends on your machine and how busy it is; the Train screen estimates it, and the run
shows its real speed. As one measured point, Small on Outpost's guides (character
tokeniser, 600 steps, batch 32) took about 80 seconds on an otherwise idle 4-core cloud
CPU. Each preset also sets a learning rate suited to its size. Change one setting at a
time and compare runs to see what it does. See
[the optimiser and learning rate](concepts/optimiser-and-learning-rate.md).

**Where it runs.** The Device setting starts at **Auto**, and the form says which
device that means for the current settings: the CPU for a model of under 1,000,000
parameters (Tiny and Small with a character tokeniser), and the Mac's GPU (`mps`) or an
NVIDIA card (`cuda`) for a bigger one (Medium). For a small model each step is many
small sums, and a GPU usually spends about as long launching them and copying data as
doing them. "Usually": this was not measured on a Mac. Choose a device by hand to try
both.

## 4. Runs: watching it learn

**Do.** Starting a run opens its page. Watch; pause, resume or stop it if you like. The
header shows the run training from any screen.

**See.** Live charts, step by step:

- **Loss**: a faint line for each step's loss on its own batch, and two lines with dots
  from the evaluations, on training and validation text. The dashed line is `ln V`, the
  loss of a model that knows nothing. Tiny on the sample starts at about 4.04 (`ln 57`),
  and after 500 steps is near 1.8 on training text and 1.9 on validation text.
- **Learning rate**: climbing during warm-up, then falling along a cosine to a tenth.
- **Speed and gradient norm**: tokens per second, and the size of the gradients before
  clipping.
- **Samples**: 200 tokens written at every evaluation from the same seed. Move the
  slider to watch the text go from noise to something with the look of the training
  text.
- **Weights and gradients, layer by layer**: every parameter tensor's size and a
  histogram of its numbers at each evaluation.
- **Checkpoints**, each with a link to open it in Explore.

![A run's page: the loss falling towards the validation loss, and the learning rate](screenshots/run.png)

![A run's samples and per-layer statistics](screenshots/runs-samples.png)

**Why.** Each step cuts 32 random windows from the training text, asks the model to
predict every next token in them, measures how wrong it was (the loss), and moves every
weight a little to make it less wrong. No rule about words is given; everything comes
from repeating that. The samples show what the loss means: here is the Tiny run's at
step 50, 250 and 500:

```
step 50:  El ad lrele A d socefs tchr an waie bthfe p aern nry os r agen sind tt flrtre
step 250: I aed the ich mot empes ove, dreac bror doad the tusmper berig, indow houtt and
step 500: Cie enow sin a not enothere cintaid curt. If hous writh of hounde on waters.
```

Spaces between word-sized groups first, then common short words (`the`, `and`, `of`),
then something like spelling. That is what a model this small, trained this briefly on
this little text, can do. See [loss and gradients](concepts/loss-and-gradients.md).

The lab has a light theme too (the buttons at the top right, or your system setting):

![The same run in the light theme](screenshots/run-light.png)

## 5. Explore: inside one checkpoint

**Do.** From the run, **Open step 500 in Explore** (or the newest checkpoint opens on its
own). Type a prompt and **Run the prompt**. Choose a token in the strip to make it the
one every panel shows.

**See.** At the top, the checkpoint and the prompt; then a strip of the prompt's tokens,
and a row of the model's stages (Text, Tokens, Embeddings, Blocks, Final norm and
unembed, Probabilities, Pick and repeat) that follows you down the page. Then one panel
per stage, in the order data flows:

![Explore: the prompt, its tokens and the stages of the model](screenshots/explore.png)

- **Tokens**: the exact list of ids the model is given.
- **Embeddings**: the chosen token's row of the token table, its position's row, and
  their sum, as heat strips; its nearest neighbours; and a map of the whole vocabulary.
  See [embeddings](concepts/embeddings.md).
- **Attention**: for the chosen token, a strip for every head in every layer showing
  how much it looks at each earlier token. Open a head to see its whole pattern. See
  [attention](concepts/attention.md).

  ![Explore's attention panel, with layer 2, head 1 opened](screenshots/explore-attention.png)

- **Layers**: the residual stream's size after each block, and the logit lens: what
  the model would guess if it stopped after each block. In the picture, after `d` the
  model's answer is a space, and it is already the top guess after block 1. See
  [the residual stream](concepts/residual-stream.md).

  ![Explore's layers panel: the residual stream and the logit lens](screenshots/explore-layers.png)

- **Next-token odds**: the 20 likeliest next tokens, before and after temperature and
  top-k. Move the temperature and watch the shares change. See
  [sampling](concepts/sampling.md).
- **Step through**: press **Next token** or **Run 20** to generate. Choose a generated
  token to see every panel above at that point, and its 20 candidates; click another
  candidate to branch the text.

  ![Step through: twenty generated tokens and the candidates at step 4](screenshots/explore-step-through.png)

  Under the candidates, the inference view shows one step as a loop (tokens in, forward
  pass, probabilities, pick, append) and which positions were computed and which reused
  from the key-value cache. **Race** writes the same text with the cache and without and
  times both. See [the key-value cache](concepts/kv-cache.md).

  ![The inference view and the race between the cache and recomputing](screenshots/explore-inference.png)

- **Compare**: the same prompt on a second checkpoint, side by side: an early and a
  late one of a run, or two runs. Early checkpoints spread their odds almost evenly;
  late ones are confident, and their attention heads sharper.

**Why.** Every number here is computed by one real forward pass on the server, with the
model's insides captured as it goes. Nothing is simulated.

## 6. Chat: the model continuing a conversation

**Do.** On **Chat**, pick the run, type a message and **Send**.

**See.** A reply appearing token by token, each token a box you can choose to see its
candidates in the side panel, and **Open this point in Explore**. Expect babble with the
look of the training text: a few real words, Markdown marks, punctuation in roughly the
right places.

![Chat with a model trained on Outpost's guides: babble in the guides' style](screenshots/chat.png)

**Why.** This is not an assistant. The lab writes the conversation out as a script,

```
You: How do I store water?
Model:
```

and the model does the only thing it can: continue the text, one token at a time, until
it writes a new line (the script's next line would be yours) or reaches the token limit.
The model has never seen a conversation, so "You:" and "Model:" are just text to it; it
cannot remember, look anything up or understand a question. **Show the exact text sent
to the model** shows the script. The assistants you have used work the same way
underneath, but are vastly larger and are trained further on conversations. See
[sampling](concepts/sampling.md).

## Where next

- Train on more text: [Outpost's guides](../README.md#training-on-outposts-guides), with
  the Small preset.
- Change one setting at a time: ten times the learning rate, no warm-up, more dropout,
  a byte-pair tokeniser. Compare the runs' loss curves and samples.
- Read the [concept guides](concepts/README.md) in order, then the code they point to.
