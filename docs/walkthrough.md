# Walkthrough: from an empty lab to chatting with your own model

Follow the six model-making screens in order. Use the [Learning path](learning-path.md)
for short lessons with a saved checkpoint, and [Guides](http://127.0.0.1:8321/guides)
to search these documents inside the app. Have the lab open beside it
(`scripts/start.sh`, then <http://127.0.0.1:8321>; see the [README](../README.md#install-and-first-run)).

The original screenshots show the Small preset after training on Outpost’s
guides with a character tokeniser on a CPU. A first Tiny run on the built-in
sample has its own measurements and outputs.

Every screen has a **What you are looking at** panel, which explains it down to the
arithmetic, and a **Where this happens in the code** panel, which shows the source that
does it. Open them as you go; the [concept guides](concepts/README.md) are the long
versions.

## 1. Datasets: the text to learn from

**Do.** Open [Datasets](http://127.0.0.1:8321/datasets). Choose **New dataset**,
give it a name, select **Use the built-in sample**, add it as a source and choose
**Make dataset**. You can also add local text, upload a file or explicitly select
a remote source. Open the dataset when it is ready.

**See.** Check its source files, held-out split and preview. Open **Pipeline**
to see what the reader took from the source and what it saved. The screenshot
shows an Outpost guides dataset from a folder of Markdown files.

![A dataset: its files and the split between training and validation](screenshots/datasets.png)

**Why.** For a typical new text dataset the lab holds back the last part of
each file for validation. It uses the training part to learn tokeniser rules
and train the model. A portable dataset import can bring its own splits.
Loss on the held-back text measures next-token predictions on that text.
The [data pipeline](data-pipeline.md) explains linked and copied sources,
optional cleaning and the exact split maintained by the app.

## 2. Tokenisers: cutting the text into numbered pieces

**Do.** Open [Tokenisers](http://127.0.0.1:8321/tokenisers), choose **New
tokeniser** and select your dataset. **Byte-pair** starts from bytes and learns
frequent pieces such as a space with part of a word. **Character** assigns an
ID to each training character and reserves an unknown ID. It makes it easy to
see single-character predictions. Use Character if you want to follow the
same route as the measured first-run example in the [README](../README.md).
Use Byte-pair to see how subword vocabularies are learned.

**See.** Open the trained tokeniser and type a word with a space, punctuation
or an accented letter in **Try it**. Note the exact IDs and pieces returned.
For Byte-pair, use **Merge replay** to see which adjacent pieces joined. A
piece that contains only part of a character may display as bytes or a
replacement mark by itself. Several pieces can decode together into the
original character.

![A byte-pair tokeniser after 40 merges, with the merge replay](screenshots/tokenisers-bpe.png)

**Why.** Training uses the IDs to look up the model’s learned rows. A model
and its tokeniser need the same mapping each time that model is opened.
See [Tokens](concepts/tokens.md).

## 3. Train: the model's settings

**Start with a short experiment.** Open
[Short training experiment](http://127.0.0.1:8321/train/lesson) to watch one real
model change. Choose your saved dataset and matching tokeniser. The lesson uses
24 CPU updates and saves the actual initial model at step 0, then steps 12 and
24. An **update** is one cycle of predicting, checking against the text and
adjusting the model's numbers. A **checkpoint** is a saved state of that model.

```mermaid
flowchart LR
  accTitle: Why each stage of the short training experiment exists
  accDescr: Saved text supplies examples. A fixed tokeniser gives their pieces consistent IDs. Training adjusts weights after checking predictions, and saved states let you compare what changed.
  A["Text: supplies examples"] --> B["Tokeniser: gives pieces stable IDs"]
  B --> C["Training: checks predictions and adjusts weights"]
  C --> D["Saved states: let you compare the change"]
```

The tokeniser's tiny practice lesson does not create a saved dataset or tokeniser.
Use the saved entries from steps 1 and 2 here. When the run finishes, compare
the same prompt at 0 and 24, then at 0 and 12. Read the next-piece bars, one
actual weight, losses and samples together. A changed number is evidence of an
update; useful language needs its own tests. The
[training lesson](concepts/one-training-step.md) explains each measurement and
links to [standard tools outside the app](standard-tools.md).

**Do.** Open [Train](http://127.0.0.1:8321/train), pick a ready dataset and its
tokeniser, select **Tiny**, then choose **Start training**. Tiny sets 500 steps.
If another run already owns the training slot, the new run waits in the queue.

**See.** The form groups the choices by job, from data and model through
training, evaluation and placement. **What this will train** estimates
parameters, time and storage for the current settings. **Break it** shows
what changes if part of the model is disabled. Open
[Guided experiments](http://127.0.0.1:8321/train/experiments) to queue a
baseline and a variant with their differences explained.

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

**Where it runs.** The Device setting starts at **Auto**. Read the proposed
device on the form. Runs reports the recorded device for that run. When you
have an available GPU, compare it with the CPU using the same settings and
batch size. GPU work also has launch and data costs that can matter for small
models. [GPU infrastructure](concepts/gpu-infrastructure.md)

## 4. Runs: watching it learn

**Do.** Starting a run opens its page in [Runs](http://127.0.0.1:8321/runs).
Watch the queue and the step count. Use Pause, Resume or Stop as needed.

**See.** Live charts, step by step. The run page opens with a strip that sums up
the run, then the loss chart; every other chart is a tile showing its latest number,
which opens in place to the full chart and how to read it:

- **Loss**: a faint line for each step's loss on its own batch, and two lines with dots
  from the evaluations, on training and validation text. The dashed line is
  `ln V`, the loss for equal probability on all `V` tokens. The measured Tiny
  character run on the sample starts near that 4.04 reference, and after
  500 steps scored near 1.8 on training text and 1.9 on validation text.
- **Learning rate**: climbing during warm-up, then falling along a cosine to a tenth.
- **Speed** and **Gradient norm**: tokens per second, and the size of the gradients
  before clipping.
- **Samples**: 200 tokens written at every evaluation from the same seed. Move the
  slider to watch the text go from noise to something with the look of the training
  text.
- **Weights and gradients, layer by layer**: every parameter tensor's size and a
  histogram of its numbers at each evaluation.
- **Saved steps** open in Explore. A checkpoint also lets you continue from
  the saved optimiser and batch state. A snapshot serves inspection and
  generation.
- **One step** follows one real update on a working copy.
  [One training step](concepts/one-training-step.md)
- **Hardware** and **Where the time goes** show recorded measurements when
  available. Enable **Measure training phases** on Train to get phase durations.
  Compare runs by milliseconds per step when the workloads match.
  [Storage and training time](storage-and-timing.md)

![A run's page: the loss falling towards the validation loss, and the learning rate](screenshots/run.png)

![A run's samples and per-layer statistics](screenshots/runs-samples.png)

**Why.** This example's settings use 32 random windows per update; the short
training lesson uses 4. The model predicts the next token at each position,
measures a loss against the actual next pieces and uses gradients to adjust its
weights. The update aims to reduce that penalty; a later measurement can still
rise. Patterns in the examples supply the training signal. The Tiny run's
recorded samples at steps 50, 250 and 500 show its continuations changing:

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

**Do.** Open a saved step in [Explore](http://127.0.0.1:8321/explore). Enter a
prompt, choose **Run the prompt** and select a token from the prompt strip.
In the panels for this position the predictions are for the next token.

**See.** At the top, the checkpoint and the prompt; then a strip of the prompt's tokens,
and a row of the model's stages (Text, Tokens, Embeddings, Blocks, Final norm and
unembed, Probabilities, Pick and repeat). Under them, an index of the panels grouped by
the question each answers ("What will it say next?", "What does it read?", "Where is it
looking?", "Why did it say that?", "How sure was it?"), with one panel shown beside it,
the next-token odds first. Choose a panel in the index or a stage in the row; in the
index the arrow keys move to the next panel. Each panel has its own address
(`panel=` in the address bar), so a link can open it. The panels, in the order data
flows:

![Explore: the prompt, its tokens and the stages of the model](screenshots/explore.png)

- **Tokens**: the exact list of ids the model is given.
- **Embeddings**: the chosen token's row of the token table, its position's row, and
  their sum, as heat strips; its nearest neighbours; and a map of the whole vocabulary.
  See [embeddings](concepts/embeddings.md).
- **Attention**: for the chosen token, a strip for every head in every layer showing
  how much it looks at each earlier token. Open a head to see its whole pattern. See
  [attention](concepts/attention.md).

  ![Explore's attention panel, with the second layer's first head opened (shown as layer 2, head 1 when the picture was taken; the screen now counts from 0: layer 1, head 0)](screenshots/explore-attention.png)

- **Layers**: the residual stream's size after each block, and the logit lens: what
  the model would guess if it stopped after each block. In the picture, after `d` the
  model's answer is a space, and it is already the top guess after the first block (block 0). See
  [the residual stream](concepts/residual-stream.md).

  ![Explore's layers panel: the residual stream and the logit lens](screenshots/explore-layers.png)

- **Next-token odds**: the 20 likeliest next tokens, before and after temperature and
  top-k. Move the temperature and watch the shares change. See
  [sampling](concepts/sampling.md).
- **Step through**: press **Next token** or **Run 20** to generate. Choose a generated
  token to see every panel at that point, and its 20 candidates; click another
  candidate to branch the text.

  ![Step through: twenty generated tokens and the candidates at step 4](screenshots/explore-step-through.png)

  Under the candidates, the inference view shows one step as a loop (tokens in, forward
  pass, probabilities, pick, append) and which positions were computed and which reused
  from the key-value cache. **Race** writes the same text with the cache and without and
  times both. See [the key-value cache](concepts/kv-cache.md).

  ![The inference view and the race between the cache and recomputing](screenshots/explore-inference.png)

- **Walkthrough** follows each operation from embeddings to probabilities.
  Select a position and head, then step through the actual arrays.
  [Following one token](concepts/following-one-token.md)
- **Which parts made the answer** shows one candidate’s direct score contributions.
  Switch off a part to measure how the new pass changes the odds. The bars
  still describe the original pass.
  [Attribution and ablation](concepts/attribution-and-ablation.md)
- **Surprise** scores the actual following tokens of a supplied text using the
  checkpoint. Compare the same tokenised text across saved steps.
  [Surprise](concepts/surprise.md)
- **Neurons** shows active units and the option to build an index from sampled
  training windows. The [neuron guide](concepts/neurons.md) starts with one
  neuron’s learned weight row and actual inputs.
- **Compare** opens a second saved step side by side. Try the same prompt
  before and after training and read how the reported scores changed.
- **Timeline** compares an observation across saved steps. Follow one attention
  head, vocabulary map or text score where the checkpoint supports that view.

**Why.** The panels read the chosen saved weights and run the required
calculations over the chosen prompt. A panel that needs a disabled part
explains the missing capability. Use **Reproduce this** where offered to
open a runnable version of the calculation.

## 6. Chat: the model continuing a conversation

**Do.** On [Chat](http://127.0.0.1:8321/chat), pick the run and a saved step,
type a message and choose **Send**.

**See.** The reply appears token by token. Choose one to see the candidates
and follow it into Explore. The text may include recognisable words, punctuation
and invented continuations.

![Chat with a model trained on Outpost's guides: babble in the guides' style](screenshots/chat.png)

**Why.** Chat formats your messages as a script and asks the checkpoint to
continue after `Model:`. Check the actual script and retained context in
**How replies work and what the model reads**. The context is what fits for
each prediction. The reply can stop at a newline, at its work limit, by
request or on error. Try sending the same message from a new conversation
with a smaller budget. [Chat and generation](chat-and-generation.md)

## Other screens to try

- Open [Downloads and tasks](http://127.0.0.1:8321/downloads) after explicitly
  requesting a download or larger build. Find the queued task and its progress.
  [Downloads and tasks guide](downloads-and-tasks.md)
- Open [Storage](http://127.0.0.1:8321/storage), read the stored items and
  measure a local location if you have space. See where it supplies bytes to
  the run. [Storage and training time](storage-and-timing.md)
- Pick a layer in [Map](http://127.0.0.1:8321/map) and follow its lab links.
  Use [Resources](http://127.0.0.1:8321/resources) for examples and further reading.
  [Application stack](the-stack.md) · [Resources guide](resources.md)
- Open [Settings](http://127.0.0.1:8321/settings) to enable a local chat API
  and try it with a saved model. The reset panel previews the records it can
  remove. [Chat and generation](chat-and-generation.md) · [Reset guide](data-reset.md)

## Where next

- Train on more text: [Outpost's guides](../README.md#training-on-outposts-guides), with
  the Small preset.
- Change one setting at a time: ten times the learning rate, no warm-up, more dropout,
  a byte-pair tokeniser. Compare the runs' loss curves and samples.
- Read the [concept guides](concepts/README.md), then work through
  [Build your own](build-your-own.md) or train a model outside the app with
  [standard tools](standard-tools.md).
