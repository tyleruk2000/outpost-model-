# Run the data-to-training lesson yourself

This lesson uses two Terminal windows and a separate practice lab. One window
runs the application; the other sends it the same kinds of requests as the
browser. You will make a dataset, fit a tokeniser, train real weights and
compare two saved stages of that model. No model or source download is needed
after installing the app's dependencies.

The checked-in programme is
[`examples/lab_lifecycle.py`](../examples/lab_lifecycle.py). You run that file;
you do not paste its contents into the Python prompt. Its output belongs to
your new practice run. It does not reproduce a different run selected in your
usual lab.

## What runs where, and why?

```mermaid
flowchart TD
  accTitle: Two Terminal windows have different jobs
  accDescr: Terminal one runs a private practice server. Terminal two runs a Python client that sends HTTP requests to that server. The server prepares text and trains the model, saving records in the new practice folder. A browser can inspect those same records.
  C["Terminal 2: run the lesson script"] --> S["Terminal 1: the practice lab server"]
  S --> D["Practice folder: data, tokeniser and saved weights"]
  B["Browser: inspect this practice lab"] --> S
  S --> C
```

| Part | Its job | Why it is separate |
| --- | --- | --- |
| Terminal 1 | Keep the lab listening for requests and doing background work. | The client needs a running application to ask for work. |
| Terminal 2 | Execute a Python script that describes the sequence and checks results. | This is one way another programme can control the lab. |
| Practice folder | Hold the new dataset, tokeniser, model checkpoints and lesson evidence. | It keeps the exercise separate from your existing models. |
| Browser | Show the same saved objects through the normal screens. | You can match the script's IDs to visible results. |

An **HTTP request** is a message from a client to a listening server. Here
both programmes run on your computer and use `127.0.0.1`, the loopback address.
The script is a client, not a second implementation of training. The server's
ordinary dataset and training code does the work.

## 1. Terminal 1: prepare and start the practice lab

Open Terminal in your Model lab checkout: the folder containing `server`,
`web` and `examples`. Use `pwd` to display the current folder. If necessary,
type `cd `, drag the checkout folder into Terminal, then press Return.

These are shell commands. The first two commands install the versions recorded
in this checkout and can download packages. The third builds the browser app.
Use the [contributing setup](../CONTRIBUTING.md#set-up) if `uv` or `pnpm` is missing.

```sh
(cd server && uv sync --locked)
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
```

Then run this in the same Terminal window:

```sh
if practice="$(mktemp -d "${TMPDIR:-/tmp}/modellab-practice.XXXXXX")" && [ -n "$practice" ] &&
   practice="$(CDPATH= cd -P -- "$practice" > /dev/null && pwd -P)" && [ -n "$practice" ]; then
  printf 'Practice folder: %s\n' "$practice" &&
    MODELLAB_DATA="$practice" PORT=18321 MODELLAB_THREADS=1 MODELLAB_NETWORK=0 MODELLAB_BIND=127.0.0.1 uv run --project server --offline --no-sync python -m modellab
else
  printf '%s\n' 'Could not prepare a practice folder. The lab has not started.' >&2
  false
fi
```

The block starts a second lab on port `18321` once it has created the practice
folder and resolved its physical path. That path expands aliases such as
`/var` on macOS. Keep the printed path and leave this window running.
If the block reports that it could not prepare the folder, check that your
temporary directory is available and writable, then run the block again.
`--offline --no-sync` uses the installed Python environment without installing
more packages. `MODELLAB_THREADS=1` uses one PyTorch CPU thread for this small
exercise. It does not select Spark, a GPU or a remote machine.

If the port is already occupied, stop here and identify what is using it.
Do not stop an unknown application. Choose another unused port and use the
same number in both windows and the browser. If dependencies are missing,
return to the explicit installation step.

## 2. Terminal 2: run the complete sequence

Open a second Terminal in the same checkout. A shell variable in Terminal 1
is not automatically available in Terminal 2. The first two lines below ask
for the exact practice-folder path printed earlier. Paste the path without
adding quote characters; `read` keeps its spaces and apostrophes.

```sh
printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
python3 examples/lab_lifecycle.py --port 18321 --data-dir "$practice" --evidence "$practice/lesson.json"
```

The client first checks that the server uses that exact folder, has network
mode off and has no existing datasets, tokenisers or runs. It refuses a
different or already-used lab. It never resets one to make the checks pass.
It then follows this sequence:

```mermaid
flowchart TD
  accTitle: Text, token rules and weights are three different saved things
  accDescr: The built-in sample becomes saved training and validation text. A character tokeniser learns the available character-to-ID table from training text. The training worker uses token IDs to update weights and saves steps zero, twelve and twenty-four. A final comparison reads steps zero and twenty-four with the same prompt.
  D["Prepare sample → save training and validation text"] --> T["Fit Character tokeniser → save character-to-ID table"]
  T --> W["Train model → save weights at 0, 12 and 24"]
  W --> E["Compare 0 and 24 with the same prompt: Water"]
```

| Stage | What changes? | Why do it? |
| --- | --- | --- |
| Prepare data | Files of text are saved and split. | Give training practice examples and reserve text for checks. No weights change yet. |
| Try editable tokenisation | Temporary rules are fitted to the small editable example. | Show how fitting text influences token rules, without replacing the saved tokeniser. |
| Fit the saved tokeniser | A table of characters and integer IDs is saved. | Give the model a consistent numerical representation of this text. |
| Train | Real adjustable model numbers, called parameters, are updated. | Make the next-token predictions respond to the training examples. |
| Compare | Saved weights are read; the same input is evaluated twice. | Observe what changed while keeping the question fixed. This does not train again. |

The editable tokeniser exercise is separate from the tokeniser selected for
training. Saving a Character tokeniser for the dataset does not mean the
temporary byte-pair lesson has changed it. Follow
[where tokens come from](concepts/tokens.md) for the difference between learning
token rules and using them on new text.

## 3. Read the evidence and find it in the browser

The script prints the saved dataset, tokeniser and run IDs. Its successful
result is `lesson.json` in the practice folder. Open that file in a text editor,
or print its structured JSON in Terminal 2:

```sh
python3 -m json.tool "$practice/lesson.json"
```

This file holds recorded responses, including the matched comparison. It is
evidence about a run, not a model file. The model's weights and optimiser state
are kept in that run's checkpoints under the practice lab's data folder.
To save a portable ZIP of the text and records you prepared,
[export the practice dataset from Terminal](export-a-dataset-by-hand.md).

Open [the practice lab](http://127.0.0.1:18321) in your browser on the same
computer. If you chose a different port, use that port instead. Do not confuse
this with your usual lab on `8321`.

| Script evidence | Where to look | What to check |
| --- | --- | --- |
| Dataset ID and preparation evidence | Datasets → that dataset → Pipeline and View data | The source became saved text; the training and validation portions differ. |
| Tokeniser ID | Tokenisers → that tokeniser | Its dataset ID matches; its vocabulary gives characters their saved IDs. |
| Run ID and saved steps | Runs → that run → checkpoints | Updates 0, 12 and 24 exist. Step 0 is the actual initial model. |
| Prompt and retained IDs | The training comparison for that run | Both sides read the same retained input, using different saved weights. |
| Changed probabilities and measured loss | The comparison's recorded fields | These are observations for this model and these inputs, not promised improvements. |

To recreate the comparison in the browser, open the printed run in **Runs**,
then open **Compare two saved steps**. Choose steps **0** and **24**, enter
`Water` in **Text to continue**, and choose **Compare saved steps**. Compare
**Shared input pieces** and **Next-piece chances** with `lesson.json`. The
client saved its response to that file; the browser makes its own comparison
request when you press the button.

```mermaid
flowchart LR
  accTitle: A fair before and after comparison holds the input still
  accDescr: The same retained token IDs enter the actual initial weights and the saved weights after twenty-four updates. Compare their measured outputs. The input and selected saved states are part of the evidence.
  I["Same retained input IDs"] --> A["Saved step 0"]
  I --> B["Saved step 24"]
  A --> C["Compare measured predictions"]
  B --> C
```

Twenty-four updates are enough to observe calculations changing, not evidence
of a useful general chat model. One prompt improving would not establish that
every prompt improved. See [one training step](concepts/one-training-step.md)
for weights, gradients and updates, and [evaluation](real-world/evaluation.md)
for choosing checks that answer your real question.

## 4. Failure, repetition and stopping

The client has a two-minute overall deadline. A timeout means it did not
complete its checks in that time; it does not prove that every server job has
stopped. Read the reported stage and any returned run ID, then inspect that
practice lab's Runs and Downloads and tasks screens. Do not blindly repeat a
creation request after losing its response: the first request may have worked.

The script refuses an existing evidence file and does not overwrite it. To
repeat the whole exercise, stop Terminal 1 with **Ctrl-C**, create a fresh
practice folder and start again. Reuse the installed dependencies. Keep the
old folder if you want to compare results. Stop only this practice server;
your usual lab is a separate process.

The folder is in temporary storage and is not a durable backup. When finished,
stop its server and use Finder or your file manager to remove the exact
practice folder you created, if you no longer need it. Never remove your usual
lab data folder as part of this exercise.

## Where this fits in a real project

Next, [choose settings and send training requests yourself](manual-training-requests.md).
That exercise exposes the JSON for an estimate, an ordinary run and a pair
with one controlled difference, using this practice dataset and tokeniser.

A scheduled job or another application can make requests in this order too.
It needs stable input identities, explicit settings, saved model versions,
failure handling and meaningful evaluation. This exercise keeps the inputs
small so you can inspect every stage. The model computations are real.

For independent training without the lab server, follow
[the standard-tools guide](standard-tools.md). For larger table preparation,
versioned datasets and experiment tracking, use
[the data-platform chapter](real-world/data-platforms.md). Those tools have
different jobs; installing a tracker or processing engine does not train a
model by itself.
