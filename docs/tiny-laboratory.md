# Tiny model laboratory

Open **Tiny laboratory** in the sidebar. This is a real native GPT with small
enough arrays to inspect, rather than an animation of pretend learning. It uses
one Transformer layer, one attention head, eight numbers per token vector, a
16-position input window, one example per batch and no dropout. It runs in
float32 on the CPU with AdamW.

## Start with a model that has not trained

Choose the authored red-hen text or your own ready dataset and matching
tokeniser. The authored recipe offers **Character** and **Whole-word**. Its
first line, including the line break, takes 28 character tokens or 15 whole-word
tokens. Each known word takes one position with Whole-word, and spaces,
punctuation and line breaks take separate positions. Text pieces outside
its saved vocabulary use ID 0 and decode as `�`. An existing run continues to
use the tokeniser saved with it.

Choose the total number of planned updates before initialising;
the default is 32 and the maximum for this laboratory is 128. This total controls
the learning-rate schedule and stays fixed.

Select **Initialise**. The worker prepares inputs and saves a full step-0 state.
It makes no training forward pass, calculates no gradient and applies no update.
The model already has an architecture and arrays of parameters. Many weights
start as small random values; biases start at zero and normalisation scales at
one. It does not start as an empty file waiting for documents to be inserted.

```mermaid
flowchart LR
    A[Prepare writing and dictionary] --> B[Create the model and its numbers]
    B --> C[Save step 0: no updates]
    C --> D[Inspect starting weights]
    D --> E[Run one actual update]
    E --> F[Save step 1 and its capture]
    F --> G[Replay or continue deliberately]
```

The same source pieces become both practice inputs and expected answers: the
answer for each position is the next piece in the text. To try Whole-word
on your own text, make a tokeniser in **Tokenisers** with a maximum vocabulary
size of 128 or less, then select it here. Tiny accepts ready tokenisers with up
to 128 entries. Byte-pair starts with 256 byte entries and is available in
ordinary **Train**.

## Watch one actual update

Choose **Run one update and capture**. One real training operation produces both
the newly saved checkpoint and the numerical capture. The lesson opens when
the capture is ready. Replay does not run the update again. Follow the input/target pair, embedding lookup, forward arrays, loss,
gradients, AdamW arithmetic and changed weights.

The first reading shows what the selected position practised: its expected next
piece, the model's guesses before and after this update, and an actual changed
weight. A starting or checkpoint-only save instead shows a stored weight and
**Read the saved weight table**. Without a capture, that save cannot show the
temporary calculations from the historical update.

The network's connections stay in the same places during training. Open
**Learn → 10. Feed-forward networks** or **Explore → GELU** to examine that
layout. The graph explains which calculations are connected; its accompanying
values come from the selected save or captured input. An unchanged drawing does
not mean that the model's weights stayed unchanged.

| Value | What it is | What changes it? |
| --- | --- | --- |
| Token ID | Address of a saved vocabulary entry | Choosing a different piece; not model training |
| Parameter | A stored adjustable number | Initialisation creates it; the optimiser updates it |
| Activation | A temporary result while processing this input | Inputs and current weights determine it |
| Gradient | Local sensitivity of loss to a parameter | Backpropagation calculates it |
| Optimiser moment | AdamW's running summary of earlier gradients | Each update changes it |
| Checkpoint | A saved model state, including continuation information | A deliberate save creates another state |

Select a cell in a weight map to read the exact coordinate and value. Technical
view supplies full arrays in pages; it does not sample the tiny model's parameters.
Compare before/after at the same coordinate. Colours represent signed numbers,
not quality. A larger change is not necessarily an improvement.

### Connect the picture to the numbers

Select a block in **Network** to open its weights or temporary results. The
numbers under a block describe the displayed array’s dimensions. Input and output
share the token table in this model; two boxes do not mean two separate sets of
weights. The curved paths carry the earlier stream into each residual addition.

| Choose | Picture | Table or selected-cell reading | Why inspect it? |
| --- | --- | --- | --- |
| Weights | Before, after and signed difference heatmaps | The same row and column in both saved states | See exactly which stored numbers changed |
| Gradients | Signed gradient maps and distribution | Before-clipping and after-clipping values, when recorded | See the numerical signal supplied to the optimiser |
| Attention | Input-position by input-position heatmap | Query position, key position, actual weight and mask | See which earlier positions contribute to a token’s calculation |
| Activations | Temporary array heatmap and distribution | Selected position and feature value | Follow results generated by this input, rather than saved parameters |
| Predictions | Paired next-token probability bars | Every vocabulary entry’s before/after probability | Check how this one update changed predictions on the same input |

Select an input position to keep the attention and prediction views aligned.
In the token table, its ID chooses the embedding row; in the position table,
its location chooses the row. These are different lookups. Selecting a coloured
cell exposes its exact coordinate and value. Use Technical for paginated full
arrays and optimiser arithmetic. Prediction tables are also available through
**Exact predictions** in Beginner.

Before and after weight maps use the same scale. The difference map has its own
labelled scale because updates can be much smaller than the original weights.
An absent training capture shows an explanation; initial weights do not imply
that an attention calculation or a prediction has already been recorded.

**Repeat prediction** uses the captured input with your chosen saved checkpoint.
It does not train. Compare its actual probabilities with another saved step.
A lower loss on this batch says what happened on that batch; it does not establish
factual accuracy or generalisation to all writing.

## Continue, stop and reopen

**Continue** asks for a chosen number of remaining updates. The worker stops at
a saved boundary; a browser timer does not race to pause it after one step. The
same optimiser and random-generator state continue with the run. A finished
horizon is complete; ordinary Train is the place for a larger new experiment.

Step records are durable and can be reopened after a browser or server restart.
If an update saves but its capture fails, the saved update remains advanced and
the trace is labelled unavailable. Retrying the same request must not train twice.
Uncertain interrupted publication blocks further advance until it is reconciled.

Each lesson run has a 64 MiB budget including checkpoints, captures, journals and
temporary publication. Capture arrays are capped at 1 MiB. The lab reserves space
before work and does not silently delete other experiments to make room.

## Memory and disk are different

Weights occupy working memory while calculations use them. Training additionally
needs gradients, optimiser averages and intermediate activations. Python,
PyTorch and memory allocation have overhead beyond these tensor totals. The
screen separates counted tensor bytes from unmeasured runtime overhead. On disk,
checkpoints and captures have their own file sizes. A checkpoint's size is not
an exact estimate of the RAM needed to run it.

## Use the API yourself

Run a separate practice instance using the
[two-Terminal lesson](run-a-training-lesson.md). In Terminal 2, from this checkout,
this Python example asks that server to initialise an authored tiny model. Set
`LAB_URL` to the practice server address, not a different machine's production
service: that lesson starts it on port `18321`; if you chose another port, use it
here. These actions create a new practice run.

```sh
LAB_URL=http://127.0.0.1:18321 python3 - <<'PY'
import json, os, secrets, urllib.request
url = os.environ['LAB_URL']
body = {'request_id': secrets.token_hex(16), 'horizon': 3}
request = urllib.request.Request(url + '/api/tiny-laboratory/runs',
    data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(request) as response:
    print(json.dumps(json.load(response), indent=2))
PY
```

The response supplies the run `id`. Poll `GET /api/tiny-laboratory/runs/{id}` until
it reports the saved boundary and a `revision`. To advance, send
`POST /api/tiny-laboratory/runs/{id}/advance` with a fresh `request_id`, that exact
`revision`, `count: 1`, and `capture: true`. Retain a request ID when retrying a
lost response; changing it asks for another operation. To inspect a saved step,
use `POST /api/tiny-laboratory/runs/{id}/steps/1` with `{}` or the required private
confirmation. Server errors explain incompatible data or missing evidence.

For learning Python itself while changing actual model code, use the separate
[coding laboratory](coding-laboratory.md). For connecting a saved example through
all eighteen stages, use [Follow one example](follow-one-example.md).

## Read a captured update as one connected lesson

Start with **What did the model practise, and what changed?** Select a piece of
text. The six cards keep that position fixed: the prefix it could see, the next
piece supplied by the dataset, the probability before learning, its loss, an
example of a changed weight and the probability after learning. The update uses
all positions in the training window. The displayed weight is one example of a
change, not an explanation of the whole prediction. An individual prediction can
get worse while the mean loss improves.

New captures include text decoded by the saved tokeniser from the input IDs and
the final target ID. Older captures still show their recorded token pieces; the
app does not join those pieces and claim that this is faithful decoded text.

**Attention** shows the selected query connected to the input positions, with
line thickness proportional to the saved attention weight. The table labels both
axes with actual token pieces and positions. A cross means the saved causal mask
blocked that position. Select a cell to change the query and contributing key.
Open the weighted-sum calculation to inspect a value-vector column, every
attention proportion, its multiplication and the resulting sum. Attention is an
information-mixing operation, not a complete explanation of model reasoning.

In **Activations**, queries, keys and values have separate column ranges. Each
row belongs to an input position. The numbers are temporary results calculated
from the input and current weights; they are not new stored knowledge. For a
projection, open **How this selected number was made** to see the input values,
pre-update weights, products, bias and sum alongside the captured result. This
calculation is reconstructed in the browser, so small differences from the saved
float32 result are possible.

Feed-forward arrays also show the actual input, expanded and output widths as a
connection diagram. Select a circle using a pointer or the keyboard to inspect
its value and relevant projection calculation. Lines show matrix connections;
their colour does not measure weight strength. The middle column shows the
recorded values after GELU; its selected value also shows the value before GELU.

**Continue** can only perform the number of updates left in the experiment. The
page explains an invalid count, and adjusts an older count when fewer updates
remain. **Replay saved update** reads saved evidence without training again.
**Repeat prediction** performs inference with the chosen checkpoint and reports
the text position selected above; it does not update weights.

## Connect the tables to the whole network

[Brendan Bycroft’s LLM visualisation](https://bbycroft.net/llm) offers a spatial
walkthrough: start with the embedding stage and locate the IDs, the embedding-table
lookup and the resulting vector. It is a separate demonstration, not this Tiny
model. Come back to [Tiny → Learn](http://127.0.0.1:8321/tiny-laboratory) and choose **10. Feed-forward networks**, or **Explore → GELU**, to inspect
the saved weights in your own example. For another pretrained model's attention
and probability views, try [Transformer Explainer](https://poloclub.github.io/transformer-explainer/).
The [Dentro collection](https://dentro.de/ai/visualizations/) gathers additional
visual explanations. Opening these links is optional; the lab's lessons work offline.
