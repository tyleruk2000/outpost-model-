# What are parameters?

## The idea

A **parameter** is one adjustable number inside a model. The model uses these numbers
to turn pieces of input text into guesses about the next piece. During training it
practises on example text and adjusts the numbers based on how well it guessed. A
saved model uses those learned values when it makes a new prediction.

In **Train**, “134,208 parameters” would mean the model has 134,208 adjustable
numbers. That count describes the size of the model. The pieces of text it reads are
counted separately in [tokens](tokens.md). A fact or pattern in the text can influence
many parameters, and the same numbers help make predictions across many contexts.
To find out how well a model performs, check its predictions on text or tasks held
back from training.

## Three parameters in one calculation

Imagine one small part of the model, called a **neuron**, receiving two inputs, `2`
and `3`. The numbers below are chosen to make the arithmetic easy to follow. Each
**weight** multiplies one input. The **bias** is a number added to the total.

```mermaid
flowchart TD
  accTitle: An example neuron with three parameters
  accDescr: Multiply input 2 by weight 0.5 and input 3 by weight minus 1. Add the products, then add the bias 0.25 to get minus 1.75.
  A[Inputs 2 and 3] --> B[Multiply by weights 0.5 and −1]
  B --> C[Add products 1 and −3 to get −2]
  C --> D[Add bias 0.25]
  D --> E[Total −1.75]
```

| Number | Its job | What happens here |
| --- | --- | --- |
| First weight, `0.5` | Multiply the first input | `2 × 0.5 = 1` |
| Second weight, `−1` | Multiply the second input | `3 × (−1) = −3` |
| Bias, `0.25` | Add an offset | `1 + (−3) + 0.25 = −1.75` |

The two weights and the bias make three parameters. If training moved the first
weight from `0.5` to `1`, the first product would become `2` and the total would
become `−0.75`. The count would still be three. The lab's GPT then passes a neuron's
total through a curve that changes how strongly it responds. The [neuron guide](neurons.md)
shows that calculation too.

## What changes the count?

Settings you choose before a run are also called **hyperparameters**. More layers
give the lab's GPT more groups of calculations. A greater width gives it more
numbers to work with at each layer. A larger vocabulary adds a row to the
[embedding table](embeddings.md) for each extra token. The total also includes the
learned scales and offsets in [layer normalisation](../glossary.md#layer-norm-no-layer-norm-use_layer_norm),
when enabled. If two parts use the same weights, the lab counts those numbers once.

Learning rate helps control how big the updates are, and training steps control how
many updates the run takes. Try changing only **Training steps** in **Train** and watch
which numbers change in the estimate. Then choose a larger preset to see the model
size change.

## How much memory will the trained model need?

The learned numbers need working memory whenever the model uses them. For the
lab's FP32 weights, each number takes four bytes. The example count above gives
`134,208 × 4 = 536,832 bytes` of weight values. That is a calculation for those
weights, **not the total RAM needed to run Python and produce a reply**.

| When | What needs space | Why |
| --- | --- | --- |
| Training | Weights, gradients, AdamW's two running averages and temporary results | The model calculates how to change its numbers and keeps information for later updates. |
| Using the trained model — inference | Weights, temporary results and a key-value cache when enabled | It calculates predictions using the saved numbers. The cache reuses earlier calculations in the current input. |
| Saving to disk | Model values and file metadata; a resumable checkpoint also includes training state | Files preserve the result between sessions. They are read into working memory when needed. |

```mermaid
flowchart LR
  F["Saved model file on disk"] --> W["Weights loaded into working memory"]
  I["Your input tokens"] --> P["Calculate the next prediction"]
  W --> P
  P --> T["Temporary results and any context cache"]
  P --> O["Next-token scores"]
```

On **Train**, the after-training subtotal adds the selected model's weight
payload and nominal cache for one sequence at full context, when applicable.
Longer context can enlarge that cache. Python, the model-loading process,
temporary arrays, memory allocation and concurrent requests can require more.
The lab's native GPT Chat and Explore currently run on CPU even if training
used the Mac GPU. A different deployment, numerical precision or runtime can
have different memory needs.

After training, [measure a real reply](../follow-a-chat-decision.md#measure-a-native-reply)
to inspect observed process memory. A sampled process reading includes the server
and its other work; it is not an exact allocation for only this model, and it can
miss a peak between samples.

## See it

- Open [Train](http://127.0.0.1:8321/train) and choose a dataset and tokeniser to see
  the count for your settings.
- Open [Neurons and neural networks](http://127.0.0.1:8321/learn?lesson=neurons-and-neural-networks)
  and choose a saved checkpoint. Keep the checkpoint, layer and neuron fixed while
  you change the prompt. The inputs can change while the saved weights stay the same.
- After training, open your run in [Runs](http://127.0.0.1:8321/runs). Follow
  [One training step](one-training-step.md) to see one weight before and after an update.
- When you're ready to train on your own text outside the lab, follow
  [Train and adapt a model with standard tools](../standard-tools.md).

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `mlp`,
  shows the two sets of learned weights and biases in the part of the model with the
  neuron example. `GPT.parameter_count` counts the individual numbers across the model.
- [`server/modellab/training/loop.py`](../../server/modellab/training/loop.py), excerpt `training_step`,
  shows how a batch of text leads to an update.
