# Neurons, layers and the MLP

## The idea

One **neuron** in the first layer of the GPT’s MLP takes a vector of numbers.
It multiplies each input by a learned weight, adds the products and a learned
bias, then applies a curve called an **activation function**. The result is one
number for this prompt token. A layer of neurons repeats that calculation with a
different weight row and bias for each neuron. All neurons in the layer read
the same input vector.

The MLP, short for multilayer perceptron, uses two linear layers with GELU
between them. The first widens the vector, giving several learned combinations
of the input. The second mixes them back to model width so its output can join
the stream. The MLP works at one position at a time, using the stream after
attention has brought in information from visible positions.

```mermaid
flowchart TD
  accTitle: One GPT neuron and its layer
  A[Stream vector at the selected token] --> B[MLP input after layer normalisation]
  B --> C[Multiply each input by its weight]
  C --> D[Sum the products and add the bias]
  D --> E[Apply GELU for this neuron's activation]
  E --> F[Output projection mixes all activations]
  F --> G[Return to the stream width]
```

The experiment with layer normalisation disabled uses the stream as the MLP’s
input. The neuron’s weights and bias are fixed for a saved checkpoint. The prompt
supplies the values they act on.

## The arithmetic

At position `p`, `h (C,)` is the MLP input and `j` selects one neuron. In
`block.mlp.fc`, `weight (4C, C)` has a row for each of the `4C` neurons;
`bias (4C,)` has one entry per row.

```text
products[i] = h[i] * fc.weight[j, i]     (C,)
weighted_sum = sum(products)            scalar
pre_activation = weighted_sum + bias[j] scalar
activation = GELU(pre_activation)       scalar
```

The activation function uses `GELU(z) = z × Φ(z)`, where `Φ` is the cumulative
probability for a standard normal distribution. This smoothly scales the raw
linear result. The negative side can have small negative outputs. The Learning
path shows all signed products and the actual result from the checkpoint’s
linear layer and GELU. Summing the products separately can differ from the
machine’s combined linear operation in the last digits because of rounding.

For the whole prompt, `h (B, T, C)` becomes `up (B, T, 4C)` in `fc`. GELU leaves
the shape `(B, T, 4C)`. Then `proj`, whose weight is `(C, 4C)`, yields the MLP
output `(B, T, C)`. With residual connections enabled, the block adds that output
to the stream.

## See it

Open [Learning path](http://127.0.0.1:8321/learn) and choose a saved GPT step
with an MLP. Select a prompt, token position, layer and neuron. Read the chart
of signed products or open the complete table. Change only the prompt while
keeping the checkpoint, layer and neuron. Which products changed? Which columns
are properties of the saved neuron? Use **Reproduce this** to check the sum and
activation in Python.

![Eight contributions to a saved neuron's weighted sum, with their signed values shown on a 390 pixel screen.](../screenshots/neuron-phone-dark.png)

## Read the neuron index

In [Explore → Neurons](http://127.0.0.1:8321/explore?panel=neurons), build an
index to find windows of the run’s training text that produced the strongest
measured activations. Use **Stop building** if you want to end the scan.
The index counts an activation as firing when its GELU value is above zero.
It keeps one peak per sampled window as a candidate for the strongest examples.
Use **Order by firing rate** and choose a unit from the layer list. Compare a
frequently firing neuron with one of the most active units at your selected
prompt token. The firing rate describes the sampled windows for this checkpoint.

**Reproduce prompt activations in Python** uses the current retained prompt
tokens, chosen position and layer. It prints activations at that position and,
when a neuron is selected, its estimated projection onto token scores. Firing
rates and strongest training passages come from the separately saved index.

Model lab builds the index on the machine running the lab. For the selected
run it posts `{"step": STEP}` to `/api/runs/RUN_ID/neurons/build`, using the real
saved step number, then reads `/api/runs/RUN_ID/neurons/status?step=STEP` to track
progress. Once the status is `ready`, the layer list reads
`/api/runs/RUN_ID/neurons/layer?step=STEP&layer=LAYER`. One neuron's firing rate
and passages come from
`/api/runs/RUN_ID/neurons?step=STEP&layer=LAYER&neuron=NEURON`. The API counts
layers and neurons from zero.

If the index is missing or out of date, choose **Build the index** for that
step. The scan needs the run's training dataset and matching tokeniser in the
lab. If either has been removed, choose another run with its training data
available. Each completed index covers the saved step it was built for.

Try a small network on a different task to see layers working together.
[TensorFlow Playground](https://playground.tensorflow.org/)

## Read it

- [`server/modellab/model/gpt.py`](../../server/modellab/model/gpt.py), excerpt `mlp`, widens the stream, applies GELU and projects back.
- [`calculate`](../../server/modellab/inspect/neuron_lesson.py) shows the selected MLP’s real input and weight row.
- [`scan` and `neuron`](../../server/modellab/inspect/neurons.py) collect strong examples and the simplified token-score directions.

## Common misunderstandings

- The signs of individual products matter alongside their sizes. Two large
  products can cancel in the sum.
- Frequent activation on similar text is a clue about a neuron. A label such as
  “the heading neuron” needs testing on other texts and settings.
- The projection tables ask how one unit of a neuron’s output points towards
  token scores. With final layer norm on, the lab centres the output column,
  applies the learned scale and holds the positive divisor at one. With the norm
  off it projects the raw column. Later computations are omitted. Without
  residual connections an earlier block has no direct additive path to the final
  stream. A negative activation can still contribute even though the index counts
  only positive activations as firing.
