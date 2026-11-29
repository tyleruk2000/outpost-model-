# Feed-forward layer

1. Follow one token. Its vector starts with C numbers, grows to 4C, then shrinks to C. The other tokens use the same two layers and their own vectors.
2. A PyTorch linear layer acts on the last axis. You can pass the whole batch to each layer while keeping the batch and time dimensions.
3. Put `torch.nn.functional.gelu` between the two layers. Try it on −1. Its small negative result helps explain the second output in the worked test.

In **Explore → Walkthrough**, follow a token through a GPT block's MLP and look at the values before and after GELU. [Residual stream guide](../../docs/concepts/residual-stream.md) · [Explore screen guide](../../docs/walkthrough.md#5-explore-inside-one-checkpoint)

For the lab's answer, follow one vector through `MLP.forward`. [Model source](../../server/modellab/model/gpt.py)
