# Concept guides

One guide per idea, in the order the ideas build on each other: the path text takes
into a model, how the model learns, and then how it writes. Each guide has the idea in
plain words, the arithmetic with tensor shapes in this code's own names, where to **see
it** in the app, where to **read it** in the code, and the misunderstandings people
commonly have.

| # | Guide | In one line | See it | Read it |
| --- | --- | --- | --- | --- |
| 1 | [Tokens](tokens.md) | Text cut into pieces, each given a number. | Tokenisers; Explore, Tokens | `tokenisers/char.py`, `tokenisers/bpe.py` |
| 2 | [Embeddings](embeddings.md) | Each id looked up as a vector, plus one for its position. | Explore, Embeddings | `model/gpt.py` |
| 3 | [Attention](attention.md) | Each token gathers from the tokens before it. | Explore, Attention | `model/gpt.py` |
| 4 | [The residual stream](residual-stream.md) | Blocks add to a running vector; the logit lens reads it early. | Explore, Layers | `model/gpt.py` |
| 5 | [Loss and gradients](loss-and-gradients.md) | How wrong the guesses were, and which way to move every weight. | Runs | `training/loop.py`, `model/gpt.py` |
| 6 | [The optimiser and learning rate](optimiser-and-learning-rate.md) | How a gradient becomes a step, and how big. | Runs; Train | `training/schedule.py`, `training/loop.py` |
| 7 | [Sampling](sampling.md) | How a trained model writes: temperature, top-k, one random pick. | Explore, Next-token odds and Step through; Chat | `model/sampling.py` |
| 8 | [The key-value cache](kv-cache.md) | Keeping earlier keys and values so each step runs one token. | Explore, Step through | `model/sampling.py`, `model/gpt.py` |
| 9 | [Context](context.md) | Everything the model can see, re-sent each time; what does not fit is dropped. | Chat | `chat/routes.py`, `model/sampling.py` |

Paths are under `server/modellab/`. The app itself carries shorter versions of the same
explanations, in each screen's "What you are looking at" panel, with the code beside
them.

New to all of it? Read the [walkthrough](../walkthrough.md) first, with the app open,
then these in order. Unfamiliar words are in the [glossary](../glossary.md).
