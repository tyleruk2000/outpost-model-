# Sampling one token

1. At temperature zero the highest score wins. At temperature one, two tokens with the same score should have equal chances when both are kept.
2. For a positive top-k below V, keep the k highest scores and set the rest to minus infinity. Below the greedy temperature threshold, choose a highest-scoring id. Otherwise divide the scores by temperature and use softmax along the vocabulary.
3. Give each token an interval whose length equals its probability. A cumulative sum gives the ends of these intervals. Draw a point using the supplied generator and return the id of the interval containing it.

In **Explore**, change temperature and top-k under **Next-token odds** and watch the probabilities move. In **Step through**, use **Next token** to see one draw. [Explore screen](../../docs/walkthrough.md#5-explore-inside-one-checkpoint) · [Concept guide on sampling](../../docs/concepts/sampling.md)

Read `adjust` for temperature and top-k and `sample` for the draw. [Sampling source](../../server/modellab/model/sampling.py)
