# One byte-pair merge

1. List the neighbours in `[4, 4, 4]`. There are two observations of the pair `(4, 4)`. How many replacements can you make when each id can be used only once?
2. Count pairs with a sliding window two ids wide. Look at every window before choosing the pair. A pair needs at least two observations to earn its own id.
3. Among the pairs with the highest count, choose the smallest pair in Python's tuple order. In a second pass, advance two places after a match and one place after a miss.

On **Tokenisers**, open a byte-pair vocabulary and advance **Merge replay** by one step. The lab counts pairs within chunks across the training text. Here you practise the same operation on a single chunk. [Screen walkthrough](../../docs/walkthrough.md#2-tokenisers-cutting-the-text-into-numbered-pieces) · [Concept guide on tokens](../../docs/concepts/tokens.md)

For the lab's answer, follow `BPETokeniser.train` into `_count_pairs` and `_merge_pair`. [Byte-pair tokeniser source](../../server/modellab/tokenisers/bpe.py)
