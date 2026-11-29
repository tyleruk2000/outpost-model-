# A character tokeniser

1. Write down the distinct characters in `"aba"`. How many entries will the model need when it also has an id for a character it has never seen?
2. Sort the distinct characters once. The first gets id 1, the second gets id 2, and so on. Keep this order when you build the lookup in each direction.
3. A dictionary can look up each incoming character with a fallback of 0. For decoding, id 0 gives `�` and positive id `i` gives character `i - 1` in the sorted list.

On **Tokenisers**, open a character vocabulary, then type a new character in **Try it** and check its id. [Screen walkthrough](../../docs/walkthrough.md#2-tokenisers-cutting-the-text-into-numbered-pieces) · [Concept guide on tokens](../../docs/concepts/tokens.md)

For the lab's answer, read `CharTokeniser.train`, `encode` and `decode`. [Character tokeniser source](../../server/modellab/tokenisers/char.py)
