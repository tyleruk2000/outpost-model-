"""Train a byte-pair tokeniser and use its learned merges to encode a phrase."""

from pathlib import Path
from tempfile import TemporaryDirectory

from modellab.tokenisers.bpe import BPETokeniser
from train_tiny import training_text


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        text = training_text(Path(directory))
        # Start with the 256 byte values. Each merge adds one token for a pair.
        tokeniser = BPETokeniser.train(text, vocab_size=288)
        print(f"Learned {len(tokeniser.merges)} merges. The first five joined these pairs:")
        for merge in tokeniser.merges[:5]:
            print(f"  {merge['left']['text']!r} + {merge['right']['text']!r}"
                  f" → {merge['new']['text']!r} ({merge['count']} occurrences)")
        phrase = "the water"
        ids = tokeniser.encode(phrase)
        print(f"{len(phrase.encode('utf-8'))} bytes → {len(ids)} tokens")
        print([(i, tokeniser.token_text(i)) for i in ids])
        print(f"Decoded {tokeniser.decode(ids)!r}")
