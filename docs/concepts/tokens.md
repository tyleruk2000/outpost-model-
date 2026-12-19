# Tokens: how text becomes numbers

**Try it from Terminal:** [run the complete practice lesson](../run-a-training-lesson.md).
It compares temporary fitting in the editable tokeniser lesson with saving
a Character tokeniser for a dataset, then uses that saved table for training.
The guide gives the exact application, folders and commands.

A model cannot read letters. Everything it does is arithmetic, so before it sees any
text, a **tokeniser** cuts the text into **tokens** and gives each
distinct token a whole number, its **token id**. A token is a piece of text: a word,
part of a word or a single character. The model only ever sees the list of
ids; turning ids back into text at the end is the tokeniser's job too.

For a new practical experiment, try byte-pair encoding (BPE) to see how a model
can read pieces of words. Choose Character to follow one character per position.
A saved model needs the vocabulary it learned with. Start a new run to try a different tokeniser.

## How your source documents affect the tokens

There are **two different uses of text**. Keeping them separate explains why
a token depends on a dataset but can also appear in a sentence you just typed.

| Building the tokeniser | Using the tokeniser afterwards |
| --- | --- |
| Input: the dataset’s prepared **training text**. | Input: any text you choose to encode. |
| Character collects the distinct characters it finds. BPE counts neighbouring tokens and learns joins. | Character looks up each character. BPE applies the joins it already learned. |
| Result: a vocabulary and, for BPE, an ordered list of rules. | Result: a sequence of IDs for this particular input. |
| Different examples **can** change the vocabulary or rules. | Editing the input does **not** change those saved rules. |

For example, repeated `hello` in the practice text gives BPE opportunities to
learn joins inside that spelling. When you later type `hello heloo`, the same
rules can make `hello` one token while leaving `heloo` as several tokens.
The text of the output tokens comes from **your new input**. The rules for
cutting that input came from fitting on the **practice data**.

A token ID is a label for a row in the tokeniser’s vocabulary. It is **not** a
location in a source document. If ID 259 means `hello` in this fitted tokeniser, every
occurrence of that same token uses 259, wherever it appears. Another tokeniser
can give `hello` a different ID, or never learn that whole token. Searching for
`hello` in a document is a separate operation from encoding it.

### Follow your saved dataset

Open a saved tokeniser and use **View dataset as tokens**. The source branch
shows the current prepared text. When the dataset retains document records, its
labels and positions come from those records. Flattened legacy splits have only
a position in the split, with no document location to recover. Document positions
refer to the cleaned text, which can differ from the original file after reading
and cleaning. Select an excerpt, encode it, then select one of its
tokens. Follow that entry’s character lookup or BPE join to its smaller tokens.
Now select a token from **Try it**: it uses the same vocabulary, with a position
in a different input.

The source may have passed through file reading, cleaning and the training /
validation split before fitting. Open the linked dataset’s pipeline to inspect
that preparation. Character fits on the full training split. Byte-pair fits
on up to the first 50 million Unicode code points. Whole-word considers
complete tokens ending within the first million code points. It can look
one point beyond the limit to tell whether a word straddles the boundary.
All three fit on the training split.

New tokenisers save a fingerprint of their fitting input alongside the
vocabulary or rules. **Verify fitting text** reads the corresponding part
of the current training split and checks it against that record. The result
shows the scope and reports if the current text differs, if the document
mapping changed, or if the text is unavailable. Older tokenisers show that
their fitting input was unrecorded. The current source reader can still
show where a literal token occurs when its dataset is available. A historical
merge position would require a saved trace of the individual fit.
[Saved rules reader](../../server/modellab/tokenisers/checked.py) · [Whole-word fitting](../../server/modellab/tokenisers/word.py)

The small guided lesson records the entire fitting example, each round it
runs and the final tokens. At the six-merge limit, its trace finishes with
the actual tokens produced by those six steps.

### Why a letter can have two different numbers

For the lesson’s starting text, Character gives `h` the row labelled **4** in its
sorted list. Byte-pair starts with standard UTF-8 bytes, where `h` is byte **104**, so
its starting BPE ID is **104**. Neither number means “hello” or “important”.
They label entries in two different lookup systems.

When BPE learns a new joined token, it allocates the next free ID. Its 256
starting bytes occupy IDs 0 through 255. The first new token gets 256, the
second 257, and so on. The frequency of a pair helps decide **which** token
gets added next; that frequency is not the token’s ID.

## Follow a tiny example yourself

Open [Learning path → Text and tokenisation](http://127.0.0.1:8321/learn?lesson=text-and-tokenisation)
and choose **Run lesson**. It fits the real Character and Byte-pair tokenisers in
memory, then lets you step through the counts and joins it recorded. It does not
save a dataset or train a language model.

The starting text contains three `hello` examples and two `help` examples. Look
for the neighbouring letters `e` and `l`: that pair occurs five times. The lab
joins them into a new token, then counts neighbours again. A later round can
join tokens made by earlier rounds. With this starting text, keep stepping until no pair occurs twice. Edited examples
may instead reach the lesson’s six-merge limit.

```mermaid
flowchart TD
    accTitle: Building and then using a tokeniser
    accDescr: Practice text supplies pair counts. Frequent pairs become ordered rules and vocabulary entries. New text uses those rules to become IDs. Decoding recovers the text from the IDs.
    A["Practice text: three hello examples and two help examples"] --> B["Count neighbouring tokens"]
    B --> C["Join the most frequent pair"]
    C --> B
    C --> D["Keep the vocabulary and ordered rules"]
    D --> E["Encode new text: hello heloo"]
    E --> F["IDs: one number per resulting token"]
    F --> G["Decode: recover the text"]
```

Before choosing **Encode both ways**, predict whether `hello` and `heloo` will
be split alike. Choose a resulting Byte-pair token to see the rules that made it. The
spelling is preserved: tokenisation is not spellchecking. The repeated practice
examples let BPE learn a complete `hello` token, while the differently spelled
`heloo` needs several tokens with these rules.

Then change only the new text. The vocabulary stays the same. Return to the
practice text and change its examples: now fitting can produce different rules.
This is the distinction between **building a tokeniser** and **using one**.
Character uses the distinct characters it saw; BPE uses bytes plus learned joins.
Neither method understands the meaning of `hello` by making these lists.

The lesson allows 120 characters and six merges so you can follow the work.
The main Tokenisers screen fits on your saved dataset with its selected vocabulary
size. A tiny lesson vocabulary is not a pretrained model's vocabulary: when using
an existing model, load its own matching tokeniser. The
[standard-tools guide](../standard-tools.md) shows the corresponding workflow
outside this app.

## The idea

### One token per character

The character tokeniser is the simplest thing that works. "Training" it means
collecting every distinct character in the dataset's training text and sorting them by
Unicode code point, so digits sit together, then capitals, then lower-case letters.
The first character gets id 1, the next id 2, and so on. Id 0 is kept for the
**unknown token**, shown as `�`: any character never seen in training, such as an
emoji typed into a prompt.

So a text of `T` characters becomes exactly `T` ids, and the vocabulary is the number
of distinct characters plus one. Outpost's guides (about 1 MB) use 173 distinct
characters, so their character tokeniser has 174 ids; the built-in sample has about
57. The model has few ids to learn, but every word takes several tokens, so it has to
learn spelling as well as language.

### Whole-word tokenisation

The lab's Whole-word tokeniser keeps runs of letters and numbers together,
including attached accents. Each space, line break and punctuation mark uses
a separate token. In the Tiny laboratory recipe, `the red hen sat on the mat.`
and its line break take 15 whole-word tokens or 28 character tokens. A
16-position model can read more of that line with whole-word IDs.

Fitting counts tokens in up to the first million characters of the training
split. It keeps the most frequent tokens that fit the chosen vocabulary limit,
including a slot for ID 0. Tokens over 256 UTF-8 bytes stay out of the vocabulary.
When encoding, every token outside the saved list, including an unfamiliar
spelling, receives ID 0 and decodes as `�`.

To see the effect on the same input, choose **Compare saved tokenisers** and
select a ready Character tokeniser and a ready Whole-word tokeniser. Both read
the same text and report their actual tokens and unknown counts.

### Byte-pair encoding

The lab’s BPE starts from bytes. Text is stored as UTF-8, where an English letter
is one byte and an accented letter or an emoji is two to four. The 256 possible bytes
are ids 0 to 255, so BPE can represent any text at all and has no unknown token.

Training then repeats one step: find the pair of neighbouring tokens that occurs most
often, give it the next free id, and replace it everywhere. Each step is a **merge**.
The list of merges, in the order they were learned, is the tokeniser.

### Read a real tokenisation

We trained Character and Byte-pair on the training split of the built-in sample and
encoded the text inside these quotes, including its initial space: `" the kettle, café!"`. With 1,024 requested
vocabulary entries, byte-pair produced these 11 tokens in order:

| Token shown | ID | Token shown | ID |
| --- | ---: | --- | ---: |
| `" the"` | 260 | `" k"` | 321 |
| `"et"` | 334 | `"tle"` | 513 |
| `","` | 44 | `" c"` | 266 |
| `"a"` | 97 | `"f"` | 102 |
| `"�"` | 195 | `"�"` | 169 |
| `"!"` | 33 | | |

Read each row from left to right. Quotation marks show where each token begins and ends. The space inside the opening quote of a token belongs to that token.
The byte tokens 195 and 169 each show a replacement mark in isolation. Joined
in sequence they decode to **é**. Decoding all 11 IDs recovered the complete
prompt. The character tokeniser produced 18 tokens. In this training split,
both é and ! were unseen, so each received its unknown ID and decoded to �.
A different training text can give different merges and IDs.

Shorter sequences mean the model's context covers more text, at the price of more ids
to learn and fewer examples of each.

## The arithmetic

**Character tokeniser.** Training is `sorted(set(text))`. Encoding is one dictionary
lookup per character, `_ids.get(char, 0)`; decoding is `chars[id - 1]`, or `�` for 0.

**Byte-pair training**, in `BPETokeniser.train`:

1. Cut the text into **chunks** with the pattern `" ?\S+|\s"`: a run of non-space
   characters with at most one space in front (`" the"`, `"cat,"`), or a single
   whitespace character. Merges are only learned inside a chunk, so a token never spans
   two words. Each distinct chunk is kept once, with its count.
2. Each chunk starts as its UTF-8 bytes: a list of ids from 0 to 255.
3. Count every neighbouring pair in every chunk; a chunk that occurs 300 times counts
   300 times (`_count_pairs`).
4. Take the most frequent pair. On a tie, the pair with the smaller ids wins, so the
   same text always gives the same merges.
5. Give it id `256 + i` for merge number `i` and replace the pair in every chunk,
   reading left to right (`_merge_pair`): in `a a a` the pair `a a` is merged once,
   giving `aa a`.
6. Repeat until there are `vocab_size - 256` merges, or stop early when no pair occurs
   twice. The vocabulary can come out smaller than asked for.

**Byte-pair encoding of new text**, in `encode`: cut it into the same chunks, turn each
into bytes, then repeatedly find the pair present in the chunk that was learned
*earliest* and merge it, until no learned pair is left. That gives the same tokens as
applying all 768 merges in order, but only looks at the pairs actually there.

**Decoding** joins the tokens' bytes and only then reads them as UTF-8, because one
character can be split across two tokens. A token holding half a character is not text
on its own, so it shows as `�`.

**Shapes.** After tokenising, a dataset split is one long tensor of ids, `(N,)`, which
training cuts into windows of shape `(B, T)`. Every later shape in the model starts from
that `(B, T)`.

## See it

- [Open Tokenisers](http://127.0.0.1:8321/tokenisers). For a character tokeniser: the **Vocabulary** table lists every id
  and its character. In **Try it**, type a word with an accent or an emoji: if the
  training text never had it, its box is marked unknown.
- **Tokenisers** screen, a byte-pair tokeniser: **Merge replay** has a slider over every
  merge. At 0 every byte is its own token; drag it and watch the earliest merges join
  frequent letter pairs and spaces, then whole common words. **Try it** shows a word
  that is not in the dataset falling apart into tokens that are.
- **Explore**, the **Tokens** panel: the prompt as the model receives it, one box per
  token with its id.

![The Tokenisers screen with a byte-pair tokeniser's merge replay](../screenshots/tokenisers-bpe.png)

## Read it

- [`server/modellab/tokenisers/char.py`](../../server/modellab/tokenisers/char.py), excerpt `char_tokeniser`: the whole character tokeniser.
- [`server/modellab/tokenisers/bpe.py`](../../server/modellab/tokenisers/bpe.py), excerpt `bpe_train`: learning the merges, with the pair counting and merging helpers it calls.
- [`server/modellab/tokenisers/bpe.py`](../../server/modellab/tokenisers/bpe.py), excerpt `bpe_encode`: encoding and decoding with them.
- [`server/modellab/datasets/store.py`](../../server/modellab/datasets/store.py), excerpt `dataset_split`: the text the tokeniser is trained on, the training split of each file.

The interface every tokeniser offers (`encode`, `decode`, `token_text`, `vocab_size`,
`unknown_id`) is in [`tokenisers/base.py`](../../server/modellab/tokenisers/base.py).

## Common misunderstandings

- **"A token is a word."** Sometimes. With the character tokeniser it is never more than
  one character; with BPE a common word may be one token, a rare word several, and a token
  can be a fragment such as `ett` or a space and a letter.
- **"The tokeniser is part of the model."** It is a separate thing trained first, from
  the text alone, with no neural network involved. The model is trained afterwards on
  its ids, and only works with the tokeniser it was trained with: the same id means a
  different token under another tokeniser.
- **"Text and ids are interchangeable."** Not with BPE. Encoding text always gives one
  canonical list of tokens, but a model can *write* tokens that encoding would never
  produce: half a character, or two tokens encoding would have merged into one. That is
  why Explore's step-through sends token ids back to the server, not text (see
  [`tokenisers/prompt.py`](../../server/modellab/tokenisers/prompt.py)). Chat does too:
  each earlier reply goes back as the ids the model wrote, and its link into Explore
  carries the ids the model read (only a conversation too long for an address falls
  back to text, and the link says so).
- **"Unknown characters are dropped."** The character tokeniser maps them to id 0, so
  the model still gets one position per character; it just cannot tell them apart. BPE
  never needs an unknown token.
- **"The tokeniser sees the validation text."** It is trained on the training split
  only, so a character found only in the validation text is unknown, as it would be in
  a new prompt. In Outpost's guides, six characters of the validation text come out
  as the unknown token this way.

Next: [Embeddings](embeddings.md), where each id becomes a vector.
