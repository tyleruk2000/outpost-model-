/**
 * The teaching text: what each screen shows, in plain words down to the arithmetic,
 * and which excerpt of the code does it.
 *
 * Every screen shows one or more topics with `<ExplainPanel topic="…" />`. Later
 * screens add their topics here: add the name to `ExplainTopic` and an entry to
 * `explain`; TypeScript then refuses a panel for a topic that has no text. An
 * `excerpt` must be a name the server lists in `source/excerpts.py` `TITLES`.
 *
 * Bodies are Markdown, of the small kind `components/Markdown.tsx` renders:
 * paragraphs, `-` and `1.` lists, `code`, **bold** and *emphasis*.
 */

import type { ExcerptName } from "../api/types";

export interface ExplainEntry {
  title: string;
  body: string;
  excerpt?: ExcerptName;
}

export type ExplainTopic = "lab_overview" | "the_model" | "datasets" | "tokens_char" | "tokens_bpe" | "tokens_bpe_encode";

export const explain: Record<ExplainTopic, ExplainEntry> = {
  lab_overview: {
    title: "How the lab is laid out",
    body: [
      "The screens follow the path text takes on its way to becoming a model, in order:",
      "1. **Datasets**: text gathered from a folder, with the last tenth of each file held back to test on.",
      "2. **Tokenisers**: the text cut into *tokens*, the pieces the model reads, each given a number (its id).",
      "3. **Train**: a model's settings, and a training run started from them.",
      "4. **Runs**: the run as it trains, its loss falling step by step, and the checkpoints it saves.",
      "5. **Explore**: one checkpoint opened up, a prompt followed through every layer to the next-token odds.",
      "6. **Chat**: the model continuing a conversation, one token at a time.",
      "Every screen says what it shows and where in the code it happens.",
    ].join("\n\n"),
  },
  the_model: {
    title: "A transformer block",
    body: [
      "The model is a stack of identical *blocks*. Each block reads the *residual stream* `x`, one vector of width `C` per token, shape `(T, C)`, and adds two things to it:",
      "- **Attention** lets each token gather information from the tokens before it.",
      "- **The feed-forward layer** works on each token's vector on its own.",
      "Each is applied to a normalised copy of `x`, and its result is added back: `x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`. Adding instead of replacing means every block refines what earlier blocks wrote, and the gradient has a straight path back through the sums during training.",
    ].join("\n\n"),
    excerpt: "block",
  },
  datasets: {
    title: "Training text, and the part held back",
    body: [
      "A dataset is the text a model learns from: every `.md` and `.txt` file under a folder, read as UTF-8 exactly as written. Markdown marks stay in, since headings, lists and links are part of what the model will learn to write. Files that are empty or not UTF-8 are skipped, and the dataset says why. The source folder is only ever read.",
      "Each file is cut in two. The first 90% goes to *training*, the text the model learns from. The last 10% (`int(len(text) * 0.1)` characters, from the end) goes to *validation*, text the model never trains on. Each side's pieces are joined with a blank line (`\"\\n\\n\"`), so the totals here are a little more than the files' sum.",
      "Why hold text back? Loss on the training text always falls with enough steps, even if the model only memorises it. Loss on validation text, from the same documents but passages the model has not seen, falls only while the model learns something that carries over. When training loss keeps falling and validation loss turns upwards, the model has started to memorise.",
      "What a small model can learn from this much text: spelling, common words and phrases, punctuation and line breaks, the shape of Markdown, the rhythm of the writing. What it cannot: facts it can be relied on for, reasoning, or answers to questions. Even a million characters (about a megabyte) is a speck beside the tens of gigabytes large models read, so expect text that looks like its source on the surface and wanders in meaning.",
      "Try making one dataset from the built-in sample and one from a whole folder, and compare their sizes; then, on Runs, watch how the gap between the two losses differs.",
    ].join("\n\n"),
    excerpt: "dataset_split",
  },
  tokens_char: {
    title: "One token per character",
    body: [
      "A model does not read letters; it reads numbers. A *tokeniser* cuts text into pieces called tokens and gives each distinct piece a number, its *id*. The character tokeniser is the simplest that works: every distinct character is a token.",
      "Training it just collects the characters in the dataset's training text and sorts them by Unicode code point, so digits sit together, then capitals, then lower-case letters. The first character gets id 1, the next id 2, and so on. Id 0 is kept for the *unknown token*, shown as `�`: any character never seen in training, such as an emoji typed into a prompt, or a character that only appears in the validation text.",
      "So the vocabulary size is the number of distinct characters plus one, from a few dozen for plain English prose to a couple of hundred once Markdown, accents and symbols come in, and a text of `T` characters becomes exactly `T` ids. The model has few ids to learn, but every word takes several tokens, so it has to learn spelling as well as language.",
      "Try typing a word with an accent or an emoji into the box: if the training text never had it, its box is marked unknown.",
    ].join("\n\n"),
    excerpt: "char_tokeniser",
  },
  tokens_bpe: {
    title: "Byte-pair encoding: learning which bytes go together",
    body: [
      "Byte-pair encoding (BPE) starts from bytes, not characters. Text is written as UTF-8, where each English letter is one byte and an accented letter or an emoji is two to four. The 256 possible bytes are ids 0 to 255, so BPE can represent any text at all and has no unknown token.",
      "Before counting, the text is cut into *chunks*: a run of non-space characters with at most one space in front (`\" the\"`, `\"cat,\"`), or a single whitespace character. Merges are learned only inside a chunk, so a token never spans two words.",
      "Training then repeats one step. Count every pair of neighbouring tokens in every chunk (a chunk that occurs 300 times counts 300 times). Take the most frequent pair; on a tie, the pair with the smaller ids. Give it the next free id, `256 + i` for merge number `i`, and replace the pair everywhere. Each step is a *merge*, and the list of merges, in the order they were learned, is the whole tokeniser.",
      "It stops when it has `vocab_size - 256` merges, or earlier if no pair occurs twice, so the vocabulary can come out smaller than asked for. Common words end up as one token; rare words as a few pieces; anything unusual as single bytes. Sequences are shorter than with characters, at the price of more ids for the model to learn.",
      "Try the merge replay: at 0 merges every byte is its own token; drag the slider and watch the earliest merges join frequent letter pairs and spaces, then whole common words.",
    ].join("\n\n"),
    excerpt: "bpe_train",
  },
  tokens_bpe_encode: {
    title: "Encoding new text with the merges",
    body: [
      "To encode text, the tokeniser cuts it into the same chunks as training did and turns each chunk into its UTF-8 bytes. Then, in each chunk, it finds the pair of neighbours that was learned *earliest*, merges every occurrence of it, and repeats until no learned pair is left. That gives the same tokens as applying every merge in learned order, but only looks at the pairs actually present.",
      "Pairs are merged reading left to right, so in `a a a` the pair `a a` is merged once, giving `aa a`: the middle `a` cannot belong to two tokens.",
      "Decoding joins the tokens' bytes and only then reads them as UTF-8, because one character can be split across tokens. A token holding part of a character is not text on its own, so it is shown as `�` and drawn with a dashed border here.",
      "Try a word that is not in the dataset: it falls apart into pieces that are.",
    ].join("\n\n"),
    excerpt: "bpe_encode",
  },
};
