/**
 * The first screens' teaching text: the lab, the model, datasets and tokenisers.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, StartTopic } from "../explain";

export const entries: Record<StartTopic, ExplainEntry> = {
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
  data_formats: {
    title: "What becomes training text",
    excerpt: "dataset_reader",
    body: [
      "For an EPUB book, the lab follows the reading order stored in the book. For DOCX and ODT documents, it extracts text from document paragraphs. For a CSV table or a JSON-lines file, it reads the field you choose. Choosing a title gives the model different text from choosing the whole article.",
      "Read the preview before training. It shows the beginning of the extracted text. If it begins with a licence notice, those words are part of the source too.",
      "For a website, check its terms and copyright before fetching pages. A site allowing a crawler to read a page does not give permission to reuse its writing.",
    ].join("\n\n"),
  },
  training_on_your_own_writing: {
    title: "What a model can remember about private writing",
    body: [
      "A model trained on your notes can repeat passages word for word. Mark the dataset private so the lab can identify the training source when you use the model. Consider who could read those words before sharing an export or serving the model on a network.",
      "Try it locally with writing you are comfortable using. In Explore, open Surprise and enter a passage from your notes. A low surprise means the model assigned a high probability to the observed next token. Familiar wording can also earn a low surprise.",
      "Then use the beginning of the passage as a prompt and compare the continuation with the original. An exact match shows what this run produced for that prompt and those sampling settings. One different continuation leaves other prompts and draws untested.",
    ].join("\n\n"),
  },
  parquet: {
    title: "Reading a dataset by column",
    excerpt: "dataset_record",
    body: [
      "Parquet stores a table in groups of rows, with values from each column kept together inside each group. A reader can ask for just the text column and leave other columns unread. Keeping similar values together can also help compression.",
      "The lab keeps training and validation passages in separate files. Each row carries its text, its source and a position measured in characters in the document. The dataset card describes the split so someone opening the export can see which passages were held back.",
    ].join("\n\n"),
  },
  storage: {
    title: "Where a run keeps its saved steps",
    body: [
      "Training writes the active run’s checkpoints and snapshots to the local data folder. Other run operations can wait while the lab checks and switches the saved files at the end of a transfer.",
      "Archiving copies a run’s checkpoints and snapshots into the chosen folder. The lab checks the copied file sizes before it removes the source files. The settings, metrics and samples stay local, so you can still read a run’s charts with the drive unplugged.",
      "Explore and Chat can open the saved weights directly from a connected archive. Reading them can take longer on a shared drive. Restore the run to bring the files back before continuing training or opening One step.",
    ].join("\n\n"),
    excerpt: "archive_run",
  },
  application_stack: {
    title: "From a chat message to next-token odds",
    body: [
      "When you send a message in Chat, the browser sends the conversation to the lab’s Python server. The server lays it out as tokens and asks your saved model to predict what comes next.",
      "At the bottom of the stack, each token has a vector of width `C`. The code below takes the vectors after the last block, applies layer norm if enabled and turns each one into `V` scores, one per token in the vocabulary. The sampler uses the scores at the last position to choose the next token.",
      "Try opening Walkthrough at the Models layer to see the scores for a real prompt. A document-search app can also look up passages and add them to a prompt before this calculation. The lab’s Chat uses the conversation itself.",
    ].join("\n\n"),
    excerpt: "unembed",
  },
  resources: {
    title: "Where to look next",
    body: "Choose a topic that matches what you are trying in the lab. Each checked entry suggests something to look for there and explains when the other tool can help. Its date records when someone read the linked page. Opening a link takes you to that tool’s own site.",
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
  downloads: {
    title: "How the download plan estimates time",
    body: [
      "When you choose a large source for a dataset, the lab writes it to a partial file. If the connection drops, the lab asks for the remaining bytes. A source that cannot resume may send the whole file again. Pausing keeps the partial file. Cancelling removes it.",
      "For a file of known size, the bytes left are its total size minus the bytes received. The plan estimates a finish time by dividing the bytes left by the speed available to each transfer. It assumes the total speed holds and is shared equally between the downloads running at once. When one finishes, another can start. An unknown file size can leave a finish time open.",
      "For a Hugging Face split, the confirmation gives an upper bound on the download: up to the total size of its Parquet files. The lab fetches one file at a time and keeps whole rows up to the extracted-text limit. It can stop sooner if the next file exceeds the confirmed transfer size. The bytes fetched can exceed the bytes of text kept.",
      "The plan uses the measured speed when available. Otherwise it can estimate from the shared speed limit you set. The forecast covers transfers. Checking a file and reading it into a dataset take more time.",
      "Try pausing a download and comparing the new forecast. Resume it to put it back in the queue. The tasks list shows other work the lab is doing, with time estimates when it has enough progress readings.",
    ].join("\n\n"),
    excerpt: "download_plan",
  },
  hub_datasets: {
    title: "Datasets from the Hugging Face Hub",
    body: [
      "The Hugging Face Hub is a public library of datasets (and models) that people and companies share. Each dataset has a *dataset card*: a page saying what the data is, where it came from, how it was gathered and under what licence it may be used. The lab shows the start of the card and its licence before anything is fetched.",
      "A dataset can come in several *configurations*: versions of it, such as one language of a multilingual corpus. Each configuration has *splits*, usually `train` and `validation` (sometimes `test`): parts its authors set aside for training and for checking. The lab takes the rows of one split, in order, and reads the column, or columns, you choose: plain text; a list of texts, one per line; or a conversation, each turn on its own line as `role: content`. Numbers, labels, images and audio are not text, so they cannot be chosen. It keeps whole rows up to the extracted-text limit you set, and records how many rows it took of how many.",
      "The rows come from the Parquet files the Hub's dataset viewer has already converted every public dataset into. Some datasets are made by a *loading script*, a program that has to run to produce the data; the lab never runs a dataset's code, so one the Hub has not converted cannot be used. A *gated* dataset asks each person to accept its terms and sign in, which needs your own access token; the lab does not use tokens yet, so it only links to such a dataset's page.",
      "Why the licence matters: training text is copied into the model's weights in a blurred way, and a model can repeat passages it saw often. Some licences allow any use, some only research or non-commercial use, some ask that what you make from the data is shared under the same terms, and some datasets state no licence at all, which does not mean anything is allowed. The lab stores the licence, the dataset's id and the revision (the exact version) with every dataset it makes, so you can always say where the text came from.",
      "Companies care about this for the same reasons, at scale: what a model was trained on decides what it can do, what it may get wrong, and whether it can be used and sold at all. Knowing exactly which text went in (its source, version and licence) is how they answer questions about copyright, private data and bias, and how they make a model again from the same text.",
    ].join("\n\n"),
  },
  tokens_char: {
    title: "One token per character",
    body: [
      "A model does not read letters; it reads numbers. A *tokeniser* cuts text into pieces called tokens and gives each distinct piece a number, its *id*. The character tokeniser is the simplest that works: every distinct character is a token.",
      "Training it just collects the characters in the dataset's training text and sorts them by Unicode code point, so digits sit together, then capitals, then lower-case letters. The first character gets id 1, the next id 2, and so on. Id 0 is kept for the *unknown token*, shown as `�`: any character never seen in training, such as an emoji typed into a prompt, or a character that only appears in the validation text.",
      "The model can also write `�` itself. Its output is a score for every id, 0 included, and nothing stops id 0 being drawn: training never shows it as the next token, so its probability is pushed down, but in an early checkpoint, or at a high temperature, it can still come up. The lab leaves it in rather than hiding it, because that is what the model really does.",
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
