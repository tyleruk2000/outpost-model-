/**
 * The first screens' teaching text: the lab, the model, datasets and tokenisers.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, StartTopic } from "../explain";

export const entries: Record<StartTopic, ExplainEntry> = {
  network_access: {
    title: "Which computer does the work?",
    body: "Your browser sends your choices to the computer running Model lab. That computer reads the shared folders, trains the model and saves its work. After signing in, check the machine name at the top of the page before choosing files or starting training.",
  },
  lab_overview: {
    title: "How the lab is laid out",
    body: [
      "The screens follow the path text takes on its way to becoming a model, in order:",
      "1. **Datasets**: the sources of your text, the training split and the text held back for validation.",
      "2. **Tokenisers**: the text cut into *tokens*, the pieces of text the model reads, each given a number (its id).",
      "3. **Train**: a model's settings, and a training run started from them.",
      "4. **Runs**: the measured loss during training and the checkpoints the run saves.",
      "5. **Explore**: one checkpoint opened up, a prompt followed through every layer to the next-token odds.",
      "6. **Chat**: the model continuing a conversation, one token at a time.",
      "The Learning path connects the steps. Guides holds the same articles and source links available in the repository. Choosing a remote dataset source can send a request to that service. The built-in sample and local files work offline after installation.",
    ].join("\n\n"),
  },
  data_formats: {
    title: "What becomes training text",
    excerpt: "dataset_reader",
    body: [
      "For an EPUB book, the lab follows the reading order stored in the book. For DOCX and ODT documents, it extracts text from document paragraphs. For a table (CSV, JSON lines, a JSON array of records or Parquet), it reads the one column you choose and ignores the rest. Choosing a title gives the model different text from choosing the whole article.",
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
  storage_speed: {
    title: "What the speed test measures",
    body: [
      "Pressing the speed-test button starts a test on the server. The lab writes fresh bytes to its own temporary file and asks the operating system to flush them before it stops the write clock. It opens the file again and times reading it from beginning to end.",
      "The first chart divides the file size by the measured time. One MB is one million bytes. A larger MB/s value means that this test transferred more data each second. The second chart times small reads from scattered positions. A millisecond is one thousandth of a second.",
      "The operating system may keep a recently written file in memory. A NAS can cache files too. Two measurements on the same folder can differ as the network, cache and other work change. A speed test alone cannot tell you what slowed a run.",
      "Try the same training settings with the token file on each location. Compare the recorded phase times. Small token files fit in memory before training starts. With larger, memory-mapped files, the operating system supplies the pages the run needs, sometimes from memory and sometimes from storage.",
    ].join("\n\n"),
    excerpt: "storage_speed",
  },
  storage: {
    title: "Where a run keeps its saved steps",
    body: [
      "Training writes new checkpoints and snapshots to the folder chosen on Train. The default is the local data folder. Other run operations can wait while the lab checks and switches the saved files at the end of a transfer.",
      "Archiving copies a run’s checkpoints and snapshots into the chosen folder. The lab checks the copied file sizes before it removes the source files. The settings, metrics and samples stay local, so you can still read a run’s charts with the drive unplugged.",
      "Explore and Chat can open the saved weights directly from a connected archive. Reading them can take longer on a shared drive. Restore the run to bring the files back before continuing training or opening One step.",
    ].join("\n\n"),
    excerpt: "archive_run",
  },
  application_stack: {
    title: "From a chat message to next-token odds",
    body: [
      "When you send a message in Chat, the browser sends the conversation to the lab’s Python server. The server lays it out as tokens and asks your saved model to predict what comes next.",
      "At the bottom of the stack, each token has a vector of width `C`, a list of `C` numbers. The code below takes the vectors after the last block, rescales each to a steady size (layer norm, when the model has it on) and turns each one into `V` scores, one per token in the vocabulary. The sampler, the code that picks each next token, uses the scores at the last position.",
      "Try opening Walkthrough at the Models layer to see the scores for a real prompt. A document-search app can also look up passages and add them to a prompt before this calculation. The lab’s Chat uses the conversation itself.",
    ].join("\n\n"),
    excerpt: "unembed",
  },
  engineering_patterns: {
    title: "How to read a pattern’s card",
    body: [
      "Each card starts with the idea in plain words and the problem it solves, then its steps, what it costs and what to watch for. Its name outside the lab links to the glossary.",
      "**Runs here** means a screen in the lab does it. The card links to that screen, says what the screen measures and, where the screen saves its results, shows your latest saved one, read from the same route the screen reads. Nothing is started or downloaded by opening a card. Where nothing is saved yet, the card says which screen would make one.",
      "**Explained only** means a guide describes it but no screen does it. **Not in the lab yet** means nothing does. A sentence about practice outside the lab always names its source.",
      "Try choosing **Held-back evaluation** after a training run: the bars compare the run’s latest training loss with its validation loss on text it never trained on.",
    ].join("\n\n"),
  },
  resources: {
    title: "Where to look next",
    body: "Choose a topic that matches what you are trying in the lab. Each checked entry suggests something to look for there and explains when the other tool can help. Its date records when someone read the linked page. Opening a link takes you to that tool’s own site.",
  },
  the_model: {
    title: "A transformer block",
    body: [
      "The model is a stack of *blocks* with the same structure and separate weights. Each block reads the *residual stream* `x`, one vector of width `C` per token, shape `(T, C)` for one prompt.",
      "- **Attention** mixes information between positions. With the causal mask on, each position can read itself and earlier positions.",
      "- **The feed-forward layer** transforms each position's vector separately.",
      "With the default settings the block normalises the vectors before each calculation and adds the result to the stream. First `x = x + attn(ln_1(x))`, then `x = x + mlp(ln_2(x))`. The sums carry the earlier vectors and give gradients a direct path back. Break it can change these operations.",
    ].join("\n\n"),
    excerpt: "block",
  },
  datasets_sources: {
    title: "Which words enter the dataset?",
    body: [
      "When you press Make dataset, the lab reads your chosen sources, extracts their text, applies any cleaning steps you selected, separates practice and checking text, and saves the result. The preview is extracted text, not an AI-generated answer.",
      "A source tells the lab where to get text. A document is one item it reads from that source. For example, a folder can supply several documents. With CSV or JSON lines, the field you select determines which words reach the dataset. The reader below shows how the lab chooses what to extract.",
      "Compare the preview with a document you recognise. Then look at each source’s share of the characters. A long document can contribute more text than a folder containing many short ones. The character count measures text length. The tokeniser determines how many token IDs that text becomes.",
      "The builder can skip a file it cannot read and record the reason. Check those entries before relying on the dataset to represent a whole folder.",
    ].join("\n\n"),
    excerpt: "dataset_reader",
  },
  datasets: {
    title: "Training text, and the part held back",
    body: [
      "A dataset is the text you have prepared for a model to practise predicting. Creating it reads and saves text; no model is trained by this step. The source records show where the text came from.",
      "Training text supplies practice examples that change the model’s weights, its adjustable numbers. Validation text is held back and used to check predictions without changing those weights. This helps compare performance on practice material with performance on the held-back material.",
      "For a new document the lab normally holds back the last tenth of its characters for validation, rounding down. The preceding characters go into the training split. Each split joins the tokens from successive documents with a blank line. An export read back without further cleaning can retain its saved split boundaries.",
      "Training uses the training split to update the weights. Validation measures how well those weights predict the next token on the held-back text. Repeated phrases can occur in both splits. A lower validation loss on a particular run tells you what happened on that text.",
      "To see what a small model learned, compare samples across saved steps. Look for punctuation, word endings or repeated phrases from the source. To test whether a passage is reproduced, prompt with its first words and compare the generated continuation with the original. Dataset size alone cannot establish that a model learned a fact.",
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
      "Search asks the Hugging Face Hub for dataset metadata. Opening a result asks for its details, including the licence and the start of the dataset card when available. Read the card to check where the text came from and whether you may use it.",
      "A configuration can identify one language or edition. A split is a set of rows supplied by the publisher. Choose a configuration, a split and the columns to read. The lab can extract text, lists of text and supported conversation fields. It joins the chosen columns and takes whole rows in order up to your extracted-text limit. Each row becomes a document of its own, and the lab holds back the last rows whole for validation, so no row is cut in two.",
      "The lab reads Parquet files available through the Hub’s dataset viewer. A gated dataset requires access from its publisher. A dataset that only offers a loading script cannot supply rows through this route. The lab does not execute a publisher’s code.",
      "Downloading a Parquet file and keeping text from it measure different things. The download size refers to the file. The amount of text kept depends on the rows and columns chosen. After building, compare the source record with your choices and inspect the preview.",
    ].join("\n\n"),
  },
  tokens_char: {
    title: "One token per character",
    body: [
      "A tokeniser translates text into numbered tokens. A character tokeniser makes each character one token: cat becomes c, a, t, each with its own number. A space is a character too. The model receives the numbers; decoding turns its output numbers back into text.",
      "A model does not read letters; it reads numbers. A *tokeniser* cuts text into *tokens*, pieces of text such as words, parts of words or single characters, and gives each distinct token a number, its *id*. The character tokeniser is the simplest that works: every distinct character is a token.",
      "Training it just collects the characters in the dataset's training text and sorts them by Unicode code point, so digits sit together, then capitals, then lower-case letters. The first character gets id 1, the next id 2, and so on. Id 0 is kept for the *unknown token*, shown as `�`: any character never seen in training, such as an emoji typed into a prompt, or a character that only appears in the validation text.",
      "The model can also write `�` itself. Its output is a score for every id, 0 included, and nothing stops id 0 being drawn: training never shows it as the next token, so its probability is pushed down, but in an early checkpoint, or at a high temperature, it can still come up. The lab leaves it in rather than hiding it, because that is what the model really does.",
      "So the vocabulary size is the number of distinct characters plus one, from a few dozen for plain English prose to a couple of hundred once Markdown, accents and symbols come in, and a text of `T` characters becomes exactly `T` ids. The model has few ids to learn, but every word takes several tokens, so it has to learn spelling as well as language.",
      "Try typing a word with an accent or an emoji into the box: if the training text never had it, its box is marked unknown.",
    ].join("\n\n"),
    excerpt: "char_tokeniser",
  },
  tokens_word: {
    title: "One token per known word",
    body: [
      "Whole-word uses one token for a run of letters or numbers, including attached accents. Each space, punctuation mark or line break is its own token. For example, `cat sat.` starts as four tokens: `cat`, a space, `sat` and a full stop.",
      "Fitting counts tokens in up to the first million characters of the training split and saves the most frequent eligible tokens up to the vocabulary limit. The limit includes ID 0, and tokens larger than 256 UTF-8 bytes are excluded.",
      "Encoding looks each token up in the saved list. Any token outside the vocabulary uses ID 0 and decodes as `�`. A model can read a known word in one position, while missing spellings all share that same unknown ID.",
    ].join("\n\n"),
    excerpt: "word_tokeniser",
  },
  tokens_bpe: {
    title: "Byte-pair encoding: learning which bytes go together",
    body: [
      "Byte-pair encoding (BPE) is another way to choose pieces of text. It joins frequently occurring neighbouring tokens so a common word may take fewer tokens than its separate letters. A token is not necessarily a whole word.",
      "Byte-pair encoding (BPE) starts from bytes, not characters. Text is written as UTF-8, where each English letter is one byte and an accented letter or an emoji is two to four. The 256 possible bytes are ids 0 to 255, so BPE can represent any text at all and has no unknown token.",
      "Before counting, the text is cut into *chunks*: a run of non-space characters with at most one space in front (`\" the\"`, `\"cat,\"`), or a single whitespace character. Merges are learned only inside a chunk, so a token never spans two words.",
      "Training then repeats one step. Count every pair of neighbouring tokens in every chunk (a chunk that occurs 300 times counts 300 times). Take the most frequent pair; on a tie, the pair with the smaller ids. Give it the next free id, `256 + i` for merge number `i`, and replace the pair everywhere. Each step is a *merge*, and the list of merges, in the order they were learned, is the whole tokeniser.",
      "It stops when it has `vocab_size - 256` merges, or earlier if no pair occurs twice, so the vocabulary can come out smaller than asked for. Common words end up as one token; rare words as a few tokens; anything unusual as single bytes. Sequences are shorter than with characters, at the price of more ids for the model to learn.",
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
      "Try a word that is not in the dataset: it falls apart into tokens that are.",
    ].join("\n\n"),
    excerpt: "bpe_encode",
  },
};
