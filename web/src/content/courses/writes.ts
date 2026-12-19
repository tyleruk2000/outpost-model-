/**
 * Course 1, "How a language model writes": text to tokens, tokens to numbers, predicting
 * the next token, sampling and temperature, the context window; the build trains the
 * person's own tiny model and has it continue their phrase.
 *
 * Every claim here was checked against the code it names: the tokenisers
 * (`server/modellab/tokenisers/char.py`, `bpe.py`), the sampler
 * (`server/modellab/model/sampling.py`), prompt cutting (`server/modellab/inspect/service.py`
 * `resolve_prompt`), the short training run (`server/modellab/training/routes.py`
 * `start_training_lesson`) and the presets (`server/modellab/model/gpt.py` `PRESETS`). No
 * measured number is quoted: anything that depends on the person's lab is computed from it.
 */
import type { Course } from "./types";

/** Text from the built-in sample (`server/modellab/datasets/sample.txt`), so the model has seen its words. */
const SAMPLE_OPENING = "Being ready is not the same as being afraid. A household that keeps water in the cupboard and a torch by the door is not expecting the worst; it has simply decided that the worst, if it comes, should find the kettle full. Most of what people call preparedness is ordinary care stretched a little further than usual.";

export const writesCourse = {
  id: "how-a-language-model-writes",
  title: "How a language model writes",
  summary: "From text to numbered tokens, to the chances of the next token, to a model of your own that continues your phrase.",
  canExplain: [
    "Why a model reads token IDs, not letters, and why a space or a comma is a token too.",
    "What a vocabulary is, and why an ID is a label rather than a meaning.",
    "That a model's whole answer is a chance for every possible next token, and how softmax makes those chances from scores.",
    "How the lab picks one token from those chances, and what temperature and top-k change (and do not change).",
    "Why a model forgets the start of a long prompt, and how that differs from the reply budget.",
    "How the loop of predict, pick and append turns one prediction into a paragraph.",
  ],
  sections: [
    {
      id: "text-to-numbers",
      title: "From text to numbers",
      lessons: [
        {
          id: "text-to-tokens",
          title: "Text becomes tokens",
          summary: "Cut text into tokens, then make a tokeniser of your own.",
          minutes: 6,
          makes: "a dataset and a byte-pair tokeniser",
          tokeniser: { type: "bpe", vocab_size: 300 },
          learningPath: "text-and-tokenisation",
          steps: [
            {
              id: "pieces",
              title: "A model reads tokens, not words",
              text: [
                "Here is a short phrase cut into tokens, one token per character. Spaces are tokens too.",
                "A token is a piece of text, such as a word, part of a word or a single character, that the tokeniser has given a number. The program that does the cutting is a tokeniser.",
              ],
              terms: [["token", "Token"], ["tokeniser", "Tokeniser"]],
              widget: { kind: "characters", text: "the red hen" },
              exercise: {
                kind: "fill",
                prompt: "How many character tokens does “the red hen” make?",
                answer: { kind: "number", value: 11, tolerance: 0 },
                why: "Nine letters and two spaces: a character tokeniser gives every character its own token, including each space.",
                hint: "Count the boxes above, the two spaces included.",
              },
            },
            {
              id: "why-join",
              title: "Bigger tokens for common text",
              text: [
                "Cutting by character makes many tokens. A byte-pair tokeniser starts from single bytes and keeps joining the neighbouring pair it sees most often, so frequent text becomes one longer token.",
              ],
              terms: [["byte-pair tokeniser", "Byte-pair encoding"], ["bytes", "Byte"]],
              exercise: {
                kind: "choose",
                prompt: "Why join frequent neighbours into one token?",
                options: [
                  { text: "So the same text takes fewer tokens", right: true, why: "Right. The model predicts one token at a time, so fewer, longer tokens mean fewer predictions for the same text, and more text fits in what it can read at once." },
                  { text: "So the model knows what each word means", right: false, why: "Not that. A token is only a numbered piece of text; joining tokens gives the model no meaning. Anything like meaning has to be learned in training." },
                  { text: "Because a computer cannot store a single letter", right: false, why: "Not that. A single letter fits in one byte, and the byte-pair tokeniser starts from exactly those single bytes." },
                ],
                hint: "Think about how many predictions the model makes for one sentence.",
              },
            },
            {
              id: "make-dataset",
              title: "Collect some text",
              text: [
                "A tokeniser learns its tokens from text. The text a model learns from is a dataset.",
                "The lab has a built-in sample: a short plain-English guide to being prepared for emergencies, already on this computer.",
              ],
              terms: [["dataset", "Dataset"]],
              exercise: {
                kind: "doit",
                task: "Make a dataset from the built-in sample. On the Datasets screen the sample is already chosen: press Make dataset, wait for it to be ready, then come back here.",
                check: { name: "dataset_ready", params: {} },
                go: { href: "/datasets?new=sample", label: "Open Datasets with the sample chosen" },
                hint: "The strip at the top of every screen has a link back to this lesson.",
                afterwards: "The lab now holds the text, split into a training part and a held-back part. Nothing was downloaded.",
              },
            },
            {
              id: "make-tokeniser",
              facts: ["bpe_default_vocab_size", "bpe_first_join_id"],
              title: "Make a tokeniser of your own",
              text: [
                "Now fit a byte-pair tokeniser on that dataset. Its vocabulary is the list of every token it knows, and you choose how many: 300 here.",
              ],
              terms: [["vocabulary", "Vocabulary"]],
              exercise: {
                kind: "doit",
                task: "On the Tokenisers screen, press New tokeniser, choose your dataset, set Tokeniser type to Byte-pair and Vocabulary size to 300, then press Make tokeniser. Come back when it says ready.",
                check: { name: "tokeniser_ready", params: { type: "bpe", vocab_size: 300 } },
                go: { href: "/tokenisers", label: "Open Tokenisers" },
                hint: "The size box starts at 1,024: change it to 300. Choose the dataset made from the built-in sample; a very short text can run out of pairs to join before 300.",
                afterwards: "Your tokeniser has 256 single bytes and 44 joined tokens it learned from the sample: 300 in all.",
              },
            },
            {
              id: "predict-count",
              facts: ["bpe_first_join_id"],
              title: "How many tokens?",
              text: [
                "Your tokeniser has learned which neighbours to join. Before it cuts a sentence from the sample, guess how many tokens it will make.",
              ],
              exercise: {
                kind: "predict",
                prompt: "How many tokens will your tokeniser make of “Keep it somewhere cool and dark”? It has 31 characters.",
                reveal: { kind: "token-count", text: "Keep it somewhere cool and dark" },
                afterwards: "Each box is one token, with its ID. Where your tokeniser learned a join from the sample, two or more characters share one token; the rest stay single bytes, with IDs below 256.",
                hint: "A character tokeniser would make 31. Joined tokens make it fewer.",
              },
            },
            {
              id: "true-of-bpe",
              facts: ["bpe_first_join_id"],
              title: "What a byte-pair token can be",
              text: [
                "Type your own text in the box to see how your tokeniser cuts it. Each box is one token.",
              ],
              widget: { kind: "encode", text: "the kettle full" },
              exercise: {
                kind: "several",
                prompt: "Which of these are true of your byte-pair tokeniser?",
                options: [
                  { text: "A token can start with a space", right: true, why: "True. The lab's byte-pair fitting groups a space with the word after it, so “ the” can be one token." },
                  { text: "Its vocabulary has 300 entries", right: true, why: "True. You asked for 300: the 256 single bytes plus 44 learned joins." },
                  { text: "Every English word is exactly one token", right: false, why: "Not so. Only tokens it learned are single tokens; a word it never joined is spelt out in smaller tokens or single bytes." },
                  { text: "It can cut text it never saw in fitting", right: true, why: "True. It starts from all 256 byte values, so any text can be written as bytes, even with no joins at all." },
                ],
                hint: "Try a word from the sample and a made-up word in the box.",
              },
            },
          ],
        },
        {
          id: "tokens-to-numbers",
          title: "Tokens become numbers",
          summary: "Every token has an ID, and every ID picks a row of learned numbers: train a tiny model to see its rows.",
          minutes: 9,
          makes: "a short training run",
          tokeniser: { type: "bpe", vocab_size: 300 },
          learningPath: "embeddings",
          steps: [
            {
              id: "ids",
              title: "Each token has a number",
              text: [
                "Under each box is the token's ID: its number in the vocabulary. The model never sees the text, only these IDs.",
              ],
              terms: [["ID", "Token id"], ["vocabulary", "Vocabulary"]],
              widget: { kind: "encode", text: "a hen and a hen" },
              exercise: {
                kind: "choose",
                prompt: "“ hen”, with its space, appears twice in “a hen and a hen”. What happens to its IDs?",
                options: [
                  { text: "Both copies get the same IDs", right: true, why: "Right. An ID names a piece of text, not a place in a sentence, so the same token gets the same ID wherever it is. Careful, though: “hen” with no space in front is a different token, with a different ID." },
                  { text: "The second copy gets higher IDs", right: false, why: "No. IDs are not counted along the sentence: the ID belongs to the token itself and stays the same everywhere." },
                  { text: "It depends on the words around it", right: false, why: "No. Your tokeniser cuts the text at spaces first and then cuts each part the same way every time, so the neighbours never change how “ hen” is cut." },
                ],
                hint: "Look at the boxes above for the two copies of “ hen”.",
              },
            },
            {
              id: "byte-ids",
              facts: ["bpe_first_join_id"],
              title: "Bytes come first",
              text: [
                "In a byte-pair tokeniser, IDs 0 to 255 are the single bytes, and the joined tokens are numbered from 256 in the order fitting learned them.",
                "The letter “a” on its own is one byte.",
              ],
              terms: [["byte", "Byte"]],
              widget: { kind: "encode", text: "the cat sat" },
              exercise: {
                kind: "fill",
                prompt: "What ID does your tokeniser give to “a” on its own?",
                answer: { kind: "computed", compute: { kind: "token-id", text: "a" }, tolerance: 0 },
                why: "The ID of a single byte is the byte's own value, and “a” is stored as the byte 97 in UTF-8, the way the lab writes text as bytes.",
                hint: "Type a single a into the box above and read the number under it.",
              },
            },
            {
              id: "vocabulary-size",
              title: "The size of the vocabulary",
              text: [
                "The number of entries in the vocabulary is called V. Type an ID into the box to see which token in your tokeniser's vocabulary it names.",
              ],
              terms: [["V", "Vocabulary"]],
              widget: { kind: "vocab", start: 97 },
              exercise: {
                kind: "fill",
                prompt: "What is the largest ID your tokeniser has? Try IDs in the box until one is refused.",
                answer: { kind: "computed", compute: { kind: "largest-id" }, tolerance: 0 },
                why: "IDs start at 0, so V entries are numbered 0 to V − 1, and there is no ID beyond the last entry: the vocabulary is fixed once the tokeniser is made.",
                hint: "IDs start at 0. Try your vocabulary size V, then one less.",
              },
            },
            {
              id: "label-not-meaning",
              title: "An ID is a label",
              text: [
                "An ID is like a cloakroom ticket: it tells you which coat, nothing about the coat. Look up 260 and then 290 in your own tokeniser.",
              ],
              widget: { kind: "vocab", start: 260 },
              exercise: {
                kind: "choose",
                prompt: "Your tokeniser gave one token the ID 290 and another the ID 260. What does that tell you?",
                options: [
                  { text: "Only that both are joined tokens, and 260 was learned earlier in fitting", right: true, why: "Right. IDs from 256 number the joins in the order they were learned. The number says nothing about importance or meaning." },
                  { text: "The token with ID 290 is more important", right: false, why: "No. IDs are labels, not scores. A bigger ID is not worth more." },
                  { text: "The two tokens mean similar things, because their IDs are close", right: false, why: "No. An ID carries no meaning at all, so close numbers say nothing about the tokens; any meaning a model uses has to be learned in its weights." },
                ],
                hint: "Read what the box says each of the two IDs was made from, and when.",
              },
            },
            {
              id: "train-short",
              facts: ["training_lesson_steps"],
              title: "Train a tiny model",
              text: [
                "The rows of learned numbers live inside a model, so to see them you need one. The short training experiment trains a Tiny GPT on your dataset for 24 updates, on this computer's CPU.",
              ],
              terms: [["Tiny GPT", "Tiny GPT"], ["CPU", "CPU"], ["updates", "Training steps"]],
              exercise: {
                kind: "doit",
                task: "Open the short training experiment, check that it chose your dataset and tokeniser, and press Start short training run. Come back when the run has finished.",
                check: { name: "run_finished", params: { min_steps: 24 } },
                go: { href: "/train/lesson", label: "Open the short training experiment" },
                hint: "If another run is training, yours waits in the queue and starts after it.",
                afterwards: "Your model has had 24 updates: each one compared its guesses with the real next tokens and nudged its weights.",
              },
            },
            {
              id: "embedding",
              title: "From an ID to numbers the model can use",
              text: [
                "Inside the model, each ID picks one row of a learned table. That row, a list of numbers, is the token's embedding. Here is a row of your own model's table.",
                "Training adjusts these rows, so tokens used in similar ways can end up with similar rows. Your model has had few updates, so its nearest rows may look unrelated.",
              ],
              terms: [["embedding", "Embedding"], ["list of numbers", "Vector"]],
              widget: { kind: "embedding", text: " water" },
              exercise: {
                kind: "fill",
                prompt: "Every row has the same length, the model's width. How many numbers are in each row of your model's table?",
                answer: { kind: "computed", compute: { kind: "embedding-width" }, tolerance: 0 },
                why: "The ID is one whole number that only chooses the row; the embedding is the whole row, one learned number for each unit of the model's width.",
                hint: "Count the cells, or read the line above them. Try another word: its row has the same length.",
              },
            },
            {
              id: "order",
              title: "Put it together",
              text: ["You have followed text all the way to the numbers the model calculates with."],
              exercise: {
                kind: "order",
                prompt: "Put these in the order text passes through them.",
                items: ["Text", "Tokens", "Token IDs", "Embedding rows", "The model's layers"],
                why: "The tokeniser cuts text into tokens and gives each its ID; the model looks up each ID's row in its embedding table, and its layers calculate with those rows.",
                hint: "Start with what you type, end inside the model.",
              },
            },
          ],
        },
      ],
    },
    {
      id: "one-token-at-a-time",
      title: "Writing one token at a time",
      lessons: [
        {
          id: "next-token",
          title: "Guessing the next token",
          summary: "Compare your guess with your own model's chances, and see where the chances come from.",
          minutes: 5,
          learningPath: "inference-and-generation",
          steps: [
            {
              id: "one-question",
              title: "The one question a model answers",
              text: [
                "A language model answers one question: given these tokens, how likely is each possible next token?",
                "Here is your own model's answer after a phrase from the sample, its likeliest tokens first. Everything it writes is built from answers like this one.",
              ],
              terms: [["language model", "Language model"]],
              widget: { kind: "odds", prompt: "Most of what people call preparedness is ordinary" },
              exercise: {
                kind: "fill",
                prompt: "For this one prediction, how many chances did your model give in all, the ones not drawn as bars included?",
                answer: { kind: "computed", compute: { kind: "vocab-size" }, tolerance: 0 },
                why: "One chance for every token in its vocabulary, V in all, adding up to 1. The model gives no answer except these chances; picking one token from them is a separate step.",
                hint: "Read the line under the bars.",
              },
            },
            {
              id: "guess",
              title: "Your guess against your model's",
              text: [
                "Here is a phrase from the sample with its last word left off. You know what comes next. Does your model?",
              ],
              exercise: {
                kind: "predict",
                prompt: "Type the next token you expect after “Keep it somewhere cool and”.",
                reveal: { kind: "next-token", prompt: "Keep it somewhere cool and" },
                afterwards: "These are your model's own chances, calculated now from its saved weights. A model that knew nothing would give every token the same chance, 1 ÷ V; compare that with its top token.",
                hint: "In the sample the phrase ends “cool and dark”. With byte-pair tokens, the next token may start with a space.",
              },
            },
            {
              id: "uniform",
              title: "Knowing nothing, in numbers",
              text: [
                "A model that has learned nothing would share its chances equally among all V tokens.",
                "Your run's page draws its loss at each update: how far its chances were from the real next tokens.",
              ],
              terms: [["V", "Vocabulary"], ["loss", "Loss"]],
              widget: { kind: "run-link", view: "page", label: "See your run's loss on its page" },
              exercise: {
                kind: "fill",
                prompt: "For your tokeniser, what chance would each token get? Give a decimal or a fraction such as 1/300.",
                answer: { kind: "computed", compute: { kind: "uniform" }, tolerance: 0.00005 },
                why: "One chance shared equally by V tokens is 1 ÷ V each. Training is what moves a model's chances away from this.",
                hint: "Divide 1 by your vocabulary size.",
              },
            },
            {
              id: "scores",
              title: "Scores, then chances",
              text: [
                "The model first gives every token a score, called a logit. Softmax then turns the scores into chances that are all positive and add up to 1.",
              ],
              terms: [["logit", "Logit"], ["Softmax", "Softmax"]],
              widget: { kind: "odds", prompt: "Keep it somewhere cool and", scores: true },
              exercise: {
                kind: "several",
                prompt: "Which are true of softmax?",
                options: [
                  { text: "A higher score always gets a higher chance", right: true, why: "True. Softmax keeps the order of the scores: the highest logit gets the highest chance." },
                  { text: "The chances add up to 1", right: true, why: "True. That is what makes them chances: across the whole vocabulary they sum to 1." },
                  { text: "A negative score gets a negative chance", right: false, why: "No. Softmax raises e to the power of each score, which is always positive, so every chance is above 0, however low the score." },
                ],
                hint: "Softmax uses e to the power of each score, then divides by the total.",
              },
            },
            {
              id: "where-from",
              title: "Where the chances come from",
              text: ["Nothing outside your lab took part in that prediction. Explore shows the same chances, and what happens inside the model on the way to them."],
              widget: { kind: "run-link", view: "explore", label: "Look inside your model in Explore" },
              exercise: {
                kind: "choose",
                prompt: "Where did your model's chances come from?",
                options: [
                  { text: "Its saved weights, calculated with your phrase", right: true, why: "Right. The lab loaded your run's latest saved checkpoint and ran your phrase through it on this computer." },
                  { text: "A count of which words followed this phrase in the sample", right: false, why: "Not here. Counting what followed is how an n-gram model predicts. Your GPT calculates with learned weights, and it can give chances for text it never saw." },
                  { text: "A search on the internet", right: false, why: "No. The lab connects out only when you ask it to, and inference needs nothing but the saved weights." },
                ],
                hint: "What did training change?",
              },
            },
          ],
        },
        {
          id: "sampling",
          title: "Picking a token: sampling and temperature",
          summary: "How the lab turns chances into one token, and what temperature changes.",
          minutes: 6,
          learningPath: "inference-and-generation",
          steps: [
            {
              id: "draw",
              title: "One token from many chances",
              text: [
                "Writing needs one actual token. The lab picks at random in proportion to the chances: a token with a chance of 0.4 is picked about 4 times in 10.",
                "Draw 100 tokens from your own model's chances, and compare how often each was drawn with its chance.",
              ],
              widget: { kind: "draws", prompt: "A household that keeps water in the" },
              exercise: {
                kind: "try",
                prompt: "Draw 100 tokens, then draw again. Look for a token with a small chance that was drawn anyway.",
                afterwards: "Any token with a chance above 0 can be drawn, and unlikely ones are drawn rarely. Always taking the top token is a different rule, called greedy, which the lab uses at temperature 0.",
              },
            },
            {
              id: "predict-temperature",
              title: "Turning the temperature down",
              text: [
                "Before picking, the lab divides every score by the temperature. At temperature 1 the model's own chances are used.",
              ],
              terms: [["temperature", "Temperature"]],
              exercise: {
                kind: "predict",
                prompt: "At temperature 0.5 instead of 1, what happens to your model's top token's chance after “Three days is long enough for most interruptions to”?",
                reveal: { kind: "temperature", prompt: "Three days is long enough for most interruptions to", temperature: 0.5 },
                options: [
                  { text: "It goes up", right: true, why: "Dividing by less than 1 widens the gaps between scores, so the favourite takes more of the chance." },
                  { text: "It goes down", right: false, why: "That happens above 1: dividing by more than 1 narrows the gaps and spreads the chance out." },
                  { text: "It stays the same", right: false, why: "Only at temperature 1 is nothing changed; any other temperature changes the gaps between scores." },
                ],
                afterwards: "Both sets of chances came from your model just now. A lower temperature makes the favourite more likely, so the writing gets more predictable and more repetitive.",
                hint: "Dividing scores by 0.5 doubles the gaps between them.",
              },
            },
            {
              id: "try-temperature",
              facts: ["greedy_below"],
              title: "Try other temperatures",
              text: [
                "Choose a temperature to see your model's chances after the same phrase.",
              ],
              widget: { kind: "odds", prompt: "Three days is long enough for most interruptions to", temperatures: [0, 0.5, 1, 2] },
              exercise: {
                kind: "choose",
                prompt: "At temperature 0, what does the lab do?",
                options: [
                  { text: "Always takes the highest-scoring token", right: true, why: "Right. The lab treats any temperature below 0.0001 as 0 and gives all of the chance to the highest score. This is greedy picking, and a seed makes no difference to it." },
                  { text: "Picks any token with equal chance", right: false, why: "That is closer to a very high temperature, where the gaps between scores shrink towards nothing." },
                  { text: "Refuses to write", right: false, why: "No. Temperature 0 is allowed; the lab just stops drawing at random." },
                ],
                hint: "Choose 0 above and look at the bars.",
              },
            },
            {
              id: "no-knowledge",
              title: "What temperature cannot do",
              text: ["Temperature only reshapes the chances the model already gives."],
              exercise: {
                kind: "choose",
                prompt: "Does a higher temperature teach your model anything new?",
                options: [
                  { text: "No: it changes only how the next token is picked", right: true, why: "Right. The weights are untouched. Temperature spreads or sharpens the same chances; only training changes what the model knows." },
                  { text: "Yes: it lets the model use more of what it read", right: false, why: "No. A higher temperature makes unlikely tokens more likely to be picked, nothing more." },
                ],
                hint: "Which numbers does temperature act on?",
              },
            },
            {
              id: "top-k",
              title: "Cutting off the long tail",
              text: [
                "Top-k keeps only the k most likely tokens and gives every other token a chance of exactly 0 before picking. Try it on your own model's chances.",
              ],
              terms: [["Top-k", "Top-k"]],
              widget: { kind: "odds", prompt: "Three days is long enough for most interruptions to", topKs: [1, 3] },
              exercise: {
                kind: "choose",
                prompt: "With top-k set to 1, what does picking do?",
                options: [
                  { text: "Always takes the top token, like greedy", right: true, why: "Right. With one token kept, it has all the chance, so every draw lands on it." },
                  { text: "Picks one token at random from all of them", right: false, why: "No. Top-k 1 rules out every token except the most likely one." },
                ],
                hint: "Choose Top-k 1 above and look at the bars.",
              },
            },
            {
              id: "loop",
              title: "From one token to a paragraph",
              text: [
                "One pick gives one token. A whole reply is a loop: run the tokens so far through the model, turn its scores into chances, pick one token, add it to the end, and go round again.",
                "Take the turns yourself on your own model, at temperature 0, where the lab always picks the likeliest token.",
              ],
              terms: [["loop", "Generation loop"]],
              widget: { kind: "loop", starter: "Keep the water", turns: 5 },
              exercise: {
                kind: "try",
                prompt: "Take five turns, and watch each picked token become part of what the model reads on the next.",
                afterwards: "This is the loop in server/modellab/model/sampling.py: predict, reshape with temperature and top-k, pick, append. Each new token becomes part of the input for the next turn, which is how one prediction at a time becomes a paragraph.",
              },
            },
          ],
        },
        {
          id: "context-window",
          title: "What the model can see: the context window",
          summary: "A model reads only its last so many tokens.",
          minutes: 5,
          learningPath: "inference-and-generation",
          steps: [
            {
              id: "window",
              facts: ["tiny_context"],
              title: "A fixed window",
              text: [
                "A model can read only so many tokens at once: its context length. The Tiny preset and the short training run both use 64.",
                "This prompt is the first three sentences of the sample's first paragraph.",
                "“" + SAMPLE_OPENING + "”",
              ],
              terms: [["context length", "Context length"]],
              exercise: {
                kind: "predict",
                prompt: "How many of its tokens will your model read?",
                reveal: { kind: "context-cut", prompt: SAMPLE_OPENING },
                afterwards: "The model reads at most its context length. The lab keeps the last tokens of a longer prompt, because what comes next depends most on the end of the text.",
                hint: "No more than the context length.",
              },
            },
            {
              id: "drop-the-start",
              title: "Outside the window",
              text: [
                "Here is the same text, cut into your model's tokens. Drag the slider to drop tokens from its start, and watch which tokens your model still reads and how its chances for the next token change.",
              ],
              widget: { kind: "window", text: SAMPLE_OPENING },
              exercise: {
                kind: "fill",
                prompt: "How many tokens can you drop from the start before your model's chances change?",
                answer: { kind: "computed", compute: { kind: "out-of-window", text: SAMPLE_OPENING }, tolerance: 0 },
                why: "The tokens before the window are never read, so dropping them changes nothing: that is the text's tokens minus the context length, or 0 when the whole text fits in the window. Drop one more and a token the model read is gone, so its chances change.",
                hint: "Drop tokens until the line above the bars says the chances are different, then go back one.",
              },
            },
            {
              id: "which-end",
              title: "Which end is kept",
              text: ["When a prompt is too long, something has to go. The lab can run your model on just the first tokens of this text, or on just the last ones, and compare both with the whole text."],
              terms: [["cut", "Truncation"]],
              exercise: {
                kind: "predict",
                prompt: "Which gives the same chances as the whole text: only its first tokens, or only its last, as many as your model's window holds?",
                reveal: { kind: "window-ends", prompt: SAMPLE_OPENING },
                options: [
                  { text: "Only its last tokens", right: true, why: "The lab cuts a long prompt to its last tokens (server/modellab/inspect/service.py, resolve_prompt), so the model still sees what it is continuing." },
                  { text: "Only its first tokens", right: false, why: "Keeping the start would throw away the very text the model is meant to continue, so the lab keeps the end instead (server/modellab/inspect/service.py, resolve_prompt)." },
                  { text: "Neither: the whole text gives other chances", right: false, why: "The model cannot read more than its window, so the whole text and its last window-full of tokens are the same prompt to it." },
                ],
                afterwards: "Both cut prompts and the whole text went through your model just now. The next token follows the end of the text, so the end is what the lab keeps.",
                hint: "The next token follows the end of the text.",
              },
            },
            {
              id: "budget",
              title: "Reading limit and writing limit",
              text: [
                "A reply also has a budget: the most new tokens one request may write. That is a separate limit from the context.",
                "Predict, then the lab has your model write 500 tokens after the sample's opening, at temperature 0, and counts the tokens it read for its 100th new token and for its 500th.",
              ],
              terms: [["budget", "Reply budget"]],
              exercise: {
                kind: "predict",
                prompt: "You raise the reply budget from 100 to 500 new tokens. What changes?",
                reveal: { kind: "budget", prompt: SAMPLE_OPENING, budgets: [100, 500] },
                options: [
                  { text: "The reply may be longer; the model still reads only its context", right: true, why: "The budget limits how much is written. As the text grows past the context, the earliest tokens fall out of what the model reads." },
                  { text: "The model can read five times as much", right: false, why: "How much the model reads is fixed by its context length, set when it was trained; a bigger budget only lets the text grow further past it." },
                ],
                afterwards: "Both counts came from your model just now. However long the text grows, each new token is predicted from at most the model's context length of tokens, the last ones.",
                hint: "One limit is on reading, the other on writing.",
              },
            },
            {
              id: "longer-context",
              title: "Seeing further back",
              facts: ["tiny_context"],
              text: [
                "A model that reads more can use more of a long prompt. The window counts tokens, not characters, so how much text it holds depends on the tokeniser as well.",
                "The lab will cut the sample's opening with your own tokeniser and count its characters beside its tokens.",
              ],
              exercise: {
                kind: "predict",
                prompt: "A window of 64 tokens, the Tiny preset's: about how many characters of the sample's opening do you expect it to hold with your tokeniser?",
                reveal: { kind: "context-chars", text: SAMPLE_OPENING, window: 64 },
                afterwards: "So two things let a model use more of a long prompt: training it with a longer context length, which is part of its shape, and a tokeniser with longer tokens, which fits more text into the same number of tokens. A higher temperature or a bigger reply budget changes neither.",
                hint: "A character tokeniser makes one token of each character; a byte-pair or whole-word tokeniser often makes one token of several.",
              },
            },
          ],
        },
      ],
    },
    {
      id: "build",
      title: "Build",
      lessons: [
        {
          id: "build-continue",
          title: "Build: a model that continues your phrase",
          summary: "Train your own tiny model for longer, then have it continue your words.",
          minutes: 10,
          build: true,
          makes: "a run of 500 updates",
          steps: [
            {
              id: "checklist",
              title: "What you have made so far",
              text: [
                "Each line is checked against your lab now.",
              ],
              widget: {
                kind: "checklist",
                items: [
                  { label: "A dataset", check: { name: "dataset_ready", params: {} }, go: { href: "/datasets?new=sample", label: "Make one" } },
                  { label: "A byte-pair tokeniser with a vocabulary of 300", check: { name: "tokeniser_ready", params: { type: "bpe", vocab_size: 300 } }, go: { href: "/tokenisers", label: "Make one" } },
                  { label: "A finished run of at least 24 updates", check: { name: "run_finished", params: { min_steps: 24 } }, go: { href: "/train/lesson", label: "Train one" } },
                ],
              },
            },
            {
              id: "train-own",
              title: "Train for longer",
              text: [
                "24 updates is only a start. Train a run of your own for 500 updates, the Train form's default, on the same dataset and tokeniser.",
              ],
              terms: [["run", "Run"]],
              exercise: {
                kind: "doit",
                task: "Open Train's “A run of your own”, where your newest dataset and tokeniser are chosen. Press Tiny, leave the rest (500 training steps) and press Start training. Come back when it has finished.",
                check: { name: "run_finished", params: { min_steps: 500 } },
                fresh: true,
                go: { href: "/train", label: "Open A run of your own" },
                hint: "The run's page shows each update as it happens. Training runs on even if you leave the page.",
                afterwards: "Your newest finished run has had at least 500 updates. The widgets in the next steps use your newest run, and each says which saved update it reads.",
              },
            },
            {
              id: "continue",
              title: "Your phrase, continued",
              text: [
                "Type the start of a sentence. Your model will continue it, one token at a time, with the loop you put in order earlier.",
              ],
              widget: { kind: "continue", starter: "Keep the water", temperatures: [0.8] },
              exercise: {
                kind: "try",
                prompt: "Press Continue my phrase.",
                afterwards: "Every token was picked from your model's chances, then added to the text for the next prediction.",
              },
            },
            {
              id: "why-fragments",
              title: "Reading what it wrote",
              text: ["Your model learned from one short guide and nothing else. Chat writes with the same loop: it lays your message out as a script (“You: …”, then “Model:”) and lets your model continue it."],
              widget: { kind: "run-link", view: "chat", label: "Chat with your model" },
              exercise: {
                kind: "choose",
                prompt: "Why are some of its words broken or made up?",
                options: [
                  { text: "It is tiny and has seen only the sample, so its chances are rough", right: true, why: "Right. It has learned which tokens tend to follow which in one short text; it has no knowledge beyond that and makes many unlikely picks." },
                  { text: "The tokeniser lost some letters", right: false, why: "No. Decoding joins the picked tokens' bytes back into text; an odd word is what the model picked, token by token." },
                  { text: "Something went wrong with the run", right: false, why: "Not necessarily. Fragments are what a model this small, trained this briefly, writes." },
                ],
                hint: "Think about what it has read.",
              },
            },
            {
              id: "compare-temperatures",
              title: "Cooler and warmer",
              text: [
                "Continue the same phrase at a low and a high temperature, and compare.",
              ],
              widget: { kind: "continue", starter: "Keep the water", temperatures: [0, 1.5] },
              exercise: {
                kind: "try",
                prompt: "Continue your phrase at both temperatures.",
                afterwards: "At 0 the lab takes the top token every time, so the same phrase gives the same text each time. At 1.5 the chances are spread out, so unlikely tokens turn up more often. A � is a single byte it picked that is not a whole character on its own.",
              },
            },
            {
              id: "done",
              title: "What you can now explain",
              text: [
                "You turned text into tokens, trained a model on them and watched it write. After this check, the end of the lesson lists what you can now explain, with your own lab as the example.",
              ],
              exercise: {
                kind: "several",
                prompt: "Last check: which of these did your model do to write each token?",
                options: [
                  { text: "Read the token IDs of the text so far", right: true, why: "Yes: the IDs, cut to its context length, are all it reads." },
                  { text: "Gave a chance to every token in its vocabulary", right: true, why: "Yes: V chances, adding up to 1." },
                  { text: "Picked one token in proportion to those chances", right: true, why: "Yes, reshaped first by the temperature." },
                  { text: "Looked the answer up in the dataset", right: false, why: "No. After training, the model needs only its weights; the dataset is not read when it writes." },
                ],
                hint: "Think of the loop you put in order.",
              },
            },
          ],
        },
      ],
    },
  ],
} as const satisfies Course;
