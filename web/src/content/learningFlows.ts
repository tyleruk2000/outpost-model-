import type { FlowStep } from "../components/LearningFlow";
import type { LearningTopic } from "./learning";

const step = (visual: NonNullable<FlowStep["visual"]>, label: string, detail: string, why: string, passes?: string): FlowStep =>
  ({ visual, label, detail, why, ...(passes ? { passes } : {}) });

export const learningFlows = {
  datasets: [
    step("text", "Choose sources", "Sample text, files or notes", "These examples determine which patterns the model can practise."),
    step("layers", "Prepare text", "Apply your cleaning choices", "Unwanted text becomes practice material too unless you remove it."),
    step("split", "Split and save", "Practice text and held-back text", "Held-back text checks predictions without being used to adjust the model."),
    step("pieces", "Tokenise", "Cut text into numbered tokens", "The model calculates with numbers rather than reading letters directly."),
  ],
  tokenisers: [
    step("text", "Text", "Include spaces and punctuation", "Spaces and punctuation change the sequence the model reads."),
    step("pieces", "Tokens", "Characters, whole words or byte-pair tokens", "The chosen method determines which tokens have entries in the vocabulary."),
    step("lookup", "Token IDs", "Look up each token’s number", "Each ID selects the matching row of numbers inside the model."),
    step("layers", "Model input", "Pass the sequence of IDs on", "Keeping the order lets the model use what came before each token."),
  ],
  train: [
    step("text", "Examples", "Read a group of token sequences", "Examples supply both starting text and the correct next token.",
      "Token IDs: the inputs, and the same IDs shifted one place as targets."),
    step("scores", "Prediction", "Score possible next tokens", "The model must make a guess before you can measure its error.",
      "A score for every vocabulary token at each position."),
    step("compare", "Measure error", "Check the actual next token", "The penalty tells training how poorly the guesses matched the examples.",
      "The batch's average loss, worked backwards into one gradient per weight."),
    step("adjust", "Update weights", "Adjust numbers, then repeat", "Changing these numbers is how the model learns from its mistakes."),
  ],
  runs: [
    step("adjust", "Train", "Start an experiment", "A controlled experiment lets you test one training choice.",
      "Losses, samples and the list of saves, written as training goes."),
    step("record", "Run record", "Watch progress and samples", "Records let you compare results instead of relying on memory.",
      "The saved steps it lists, one of which you choose."),
    step("save", "Checkpoint", "Save the model at one step", "A saved copy lets you return to the model as it was at that point.",
      "The weights saved at that step."),
    step("inspect", "Explore or Chat", "Inspect or try the saved model", "Trying saved models connects the measurements to their actual predictions."),
  ],
  explore: [
    step("text", "Prompt", "Starting text becomes token IDs", "Predictions depend on the starting text the model can see.",
      "The prompt's token IDs."),
    step("lookup", "Embeddings", "Look up lists of numbers", "Learned number lists give the layers values they can calculate with.",
      "One list of numbers per position."),
    step("layers", "Model layers", "Update the numbers in stages", "Each stage can combine and transform information from the input.",
      "The last layer's numbers, turned into a score for each vocabulary token."),
    step("scores", "Next-token odds", "A chance for each possible token", "The chances show alternatives, including those that were not chosen."),
  ],
  chat: [
    step("chat", "Conversation", "Text supplied for this reply", "The supplied conversation gives the model context for this reply.",
      "The conversation as token IDs, cut to the model's context."),
    step("scores", "Predict one token", "Use the saved model’s weights", "Chat needs a score for each possible next token before it can choose one.",
      "One token, drawn from those scores."),
    step("append", "Add the token", "Extend the growing reply", "The following prediction needs to know which token was just chosen.",
      "The input with the new token on the end."),
    step("repeat", "Repeat or stop", "Use the longer input next time", "Repeated predictions build text; stopping prevents an endless reply."),
  ],
  // No map or patterns row: the Map's clickable layer diagram and its pattern table are the
  // pictures there, and a "Question → Application → Response" row only repeated their words.
  // No downloads, storage, settings or resources row either: each repeated its page's words
  // ("Source → Transfer → Local files"), and the page below shows the real thing: the
  // transfers with their progress, the disk and saved steps by size, a reply from the local
  // chat API, and the tools by topic.
} satisfies Partial<Record<LearningTopic, FlowStep[]>>;

/** Short definitions for the six learning steps, with the reason for each action. */
export const introductions: Partial<Record<LearningTopic, string>> = {
  datasets: "A dataset is a collection of text. Your model practises on one part. You keep another part back to check its guesses on text it hasn’t practised on.",
  tokenisers: "A tokeniser cuts text into tokens (words, parts of words or single characters) and gives each token a number, its ID. The model uses each ID to look up the numbers that represent the token.",
  train: "During training the model practises guessing the next token, the next piece of text. It checks what really followed, then adjusts the numbers that shape its guesses.",
  runs: "A run is one training experiment. Open its record to compare guesses on practice text with guesses on text you kept back.",
  explore: "A checkpoint is a saved copy of the model. Give it some starting text, called a prompt, to see which tokens it thinks might come next.",
  chat: "Chat uses a saved model to write a reply one token at a time. Each new token becomes part of what the model reads for its next guess.",
};

export const firstActions = {
  datasets: "Choose Try the built-in sample to start with text already on this machine.",
  tokenisers: "Choose New tokeniser and select your dataset.",
  train: "Select your dataset and tokeniser, then try the Tiny preset.",
  runs: "Open a run and compare two points on its loss chart.",
  explore: "Choose a saved step and run a short prompt.",
  chat: "Choose a saved model and send it a short message.",
  map: "Select a layer to see what it does.",
  patterns: "Choose a row in the table to open its card.",
  downloads: "If a transfer is listed below, open it to see its progress. If you have not started a transfer, choose a source in Datasets. If this list cannot load, use Try again to check existing work first.",
  storage: "Check Local disk to see how much space is free.",
  settings: "Read Local chat API to see how another program can request a reply.",
  resources: "Choose a tool related to a question from your experiment.",
} satisfies Record<LearningTopic, string>;
