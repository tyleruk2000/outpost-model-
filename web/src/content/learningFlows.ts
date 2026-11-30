import type { FlowStep } from "../components/LearningFlow";
import type { LearningTopic } from "./learning";

const step = (visual: NonNullable<FlowStep["visual"]>, label: string, detail: string): FlowStep => ({ visual, label, detail });

export const learningFlows = {
  datasets: [
    step("text", "Choose sources", "Sample text, files or notes"),
    step("layers", "Prepare text", "Apply your cleaning choices"),
    step("split", "Split and save", "Practice text and held-back text"),
    step("pieces", "Tokenise", "Cut text into numbered pieces"),
  ],
  tokenisers: [
    step("text", "Text", "Include spaces and punctuation"),
    step("pieces", "Pieces", "Characters or groups of bytes"),
    step("lookup", "Token IDs", "Look up each piece’s number"),
    step("layers", "Model input", "Pass the sequence of IDs on"),
  ],
  train: [
    step("text", "Examples", "Read a group of token sequences"),
    step("scores", "Prediction", "Score possible next tokens"),
    step("compare", "Measure error", "Check the actual next token"),
    step("adjust", "Update weights", "Adjust numbers, then repeat"),
  ],
  runs: [
    step("adjust", "Train", "Start an experiment"),
    step("record", "Run record", "Watch progress and samples"),
    step("save", "Checkpoint", "Save the model at one step"),
    step("inspect", "Explore or Chat", "Inspect or try the saved model"),
  ],
  explore: [
    step("text", "Prompt", "Starting text becomes token IDs"),
    step("lookup", "Embeddings", "Look up lists of numbers"),
    step("layers", "Model layers", "Update the numbers in stages"),
    step("scores", "Next-token odds", "A chance for each possible piece"),
  ],
  chat: [
    step("chat", "Conversation", "Text supplied for this reply"),
    step("scores", "Predict one token", "Use the saved model’s weights"),
    step("append", "Add the token", "Extend the growing reply"),
    step("repeat", "Repeat or stop", "Use the longer input next time"),
  ],
  map: [
    step("chat", "Question", "A person supplies the input"),
    step("layers", "Application", "Code prepares a model request"),
    step("text", "Response", "The screen shows the reply"),
  ],
  downloads: [
    step("text", "Source", "Choose what to fetch"),
    step("record", "Transfer", "Follow its progress"),
    step("save", "Local files", "Use the data on this machine"),
  ],
  storage: [
    step("layers", "Training", "Build a model over many steps"),
    step("save", "Saved steps", "Keep copies of the weights"),
    step("inspect", "Storage", "Inspect locations and file sizes"),
  ],
  settings: [
    step("chat", "Another program", "Send a chat request"),
    step("layers", "Local chat API", "Use the selected saved model"),
    step("text", "Reply", "Return the generated text"),
  ],
  resources: [
    step("inspect", "Choose a topic", "Start with your question"),
    step("lookup", "Find a resource", "Read what each tool offers"),
    step("compare", "Compare", "Relate it to your experiment"),
  ],
} satisfies Record<LearningTopic, FlowStep[]>;

/** Short definitions for the six learning steps, with the reason for each action. */
export const introductions: Partial<Record<LearningTopic, string>> = {
  datasets: "A dataset is a collection of text. Your model practises on one part. You keep another part back to check its guesses on text it hasn’t practised on.",
  tokenisers: "A tokeniser cuts text into pieces called tokens and gives each piece a number, its ID. The model uses each ID to look up the numbers that represent the piece.",
  train: "During training the model practises guessing the next piece of text. It checks what really followed, then adjusts the numbers that shape its guesses.",
  runs: "A run is one training experiment. Open its record to compare guesses on practice text with guesses on text you kept back.",
  explore: "A checkpoint is a saved copy of the model. Give it some starting text, called a prompt, to see which pieces it thinks might come next.",
  chat: "Chat uses a saved model to write a reply one piece, or token, at a time. Each new piece becomes part of what the model reads for its next guess.",
};

export const firstActions = {
  datasets: "Choose New dataset to start with the built-in sample.",
  tokenisers: "Choose New tokeniser and select your dataset.",
  train: "Select your dataset and tokeniser, then try the Tiny preset.",
  runs: "Open a run and compare two points on its loss chart.",
  explore: "Choose a saved step and run a short prompt.",
  chat: "Choose a saved model and send it a short message.",
  map: "Select a layer to see what it does.",
  downloads: "Open a transfer to see its progress.",
  storage: "Check Local disk to see how much space is free.",
  settings: "Read Local chat API to see how another program can request a reply.",
  resources: "Choose a tool related to a question from your experiment.",
} satisfies Record<LearningTopic, string>;
