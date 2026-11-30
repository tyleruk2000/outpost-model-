import type { FlowStep } from "../components/LearningFlow";
import type { LearningTopic } from "./learning";

const step = (label: string, detail: string): FlowStep => ({ label, detail });
export const learningFlows: Partial<Record<LearningTopic, FlowStep[]>> = {
  datasets: [step("Choose sources", "Sample, files or other text"), step("Prepare text", "Read and apply your cleaning choices"), step("Split and save", "Practice text + held-back checks"), step("Next: tokenise", "Give the text numbered pieces")],
  tokenisers: [step("Text", "Keep spaces and punctuation"), step("Pieces", "Characters or learned groups of bytes"), step("Token IDs", "Look up each piece’s number"), step("Model input", "The model works with those IDs")],
  train: [step("Examples", "A group of token sequences"), step("Prediction", "Chances for the next token"), step("Measure error", "Compare with the actual next token"), step("Update weights", "Adjust numbers, then repeat")],
  runs: [step("Train page", "Start an experiment"), step("Run record", "Watch progress and samples here"), step("Checkpoint", "Save a model at one step"), step("Explore or Chat", "Inspect or use that saved model")],
  explore: [step("Prompt", "Starting text becomes token IDs"), step("Embeddings", "IDs become lists of numbers"), step("Model layers", "Transform and combine the numbers"), step("Next-token odds", "A chance for each possible piece")],
  chat: [step("Conversation", "Text supplied for this reply"), step("Predict one token", "Use the saved model’s weights"), step("Add the token", "Decode it into the growing reply"), step("Repeat or stop", "A later prediction can read that token")],
};
