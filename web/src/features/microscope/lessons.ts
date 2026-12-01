import { guideHref } from "../guides/guideSlugs";
import type { StageId } from "./paths";

interface Lesson {
  title: string;
  action: string;
  what: string;
  why: string;
  input: string;
  output: string;
  fixed: string;
  before: string;
  training: string;
  inference: string;
  guide: string;
}

export const lessons: Record<StageId, Lesson> = {
  text: {
    title: "Saved text",
    action: "Gather examples",
    what: "The lab prepares a collection of writing and splits it into training and validation text.",
    why: "The training examples supply the next pieces to predict. Holding some writing back lets the lab check guesses on examples it did not train on.",
    input: "Text from the chosen dataset sources.",
    output: "Prepared training and validation text. Original source text is available only where it was retained.",
    fixed: "Training uses the prepared text recorded with the run.",
    before: "The text can be ready before the network has weights.",
    training: "The lab turns the prepared training split into batches. The held-out split is used to check the model.",
    inference: "The model starts with the text you give it and uses the saved weights to predict what comes next.",
    guide: guideHref("docs/data-pipeline.md"),
  },
  tokeniser: {
    title: "Tokeniser",
    action: "Cut into pieces",
    what: "The tokeniser cuts writing into pieces and looks up a number for each one.",
    why: "A fixed vocabulary gives the network a consistent set of pieces to work with.",
    input: "Text and the fitted tokeniser's vocabulary and rules.",
    output: "A sequence of token pieces with their corresponding IDs.",
    fixed: "The run keeps the same fitted tokeniser throughout training.",
    before: "The tokeniser can already have learned how to split examples before the network sees a single batch.",
    training: "The lab encodes the prepared text using the same rules for each split.",
    inference: "The model uses its saved tokeniser to encode prompts and turn generated IDs back into text.",
    guide: guideHref("docs/concepts/tokens.md"),
  },
  ids: {
    title: "Token IDs",
    action: "Look up numbers",
    what: "A token ID is a label for one piece of the vocabulary. Its size says nothing about the piece's meaning.",
    why: "A stable ID lets the model use the same row whenever that piece appears.",
    input: "The tokeniser's numbered pieces, in the order they appeared.",
    output: "Input IDs for the model. When training, the next actual ID is the target for each position.",
    fixed: "Each piece keeps the same ID for this tokeniser.",
    before: "The examples and their target IDs can already be prepared.",
    training: "The lab takes short sequences of IDs from the training split. Each target sequence is shifted one position ahead.",
    inference: "The prompt supplies the input IDs. The model generates the following IDs.",
    guide: guideHref("docs/concepts/tokens.md"),
  },
  embeddings: {
    title: "Embeddings",
    action: "Look up vectors",
    what: "An embedding is a row of numbers the model looks up for a token.",
    why: "A row turns an arbitrary ID into a set of features that training can improve.",
    input: "Token IDs and, if enabled, their positions.",
    output: "One vector for each input position.",
    fixed: "The number of values in each row is set by the model width. The numbers in the rows are trained.",
    before: "The token rows start as small random numbers. They already exist at a real saved step 0.",
    training: "Updates adjust the embedding weights along with the rest of the model.",
    inference: "The model reads its saved rows for the tokens in the input.",
    guide: guideHref("docs/concepts/embeddings.md"),
  },
  layers: {
    title: "Transformer layers",
    action: "Mix information",
    what: "Each layer turns the current token vectors into new ones. Attention draws on other allowed positions. Other parts of the layer can reshape those values.",
    why: "A piece can be useful in different ways depending on the pieces around it. Layers let its representation depend on the input.",
    input: "The vectors from the embeddings or the previous layer.",
    output: "New vectors for each position. These temporary values are called activations.",
    fixed: "The layer layout and switches are fixed for the run. The weights inside the layers are trained.",
    before: "The layers already have weights, with random values and fixed starting defaults.",
    training: "The lab calculates new activations for each batch and uses their connection to the loss to update weights.",
    inference: "The saved layers calculate fresh activations for the given input.",
    guide: guideHref("docs/concepts/following-one-token.md"),
  },
  predictions: {
    title: "Predictions",
    action: "Score next pieces",
    what: "The output of the last layer is turned into a score for every possible next token. These can become probabilities that add up to one.",
    why: "Scoring all the candidates lets the model choose a continuation and gives training a probability to compare against the actual next piece.",
    input: "The last layer's vectors and the model's output weights.",
    output: "A score, called a logit, for each vocabulary ID at each input position.",
    fixed: "The vocabulary is fixed. The output weights are trained and can share the token embedding table.",
    before: "The starting weights already produce scores for any supported input.",
    training: "The lab compares scores with the next token that actually follows each input position.",
    inference: "Generation uses the final position's scores to choose the next ID, then adds that ID to the input.",
    guide: guideHref("docs/chat-and-generation.md"),
  },
  loss: {
    title: "Loss",
    action: "Check guesses",
    what: "Loss summarises how much probability the model assigned to the right answers. Giving a target higher probability lowers its loss.",
    why: "An average error gives the lab one value to track or try to reduce while the model learns.",
    input: "Prediction scores and the actual next-token IDs from the text.",
    output: "An average cross-entropy loss for the scored positions.",
    fixed: "The calculation is fixed. Its value depends on the input and the model's predictions.",
    before: "Given targets, the lab can score the starting model.",
    training: "This value gives the training update something to improve.",
    inference: "A separate evaluation can score predictions when targets are provided. Generating text needs no target loss.",
    guide: guideHref("docs/concepts/loss-and-gradients.md"),
  },
  gradients: {
    title: "Gradients",
    action: "Find directions",
    what: "A gradient tells how the training loss would change for a very small change in a weight.",
    why: "Working backwards through the calculation finds these sensitivities across many weights in one pass.",
    input: "The batch loss and the calculations that produced it.",
    output: "A derivative for each weight that contributed to the loss.",
    fixed: "The differentiation rule is fixed. The numbers depend on the batch and the current weights.",
    before: "The first training batch produces the first gradients for an update.",
    training: "The lab works backwards through the calculation to find gradients. It can limit their combined size before an update.",
    inference: "Text generation uses the forward calculation alone.",
    guide: guideHref("docs/concepts/loss-and-gradients.md"),
  },
  update: {
    title: "Weight update",
    action: "Adjust the model",
    what: "The optimiser changes the weights using the current gradients and running information from earlier updates.",
    why: "Changing weights changes what the model can predict on the next batch. Saving some of those states lets you look back at them.",
    input: "Current weights, gradients, the learning rate and optimiser state.",
    output: "Updated weights the model will use in the next batch.",
    fixed: "The lab uses AdamW for this kind of model. Weights and optimiser statistics change during training.",
    before: "A saved step 0 records the weights before any update.",
    training: "Each update can change many weights. The run saves selected steps so their weights can be opened later.",
    inference: "Text generation reads the saved weights without doing a training update.",
    guide: guideHref("docs/concepts/optimiser-and-learning-rate.md"),
  },
};
