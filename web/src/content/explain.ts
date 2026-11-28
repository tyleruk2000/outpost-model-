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

export type ExplainTopic = "lab_overview" | "the_model";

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
};
