/**
 * The teaching text of Chat.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, ChatTopic } from "../explain";

export const entries: Record<ChatTopic, ExplainEntry> = {
  chat_is_continuation: {
    title: "A model continuing a script",
    body: [
      "This is not an assistant. The model has only ever read the text of the dataset it was trained on, and it was never trained on conversations. Nothing in it knows what a question is, or that it is being spoken to.",
      "To chat, the app writes the conversation out as a script, one line per message, and ends it where the model's next line begins:",
      "`You: Hi\\nModel: Hello\\nYou: How are you?\\nModel:`",
      "A new line inside a message becomes a space, so every message stays on its own line. **Show the exact text sent to the model** shows the script for the reply chosen, character for character. \"You:\" and \"Model:\" are just text, cut into tokens like the rest; if the training text has few lines like these, the model has little idea what follows \"Model:\" beyond what usually follows a colon.",
      "Then the model does the only thing it can: it continues the text, one token at a time. Each step runs the script and the reply so far through the model, `(1, T)` token ids to `(1, T, V)` scores (with the key-value cache, only the newest token is computed afresh until the script is longer than the context; after that every step reads the whole last-`block_size` window again, and in a chat, which sends the whole conversation each time, that soon happens), keeps the last row `(V,)`, turns it into probabilities with temperature and top-k, and draws one token. The reply ends at the first token that holds a new line, since the script's next line would be yours, or after the maximum number of new tokens. That last token is shown in the reply, so you can see the new line that ended it; the reply's text is what came before it, without the space after \"Model:\".",
      "**What it cannot do.** It cannot remember: each reply is a new request that sends the whole conversation again (your messages as text, cut into tokens afresh; its own earlier replies as the very token ids it wrote, so it reads them as it wrote them), and once that is longer than the model's context (`block_size` tokens) it reads only the last `block_size` of them, so the start of a long conversation is simply gone. It cannot look anything up: nothing leaves your machine, and the model has no store of facts beyond patterns in its weights. It cannot understand a question: a reply that looks like an answer is the shape of text it has seen, not a thought about yours.",
      "**What it can show you.** The assistants you may have used work the same way underneath: tokens in, a probability for every possible next token out, one picked, repeat. Theirs are vastly larger models, trained on far more text and then trained further on conversations. Here the whole loop is small enough to inspect: choose any token of a reply to see what else the model might have written there, and open it in Explore to follow it through every layer. Real question answering comes from that further training, and a later part of this project, fine-tuning an open model, is where it will come in.",
      "Each reply is drawn with seed + the number of replies before it, so the same conversation with the same settings gives the same replies, but each reply gets its own random draws. Try asking the same thing at temperature 0 (always the likeliest token) and at 1.5, and look at the candidates of the first token in each.",
    ].join("\n\n"),
    excerpt: "generate_loop",
  },
};
