/**
 * The teaching text of Chat.
 * Loaded when a panel first asks for one of its topics (see `../explain.ts`).
 */

import type { ExplainEntry, ChatTopic } from "../explain";

export const entries: Record<ChatTopic, ExplainEntry> = {
  chat_api: {
    title: "How another program gets a reply",
    body: [
      "An *API* is an agreed way for programs to ask each other to do something. Here a program on your computer can ask the lab for its list of models, then send a model name and messages to get back the next line. That reply is called a *chat completion*. The request uses the OpenAI chat format and goes to your lab.",
      "Each name belongs to a run that can write text and has saved a checkpoint or a snapshot. When a program uses that name, the lab opens the latest saved step available for the run. The same name can therefore give different results as training progresses.",
      "The lab lays out the messages as a script, with any system instructions first, then the conversation and the cue `Model:`. To pick the next token, the model reads up to its context length from the end of that script. Each new token joins the script for the next pick. Try it here to see the line that the model wrote.",
      "A program using `127.0.0.1`, the *loopback* address, contacts its own computer. In network mode a program on another computer uses the lab’s network address and its access token. The switch controls whether the lab serves chat API requests.",
    ].join("\n\n"),
    excerpt: "generate_loop",
  },
  chat_is_continuation: {
    title: "A model continuing a script",
    body: [
      "The lab's scratch GPT was trained to predict the next token in your dataset. Chat asks it to continue a script. A reply can look like an answer even when its claims are wrong.",
      "To chat, the app writes the conversation out as a script, one line per message, and ends it where the model's next line begins:",
      "`You: Hi\\nModel: Hello\\nYou: How are you?\\nModel:`",
      "A new line inside a message becomes a space, so every message stays on its own line. **Show the full script** shows the text assembled for the chosen reply, before the window cuts it to fit. \"You:\" and \"Model:\" are just text, cut into tokens like the rest; if the training text has few lines like these, the model has little idea what follows \"Model:\" beyond what usually follows a colon.",
      "At each prediction the model uses the script and any reply tokens that fit in the window, with up to `T` input positions. It uses the last position's `V` scores to choose the next token with temperature and top-k. Chat stops at a newline token, at the chosen reply budget, or when you press Stop. The reply text excludes the newline. When you inspect reply tokens, the token that ended the line is still visible.",
      "Each turn sends a new script made from your messages and the finished replies. The app can send earlier reply IDs so the same token pieces survive. The server uses the last `block_size` tokens at each step. The weights stay fixed. Sending a message does not trigger a document search.",
      "Choose any generated token to inspect the alternatives at that step. **Open this point in Explore** sets up the prediction that follows that token. The link carries the script and the reply up to and including the selected token. It uses the exact IDs when they are available and fit in the address. Otherwise Explore cuts the text into tokens again. Check a response against a source before treating it as evidence.",
      "Each reply is drawn with seed + the number of replies before it, so the same conversation with the same settings gives the same replies, but each reply gets its own random draws. Try asking the same thing at temperature 0 (always the likeliest token) and at 1.5, and look at the candidates of the first token in each.",
    ].join("\n\n"),
    excerpt: "generate_loop",
  },
  context: {
    title: "What the model reads: its context",
    body: [
      "A model's *context* is the sequence of tokens available for one prediction. Chat rebuilds the script for each turn and uses saved weights.",
      "The app sends your messages and finished earlier replies, followed by the cue `Model:`. Your messages are sent as text. Earlier replies can be sent as the token IDs the model wrote. The bar sizes the segments by token count and labels the speaker and turn.",
      "**Why tokens.** A context is measured in tokens because the model uses one position per token. A character token holds one character. A byte-pair token may hold part of a character or a group of characters. The checkpoint's context length, `block_size`, sets the maximum number of input positions. A Tiny preset starts with 64 positions.",
      "**When the script is longer than the window.** The model reads the last `block_size` tokens, so earlier tokens fall outside that prediction's input. The bar draws that part before the window. The boundary is counted in tokens and may cut through a word.",
      "**The reply joins the context as it is written.** Each prediction adds a token after it reads its input. The separate box shows that new token. A following step can read it. This reply's last token can be read in a later turn if its script keeps the token and it fits. Chat omits the newline token that ended a line and inserts the script's line break.",
      "The first event reports the script's token count `total` and the window length `block_size`. After writing `n` tokens, the next prediction uses `min(total + n, block_size)` input positions. The key-value cache can reuse results while the positions stay the same. When the window slides, the model recomputes it.",
      "**What to try.** Open **Show the tokens in the window** after a short reply. Send a longer message and find where the window begins. Then compare separate conversations with the same message and different reply budgets. The budget limits the number written. The window limits how many can be read at each step.",
      "An application can put its instructions, earlier messages, retrieved passages and tool results into the same window. Deciding what to include and in what order is what Anthropic calls *context engineering* (the guide cites its article). Use the guide to compare that with this lab's script.",
    ].join("\n\n"),
    excerpt: "chat_context",
  },
};
