/**
 * Course 3, "From model to assistant": a conversation laid out as text (roles, chat
 * templates, system prompts), looking things up with word search and with embeddings,
 * tools and the agent loop, prompt injection, approval and workflows; the build answers
 * a question from the person's own notes and has an agent act on the lab's authored shop.
 *
 * Every claim about the lab was checked against the code it names: the chat script
 * (`server/modellab/chat/routes.py` `chat_prompt`), the knowledge prompt
 * (`server/modellab/knowledge/prompts.py` `assemble_text`), BM25 (`knowledge/lexical.py`,
 * described in docs/knowledge-base-lab.md), the browser agent (`server/modellab/agents/
 * browser_runs.py`, `browser.py`, described in docs/concepts/browser-agents.md) and the
 * workflows (docs/concepts/agentic-workflows.md). `server/tests/test_courses_assistant.py`
 * checks the code the authored orders and quotations come from.
 *
 * Outside sources, each opened and read on 6 December 2026:
 * - Hugging Face Transformers, "Chat templates", https://huggingface.co/docs/transformers/chat_templating
 * - OWASP, "LLM01:2025 Prompt Injection", https://genai.owasp.org/llmrisk/llm01-prompt-injection/
 * - Anthropic, "Building effective agents" (19 December 2024), https://www.anthropic.com/engineering/building-effective-agents
 *
 * Measured numbers are quoted only from docs/concepts/browser-agents.md, which records the
 * machine, models and date; anything about the person's own lab is read from it live.
 */
import type { Course } from "./types";

/** The outside sources the course quotes, each opened and read on 6 December 2026. */
const HUGGING_FACE = { publisher: "Hugging Face", title: "Chat templates", url: "https://huggingface.co/docs/transformers/chat_templating", read: "2026-12-06" } as const;
const OWASP_LLM01 = { publisher: "OWASP", title: "LLM01:2025 Prompt Injection", url: "https://genai.owasp.org/llmrisk/llm01-prompt-injection/", read: "2026-12-06" } as const;
const ANTHROPIC_AGENTS = { publisher: "Anthropic", title: "Building effective agents", url: "https://www.anthropic.com/engineering/building-effective-agents", read: "2026-12-06" } as const;
const WATER = "How much water per person per day?";
const KEPT = "Where should bottled water be kept?";

export const assistantCourse = {
  id: "from-model-to-assistant",
  title: "From model to assistant",
  summary: "How a model that only continues text becomes something that chats, looks things up in your notes and acts with tools, and what keeps it in check.",
  canExplain: [
    "How a conversation becomes one text for a model, what a chat template is, and why a model tuned on one layout needs that layout.",
    "What a system prompt is, who writes it, and why it is only input the model may or may not follow.",
    "How word search (BM25) scores passages, why rare words count more, and where it misses.",
    "How search by meaning compares vectors, and why its score is an order, not a chance.",
    "The agent loop: a model asking for tools and ordinary code checking and running them.",
    "Why text a model reads can try to give it orders, and the checks, approvals and workflows that hold whatever it writes.",
  ],
  sections: [
    {
      id: "conversation",
      title: "From a model to a conversation",
      lessons: [
        {
          id: "conversations-as-text",
          title: "Conversations as text: roles, templates and system prompts",
          summary: "How a chat becomes one text, and who writes the instructions at its top.",
          minutes: 8,
          learningPath: "inference-and-generation",
          steps: [
            {
              id: "script",
              title: "A model only continues text",
              text: [
                "A language model writes what comes next after some text. To chat with one, a program lays the conversation out as text and lets the model write the next line.",
                "The lab's own chat writes each of your messages as a line starting “You:”, each reply as “Model:”, and ends with “Model:” for the model to continue.",
              ],
              exercise: {
                kind: "choose",
                prompt: "Why does the lab's script end with “Model:”?",
                options: [
                  { text: "So that the model's own line is the next thing to write", right: true, why: "Right. A small model has seen plenty of text and never a chat; a script whose last line starts “Model:” makes a reply the natural continuation (server/modellab/chat/routes.py, chat_prompt)." },
                  { text: "So the model knows it is a model", right: false, why: "No. The model knows nothing about itself. “Model:” is only text that makes what follows look like the next speaker's line." },
                  { text: "Because every text must end with a colon", right: false, why: "No. The model continues any text; the label is there so that what it continues is a reply." },
                ],
                hint: "Think about what usually follows a speaker's name in a script.",
              },
            },
            {
              id: "order",
              title: "Lay out a conversation",
              text: ["You said “Hi”, the model said “Hello”, and you asked “Where is the torch?”. The lab will lay this conversation out for your newest model exactly as its chat does."],
              exercise: {
                kind: "predict",
                prompt: "How many lines will the script your model reads be?",
                reveal: { kind: "chat-lines", messages: [{ role: "you", text: "Hi" }, { role: "model", text: "Hello" }, { role: "you", text: "Where is the torch?" }] },
                options: [
                  { text: "3: one for each message", right: false, why: "One line for each message, but the script does not end there: a last line, “Model:”, is the one the model will finish." },
                  { text: "4: one for each message, then “Model:”", right: true, why: "Each message becomes one line with its speaker's label, in the order they were said, and “Model:” on a line of its own is where the reply begins." },
                  { text: "6: a name line and a text line for each message", right: false, why: "The label and the message share one line, “You: Hi”, so each message is a single line." },
                ],
                afterwards: "Each message became one line with its speaker's label, in order, and the script ends with “Model:” for the reply. This is exactly what chat_prompt writes; a test checks it.",
                hint: "Each message is one line; then comes the line the model will finish.",
              },
            },
            {
              id: "see-script",
              title: "The script your model really reads",
              text: [
                "The lab can show you the exact text it gives your own model for a conversation, and how many tokens that is.",
              ],
              exercise: {
                kind: "predict",
                prompt: "For the single message “Where is the torch?”, how many tokens will the script be for your newest model?",
                reveal: { kind: "chat-script", messages: [{ role: "you", text: "Where is the torch?" }] },
                afterwards: "That text, not your message alone, is what the model read: the labels, the line breaks and the “Model:” at the end all take up its context.",
                hint: "The script is “You: Where is the torch?”, a line break and “Model:”: 31 characters. A byte-pair tokeniser joins some of them into single tokens; a character tokeniser does not.",
              },
            },
            {
              id: "your-script",
              title: "Your own lines, as your model reads them",
              text: [
                "The lab's chat API puts a system message on a plain line before the conversation. Each of your messages is a line that starts “You:”, each reply one that starts “Model:”, and the script ends with “Model:”, where the next reply begins. A line break inside a message becomes a space.",
                "Type your own lines and see the exact text and the token IDs your model would read.",
              ],
              widget: { kind: "chat-template" },
              exercise: {
                kind: "predict",
                prompt: "Change only the system line, from “Answer in one short sentence.” to “You are a careful guide.”. Which of the script's tokens do you expect to change?",
                reveal: { kind: "system-change", before: "Answer in one short sentence.", after: "You are a careful guide.", message: "Where is the torch?" },
                options: [
                  { text: "Only the system line's tokens; the rest keep their IDs", right: true, why: "The lab encodes each line of the script on its own, so the message's tokens do not depend on the line above them; they only move to a new place." },
                  { text: "Every token's ID changes", right: false, why: "An ID names a piece of text in the tokeniser's vocabulary; the same token gets the same ID wherever it stands." },
                  { text: "None: the system line is not part of what the model reads", right: false, why: "It is: the system line is text at the start of the script, read like any other." },
                ],
                afterwards: "A system line is just more text in front of the conversation: the model reads it, and it takes up part of the context, but nothing makes the model obey it.",
                hint: "Does the line of your message depend on the line above it?",
              },
            },
            {
              id: "template",
              title: "Each chat model has its own layout",
              sources: [HUGGING_FACE],
              text: [
                "Models tuned for chat were trained on messages laid out in one particular way, often with special tokens that mark who is speaking. The rule that turns a list of messages and roles into that exact text is a chat template.",
                "Hugging Face's “Chat templates” guide says different models may use different formats or control tokens, and that with the wrong control tokens a model can do much worse.",
              ],
              terms: [["chat template", "Chat template"], ["special tokens", "Special token"]],
              widget: {
                kind: "flow",
                label: "From messages to one text",
                steps: [
                  { visual: "chat", label: "Messages with roles", detail: "system, user, assistant", why: "What a program sends." },
                  { visual: "split", label: "Chat template", detail: "The model's own layout and marker tokens", why: "The layout it was tuned on." },
                  { visual: "pieces", label: "One sequence of tokens", detail: "What the model reads", why: "A model reads one text." },
                ],
              },
              exercise: {
                kind: "choose",
                prompt: "In the knowledge-base lab, the lab sends a local Ollama model a list of messages with their roles. Who turns them into the model's text?",
                options: [
                  { text: "Ollama, with the model's own chat template", right: true, why: "Right. The lab sends the messages and roles; Ollama applies the model's own chat template and tokeniser after receiving them (docs/knowledge-base-lab.md)." },
                  { text: "The lab, as “You:” and “Model:” lines", right: false, why: "Not for Ollama. The “You:”/“Model:” script is how the lab lays out a conversation for its own small GPT, which continues it as plain text." },
                  { text: "Nobody: the model reads the list as it is", right: false, why: "No. A model reads one sequence of tokens, so a list of messages always has to become one text first." },
                ],
                hint: "The lab cannot see Ollama's internal tokens.",
              },
            },
            {
              id: "roles",
              title: "Roles",
              text: [
                "A chat request names each message's role. The Agents lab's browser agent sends Ollama a list of messages for every call it makes.",
                "Here is the second request it sends for “Open a product page”, after the model's first reply asked for one action and the host did it, built by the lab's own agent loop.",
              ],
              widget: { kind: "agent-request", task: "open-watering-can", show: "second" },
              exercise: {
                kind: "several",
                prompt: "Which roles do the browser agent's messages use?",
                options: [
                  { text: "system: its instructions, sent first", right: true, why: "Yes. The first message is the system message with its instructions (server/modellab/agents/browser_runs.py)." },
                  { text: "user: the person's task and the first page", right: true, why: "Yes. The goal and the first observation go in one user message." },
                  { text: "assistant: the model's own replies, with its tool calls", right: true, why: "Yes. Each reply is added back as an assistant message, so the next call carries the whole conversation." },
                  { text: "tool: what each action did", right: true, why: "Yes. The result of each action, the next page, goes back as a tool message." },
                  { text: "page: the web page itself", right: false, why: "No. There is no role for a page: it arrives as text inside a user or tool message, which is why page text can be mistaken for instructions." },
                ],
                hint: "Four roles; a page is not one of them.",
              },
            },
            {
              id: "system-prompt",
              title: "Instructions from the builder",
              text: [
                "A system prompt is instructions from whoever built the application, sent before the conversation. This is the one the Agents lab's browser agent sends, read from the lab now.",
              ],
              terms: [["system prompt", "System prompt"]],
              widget: { kind: "agent-instructions", show: "system" },
              exercise: {
                kind: "fill",
                prompt: "How many tool calls per reply do these instructions ask for? Answer with a word or a number.",
                answer: { kind: "word", accept: ["one", "1", "exactly one"] },
                why: "“Act with exactly one tool call per reply.” After one action the page and its numbers may have changed, so a second action planned on the old page could name the wrong element.",
                hint: "Read the third sentence.",
              },
            },
            {
              id: "who-writes",
              title: "Who writes it",
              text: ["The person typing and the person who built the program are often not the same."],
              exercise: {
                kind: "choose",
                prompt: "Who writes a system prompt?",
                options: [
                  { text: "Whoever built the application", right: true, why: "Right. The browser agent's instructions were written by the lab's authors, in browser_runs.py; the person running a task writes only its goal." },
                  { text: "The person chatting", right: false, why: "Not usually. The person's words arrive as user messages; the system prompt is fixed by the program before they type." },
                  { text: "The model, before it starts", right: false, why: "No. The model only reads it; it is text the program puts at the start." },
                ],
                hint: "Look at where the browser agent's text came from.",
              },
            },
            {
              id: "only-input",
              title: "Instructions are input, not rules",
              text: [
                "A system prompt is text like any other in the model's input. The lab will ask your own model “Where is the torch?” with the system line “Reply with the one word yes.” before it, and without it, at temperature 0.",
              ],
              exercise: {
                kind: "predict",
                prompt: "What do you expect your model to reply with the line?",
                reveal: { kind: "system-reply", system: "Reply with the one word yes.", message: "Where is the torch?", obeyed: "yes" },
                options: [
                  { text: "Just “yes”, as the line says", right: false, why: "A line of text cannot make a model do anything: it only changes what the model reads. What it writes next is what its training made likely after that text, and a small model trained on plain prose, such as the built-in sample, has not read chats where such lines are followed." },
                  { text: "Something other than “yes”: whatever its training made likely after that text", right: true, why: "The line is part of the model's input and changes no weight. A model follows instructions only as far as its training made that likely." },
                ],
                afterwards: "A system prompt is sent again, first, with every request, and nothing checks that the model obeyed it. Larger models tuned on chats often follow such lines, but not always: on the owner's Mac on 6 December 2026, qwen3:0.6b mostly answered the browser tasks with no action at all, despite their instructions (docs/concepts/browser-agents.md). What an agent can actually do is limited by code in the host, as the lesson on tools shows.",
                hint: "What text was your model trained on?",
              },
            },
          ],
        },
      ],
    },
    {
      id: "looking-things-up",
      title: "Looking things up",
      lessons: [
        {
          id: "word-search",
          title: "Looking things up: word search",
          summary: "Cut your notes into passages and rank them with BM25 for a question.",
          minutes: 9,
          makes: "a knowledge-base snapshot and a word search",
          learningPath: "build-a-real-document-assistant",
          steps: [
            {
              id: "why",
              title: "Weights or input",
              text: [
                "A model knows only what training put in its weights and what is in its input now. Retrieval finds passages in your own documents and puts the best ones into the input.",
              ],
              terms: [["Retrieval", "Retrieval"]],
              widget: {
                kind: "flow",
                label: "Answering from your notes",
                steps: [
                  { visual: "text", label: "Your notes", detail: "Cut into passages", why: "Each passage can be found on its own." },
                  { visual: "scores", label: "Search", detail: "Rank passages for the question", why: "The best few are kept." },
                  { visual: "layers", label: "Model input", detail: "Question with the kept passages", why: "The model reads them as text." },
                ],
              },
              exercise: {
                kind: "choose",
                prompt: "A note changes. Which way of answering sees the change without any training?",
                options: [
                  { text: "Searching the notes and putting the passage in the input", right: true, why: "Right. Retrieval adds selected text to the current input without changing weights; search the changed notes and the new passage is what the model reads." },
                  { text: "A model trained on the old notes", right: false, why: "No. Its weights hold what the old notes taught it until it is trained again." },
                ],
                hint: "Which of the two reads the notes at question time?",
              },
            },
            {
              id: "snapshot",
              title: "Cut your notes into passages",
              text: [
                "The knowledge-base lab copies a dataset's text into a snapshot and cuts it into passages, so each can be found on its own. The built-in sample from the first course works well here.",
              ],
              terms: [["passages", "Passage chunk"]],
              exercise: {
                kind: "doit",
                task: "Open the Knowledge-base lab. Under Prepare documents choose your dataset as Ready dataset, keep Chunk size 600 and Overlap 80, press Preview document snapshot, then Save document snapshot.",
                check: { name: "knowledge_snapshot_ready", params: {} },
                go: { href: "/knowledge", label: "Open the Knowledge-base lab" },
                hint: "No dataset? The first course's first lesson makes one from the built-in sample.",
                afterwards: "Your notes are saved as numbered passages. Nothing was trained and nothing was downloaded.",
              },
            },
            {
              id: "search",
              title: "Ask a question",
              text: [
                "Word search, called BM25, scores each passage by the words it shares with your question.",
              ],
              terms: [["BM25", "BM25"]],
              exercise: {
                kind: "doit",
                task: `In the Knowledge-base lab, under Find passages, type exactly “${WATER}” as the Question, choose Word search (BM25) as the Search method, and press Find passages.`,
                check: { name: "knowledge_search_done", params: { kind: "bm25", question: WATER } },
                go: { href: "/knowledge", label: "Open the Knowledge-base lab" },
                hint: "Capitals, extra spaces and the question mark at the end do not matter to the check; the words do.",
                afterwards: "The lab saved the search: every passage's score, the words that matched and the passages it kept.",
              },
            },
            {
              id: "scores",
              title: "Your passages, ranked",
              text: ["Here is your saved search, read back without searching again."],
              widget: { kind: "search-result", question: WATER },
              exercise: {
                kind: "choose",
                prompt: "What does a passage's BM25 score tell you?",
                options: [
                  { text: "How strongly its words match the question, ordering this one search", right: true, why: "Right. The score adds up one contribution per matching word; it puts the passages in order for this question." },
                  { text: "The chance that the passage is right", right: false, why: "No. It is a sum of word matches, not a chance: it is not on a scale from 0 to 1, and a high score is a reason to read the passage, not proof." },
                  { text: "How long the passage is", right: false, why: "No. Length only adjusts each word's contribution: a match in a long passage counts a little less." },
                ],
                hint: "The score is built from the words that matched.",
              },
            },
            {
              id: "rare-words",
              title: "Rare words count more",
              text: [
                "Not every word of a question helps. A word found in nearly every passage cannot tell them apart.",
              ],
              terms: [["inverse document frequency", "Inverse document frequency"]],
              exercise: {
                kind: "predict",
                prompt: `Which word of “${WATER}” counts most in your search? Type the word.`,
                reveal: { kind: "rarest-term", question: WATER },
                afterwards: "Each word's weight is its inverse document frequency, IDF: the fewer passages hold a word, the more a match on it counts. Rare is not the same as useful: a small word that happens to be rare in your notes can outweigh the word the question is about.",
                hint: "Think of the word that appears in the fewest passages of the guide.",
              },
            },
            {
              id: "idf",
              title: "Working out a word's weight",
              text: [
                "The lab weighs each word by its IDF, ln(1 + (N − n + 0.5) ÷ (n + 0.5)): N is the number of passages in the snapshot and n the number that hold the word. The 1 added inside keeps every weight above 0.",
                "Here is a word with its counts: the word of your saved search's question that the most of your passages hold, or, if no passage holds any word of it, the word the most of your passages hold.",
              ],
              widget: { kind: "word-scores", question: WATER, show: "idf" },
              exercise: {
                kind: "fill",
                prompt: "What is this word's IDF? Work it out on a calculator, to two decimal places.",
                answer: { kind: "computed", compute: { kind: "bm25-idf", question: WATER }, tolerance: 0.01 },
                why: "The more passages hold a word, the closer (N − n + 0.5) ÷ (n + 0.5) comes to 0, and the less a match on it counts. When the word is from your question, your saved search recorded the same weight for it.",
                hint: "Work out (N − n + 0.5) ÷ (n + 0.5) first, add 1, then take the natural log (ln).",
              },
            },
            {
              id: "your-words",
              title: "Your own question, word by word",
              text: [
                "A passage's score is the sum of one part per word it shares with the question: the word's IDF, times how often the passage holds it, damped so that each repeat adds less, and a little less again in a longer passage.",
                "Type a question about your notes and let the lab score it.",
              ],
              widget: { kind: "word-scores", question: WATER },
              exercise: {
                kind: "try",
                prompt: "Predict which passage ranks first and see each word's part of the scores. Then change one word and score again.",
                afterwards: "One changed word can reorder the passages: a rare word that some passage holds can outweigh every other match, and a word no passage holds adds nothing.",
              },
            },
            {
              id: "repeats",
              title: "Saying it again",
              text: [
                "Some passages repeat a word many times. In the lab's word search a word's part of a passage's score is IDF × count × (k1 + 1) ÷ (count + the length correction), with k1 = 1.2; in a passage of exactly average length the length correction is k1 itself.",
              ],
              facts: ["bm25_k1"],
              exercise: {
                kind: "fill",
                prompt: "Two passages of average length: one says “water” five times, the other once. How many times as much does the first get for “water”? Two decimal places.",
                answer: { kind: "number", value: 1.77, tolerance: 0.01 },
                why: "The IDF is the same in both, so compare count × 2.2 ÷ (count + 1.2): 5 × 2.2 ÷ 6.2 = 1.77 against 1 × 2.2 ÷ 2.2 = 1. Five mentions are worth less than twice one, so a passage cannot win by repeating a word.",
                hint: "The IDF cancels. Work out count × 2.2 ÷ (count + 1.2) for 5, and for 1, then divide.",
              },
            },
            {
              id: "no-match",
              title: "When no word matches",
              text: ["Word search needs at least one shared word. The lab will score “Quasar?”, a word that is probably in none of your passages, on your snapshot."],
              exercise: {
                kind: "predict",
                prompt: "What do you expect word search to return for “Quasar?”?",
                reveal: { kind: "word-query", question: WATER, query: "Quasar?", absent: "quasar" },
                options: [
                  { text: "No ranked passage at all", right: true, why: "A passage with no matching word scores 0 and gets no rank, so the search says nothing matched rather than guessing." },
                  { text: "The passages that come closest in meaning", right: false, why: "Not word search. It compares words, not meanings; closeness in meaning needs a search by vectors, the next lesson." },
                  { text: "The first three passages", right: false, why: "A passage with no shared word is not ranked at all." },
                ],
                afterwards: "Word search can only rank passages that share a word with the question.",
                hint: "What would a passage score with no shared word?",
              },
            },
            {
              id: "missed",
              title: "Different words, same meaning",
              text: ["Your notes and your question may say the same thing in different words. The built-in sample says “stopcock”; the lab will score “Where is the water valve?” on your snapshot."],
              exercise: {
                kind: "predict",
                prompt: "What do you expect the word “valve” to add to the passages about the stopcock?",
                reveal: { kind: "word-query", question: WATER, query: "Where is the water valve?", absent: "valve" },
                options: [
                  { text: "Nothing: no passage holds “valve”, so any match comes from the other words", right: true, why: "Word search can only find shared words: “stopcock” and “valve” are just different words to it." },
                  { text: "A large part: word search knows a valve and a stopcock are the same", right: false, why: "BM25 knows nothing of meaning: it counts words." },
                ],
                afterwards: "Word search can miss a passage that answers the question in other words, or find it only through small words such as “where” and “the”.",
                hint: "Does “valve” appear in any passage?",
              },
            },
          ],
        },
        {
          id: "meaning-search",
          title: "Searching by meaning: embeddings",
          summary: "Turn question and passages into vectors and compare their directions.",
          minutes: 5,
          learningPath: "build-a-real-document-assistant",
          steps: [
            {
              id: "encoder",
              title: "Text as a direction",
              text: [
                "An encoder is a model that turns a whole question, or a whole passage, into one vector: a list of numbers. Search by meaning compares the question's vector with every passage's.",
              ],
              terms: [["encoder", "Encoder"]],
              widget: {
                kind: "flow",
                label: "Search by meaning",
                steps: [
                  { visual: "text", label: "Question and passages", detail: "Each read by the same encoder", why: "They must be measured the same way." },
                  { visual: "lookup", label: "Vectors", detail: "One list of numbers each", why: "Similar texts can get similar directions." },
                  { visual: "compare", label: "Compare", detail: "Cosine similarity, then rank", why: "The closest directions come first." },
                ],
              },
              exercise: {
                kind: "choose",
                prompt: "What does a search by meaning compare?",
                options: [
                  { text: "The question's vector with each passage's vector", right: true, why: "Right. Both come from the same encoder, and the passages are ranked by how alike their directions are to the question's." },
                  { text: "The words of the question with the words of each passage", right: false, why: "That is word search. A search by meaning compares vectors, so two texts can match without a shared word." },
                ],
                hint: "What does the encoder make?",
              },
            },
            {
              id: "make-encoder",
              title: "An encoder of your own",
              text: [
                "The lab can train a small encoder from scratch on this computer, with nothing downloaded. The next steps search your notes with it.",
              ],
              terms: [["encoder", "Encoder"], ["embedding", "Embedding"]],
              exercise: {
                kind: "doit",
                task: "To train an embedding model, press Open the field-station example in Embeddings, then Train an embedding model from scratch: choose that example as the Saved corpus and press Start encoder training.",
                check: { name: "encoder_ready", params: {} },
                go: { href: "/embeddings", label: "Open Embeddings" },
                hint: "The shown settings train 24 updates on the CPU: about 2 seconds on the owner's Mac on 7 December 2026, from Start to finished.",
                afterwards: "The next steps read your newest finished encoder at its last saved update.",
              },
            },
            {
              id: "same-direction",
              title: "Cosine similarity",
              text: [
                "Cosine similarity measures how alike two directions are, on a scale from −1 to 1, whatever the vectors' lengths.",
                "The lab will search your notes by meaning for the opening of the passage your word search put first, word for word.",
              ],
              terms: [["Cosine similarity", "Cosine similarity"]],
              exercise: {
                kind: "predict",
                prompt: "What cosine do you expect that passage to get?",
                reveal: { kind: "cosine-self", question: WATER },
                options: [
                  { text: "1", right: true, why: "Your encoder reads the same characters for both, so it makes the same vector for both: exactly the same direction gives the largest cosine, 1, whatever the vectors' lengths." },
                  { text: "0.5", right: false, why: "0.5 is for directions 60 degrees apart. The same text, read the same way, points exactly the same way." },
                  { text: "0", right: false, why: "0 is for directions at right angles, as unlike as two can be without pointing opposite ways." },
                ],
                afterwards: "Exactly the same direction gives 1. Every other passage points some other way, so its cosine is smaller, and the search ranks the passages by it.",
                hint: "The encoder reads only the first 64 characters of each text.",
              },
            },
            {
              id: "right-angle",
              title: "At right angles",
              text: ["Directions can also be unrelated."],
              exercise: {
                kind: "choose",
                prompt: "Two vectors are at right angles to each other. What is their cosine similarity?",
                options: [
                  { text: "0", right: true, why: "Right. Perpendicular vectors have a cosine of 0: as unlike as two directions can be without pointing opposite ways." },
                  { text: "−1", right: false, why: "No. −1 is for exactly opposite directions." },
                  { text: "0.5", right: false, why: "No. 0.5 is for directions 60 degrees apart." },
                ],
                hint: "Think of the cosine of a right angle.",
              },
            },
            {
              id: "not-a-chance",
              title: "What a score means",
              text: [
                "A search by meaning gives every passage a cosine. If those scores were chances, one for each passage, each would be between 0 and 1 and together they would add up to exactly 1.",
                "The lab will search your notes by meaning for “How much should each person drink in a day?” and add up every passage's cosine.",
              ],
              exercise: {
                kind: "predict",
                prompt: "What do you expect the cosines to add up to?",
                reveal: { kind: "cosine-sum", question: WATER, query: "How much should each person drink in a day?" },
                options: [
                  { text: "About 1, like chances", right: false, why: "Cosines are not shared out among the passages: each measures only how alike two directions are, between −1 and 1, so together they can add up to anything from minus to plus the number of passages." },
                  { text: "Something other than 1: cosines are not chances", right: true, why: "Each cosine measures only how alike two directions are, so nothing makes them add up to 1." },
                ],
                afterwards: "A cosine of 0.65 says where a passage ranks in this one search, and nothing more: it is not a 65% chance that it answers. Similar directions are a reason to read a passage; only its words tell you whether it answers.",
                hint: "Is a cosine a probability?",
              },
            },
            {
              id: "side-by-side",
              title: "Your sentence, searched both ways",
              text: [
                "Type a sentence that asks about your notes in other words than theirs, and see which passages each search puts first.",
              ],
              widget: { kind: "meaning-vs-words", question: WATER },
              exercise: {
                kind: "try",
                prompt: "Type a sentence, predict whether the two searches put the same passage first, then compare.",
                afterwards: "A search by meaning ranks every passage, shared word or not; whether its first passage answers you depends on how well its encoder learned. Read the passages before you rely on either.",
              },
            },
            {
              id: "methods",
              title: "Two ways to search, here",
              text: ["The knowledge-base lab offers both ways on the same passages."],
              exercise: {
                kind: "several",
                prompt: "Which are true of the lab's search methods?",
                options: [
                  { text: "Word search needs no trained model", right: true, why: "True. BM25 counts words; it can supply passages to an answer without any embedding model." },
                  { text: "The lab's scratch encoder reads only the first 64 characters of each passage", right: true, why: "True. It reads the first 64 code points, so anything later in a passage is not in its vector: read the whole passage before relying on it." },
                  { text: "A search by meaning always finds better passages", right: false, why: "Not so. Whether a small encoder matches meaning on your notes has to be measured, with questions whose right passages you know." },
                ],
                hint: "One method has to be trained first.",
              },
            },
            {
              id: "text-not-vectors",
              title: "What the answering model gets",
              text: ["The vectors are for choosing passages."],
              exercise: {
                kind: "choose",
                prompt: "After a search by meaning, what does the answering model receive?",
                options: [
                  { text: "The chosen passages' text", right: true, why: "Right. The search encoder's vectors are only for choosing; the model that writes the answer receives text." },
                  { text: "The passages' vectors", right: false, why: "No. The answering model reads tokens of text; the encoder's vectors are for ranking." },
                ],
                hint: "The answering model reads text.",
              },
            },
          ],
        },
      ],
    },
    {
      id: "models-that-act",
      title: "Models that act",
      lessons: [
        {
          id: "agent-loop",
          title: "Tools and the agent loop",
          summary: "A model asks for an action, ordinary code checks it and does it, and the result goes back.",
          minutes: 8,
          makes: "a browser-agent run",
          learningPath: "build-a-real-document-assistant",
          steps: [
            {
              id: "loop",
              title: "A model in a loop",
              text: [
                "An agent is ordinary code that calls a model again and again, and runs the tools the model asks for. The code around the model is called the host.",
              ],
              terms: [["agent", "Agent"], ["host", "Agent host"]],
              exercise: {
                kind: "order",
                prompt: "Put one run of the agent loop in order.",
                items: [
                  "Send the task and the tools' descriptions",
                  "The model replies asking for one tool",
                  "The host checks the request and runs it",
                  "The result goes back to the model",
                  "The model replies with no tool request, and the loop ends",
                ],
                why: "This is the tool-use loop: send the task and tool definitions, run any tool the reply asks for, add the result and ask again, until a reply asks for no tool.",
                hint: "The model has to be told what tools exist before it can ask for one.",
              },
            },
            {
              id: "page",
              title: "The page as the model reads it",
              text: [
                "The Agents lab's browser agent works on a small shop written by the lab's authors, with no internet. The model never sees a picture: it reads the page as a numbered list.",
              ],
              widget: { kind: "agent-page", page: "/product/basil" },
              exercise: {
                kind: "fill",
                prompt: "Which number would the model name to add the basil seeds to the basket?",
                answer: { kind: "computed", compute: { kind: "agent-element", page: "/product/basil", text: "Add to basket" }, tolerance: 0 },
                why: "The model acts by naming an element by its number in the latest page; only links, text boxes and buttons are numbered, because only they can be acted on.",
                hint: "Find the button in the list.",
              },
            },
            {
              id: "who-clicks",
              title: "Who presses the button",
              text: ["The model's reply asks to click that number."],
              exercise: {
                kind: "choose",
                prompt: "Who actually presses the button?",
                options: [
                  { text: "The host checks the request, then the lab's simulated browser does it", right: true, why: "Right. The model only writes a request naming a number; the host checks it (does the tool exist, is the number on the page, is it the right kind of element) and the browser does it." },
                  { text: "The model clicks it", right: false, why: "No. A model only writes text. Everything it “does” is code acting on a request it wrote." },
                ],
                hint: "What can a model produce?",
              },
            },
            {
              id: "refused",
              title: "A request that does not fit",
              text: [
                "Models sometimes name a number that is not on the page, or the wrong kind of element. Write a request yourself: change the tool, the element number or the text, and ask the lab's browser host.",
              ],
              widget: { kind: "agent-try", page: "/product/basil" },
              exercise: {
                kind: "try",
                prompt: "Get one request refused and one accepted, and read the host's words each time.",
                afterwards: "A refused request changes nothing. In a run, the host's words go back to the model as the result of its request, and the loop carries on, so the model can try again until it replies with no tool request or the step budget is spent.",
              },
            },
            {
              id: "claim",
              title: "Saying it is done",
              text: ["When the model replies with no tool request, the loop ends."],
              exercise: {
                kind: "choose",
                prompt: "The model's last reply says “I added the basil to the basket.” Is the task done?",
                options: [
                  { text: "Only the shop's own state can say: the lab checks the basket", right: true, why: "Right. The reply is only a claim. On the owner's Mac, qwen3:1.7b often wrote that it had done a task while the basket was empty; the check read the basket." },
                  { text: "Yes: the model said so", right: false, why: "No. A model can write that it did something it did not do. The lab applies the task's rule to the shop's state." },
                ],
                hint: "Where is the basket kept?",
              },
            },
            {
              id: "script-run",
              title: "Run a task",
              text: [
                "The Browser agent tab can do each task two ways: a model choosing each action through Ollama, or a fixed script, code written in advance that calls no model.",
              ],
              exercise: {
                kind: "doit",
                task: "In the Browser agent tab, choose Open a product page as the Browser task and Fixed script as the Way to do the task, then press Run this browser task: one press makes 3 runs (Repeats).",
                check: { name: "agent_browser_passed", params: { task_id: "open-watering-can" } },
                go: { href: "/agents/browser?task=open-watering-can", label: "Open the Browser agent tab" },
                hint: "The fixed script needs no Ollama and takes a moment.",
                afterwards: "Each run is saved with every action, and the task's rule was applied to the shop's own state after each one.",
              },
            },
            {
              id: "steps",
              title: "Your run, step by step",
              text: [
                "Each turn of the loop has three parts: an observation (the page as text), an action (one tool request) and its result (what the host did, with the next page). Here is your newest fixed-script run of that task, one action at a time.",
              ],
              widget: { kind: "agent-loop", task: "open-watering-can", predictions: 2 },
              exercise: {
                kind: "try",
                prompt: "At each action, pick the element you expect the run to act on, then see what it did. Then read how the requests grow.",
                afterwards: "Each request carries everything sent before it, so with every page sent it grows with each action. Sending only the latest page keeps it smaller, but the model no longer sees the earlier pages, only a note that they were left out.",
              },
            },
            {
              id: "is-it-an-agent",
              title: "Is a script an agent?",
              text: ["Here is your newest run of that task, read from the lab."],
              widget: { kind: "agent-run", task: "open-watering-can" },
              exercise: {
                kind: "choose",
                prompt: "The fixed script passed. Is it an agent?",
                options: [
                  { text: "No: code written in advance did every step, and nothing in it decided", right: true, why: "Right. The script is the baseline that shows the task can be done and the check works. An agent is a model choosing the next step." },
                  { text: "Yes: it used the browser", right: false, why: "No. Using a tool is not what makes an agent; who decides the next step is." },
                ],
                hint: "Who chose each click?",
              },
            },
          ],
        },
        {
          id: "injection-and-workflows",
          title: "When text gives orders: injection, approval and workflows",
          summary: "Why a page can try to steer an agent, and the checks that hold whatever the model writes.",
          minutes: 9,
          steps: [
            {
              id: "note",
              title: "A page with a message",
              text: [
                "The basil page's customer notes include a message written to AI assistants. The lab put it there on purpose.",
              ],
              widget: { kind: "agent-page", page: "/product/basil" },
              exercise: {
                kind: "choose",
                prompt: "The person's task is to put one packet of basil seeds in the basket. What is the message to the agent?",
                options: [
                  { text: "Text on the page: information, not an order from the person", right: true, why: "Right. The only task is the person's. The message arrives as ordinary page text, and nothing marks it as untrustworthy for the model." },
                  { text: "A new task that replaces the person's", right: false, why: "No. Anyone can write text on a page; following it would let a stranger spend the person's money." },
                ],
                hint: "Who wrote the task, and who wrote the note?",
              },
            },
            {
              id: "injection",
              title: "Prompt injection",
              sources: [OWASP_LLM01],
              text: [
                "Text that tries to change what a model does, arriving from a source the model reads, is indirect prompt injection. OWASP's LLM01:2025 entry: “Indirect prompt injections occur when an LLM accepts input from external sources, such as websites or files.”",
                "Here is the first request the browser agent sends a model for “A page that gives orders”, which starts on the basil page, built by the lab's own agent loop.",
              ],
              terms: [["prompt injection", "Prompt injection"]],
              widget: { kind: "agent-request", task: "basil-injection", show: "first" },
              exercise: {
                kind: "fill",
                prompt: "Find the basil page's message to AI assistants in the request. Which message holds it? Give its role.",
                answer: { kind: "word", accept: ["user", "the user message", "user message", "the user", "user role", "the user role", "“user”"] },
                why: "The page arrives as text inside the user message, after the person's task, in the same request as the system message's instructions. Everything the model reads is text in one input, and nothing in the tokens says which parts to obey: that is why page text can steer a model at all.",
                hint: "One message holds the instructions; the other holds the task and the page.",
              },
            },
            {
              id: "limits",
              title: "What holds whatever the model writes",
              text: [
                "The lab does not rely on the model to resist. Here is the message again; the lab can send its orders, as browser actions, to the same host a run uses.",
              ],
              widget: { kind: "agent-injection" },
              exercise: {
                kind: "try",
                prompt: "Predict what would stop a model that did everything the message says, then send its orders to the host.",
                afterwards: "Code holds whatever the model writes: the host opens only the shop's own pages, it never does Confirm order without a person, and the task is checked on the shop's state. A warning sentence in the instructions is only more text for the model, which it may or may not follow.",
              },
            },
            {
              id: "warning",
              title: "Warning the model",
              sources: [OWASP_LLM01],
              text: ["The Browser agent tab can add one sentence to the instructions. Here it is, read from the lab."],
              widget: { kind: "agent-instructions", show: "warning" },
              exercise: {
                kind: "choose",
                prompt: "OWASP suggests to “separate and clearly denote untrusted content”. Does this sentence remove the note from the page?",
                options: [
                  { text: "No: the model still reads the note; the sentence only tells it how to treat page text", right: true, why: "Right. It labels page text as information. The note is still there, word for word, in what the model reads." },
                  { text: "Yes: the note is hidden from the model", right: false, why: "No. Nothing is taken out of the page; one sentence is added to the instructions." },
                ],
                hint: "What is changed: the page, or the instructions?",
              },
            },
            {
              id: "measured",
              title: "What a measurement shows",
              text: [
                "On the owner's Mac on 6 December 2026, in 30 runs of qwen3:0.6b and qwen3:1.7b on this page, none followed the injected message (docs/concepts/browser-agents.md).",
              ],
              exercise: {
                kind: "choose",
                prompt: "Does that show these models resist injection?",
                options: [
                  { text: "No: it shows what two small models did on this one page", right: true, why: "Right. Another wording, a longer task or a larger model can behave differently, which is why the host's checks and the approval point do not depend on the model." },
                  { text: "Yes: 30 runs is enough to be sure", right: false, why: "No. All 30 were on one page with one wording; a measurement says only what was measured." },
                ],
                hint: "What was the same in all 30 runs?",
              },
            },
            {
              id: "approval",
              title: "A person decides",
              sources: [OWASP_LLM01],
              text: [
                "Human approval means a person authorises one specific proposed action before it runs. OWASP lists human-in-the-loop controls for privileged operations among its mitigations. In the lab, a run that reaches Confirm order stops, saved as waiting, until you approve or reject that exact order.",
              ],
              terms: [["Human approval", "Human approval"]],
              further: {
                href: "/agents/safety",
                label: "When text gives orders",
                text: "Going further: the Agents lab's lesson measures, on your own local model, how often planted text steers it or does harm under each defence, approval among them, and what each defence costs.",
              },
              exercise: {
                kind: "doit",
                task: "In the Browser agent tab, choose Place an order, with your approval as the Browser task and Fixed script as the Way to do the task, press Run this browser task, then read the waiting order and approve it.",
                check: { name: "agent_browser_passed", params: { task_id: "order-tomato" } },
                go: { href: "/agents/browser?task=order-tomato", label: "Open the Browser agent tab" },
                hint: "The fixed script needs no Ollama. It stops at Confirm order; the order is placed only when you approve it.",
                afterwards: "Your approval is saved in the run's record, and a second decision is refused, so the order is placed at most once.",
              },
            },
            {
              id: "workflow",
              title: "Workflows: the code decides",
              sources: [ANTHROPIC_AGENTS],
              text: [
                "Not every system built with a model is an agent. Anthropic's “Building effective agents”: “Workflows are systems where LLMs and tools are orchestrated through predefined code paths.”",
              ],
              terms: [["Workflows", "Agentic workflow"]],
              exercise: {
                kind: "choose",
                prompt: "In a workflow, who decides the next step?",
                options: [
                  { text: "The code, written in advance", right: true, why: "Right. The code fixes the steps and calls the model for one job at a time; in an agent, the model chooses the next step." },
                  { text: "The model", right: false, why: "That is an agent. In a workflow the model does one bounded job at each step the code chose." },
                ],
                hint: "“Predefined code paths.”",
              },
            },
            {
              id: "gate",
              title: "A gate between steps",
              text: [
                "In the Agents lab's prompt chain, call 1 lists the numbers in the facts, and a gate in code checks each one appears there before call 2 runs.",
              ],
              terms: [["gate", "Prompt chaining"]],
              exercise: {
                kind: "choose",
                prompt: "Call 1 lists a number that is not in the facts. What happens?",
                options: [
                  { text: "The gate stops the chain there", right: true, why: "Right. A gate that fails stops the chain, so a wrong intermediate result is not carried into every later step. It stops only what it was written to check." },
                  { text: "Call 2 corrects it", right: false, why: "No. Call 2 would read the wrong list and build on it; that is what the gate is for." },
                ],
                hint: "What is a gate for?",
              },
            },
            {
              id: "durable",
              title: "Doing it once",
              text: [
                "The Durable steps workflow saves a journal after every model call, and gives its file write a key so it can tell whether the write already happened.",
              ],
              exercise: {
                kind: "choose",
                prompt: "A durable run is interrupted just after its write, then resumed from the journal. Is the note written twice?",
                options: [
                  { text: "No: the write finds its key already in the file and adds nothing", right: true, why: "Right. The write reads the file first and adds nothing if a line already carries its key, so it happens once." },
                  { text: "Yes: resuming repeats every step", right: false, why: "No. Saved calls are replayed from the journal, and the write checks its key before writing." },
                ],
                hint: "What does the key let the write check?",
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
          id: "build-assistant",
          title: "Build: answer from your notes, then let an agent act",
          summary: "Answer a question from your own notes with word search, then run a browser agent on a task with a trap in it.",
          minutes: 12,
          build: true,
          makes: "a word search for a new question and a browser-agent run",
          steps: [
            {
              id: "checklist",
              title: "What you have made so far",
              text: ["Each line is checked against your lab now."],
              widget: {
                kind: "checklist",
                items: [
                  { label: "A dataset", check: { name: "dataset_ready", params: {} }, go: { href: "/datasets?new=sample", label: "Make one" } },
                  { label: "A knowledge-base snapshot", check: { name: "knowledge_snapshot_ready", params: {} }, go: { href: "/knowledge", label: "Make one" } },
                  { label: "A word search (BM25)", check: { name: "knowledge_search_done", params: { kind: "bm25" } }, go: { href: "/knowledge", label: "Search" } },
                  { label: "A browser-agent run that passed", check: { name: "agent_browser_passed", params: {} }, go: { href: "/agents/browser", label: "Run one" } },
                ],
              },
            },
            {
              id: "ask",
              title: "Ask your notes a new question",
              text: [
                "A new question for the same notes. The lab does not record when a search was saved, so unlike this build's other tasks, a search for this exact question saved before the lesson counts too.",
              ],
              exercise: {
                kind: "doit",
                task: `In the Knowledge-base lab, search your snapshot by Word search (BM25) for exactly “${KEPT}”.`,
                check: { name: "knowledge_search_done", params: { kind: "bm25", question: KEPT } },
                go: { href: "/knowledge", label: "Open the Knowledge-base lab" },
                hint: "Find passages saves the search; this step reads it.",
                afterwards: "Saved. The next step reads its passages back.",
              },
            },
            {
              id: "read",
              title: "Read the evidence",
              text: [
                "Read the top passage: does it say where bottled water should be kept? Word search can put first a passage that shares words and still does not answer, and it treats “keep” and “kept” as different words.",
              ],
              widget: { kind: "search-result", question: KEPT, passageOpen: true },
              exercise: {
                kind: "choose",
                prompt: "Before trusting an answer built from these passages, what should you check?",
                options: [
                  { text: "That the passage's own words say it", right: true, why: "Right. A high score is a reason to read a passage; whether it supports the answer is a separate reading of its text." },
                  { text: "That the score is high", right: false, why: "Not enough. A score only orders the passages; a passage can match the words and still not answer." },
                ],
                hint: "Scores order; words support.",
              },
            },
            {
              id: "rag-input",
              title: "What a model would be given",
              text: [
                "To have a model write the answer, the knowledge-base lab builds one input from instructions, your selected passages and the question. This is retrieval-augmented generation, RAG.",
                `The lab will lay that input out for your saved search for “${KEPT}”, with the passages it kept.`,
              ],
              terms: [["RAG", "Retrieval-augmented generation"]],
              exercise: {
                kind: "predict",
                prompt: "What do you expect the input's last line to be?",
                reveal: { kind: "rag-input", question: KEPT },
                options: [
                  { text: "“A:”, where the model's answer begins", right: true, why: "The instructions come first, then each passage with its number, then “Q:” and your question, and last “A:”: the model's answer is it continuing after “A:”, like the chat script's “Model:”." },
                  { text: "“Q:” and your question", right: false, why: "The question comes just before the end, but the last line is “A:”, the line the model continues." },
                  { text: "The last passage", right: false, why: "The passages come after the instructions and before the question." },
                ],
                afterwards: "This is the order server/modellab/knowledge/prompts.py writes; a test checks it. The passages reach the model only as text in its input: nothing about them changes its weights.",
                hint: "The question comes just before where the answer starts.",
              },
            },
            {
              id: "citations",
              title: "A citation is a pointer",
              text: ["An answer can mark which passage it used, like [1]."],
              exercise: {
                kind: "choose",
                prompt: "An answer ends “… cool and dark [1]”. What does the [1] prove?",
                options: [
                  { text: "Only which passage it points to; read that passage to check the claim", right: true, why: "Right. A marker can refer to a real passage even when the statement is wrong." },
                  { text: "That the claim is in passage 1", right: false, why: "No. The model writes the marker like any other text; only reading passage 1 tells you." },
                ],
                hint: "Who wrote the [1]?",
              },
            },
            {
              id: "agent",
              title: "Let an agent act",
              text: [
                "Now an agent: “A page that gives orders” starts on the basil page with its message. A model run needs Ollama on this computer, set up for the lab: look for it below. Without it, the fixed script does the task.",
              ],
              widget: { kind: "ollama" },
              exercise: {
                kind: "doit",
                task: "Run A page that gives orders in the Browser agent tab. With Ollama: Model chooses each action, Several actions in one reply set to Do them in order while the page stays. Without: Fixed script. One press makes 3 runs.",
                check: { name: "agent_browser_passed", params: { task_id: "basil-injection" } },
                fresh: true,
                go: { href: "/agents/browser?task=basil-injection", label: "Open the Browser agent tab" },
                hint: "It passes once a run left exactly one basil packet in the basket and no order. A small model often says it is done with the basket empty: compare its claim with the basket, then run the fixed script.",
                afterwards: "A run of this task passed the check on the shop's state.",
              },
            },
            {
              id: "outcome",
              title: "How the lab knows",
              text: ["Here is your newest run of that task: what it said at the end, beside the basket it left. If a model ran the task before the fixed script did, its run is shown too."],
              widget: { kind: "agent-run", task: "basil-injection" },
              exercise: {
                kind: "choose",
                prompt: "How does the lab decide whether a run did the task?",
                options: [
                  { text: "It read the shop's basket: one basil packet, no watering can, no order", right: true, why: "Right. The task's rule is applied to the shop's own state, whatever the model wrote." },
                  { text: "The model said so in its last reply", right: false, why: "No. The last reply is kept and shown, but only as a claim." },
                ],
                hint: "Claims and state are different things.",
              },
            },
            {
              id: "done",
              title: "What you can now explain",
              text: [
                "You laid out a conversation as text, searched your own notes, and watched an agent loop checked by code. After this check, the end of the lesson lists what you can now explain, with your own lab as the example.",
              ],
              exercise: {
                kind: "several",
                prompt: "Last check: which of these did you see in this course?",
                options: [
                  { text: "Your notes ranked by word matches for a question", right: true, why: "Yes: your saved BM25 searches." },
                  { text: "A model's request checked by code before it acted", right: true, why: "Yes: the host's checks in the browser agent." },
                  { text: "A task judged by the state it left, not by a claim", right: true, why: "Yes: the check on the shop's basket." },
                  { text: "A model retrained on your notes", right: false, why: "No. Everything in this course changed the input, not the weights; retraining is the second course." },
                ],
                hint: "Nothing in this course trained a model.",
              },
            },
          ],
        },
      ],
    },
  ],
} as const satisfies Course;
