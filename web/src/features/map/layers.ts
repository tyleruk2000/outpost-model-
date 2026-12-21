// Vite copies the guide into the build. The lab's static file server can then serve
// the actual document on this machine, including when the lab is offline.
import architectureUrl from "../../../../docs/architecture.md?url";

interface Destination {
  label: string;
  href: string;
  document?: boolean;
}

export interface StackLayer {
  name: string;
  purpose: string;
  tools: string;
  lab: string;
  next: string;
  links: Destination[];
}

export const modelsLayer: StackLayer = {
  name: "Models",
  purpose: "A language model scores possible next tokens (the numbered pieces of text it reads and writes) to continue text. An embedding model turns a question or passage into a vector (a list of numbers) so a search can compare them. The output depends on the model’s job.",
  tools: "Pythia and OLMo publish trained language models whose weights you can inspect.",
  lab: "The lab trains a small GPT and a scratch embedding model in PyTorch. The GPT produces next-token scores; the embedding model produces a passage or question vector. Saved weights are separate from the temporary values calculated for an input.",
  next: "Follow a token through a saved GPT in Explore or its Walkthrough, or inspect a question and passage in an embedding model. Opening these pages does not train either model.",
  links: [{ label: "Explore", href: "/explore" }, { label: "Walkthrough", href: "/explore?panel=walkthrough" }, { label: "Inspect an embedding model", href: "/embeddings/inspect" },
    { label: "Thinking on and off with a local model", href: "/knowledge/thinking" },
    { label: "Train the lab’s Tiny GPT to write its working first", href: "/knowledge/thinking/steps" },
    { label: "Models that are not neural networks", href: "/classic" },
    { label: "Fine-tune, adapter, merge and quantise: the model tree", href: "/model-tree" },
    { label: "Use a model from the Hugging Face Hub, from its card to your own picture", href: "/hub-model" }],
};

// Drawn from the screen a person touches down to the weights that make each prediction.
export const layers: StackLayer[] = [
  {
    name: "Frontend",
    purpose: "Give a person somewhere to type a question and read the reply as it arrives.",
    tools: "Gradio builds interfaces for model demos. Svelte builds interactive pages in the browser.",
    lab: "React draws the screens in this app. In Chat, each token appears as the server sends it, so you can watch the reply grow.",
    next: "Open Chat to send a message. Try a run that has saved a checkpoint.",
    links: [{ label: "Chat", href: "/chat" }],
  },
  {
    name: "Backend and orchestration",
    purpose: "Coordinate the work behind a question. An app might look up passages, put them into a prompt, ask the model to continue it and send the reply back.",
    tools: "Django can handle incoming web requests. Haystack can connect a passage search to a model call.",
    lab: "The FastAPI server lays out the conversation as token ids, runs generation and streams the reply. Keeping these steps in Python makes it possible to follow one message through the code. Chat does no passage lookup.",
    next: "Read how a chat request moves between the browser and Python.",
    links: [{ label: "Architecture guide", href: architectureUrl, document: true },
      { label: "What Outpost put in a model’s context", href: "/recorder?view=captures" },
      { label: "A model in a loop with tools: the Agents lab", href: "/agents" },
      { label: "Workflows: code paths around a model", href: "/agents/workflows" },
      { label: "An agent that uses a browser", href: "/agents/browser" }],
  },
  {
    name: "Data and vector stores",
    purpose: "Keep passages alongside their vectors, so a search can return the text behind the closest matches.",
    tools: "pgvector adds vector search to PostgreSQL. Qdrant stores and searches vectors alongside information about each item.",
    lab: "A saved snapshot keeps prepared passages and their source positions in local files. A saved search connects the question and its scores to those same passages.",
    next: "Open Knowledge-base lab to choose a dataset, prepare a snapshot and inspect the source text behind a search result.",
    links: [{ label: "Search passages in the Knowledge-base lab", href: "/knowledge" }, { label: "Training data in Datasets", href: "/datasets" },
      { label: "One format for every source", href: "/datasets/one-format" }, { label: "Learn the notes or look them up", href: "/knowledge/learn-or-look-up" }],
  },
  {
    name: "Embeddings and retrieval libraries",
    purpose: "Turn a question and passages into lists of numbers called vectors. Compare them to find passages that may help answer the question.",
    tools: "Sentence Transformers can encode passages. Faiss can find nearby vectors in a collection.",
    lab: "Knowledge-base lab can compare a question and passages using a saved scratch encoder or verified local MiniLM. The GPT uses a separate vector for each token as an input to its next-token calculation.",
    next: "Inspect how an encoder combines the tokens of a passage into one vector, then see how search uses those vectors to rank passages.",
    links: [{ label: "Inspect a passage encoder", href: "/embeddings/inspect" }, { label: "Token embeddings in Explore", href: "/explore?panel=embeddings" }],
  },
  {
    name: "Model access and serving",
    purpose: "Load trained weights and give another program an address where it can send a request and receive a reply.",
    tools: "llama.cpp and vLLM can both serve language models through a chat API.",
    lab: "The optional local chat API gives each run that can write text a model name once it has saved weights. Each request uses the latest checkpoint or snapshot. The API uses Chat’s script format and generation code so both continue the conversation in the same way.",
    next: "Settings shows the address, available model names and a way to send a request.",
    links: [{ label: "Chat API in Settings", href: "/settings" },
      { label: "Compare local models on Outpost’s questions", href: "/recorder?view=compare" }],
  },
  modelsLayer,
];
