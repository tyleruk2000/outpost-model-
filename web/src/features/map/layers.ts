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
  planned?: { title: string; description: string };
  next: string;
  links: Destination[];
}

export const modelsLayer: StackLayer = {
  name: "Models",
  purpose: "Given the tokens so far, calculate a score for each possible next token. Turn those scores into probabilities to pick what to write next.",
  tools: "Pythia and OLMo publish trained language models whose weights you can inspect.",
  lab: "The lab trains a small GPT written in PyTorch. Each operation is written out so you can follow the numbers from a token to the scores for what comes next.",
  next: "Follow a token through a saved model in Explore or its Walkthrough.",
  links: [{ label: "Explore", href: "/explore" }, { label: "Walkthrough", href: "/explore?panel=walkthrough" }],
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
    links: [{ label: "Architecture guide", href: architectureUrl, document: true }],
  },
  {
    name: "Data and vector stores",
    purpose: "Keep passages alongside their vectors, so a search can return the text behind the closest matches.",
    tools: "pgvector adds vector search to PostgreSQL. Qdrant stores and searches vectors alongside information about each item.",
    lab: "The lab keeps its training text, token ids and checkpoints in local files so you can inspect and copy them. It has no store for searching passage vectors.",
    planned: { title: "Comes with the retrieval lab", description: "Store passage vectors and use them to look up the matching text." },
    next: "You can inspect the text kept for training today.",
    links: [{ label: "Training data in Datasets", href: "/datasets" }],
  },
  {
    name: "Embeddings and retrieval libraries",
    purpose: "Turn a question and passages into lists of numbers called vectors. Compare them to find passages that may help answer the question.",
    tools: "Sentence Transformers can encode passages. Faiss can find nearby vectors in a collection.",
    lab: "Explore shows the learned vector for each token, because that is what the GPT reads. Searching passages by meaning needs vectors for whole passages and a way to compare them with a question.",
    planned: { title: "Comes with the embedding lab", description: "Encode whole passages and compare them with a question." },
    next: "Open saved weights to inspect individual token vectors.",
    links: [{ label: "Token embeddings in Explore", href: "/explore?panel=embeddings" }],
  },
  {
    name: "Model access and serving",
    purpose: "Load trained weights and give another program an address where it can send a request and receive a reply.",
    tools: "llama.cpp and vLLM can both serve language models through a chat API.",
    lab: "The optional local chat API gives each run that can write text a model name once it has saved weights. Each request uses the latest checkpoint or snapshot. The API uses Chat’s script format and generation code so both continue the conversation in the same way.",
    next: "Settings shows the address, available model names and a way to send a request.",
    links: [{ label: "Chat API in Settings", href: "/settings" }],
  },
  modelsLayer,
];
