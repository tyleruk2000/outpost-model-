# The application stack

A person types into a screen. A program behind it prepares a request, a model
predicts what to write, and a reply comes back. A document-search app also needs a
way to find relevant passages before the model writes. The Map follows these jobs
from the model at the bottom to the interface at the top.

Today the lab shows the bottom of the stack in depth and the upper layers hardly
at all. The open tools named here change quickly. Naming an example implies no
endorsement. Open **Map** in the running lab to select a layer. Links into the lab
below use its default local address. If you run it on another port, use the same
path there.

## Models

Given the tokens so far, calculate a score for each possible next token. Turn
those scores into probabilities to pick what to write next.

**Open tools.** Pythia and OLMo publish trained language models whose weights you
can inspect.

**In this lab.** The lab trains a small GPT written in PyTorch. Each operation is
written out so you can follow the numbers from a token to the scores for what
comes next.

**Here now.** Open a saved checkpoint in Explore, or go straight to its Walkthrough
to follow a token. [Explore](http://127.0.0.1:8321/explore) ·
[Walkthrough](http://127.0.0.1:8321/explore?panel=walkthrough)

## Model access and serving

Load trained weights and give another program an address where it can send a
request and receive a reply.

**Open tools.** llama.cpp and vLLM can both serve language models through a chat API.

**In this lab.** An optional local chat API lets another program use a checkpoint
from one of your runs. It calls the lab’s own generation code so the model
continues the conversation in the same way as in Chat.

**Here now.** Settings shows the address, available model names and a way to send
a request. [Chat API in Settings](http://127.0.0.1:8321/settings)

## Embeddings and retrieval libraries

Turn a question and passages into lists of numbers called vectors. Compare them
to find passages that may help answer the question.

**Open tools.** Sentence Transformers can encode passages. Faiss can find nearby
vectors in a collection.

**In this lab.** Explore shows the learned vector for each token, because that is
what the GPT reads. Searching passages by meaning needs vectors for whole passages
and a way to compare them with a question.

**Comes with the embedding lab.** With a checkpoint you can inspect individual
token vectors today. [Token embeddings in Explore](http://127.0.0.1:8321/explore?panel=embeddings)

## Data and vector stores

Keep passages alongside their vectors, so a search can return the text behind the
closest matches.

**Open tools.** pgvector adds vector search to PostgreSQL. Qdrant stores and
searches vectors alongside information about each item.

**In this lab.** The lab keeps its training text, token ids and checkpoints in
local files so you can inspect and copy them. It has no store for searching
passage vectors.

**Comes with the retrieval lab.** You can inspect the text kept for training
today. [Training data in Datasets](http://127.0.0.1:8321/datasets)

## Backend and orchestration

Coordinate the work behind a question. An app might look up passages, put them
into a prompt, ask the model to continue it and send the reply back.

**Open tools.** Django can handle incoming web requests. Haystack can connect a
passage search to a model call.

**In this lab.** The FastAPI server lays out the conversation as token ids, runs
generation and streams the reply. Keeping these steps in Python makes it possible
to follow one message through the code. Chat does no passage lookup.

**Here now.** Read how a chat request moves between the browser and Python.
[Architecture guide](architecture.md)

## Frontend

Give a person somewhere to type a question and read the reply as it arrives.

**Open tools.** Gradio builds interfaces for model demos. Svelte builds
interactive pages in the browser.

**In this lab.** React draws the screens in this app. In Chat, each token appears
as the server sends it, so you can watch the reply grow.

**Here now.** Open the chat screen. To send a message, choose a run with a saved
checkpoint. [Chat](http://127.0.0.1:8321/chat)
