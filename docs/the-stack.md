# The application stack

A person types into a screen. A program behind it prepares a request, a model
predicts what to write, and a reply comes back. A document-search app also needs a
way to find relevant passages before the model writes. The Map follows these jobs
from the model at the bottom to the interface at the top.

Each block names a responsibility. Its size and position explain the structure of
the app rather than measure the length or importance of an operation. The open
tools named here change quickly. Naming an example implies no
endorsement. Open **Map** in the running lab to select a layer. Links into the lab
below use its default local address. If you run it on another port, use the same
path there.

On a teaching panel, **Where this fits** follows one operation from its input to
the part of the lab that uses its result. For example, when you make a dataset,
your browser asks the lab to prepare the text. The dataset builder splits each new
document into training and validation passages. The writer saves these on disk,
ready for a later training run. Open **Read the Python** to compare the worked
example with the lines that perform the split.

## Where the code lives

| Project folder | Its job in the lab |
| --- | --- |
| `web/src/` | React builds the screens that run in your browser. For example, the dataset form sends the source choices you made to the lab. |
| `server/modellab/` | Python runs on the lab machine. The `datasets/` folder prepares text, `training/` runs the updates and `model/` contains the GPT calculations. |
| `data/` | The default place on disk for saved inputs and results, including datasets and model checkpoints. The lab can use other storage locations you select. |

A path such as `server/modellab/datasets/store.py` starts at the project folder.
Here `datasets` names the part that manages datasets, and `store.py` is a file
of Python code. **From line** gives the line number where the excerpt starts
in that file.

## Models

A language model scores possible next tokens (the numbered pieces of text it reads and writes) to continue text. An embedding model turns a question or passage into a vector (a list of numbers) so a search can compare them. The output depends on the model’s job.

**Open tools.** Pythia and OLMo publish trained language models whose weights you can inspect.

**In this lab.** The lab trains a small GPT and a scratch embedding model in PyTorch. The GPT produces next-token scores; the embedding model produces a passage or question vector. Saved weights are separate from the temporary values calculated for an input.

**Here now.** Follow a token through a saved GPT in Explore or its Walkthrough, or inspect a question and passage in an embedding model. Opening these pages does not train either model.
[Explore](http://127.0.0.1:8321/explore) ·
[Walkthrough](http://127.0.0.1:8321/explore?panel=walkthrough) ·
[Inspect an embedding model](http://127.0.0.1:8321/embeddings/inspect)

![The Map distinguishes text generation from embedding search](screenshots/map-model-jobs-light.png)

[Narrow dark-theme view](screenshots/map-model-jobs-narrow-dark.png). This is a
static application map, not a measurement from a trained model.

## Model access and serving

Load trained weights and give another program an address where it can send a
request and receive a reply.

**Open tools.** llama.cpp and vLLM can both serve language models through a chat API.

**In this lab.** The optional local chat API gives each run that can write text a
model name once it has saved weights. Each request uses the latest checkpoint or
snapshot. The API uses Chat’s script format and generation code so both continue
the conversation in the same way.

**Here now.** Settings shows the address, available model names and a way to send
a request. [Chat API in Settings](http://127.0.0.1:8321/settings)

## Embeddings and retrieval libraries

Turn a question and passages into lists of numbers called vectors. Compare them
to find passages that may help answer the question.

**Open tools.** Sentence Transformers can encode passages. Faiss can find nearby
vectors in a collection.

**In this lab.** Knowledge-base lab can compare a question and passages using a
saved scratch encoder or verified local MiniLM. The GPT uses a separate vector
for each token as an input to its next-token calculation.

**Here now.** Inspect how an encoder combines the pieces of a passage into one
vector, then see how search uses those vectors to rank passages.
[Inspect a passage encoder](http://127.0.0.1:8321/embeddings/inspect) ·
[Token embeddings in Explore](http://127.0.0.1:8321/explore?panel=embeddings)

## Data and vector stores

Keep passages alongside their vectors, so a search can return the text behind the
closest matches.

**Open tools.** pgvector adds vector search to PostgreSQL. Qdrant stores and
searches vectors alongside information about each item.

**In this lab.** A saved snapshot keeps prepared passages and their source
positions in local files. A saved search connects the question and its scores
to those same passages.

**Here now.** Open Knowledge-base lab to choose a dataset, prepare a snapshot and
inspect the source text behind a search result.
[Search passages in the Knowledge-base lab](http://127.0.0.1:8321/knowledge) ·
[Training data in Datasets](http://127.0.0.1:8321/datasets)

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

**Here now.** Open Chat to send a message. Try a run that has saved a checkpoint. [Chat](http://127.0.0.1:8321/chat)
