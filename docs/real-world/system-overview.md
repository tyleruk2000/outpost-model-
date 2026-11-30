# A system from end to end

[Real-world AI systems](README.md)

The Morrow tool library has a manual, a loan register and a form where a
person can ask questions. The manual describes a rule that changes only
when someone revises the document. The register describes who has a tool
today and changes with every loan. A language model writes text from the
input it receives at the moment. Give the search index, loan register and
model distinct jobs so that you can look at a failed answer and find the
first wrong hand-off.

## Follow one request

```mermaid
flowchart TD
  accTitle: A cited answer passes through five parts
  accDescr: The interface sends a question, the service finds passages and builds an input within budget, the model writes a draft, and the service delivers an answer with sources.
  A[Question in browser] --> B[Application service]
  B --> C[Search local passages]
  C --> D[Build messages and source list]
  D --> E[Local model runtime]
  E --> F[Check reply and source markers]
  F --> G[Answer and source links in browser]
```

1. The browser sends the question, conversation ID and any user-selected
   scope, such as “this manual only”. The app resolves the conversation and
   the documents the user can access.
2. Search receives the query and scope. It returns ranked passage IDs,
   text and page or heading information. For the question about rain,
   the useful passage says “Use the PX-17 only in a dry work area.” A hit
   about the extension lead alone leaves the sander rule unresolved.
3. The app builds messages. These include instructions, the question,
   the numbered passage and earlier exchanges that fit the chosen
   budget. The app retains the association between each number and its
   original passage. See [chat with evidence](rag.md).
4. The model runtime loads the selected weights and tokeniser. It converts
   messages into the model's input, predicts successive tokens and returns
   fragments of a reply. A possible reply for these fictional records is
   “Wait until the work area is dry [1].”
5. The app associates a visible source link with marker `[1]`. Opening it
   reveals the original wording. The app can verify that marker 1 exists.
   To judge whether the claim follows, compare it with the quoted text.

| Part | Receives | Returns | Retains in this design |
| --- | --- | --- | --- |
| Interface | Person's input and app events | Request, displayed reply and source links | Draft text while the form stays open |
| Retrieval | Query, scope and index revision | Ranked passage IDs, scores and extracts | Search index and passage records |
| Application service | Question, session, hits and model events | Stream and final result | Conversation rows and source references, subject to retention rules |
| Model runtime | Messages, model ID and generation settings | Text or structured tool requests and completion metadata | Loaded model and any temporary inference cache |
| Loan register | Item ID and time or an authorised operation | A typed result such as availability | The authoritative loan state |

## Separate preparation from answering

```mermaid
flowchart TD
  accTitle: Preparation makes files that answering reads
  accDescr: A preparation path builds a corpus index or saves trained weights. The answering path reads the appropriate artifacts and uses a current question to produce a reply.
  A[Source files] --> B[Prepare searchable passages]
  B --> C[Versioned index]
  A --> D[Prepare training data]
  D --> E[Train and save model weights]
  C --> F[Answer a new question]
  E --> F
  G[Already installed model] --> F
```

A retrieval application can use an already installed model and skip model
training entirely. When the library changes the PX-17 manual, process the
new version and publish the matching index. An app that needs to check
Saturday availability should read the register at request time. A record
can change again after the reply, so show the time the lookup happened.

Training changes weights and produces a new model artifact. Retrieval
changes which written evidence is sent with each request. Tools let the
application look up or act on structured state. A prompt asks the model
to use the evidence and format its reply. These are independent places to
measure a change.

## Compare Model lab and Outpost

**Try in this lab.** Use [Chat](http://127.0.0.1:8321/chat) with a saved
checkpoint. Send the rain question, select a generated token and choose
**Open this point in Explore** in Candidates. Explore opens Step through
at the same checkpoint with the Chat script through that token, including
prior input and generated text. The link carries the original token IDs
when they fit in the address. Otherwise Explore tokenises the script
again. A Tiny checkpoint trained on sample text shows how continuation
works. Use the exercise below to see passage lookup. [Chat and generation](../chat-and-generation.md) ·
[Model lab chat route](../../server/modellab/chat/routes.py)

**Run outside the lab.** With Outpost and a local Ollama model already
prepared for offline use, open Outpost Chat and ask about a fictional
document you added locally. Compare a plain conversation with one using
the library and open the reply's sources. Outpost's app owns the conversation
and retrieval. For an Ollama server it uses native `/api/chat` to generate.
Its separate built-in embedding component, when used for search by meaning,
does the search representation job. The setup in this manual uses Ollama for
chat and, if you choose an external embedding server, local Ollama for that
server as well.
[Outpost's Chat guide](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md#chat) ·
[Outpost's model provider](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/answers/provider.ts) ·
[Ollama's chat request and response](https://docs.ollama.com/api/chat)

**Try in this lab.** Open [Outpost recorder](http://127.0.0.1:8321/recorder), import a fictional document and ask a question. Follow the selected turn from its messages through Ollama's reply and Outpost's displayed citation blocks. [Recorder setup and experiments](../outpost-recorder.md)

## Find the stage that lost the answer

| Observation | First thing to inspect | Measurement to keep |
| --- | --- | --- |
| Search missed the current manual | Source version, scope and highest-ranked candidates | Whether a passage with the answer reached the first few results |
| Search found the rule and the answer contradicted it | Exact messages, model reply and source mapping | Correct supported claims per case |
| Answer quoted the manual when asked about a current loan | Which data source or tool the app used | Fraction of availability questions answered from the register |
| Answer finished slowly | Queue, lookup, first visible content and completion timestamps | Time at each boundary across several runs |

Try replacing a guessed source with the correct quotation by hand while
holding the model and question fixed. If the same model now answers
correctly, retrieval or context assembly is a plausible place to improve.
If the quoted rule is clearly present and the reply still contradicts it,
look at the model, instructions or answer format.
