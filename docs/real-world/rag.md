# Chat with evidence

[Real-world AI systems](README.md)

Retrieval-augmented generation, or RAG, gives a text model evidence
found at request time. Use it when the answer should depend on a body of
documents that can change, and the reader needs to see the source.
For an exact known field or a short policy that can be shown directly,
a search result or a link may already answer the question. The original
research used a different architecture than the simple application
workflow below. Both pair a generator with material retrieved from
external memory. [Original RAG paper](https://arxiv.org/abs/2005.11401)

## Retrieve, pack, answer and check

```mermaid
flowchart TD
  accTitle: Use evidence before asking for an answer
  accDescr: The application retrieves passages and checks whether any evidence is available. It packs the best sources with the question, then checks citation markers. When evidence is missing it reports that explicitly.
  A[Question and allowed scope] --> B[Retrieve candidate passages]
  B --> C{Usable evidence}
  C -->|No| D[Report no supporting passage]
  C -->|Yes| E[Pack numbered passages and the question]
  E --> F[Ask the model for a cited answer]
  F --> G[Check source IDs and show citations]
```

1. Resolve the user's access and any selected document scope before searching.
   The retriever can use exact words, meaning or both. For the rain question,
   keep the current manual eligible and record the year.
2. Keep the passage that establishes dry operation. Keep the extension-lead
   passage only if it answers a separate part of the question. Record candidate
   IDs and which ones fit into the final input. Retrieval and context
   assembly have different failure points.
3. Give each selected passage a short source number and keep a separate map
   from that number to a document revision, heading or page and quote. Use
   the original question as the user message. Provide the extracts as data
   and keep application instructions separate from document text.
4. Ask the model to cite an allowed source after each factual claim and
   say when a needed fact is missing. A possible answer for the fictional
   library is “Wait until the work area is dry [1].”
5. Reject, flag or repair unknown markers according to your product's
   response policy. Count known markers and separately inspect factual
   support. A passage about cleaning the sander can have a valid marker
   and still fail to justify a claim about rain.

When there is no relevant passage, return a clear insufficient-evidence
result or ask a clarifying question. Distinguish a successful lookup with
no results from a retrieval error. A valid citation number can establish a
reference. Factual support still needs the source text to entail the claim.
Measure how often answers are right, how often they cite support and how
often they answer despite missing evidence. See [evaluation](evaluation.md).

## Give each kind of input a budget

Suppose the reader's model accepts 2,048 total tokens. In a **computed
example**, setting aside 256 for the reply leaves 1,792 for its input.
If the system instructions, message wrapper and current question use
192, and included history uses 400, then 1,200 tokens remain for evidence.
The counts are illustrative. Measure the actual model's assembled input
when the runtime exposes it, because role markers and the chat template
add tokens beyond the visible prose.

Pack source headers, extracts and delimiters into the same budget as their
text. When two chunks overlap heavily, retain the stronger one unless both
contribute distinct support. If the budget cuts a passage before an
exception or warning, shorten at a clearer boundary or omit it. Keep a
list of what was left out. Scope is an application decision, enforced by
the retrieval step. Claims or instructions written inside a document
should have no authority to expand it.

The complete Python examples below run in a local Terminal using Python 3's
standard library. They need no Model lab server, model download or extra
packages. Their inputs are written in the programme so you can change them.

Start in any folder. In **Terminal**, make a fresh folder for these examples:

```sh
modellab_example="$(mktemp -d)"
printf 'Save the example files in: %s\n' "$modellab_example"
```

Keep this Terminal open. In your text editor, create the named `.py` file in
that printed folder and paste the complete Python block into it. The shell
command after each programme runs that file. The shell command and the Python
programme belong in different places.

**Run outside the lab.** Copy this Python 3 example to see selection and
marker checking. The sizes are pre-counted toy values including each
source header. This exercise uses a fixed priority order and whole
passages.

**In your editor:** save this complete programme as `budget_passages.py` in the
folder printed above.

```python
import re

passages = [
    ("manual-2026-dry", 500),
    ("manual-2026-lead", 480),
    ("desk-return", 350),
]
remaining = 1200
sources = {}
for passage_id, size in passages:
    if size <= remaining:
        sources[len(sources) + 1] = passage_id
        remaining -= size

draft = "Wait until the work area is dry [1]. It is waterproof [9]."
markers = {int(value) for value in re.findall(r"\[(\d+)\]", draft)}
print(sources, remaining, sorted(markers - sources.keys()))
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/budget_passages.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

The computed result keeps sources 1 and 2, leaves 220 tokens and
reports marker 9 as unknown. If you replace 9 with 2, the marker check
passes. Ask whether the extension-lead passage proves the tool is
waterproof. This is a quick illustration of why you need both checks.

## Rewrite a follow-up only as far as the evidence permits

```mermaid
flowchart TD
  accTitle: Choose search text without changing the question
  accDescr: An explicit topic uses the new question. An ambiguous follow-up may use a standalone search query derived from context, and unresolved referents can trigger clarification.
  A[New message and recent context] --> B{Topic clear}
  B -->|Yes| C[Search the new question]
  B -->|No| D[Resolve the follow-up referent]
  D --> E[Search a standalone query]
  D --> F[Ask which subject the person means]
  C --> G[Answer the original message]
  E --> G
```

Query rewriting is useful when “What if it's still damp?” follows several
messages about the PX-17. A search phrase such as “PX-17 sander use in
damp work area” retains the subject. If a user names a different model,
search for that new identifier. If the history contains two plausible
referents, ask which one the user means. For a single clear question an
extra rewriting step can add latency and introduce errors.

One design uses deterministic follow-up rules. Another asks a model to
produce a search query, with the original message still available to the
answering stage. Log the original question, search query and whether
rewriting used prior context. Test preserved identifiers, negation and
date qualifiers. Compare reference-passage recall and time on a labelled
set of follow-ups and new subjects. A rewriter that turns “Can I use it
while wet?” into “How to use it in a dry place” may lose the very contrast
that needs answering.
[Ma et al., Rewrite–Retrieve–Read](https://arxiv.org/abs/2305.14283)

## What Outpost does today

**Run outside the lab.** In a separate offline Outpost installation
with local Ollama, add two fictional Markdown notes, one about the
PX-17 and one about the return desk. In library Chat, ask the rain
question, ask “Why?” and then ask about a new subject you have not
added. Read which search and sources Outpost shows. Its chat code uses
a subject rule and the previous search for follow-ups that name no new
subject. This is a hand-written rule. A model-generated standalone rewrite
and a learned reranker are alternative patterns.

This optional exercise requires prepared, running local services: the test
Outpost at `http://127.0.0.1:8080` and its offline Ollama connection. Before the
Chat part, select a local chat model already installed in that Ollama instance.
Use a disposable practice library for the two notes, keeping its folder and
launch method recorded. No live library or Outpost code needs changing. The
standalone passage-budget calculation above does not require either service.

With search by meaning switched off, as it is by default, Outpost
retrieves by keywords. An available semantic source can enable hybrid
passage search. For ordinary library Chat without a document scope,
the runner requests up to five document or note passages and starts
with a 6,000-character passage budget by default. The assembler can
keep the first passage even when it exceeds this selection budget.
Outpost numbers the excerpts, keeps source references with the reply
and can add tool results when the conversation offers tools. With
tools disabled, an empty library search ends the grounded turn
without a generation request.
[Outpost Chat documentation](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md#chat) ·
[Outpost's retrieval and context API](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/ai.md#the-api) ·
[Chat runner and follow-up rule](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/chat/run.ts) ·
[Context assembly and marker checks](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/retrieval/index.ts)

With those notes indexed in a local test Outpost, you can also inspect
the assembled context without asking Ollama to generate. Adjust the port
to your local instance if needed. Outpost requires the `X-Outpost-Request: 1`
header on a script's API POST, including this read. On success, inspect
`text` for numbered passages and `citations` for their source records.
Check that at least one quote supports the dry-area rule, then try the
unknown item and compare. Empty `text` means no passages matched.

```sh
curl --noproxy 127.0.0.1 --silent --show-error --fail \
  http://127.0.0.1:8080/api/retrieval/context \
  -H 'X-Outpost-Request: 1' \
  -H 'Content-Type: application/json' \
  --data '{"query":"PX-17 dry","limit":3,"maxChars":1000,"mode":"keyword"}'
```

Run that command in **Terminal** on the test Outpost computer, from any folder.
It prints the context response and exits; it does not start either service.
When finished, stop each dedicated practice instance through the method that
launched it: **Ctrl+C in its own Terminal** for a foreground process, or its
app/container controls otherwise. Leave any service that was already shared
with other work running. After the dedicated test Outpost has stopped, you can
discard the disposable library folder you created for these notes. Keep any
exported evidence you want to study; do not use your normal library as this
cleanup target.

**Try in this lab.** In [Chat](http://127.0.0.1:8321/chat), use the
context view of a saved checkpoint to see what happens as a conversation
gets longer. This shows the token budget for the lab's GPT. Use the
outside-lab exercises above to observe retrieval.
[How the lab lays out a conversation](../chat-and-generation.md)

In [Outpost recorder](http://127.0.0.1:8321/recorder), ask the same question in two fresh conversations with library search on and off. Inspect the actual request for the passage that contains the answer. [Worked retrieval exercise](../outpost-recorder.md#try-the-same-question-with-and-without-a-passage)

**Try in this lab.** In [Knowledge-base lab](http://127.0.0.1:8321/knowledge),
read the search-only result, then compare the same question with and without
the passages supplied to one pinned answer model. Import the changed Falcon
note and repeat the question. Inspect which text reached each model and
whether its answer follows from the source. [Falcon exercises](../knowledge-base-lab.md#try-the-falcon-notes)

## Follow a real comparison in the lab

Open **Knowledge-base lab → Try RAG patterns → Open recorded example**.
The fictional Juniper relay takes ten minutes after the amber status before
its transfer latch can open. A training board uses the same words but gives
a different instruction. The screen shows which note came first and what
actually reached the pinned Qwen model. In the rank diagram, choose any note
to highlight its path and read its exact source and before-and-after
positions. The wording control opens another saved ranking. The answer
panel names the search words used for its saved replies.

- **Resolve the subject.** “Can I lift it straight away?” receives the earlier
  XR-71 identifier for search. Word search previously gave the supporting
  note no rank. It moved to rank 3 after resolution. The answer prompt uses
  the original question and the earlier message in every arm.
- **Compare fusion and reordering.** Choose **Ask in different words**.
  The fused list put the supporting note first. Counting adjacent word pairs
  moved it to third, outside the two passages given to the model. The
  fused-context Qwen reply gave ten minutes. The reranked-context reply said
  it could not determine the time. The set in the first five stayed fixed.
- **Read the source behind a marker.** The follow-up reply cited the actual
  relay note alongside the training board, leaving the decision unclear.
  The arm with the reviewed relay passage gave the correct wait and omitted
  a numeric marker. Meaningful evidence and visible citations need separate
  checks.
- **Try a missing answer.** The XR-71 valve number is absent. A similar note
  names the XR-17 number. The strict no-answer reply says the requested
  number is missing. A search result can be relevant in topic and still
  provide no answer.

The recorded run used eight fixed passages and seven evaluation cases.
Five have a reviewed answer, one declares no answer and one names two
possible subjects. Top-five hit rate counts cases with any supported
passage in the first five. Recall at 5 counts the proportion of all
supporting passages retrieved and needs complete grades. Both fused and
reordered lists had a top-five hit on 5 of 5 eligible cases. Mean known-gain
nDCG at 5 fell from 0.869 to 0.806 after reordering. These are results from
the authored fixture and the displayed recipe.

The first-stage merger is reciprocal-rank fusion. The reranker is a
deterministic word-pair exercise. A learned reranker would score each
question and candidate passage with a trained network. Outpost's actual
follow-up and passage-search behaviour are described above. The
[Outpost Recorder](../outpost-recorder.md) shows actual captured requests
and replies from that separate application.

The [Knowledge command](../../examples/knowledge_base.py) can open the
recording or reproduce the fixed cases through the ordinary local server.
Each generated answer requires a reviewed payload digest. Here are the
terminal steps on a disposable server with the pinned MiniLM assets and
the approved local-only Qwen model configured.

```sh
practice_url="http://127.0.0.1:18321"
python3 examples/knowledge_base.py --base-url "$practice_url" practice recorded > recorded.json
python3 examples/knowledge_base.py --base-url "$practice_url" practice search paraphrase > practice-search.json
search_id="$(python3 -c 'import json; print(json.load(open("practice-search.json"))["id"])')"
python3 examples/knowledge_base.py --base-url "$practice_url" practice preview "$search_id" > practice-preview.json
python3 -m json.tool practice-preview.json
preview_digest="$(python3 -c 'import json; print(json.load(open("practice-preview.json"))["digest"])')"
python3 examples/knowledge_base.py --base-url "$practice_url" practice answer "$search_id" "$preview_digest" > practice-answer.json
```

The recorded path opens without optional tools. For an actual rerun the
provider uses Ollama 0.40.16 and the exact approved `qwen3:0.6b` digest
`6f76d4346c34ba89df6e137fb661b4bb4daf322c1151b6ef0dfda981070a851f`.
The lab keeps the actual ordered messages and provider-reported input
and output counts. Internal token positions and per-reply model memory
remain unavailable.
