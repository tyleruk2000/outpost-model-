# Embeddings and search

[Real-world AI systems](README.md)

Search should put useful passages where a person or an answer system
can reach them. “PX-17” is an exact identifier. “Can I use it outside
after rain?” might only share a few words with “Operate the sander only
in a dry work area.” Use a labelled query set to see which kinds of
matching matter.

## Turn a document into passages

```mermaid
flowchart TD
  accTitle: Build passages with readable source locations
  accDescr: Extracted sections are divided into passages, with optional shared boundary text. Each passage keeps its source position and is available to keyword or vector search.
  A[Text with page and heading] --> B[Cut into passages]
  B --> C[Keep passage text and source position]
  C --> D[Build keyword index]
  C --> E[Encode passage vectors]
```

Treat headings, paragraphs, pages and repeated table headers as clues
about what belongs together. For a long section, use a length target
and back up to a sensible boundary. For every passage keep the
document and revision, heading or page, text span and a stable ID.
A token budget belongs to a specific tokeniser. A character budget
can be convenient for extraction but gives only a rough limit on
how many tokens the model reads.

**Computed example.** Number the tokens of a section 1 to 24. Cutting
at 8 tokens with 2 tokens of overlap yields windows 1–8, 7–14, 13–20
and 19–24. A phrase at positions 7–10 can appear together in the second
window, provided those cuts are allowed. The four windows store 30
token positions, six of them repeated. The example uses fixed windows.
A section-aware chunker can shift the endpoints to preserve words.

1. Start with a whole section if it fits the reader's budget and answers
   one question. Cut longer sections into passages.
2. Try overlap if evidence crosses a cut. Reuse the minimum boundary
   text needed to answer the representative questions.
3. In the results, group repeated hits by source or text identity where
   they crowd out another supporting passage. Keep distinct pieces
   needed for questions with multiple supporting facts.
4. Compare a small and a larger window with the same queries.
   Measure whether the answer and qualifier occur together, how many
   duplicate positions get packed and how much context is used.

Very large passages can mix topics. Very small ones can split a rule
from its exceptions. Overlap increases indexing and retrieval work
and can return near-identical candidates. When a fact belongs to a
known structured field, a direct lookup can preserve it more clearly
than splitting it into prose.
[Outpost's section-aware chunker](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/search/chunker.ts)

## Search by terms and by vectors

A lexical index connects a term to the passages in which it appears.
A ranking method such as BM25 can account for term frequency and
passage length. Preserve identifiers such as `PX-17` in a field with a
known matching rule when punctuation or stemming changes what users
need to look up. [SQLite FTS5 and BM25](https://www.sqlite.org/fts5.html#the_bm25_function)

A passage embedding is a vector calculated by an encoder from an
entire passage. A query encoder produces a vector in the compatible
space. Some model families use different query and document
instructions, so read the model's input requirements. Compare each
query vector with stored passage vectors. Cosine similarity divides
the dot product by both vector lengths. With unit vectors the dot
product alone gives the same ranking. For a small corpus, compare
against every vector as a reference. An approximate nearest-neighbour
index can reduce search work on a larger corpus, and it may miss
results the exact search finds. Check that trade-off under the same
filters. [Faiss on metric choice and normalisation](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)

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

**Run outside the lab.** Save this as `cosine_search.py` and run it with
Python 3. The query and three passage vectors use hand-chosen coordinates
so you can follow the arithmetic.

**In your editor:** save this complete programme as `cosine_search.py` in the
folder printed above.

```python
from math import hypot

query = (3, 4)
passages = {
    "dry-work rule": (6, 8),
    "extension lead": (0, 2),
    "return desk": (4, -3),
}

def cosine(left, right):
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimension")
    length_product = hypot(*left) * hypot(*right)
    if not length_product:
        raise ValueError("cosine needs non-zero vectors")
    return sum(a * b for a, b in zip(left, right)) / length_product

ranked = sorted(passages, key=lambda title: -cosine(query, passages[title]))
for title in ranked:
    print(f"{cosine(query, passages[title]):.2f}  {title}")
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/cosine_search.py"
```

In this **computed example**, the query has length 5. The dry-work
vector points in the same direction, so its cosine is
`(3 × 6 + 4 × 8) / (5 × 10) = 1.00`. The extension vector
scores `8 / (5 × 2) = 0.80`. The return desk scores
`(3 × 4 + 4 × (−3)) / (5 × 5) = 0.00`. That is the ranking the
script prints. Multiply the extension vector by 10 and run it again.
Its direction and cosine stay the same. All three vectors have two
coordinates, yet they point in different directions. In real retrieval,
same-size vectors from different models can also use different coordinate
spaces. Use a compatible query and passage encoder when comparing them.

**Run outside the lab.** If local Ollama and an embedding model are
already installed, set `embedding_model` to the installed name. Sending
a list of strings to native `/api/embed` returns a vector per input.
The pipe prints the number of vectors and the dimension of the first.

This optional command runs in **Terminal**, from any folder on the computer
with the prepared Ollama service already running at `http://127.0.0.1:11434`.
It uses the installed local embedding model; it does not launch the server or
download a model. Start the prepared service with your normal launcher first
if it is not running. The standalone cosine example above needs neither.

```sh
embedding_model=nomic-embed-text
python3 -c 'import json, sys; print(json.dumps({
    "model": sys.argv[1],
    "input": ["dry work area", "outside after rain"],
    "truncate": False,
}))' "$embedding_model" |
  curl --noproxy 127.0.0.1 --silent --show-error --fail http://127.0.0.1:11434/api/embed \
    -H 'Content-Type: application/json' --data-binary @- |
  python3 -c 'import json, sys; v = json.load(sys.stdin)["embeddings"]; print(len(v), len(v[0]))'
```

The client prints the dimensions and exits without saving a vector file. If
you started a dedicated foreground Ollama session just for this exercise,
stop it with **Ctrl+C in that session's Terminal** afterwards. Stop a dedicated
app or container through the launcher you used; leave a pre-existing shared
service running. The Python example folder is separate from Ollama's model
storage, so cleaning up that folder does not require deleting installed models.

This exercise sends two strings through a local endpoint. To build a
search system, persist each passage vector with its model version, input
processing rule and source identity. Encode later queries with the
matching model and compatible formatting. Rebuild or migrate the index
when the encoder changes. Equal vector dimensions alone do not make
different encoder versions interchangeable.
[Ollama's embedding request](https://docs.ollama.com/api/embed)

## Fuse two result lists, then consider reranking

```mermaid
flowchart TD
  accTitle: Search in parallel and rerank a shortlist
  accDescr: The same query goes to keyword and dense search. The results merge by rank. An optional scorer then handles each query and passage together before choosing the items sent on.
  A[Query and permitted scope] --> B[Rank keyword matches]
  A --> C[Rank nearby vectors]
  B --> D[Fuse by passage ID and rank]
  C --> D
  D --> E[Keep a shortlist]
  E --> F[Optional query and passage scorer]
  F --> G[Select final passages]
```

For a hybrid search, run both branches within the allowed scope.
Reciprocal rank fusion (RRF) gives a candidate a contribution
`1 / (k + rank)` from each list in which it occurs. Use 1-based ranks
and use zero for an absent candidate. Rank fusion compares positions,
so BM25 values and cosine values can keep their original units.
The constant `k` controls how strongly early rank differences matter.
[Paper introducing RRF](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)

**Run outside the lab.** Copy this Python 3 example to see the fusion
arithmetic using equal weights and `k = 10`.

**In your editor:** save this complete programme as `fuse_rankings.py` in the
folder printed above.

```python
from collections import defaultdict

lists = [["A", "B"], ["C", "B"]]
scores = defaultdict(float)
for candidates in lists:
    for rank, passage in enumerate(candidates, start=1):
        scores[passage] += 1 / (10 + rank)
print(sorted((round(score, 4), passage) for passage, score in scores.items())[::-1])
```

**Back in the same Terminal:**

```sh
python3 "$modellab_example/fuse_rankings.py"
```

When you have finished this chapter's local Python examples, delete the
printed temporary folder in your file manager. Keep it if you want to edit and
repeat the programmes; closing Terminal only forgets the folder variable.

The **computed example** gives B about 0.1667 and A and C about
0.0909 each. With B in both lists it can outrank a first result
from either list. A production tie-break can prefer the current
revision or a stable ID. Record that rule. Compare keyword only,
dense only and fused on exact names, paraphrases and absent topics.
Run the comparison before adding another stage.

A reranker reads each query–passage pair in the short list and gives
it a new relevance score. For PX-17, it might re-order two similar
passages after looking for the clause about dry operation. Try it when
the correct passage appears in the candidate pool and is repeatedly
too far down to be used. If it never makes the pool, improve
candidate retrieval first. Reranking adds model work per pair. Keep
first-stage recall fixed and measure final ranking quality and
latency with and without the reranker. The Sentence Transformers guide
has runnable examples using a bi-encoder first and a cross-encoder on
the shortlist. Follow its setup separately and prepare weights
explicitly before offline use. This is a general method.
[Sentence Transformers retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)

## Compare the two applications

**Try in this lab.** Open a saved checkpoint in
[Explore's embeddings view](http://127.0.0.1:8321/explore?panel=embeddings)
to compare individual token vectors. The vectors in a GPT embedding
table are used to read token IDs. Whole-passage search requires a
separate representation such as the one above. You can search
[Datasets](http://127.0.0.1:8321/datasets) for text that was kept
during preparation. [Token embeddings](../concepts/embeddings.md)

**Run outside the lab.** Outpost offers keyword search and optional
search by meaning. With semantic search disabled, passage lookup
uses keywords. When a semantic source is available, passage search
defaults to hybrid, fuses ranks and limits repeated results. Outpost
can use its own built-in local encoder or a configured local embedding
server. Use local Ollama if you choose the separate server for this
exercise. The retrieval service has a reranker interface with no
registered reranker in the inspected revision.
[Outpost's search-by-meaning guide](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/docs/search-by-meaning.md) ·
[Passage search source](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/search/service.ts) ·
[Retrieval registration](https://github.com/tyleruk2000/outpost/blob/2ff2e7f16f9c621bedce2c154d15fdc171b2ce92/apps/server/src/modules/retrieval/index.ts)

**Try in this lab.** In [Knowledge-base lab](http://127.0.0.1:8321/knowledge),
run Word search and a saved scratch encoder on the same question and snapshot.
Compare their actual rankings, then choose a passage to inspect its term
contributions or cosine calculation. Keep the answer model fixed to see what
changing retrieval does. [Knowledge-base lab lesson](../knowledge-base-lab.md#find-passages)

For a next experiment, label which passage answers each query. Print
its positions at the candidate, fused and final stages. A changed
final answer tells you little about which stage improved until these
positions are visible. See [evaluation and experiments](evaluation.md).
