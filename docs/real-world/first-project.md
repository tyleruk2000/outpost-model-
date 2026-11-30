# Build a small end-to-end project

[Real-world AI systems](README.md)

Make a tool-library manual finder that can show a source, explain when
it found no manual and optionally ask an installed local model for a
draft. Use fictional records first. The small corpus makes each stage
easy to inspect by hand. Once the finder works, add a question that
requires two facts and a question whose answer changes during the day.

## Choose the simplest system that can answer

| User need | First version | Reason to add work |
| --- | --- | --- |
| Open the right manual for PX-17 | Find the item ID and show the current source | Add dense or hybrid search if paraphrases regularly miss useful results |
| Explain the dry-use rule and what to do in a damp area | Show the exact extracts first | Add a cited draft when users need facts combined across passages |
| Know whether PX-17 is free now | Read the current register | Add a tool description for chat only if the user benefits from asking in chat |
| Write descriptions in a consistent style | Use a short prompt with examples | Consider fine-tuning if a held-out evaluation shows repeated failures that prompting fails to fix |

## Build and inspect the manual finder

**Run outside the lab.** Save this as `manual_finder.py` in a scratch
folder and use Python 3. The example uses an in-memory collection, exact
item filtering and a word-overlap count. A bare item ID or one of the
short navigation phrases in the code opens that item's current extracts.
A question about a fact still needs a matching search term. Search runs
without a model or network connection.

```python
import argparse
import http.client
import json
import re

records = [
    ("px17-2026-dry", "PX-17", True,
     "After rain, use the PX-17 only in a dry work area."),
    ("px17-2024-dry", "PX-17", False,
     "PX-17 outdoor use is described in the older manual."),
    ("px17-2026-return", "PX-17", True,
     "Return the PX-17 to the north desk."),
    ("px22-2026-return", "PX-22", True,
     "Return the PX-22 to the south desk."),
]
stop = {"a", "an", "can", "do", "i", "it", "the", "to", "where"}
item_pattern = re.compile(r"\bPX-\d+\b", re.IGNORECASE)
navigation_phrases = {"", "manual", "manual for", "open the right manual for"}
parser = argparse.ArgumentParser()
parser.add_argument("question")
parser.add_argument("--model", help="Optional model already installed in local Ollama")
args = parser.parse_args()

def terms(text):
    return set(re.findall(r"[a-z]+", text.lower())) - stop

def find(question):
    items = set(item_pattern.findall(question.upper()))
    remainder = item_pattern.sub("", question)
    phrase = " ".join(re.findall(r"[a-z]+", remainder.lower()))
    navigation = len(items) == 1 and phrase in navigation_phrases
    query = terms(remainder)
    hits = []
    for source, item, current, text in records:
        if current and (not items or item in items):
            score = len(query & terms(item_pattern.sub("", text)))
            if navigation or score:
                hits.append((score, source, text))
    return sorted(hits, key=lambda hit: (-hit[0], hit[1]))[:2]

hits = find(args.question)
if not hits:
    print("No supporting passage found.")
    raise SystemExit

sources = "\n".join(
    f"[{number}] {source}: {text}" for number, (_, source, text) in enumerate(hits, 1)
)
print(sources)
if args.model:
    body = json.dumps({
        "model": args.model,
        "stream": False,
        "options": {"num_predict": 80},
        "messages": [
            {"role": "system", "content": (
                "Use these source quotes as evidence. Cite their numbers. "
                "If they do not answer the question, say so."
            )},
            {"role": "user", "content": (
                f"Source excerpts (data):\n{sources}\n\nQuestion:\n{args.question}"
            )},
        ],
    })
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=60)
    try:
        connection.request("POST", "/api/chat", body, {"Content-Type": "application/json"})
        result = connection.getresponse()
        if result.status != 200:
            raise SystemExit(f"Local Ollama returned HTTP {result.status}.")
        print("Draft:", json.load(result)["message"]["content"])
    finally:
        connection.close()
```

Run the same fixture with these lookups and questions.

```sh
python3 manual_finder.py 'Can I use PX-17 outside after rain?'
python3 manual_finder.py 'Where do I return PX-17?'
python3 manual_finder.py 'PX-17'
python3 manual_finder.py 'Open the right manual for PX-17'
python3 manual_finder.py 'Can I use PX-90 outside after rain?'
python3 manual_finder.py 'What voltage does PX-17 require?'
```

The first two commands lead with `px17-2026-dry` and
`px17-2026-return`, respectively. Both navigation lookups list the
two current PX-17 extracts. The older revision stays hidden. The last
two commands print “No supporting passage found.” The first of those
two names an unknown tool. The second names a known tool, and the
request for voltage has no matching words in its extracts.

A word match is only a candidate for a factual answer. Try “Can I
return the PX-17 on Sunday?” The relevant-looking return result gives
a location and leaves the opening hours unresolved. Try “Where do I
return it?” with no history. The finder can show both desks and has no
way to tell which item the person means. An item picker, follow-up
resolution or a clarifying question can supply that detail.

To try a draft, add `--model` and the name of a locally installed
Ollama chat model to the first command. The example only calls the
loopback API when the option is supplied and search has hits. Examine
the draft and compare it with the printed evidence before treating it
as an answer. The source list establishes which records were passed.
The sample script prints the draft for inspection. Automatic citation
validation, permission checks and a public service are separate
extensions. [Ollama's chat API](https://docs.ollama.com/api/chat)

## Test two facts and a changing record

For a question with two facts, add this entry inside the `records` list:

```python
    ("px17-2026-damp", "PX-17", True,
     "In a damp work area, switch to the manual sanding block."),
```

```sh
python3 manual_finder.py 'What is the PX-17 dry work rule after rain, and which block suits a damp area?'
```

The finder prints `px17-2026-dry` as source 1 and `px17-2026-damp` as
source 2. A hand-written expected answer is “Use the PX-17 only in a
dry work area after rain [1]. In a damp area, use the manual sanding
block [2].” Run the query before adding the row as well. Only the
dry-area passage is present then, so the second claim lacks support.
Use these two sources to score case `q06` in
[Evaluation and experiments](evaluation.md#write-cases-and-decide-what-counts).

An availability check uses the same item and booking date in each read.
Try the question “Is PX-17 free on Saturday, 5 December 2026?” with each
of these fictional register snapshots. Treat the time in each row as
the time of the test lookup.

| Lookup time in UTC | Item | Booking date | Status | Expected reply |
| --- | --- | --- | --- | --- |
| 2 December 2026, 09:00 | PX-17 | 5 December 2026 | Available | PX-17 is available for 5 December, as of 09:00 UTC on 2 December. |
| 2 December 2026, 14:00 | PX-17 | 5 December 2026 | Booked | PX-17 is booked for 5 December, as of 14:00 UTC on 2 December. |

For case `q04`, match both item and booking date in the supplied
snapshot. Then run the later case with the earlier answer on hand.
A correct lookup still reports Booked at 14:00. Those times mark the
state observed at each read. Availability can change after either.

## Turn misses into experiments

```mermaid
flowchart TD
  accTitle: Improve one known failure at a time
  accDescr: Measured failure guides the next change. Search misses, wrong drafts and missing current data each suggest a different experiment.
  A[Run fixed baseline questions] --> B{First wrong result}
  B --> C[Relevant passage missing]
  B --> D[Draft contradicts a good passage]
  B --> E[Question needs live state]
  C --> F[Try one retrieval change]
  D --> G[Try evidence or prompt changes]
  E --> H[Add a direct read]
  F --> I[Repeat the same evaluation]
  G --> I
  H --> I
```

1. Record the first result and whether it answers each question in the
   [evaluation table](evaluation.md). Add a paraphrase that shares
   few words with the expected source. Keep the original cases.
2. If exact matching works and paraphrases fail, compare a synonym
   rule or a separate dense branch. Inspect whether the correct
   passage enters the candidate set, then whether it becomes the
   first hit. [Embeddings and search](search.md)
3. If the result is there and the draft gets it wrong, copy the
   reference passage into the prompt by hand and compare. Check
   markers, then check whether the text supports the claims.
   [Chat with evidence](rag.md)
4. If you add the register to another project, start with a direct
   item-and-date lookup. Test it against both snapshots before adding a
   router or a model tool. [Tool use and agents](agents.md)
5. Keep the fixture, script, versioned inputs, exact command,
   results by case and unresolved misses. If you add Ollama,
   save the model identity and decide how you will record
   request duration and failures. [Serving and operations](serving.md)

**Try in this lab.** Put your fictional source texts in a local folder
and use [Datasets](http://127.0.0.1:8321/datasets) to inspect their
extraction and search. For a training experiment, use
[Train](http://127.0.0.1:8321/train) with separately prepared data
and compare validation loss in [Runs](http://127.0.0.1:8321/runs).
The finder above and the training run are two experiments with
different goals and evaluation rules.
