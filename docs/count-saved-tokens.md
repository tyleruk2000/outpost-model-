# Count the tokens in the actual training input

**Model microscope → Token frequencies** connects three things: the text you
prepared, the numbered tokens saved for a run, and the vocabulary used to name
those numbers. Choose a saved model and a split, then start the count.

This is a measurement of the **saved input stream**. It does not fit another
tokeniser, change model weights or count words in a newly encoded copy of the
text. The lab verifies the original input evidence before returning a result.

```mermaid
flowchart LR
  accTitle: How a piece of text becomes a count
  accDescr: Preparing a run encodes its prepared text with a fitted tokeniser and saves a sequence of IDs. The frequency explorer counts each ID in that saved sequence and uses the run's frozen vocabulary to label the count.
  T["Prepared training text"] --> E["Run preparation: use the fitted tokeniser"]
  V["Fitted vocabulary and splitting rules"] --> E
  E --> I["Saved IDs in reading order"]
  I --> C["Count each ID"]
  V --> F["Frozen copy belonging to this run"]
  F --> L["Name each counted ID"]
  C --> L
  L --> R["Bars and a complete numerical table"]
```

## What is a token, and where did it come from?

A token is a piece of text that a tokeniser knows how to represent. It can be a letter,
space, punctuation mark, part of a word or several characters. A byte-pair
tokeniser can also use a token containing only part of a multi-byte character.
The whole sequence may decode correctly even when one isolated token cannot.

Fitting the lab's Character tokeniser discovers its supported characters.
Fitting its byte-pair tokeniser starts with bytes and learns joins from fitting
text. Later, encoding applies the **saved rules** to text. It does not invent a
new vocabulary every time you type into Try it.

An ID is the vocabulary entry's number. The number itself does not mean “cat”,
“important” or “similar to the neighbouring ID”. During model processing it
selects the corresponding row of the model's embedding table. During this
count it selects the counter to increment.

| Question | Where to look | What the evidence means |
| --- | --- | --- |
| Why did these characters become this token? | Tokeniser explorer and its construction explanation. | The fitted vocabulary and encoding rules decide the split. |
| How often was this ID saved for this run? | Token frequencies. | An exact count in the selected verified input split. |
| Which numbers does the model look up for this ID? | Model microscope's embedding or weight view. | A row of learned parameters in the chosen saved model. |
| Is the model likely to produce this token next? | Prediction explorer with a specific input. | A model probability for that input, not this frequency count. |

The run keeps its own frozen vocabulary. A current catalogue tokeniser or a
newly fitted tokeniser need not assign the same ID to the same token. These
counts use the run's frozen labels, including exact bytes where applicable.

## Read the chart

The bar length is the number of occurrences of that ID. The denominator is the
number of IDs in the entire selected stream. A displayed percentage divides
one count by that denominator; it may be rounded for readability. The numerical
table retains the integer count. Zero-count entries remain in the vocabulary.

For an **illustrative** stream `[4, 8, 4, 9]`, ID 4 occurs twice out of four
positions. That would be 50%. This example is not a measurement of your data.
The actual screen calculates its bars from your saved IDs.

Common tokens can be spaces, punctuation or short fragments. A frequent token
is not necessarily a useful fact or a meaningful whole word. A rare or absent
token can still be a vocabulary entry because the vocabulary and the selected
split have different roles.

<details>
<summary>Why this is different from vocabulary size and training exposure</summary>

**Vocabulary size** counts distinct available entries. **Token frequency**
counts occurrences of one entry in a selected sequence. The sum of all the
frequencies equals the sequence's length, not its vocabulary size.

This screen counts the stored sequence once. Training selects windows from
that sequence for successive batches. Depending on the sampling mode and run
length, some positions may be used repeatedly. These counts therefore do not
tell you how many times the optimiser trained on a particular position.

They also do not reconstruct the tokeniser's original fitting frequencies.
The selected run's input stream is the measured source. A vocabulary join
history, character length chart and fitted-text identity answer other questions.

</details>

## Why training and validation have separate counts

Training text supplies examples used to change the weights. Validation text is
held back so the programme can check predictions without updating those weights.
Both are encoded into IDs using the run's tokeniser. Counting either split is a
read-only observation, not a training or validation forward pass.

```mermaid
flowchart TD
  accTitle: The same token rules, two different uses of data
  accDescr: Training IDs provide batches that update model weights. Validation IDs provide checks that do not update them. Either saved split can be counted without running a model.
  V["One frozen tokeniser"] --> T["Saved training IDs"]
  V --> H["Saved validation IDs"]
  T --> U["Training batches: update weights"]
  H --> E["Validation checks: weights stay fixed"]
  T --> C["Frequency count: inspect saved IDs only"]
  H --> C
```

A difference between the two count charts is a clue about their content. It
does not establish data quality, absence of leakage or model generalisation.
Use validation loss and appropriately separated evaluation examples for those
questions. An empty split has no percentage denominator; zero is not a measured
percentage in that case.

## Run the same count from a terminal

First complete the [two-Terminal training lesson](run-a-training-lesson.md).
Keep its separate practice server running in Terminal 1. The following is a
**Python client in Terminal 2**, launched from the checkout folder. It uses
only Python's standard library. The Model lab server does the actual verification
and counting; this script requests the result and prints it.

The script deliberately checks the separate practice folder and local mode
before starting work. It counts both training and validation streams from the
real initial save. It writes `saved-token-counts.json` in the practice folder,
replacing an older file of that name if you run it again.

```sh
python3 - "$practice" <<'PY'
import base64
import http.client
import json
import sys
import time
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
run_id = evidence["run_id"]

def request(path, body=None, expected=200):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=40)
    try:
        connection.request(
            "GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = connection.getresponse()
        raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise RuntimeError("Unexpected response size")
        value = json.loads(raw)
        if response.status != expected:
            raise RuntimeError((response.status, value))
        return value
    finally:
        connection.close()

system = request("/api/system")
if system["network"] is not False or Path(system["data_dir"]).resolve() != practice:
    raise RuntimeError("Use the separate local practice lab and its data folder")
state = request(f"/api/runs/{run_id}/model-state", {
    "step": 0, "confirm_private": True,
})
source = {
    "run_id": run_id, "step": 0,
    "expected_revision": state["revision"], "confirm_private": True,
}
results = []
for split in ("train", "val"):
    selection = {"source": source, "split": split, "scope": "exact"}
    started = request("/api/model-token-frequencies/start", selection, 202)
    claim = {**selection, "token": started["token"]}
    result = None
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status = request("/api/model-token-frequencies/status", claim)
            if status["state"] == "ready":
                result = request("/api/model-token-frequencies/result", claim)
                break
            if status["state"] in {"failed", "cancelled"}:
                raise RuntimeError(status)
            time.sleep(0.1)
        if result is None:
            raise TimeoutError("The practice count did not finish")
    finally:
        if result is None:
            try:
                request("/api/model-token-frequencies/cancel", claim)
            except Exception:
                pass
    counts = result["counts"]
    total = result["observed_ids"]
    assert sum(counts) == total
    assert len(counts) == len(result["vocabulary"]["pieces"])
    print(split, "IDs:", total, "vocabulary entries:", len(counts))
    for token_id in sorted(range(len(counts)), key=lambda i: (-counts[i], i))[:8]:
        piece = result["vocabulary"]["pieces"][token_id]
        if result["vocabulary"]["type"] == "bpe":
            raw = base64.b64decode(piece, validate=True)
            label = repr(raw)  # bytes can include a partial UTF-8 character
        else:
            label = repr(piece)
        percentage = f"{100 * counts[token_id] / total:.2f}%" if total else "undefined"
        print(token_id, label, counts[token_id], percentage)
    print("Frozen vocabulary SHA:", result["vocabulary"]["sha256"])
    print("Ordered input IDs SHA:", result["input"]["ids_sha256"])
    results.append(result)
(practice / "saved-token-counts.json").write_text(json.dumps(results, indent=2) + "\n")
PY
```

The two results may have different stream lengths and counts. Their vocabulary
identity should agree because both belong to the same saved run. The source
hashes identify what was verified; they do not give the ID a semantic meaning.

## What happens if the saved source is unavailable?

The lab checks the selected save, privacy permission, prepared split and ordered
ID stream before it returns counts and frozen labels. It repeats those checks
when a ready result is claimed, and before reusing a cached numeric count.
Older dataset records that lack the required fingerprint cannot establish this
identity and are reported as unsupported. Changed or missing input is reported
rather than silently replaced with a
newly encoded corpus. The complete result has bounded vocabulary and input
sizes; an oversized source is refused with an explanation.

Start is explicit, and Stop requests cancellation. File reads already in progress
can take time to finish. Searching the returned vocabulary and paging its table
work locally; those actions do not recount your corpus.

## Find the code and the next experiment

- [Count the verified ID chunks](../server/modellab/inspect/model_token_frequency_counts.py).
- [Request, progress and result routes](../server/modellab/inspect/model_token_frequency_routes.py).
- [Compare two saved tokenisers on identical text](compare-tokenisers.md).
- [Inspect the actual shifted inputs and targets](inspect-training-inputs.md).
- [Follow one actual training update](inspect-training-update.md).
