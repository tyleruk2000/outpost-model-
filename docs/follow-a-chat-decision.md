# Follow one actual Chat decision

A reply is made one token at a time. The model reads the conversation it can
currently fit, calculates a score for each possible next token, and selects one.
That selected token becomes part of the input for the next decision.

In Chat, open **Explain this reply**, select a piece, then choose **Open this
piece in the model microscope**. The microscope keeps that decision's original
input IDs and saved-model identity. It does not turn the displayed reply back
into tokens and pretend those were the original inputs.

Choose **Calculate recorded input** when you want a new read-only CPU
calculation. Opening the view alone does not start it. You can also choose a
compatible saved step from the same run as comparison B.

```mermaid
flowchart TD
  accTitle: The input belongs to one particular decision
  accDescr: Conversation tokens and the earlier generated pieces form the next input. Only the retained window reaches the model. The selected output piece joins the input of the following decision.
  C["Conversation token IDs"] --> W["Keep the input that fits this model"]
  E["Pieces already generated"] --> W
  W --> M["Read this exact saved model"]
  M --> P["Scores, probabilities and the selection rule"]
  P --> T["Select one new piece"]
  T --> E
```

## Why does the input change with every piece?

Suppose a reply has already generated three pieces. To explain its fourth
choice, use the conversation plus those first three pieces. The fourth piece
is the answer being selected; putting it into the input would ask a different
question.

The model's **context window** limits how many input tokens it processes at
once. Once that window fills, earlier tokens leave the left-hand side as new
ones enter at the right. Leaving this window does not delete your conversation
from the screen. It means those earlier IDs were not part of this calculation.

The visual separates the retained input from the chosen output and reports how
many earlier tokens were outside the window. The raw view preserves the exact
IDs. An ID identifies a vocabulary entry; the ID's numerical size is not a
measure of meaning or importance.

## Three kinds of evidence

| Evidence | Where does it come from? | What can it tell you? |
| --- | --- | --- |
| Recorded choice | The events returned while Chat generated this reply. | The selected ID, available candidates, settings, timing and other values actually recorded. Some displayed scores are rounded. |
| Reconstructed calculation | A new read-only CPU calculation with the same retained IDs and verified saved weights. | Internal scores, attention and temporary activations for that exact input. Different precision or cached execution can cause small numerical differences. |
| Comparison model | The same input evaluated using a deliberately selected compatible save B. | How another saved model responds to the input. This was not the model that wrote the original reply. |

```mermaid
flowchart LR
  accTitle: Preserve the original event while checking a calculation
  accDescr: Recorded Chat evidence remains distinct from a new calculation on the original save and a counterfactual calculation on a comparison save.
  I["Same retained input IDs"] --> A["Original verified save A"]
  I --> B["Optional compatible save B"]
  A --> R["Reconstructed values"]
  B --> S["Comparison values"]
  O["Original Chat event"] --> V["Compare with care: recorded versus calculated"]
  R --> V
  S --> V
```

An attention line shows how one calculation mixes token representations.
It is not a transcript of reasoning. A plausible-looking sentence is not proof
that the model checked its facts. Use held-back examples and task-specific
tests to judge its behaviour.

## What changes during this inspection?

The weights stay fixed. The prompt produces temporary **activations**, including
the token representations and scores you inspect. No loss is used to update
the model, no training step is captured, and opening this view generates no
new continuation. The [prediction guide](follow-a-prediction.md) explains
each forward stage and its numerical values.

Before training, the real initial save already contains numbers. Its tokeniser
and architecture let it process inputs, but its weights have not received a
training update. Repeating this inspection on later saved states lets you see
how learning changes the calculation. The model does not contain a collection
of sentences that this view simply looks up.

## Returning to the conversation

The linked Chat and microscope views keep one bounded receipt in this browser
tab for 15 minutes. It preserves the recorded conversation and selected piece
for the return journey. It is not a permanent chat-history feature. Reloading,
expiry, withdrawing private-data permission or leaving the linked flow clears
the receipt. An oversized conversation is refused without cutting it down or
interrupting the current stream.

Returning shows the historical conversation. Start a fresh conversation before
asking for another reply from a newly selected model. This keeps a later model
from being presented as the one that wrote the old answer.

**Leave recorded reply** discards this receipt and opens ordinary microscope
selection. Subsequent observations are separate from the original Chat event.

If the original save is gone or replaced, the recorded event can still be read
while its receipt remains valid. A fresh internal calculation is unavailable.
The app must not quietly substitute a different model at the same step number.

## Run the calculation yourself in Terminal

Complete the [two-Terminal practice lesson](run-a-training-lesson.md). Leave its
separate practice lab running in Terminal 1. From the checkout, paste this
whole command into Terminal 2, where `$practice` names that lesson's folder.

This Python client asks the ordinary Chat endpoint for a short real reply from
saved step 24. It then opens the exact saved version that the stream identifies
and reconstructs its first choice using the original IDs. The eight-token
budget keeps this particular exercise small; it is an explicit request setting,
not a claim that a model is only capable of eight tokens. A newline can end the
reply sooner.

```sh
python3 - "$practice" <<'PY'
import http.client
import json
import sys
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
lesson = json.loads((practice / "lesson.json").read_text())
run_id = lesson["run_id"]

def request(path, body=None, stream=False):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=60)
    try:
        connection.request("GET" if body is None else "POST", path,
            body=None if body is None else json.dumps(body),
            headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        raw = response.read(2 * 1024 * 1024 + 1)
        if len(raw) > 2 * 1024 * 1024:
            raise RuntimeError("Unexpected response size")
        if response.status != 200:
            raise RuntimeError((response.status, raw.decode()))
        return raw.decode() if stream else json.loads(raw)
    finally:
        connection.close()

system = request("/api/system")
if system["network"] is not False or Path(system["data_dir"]).resolve() != practice:
    raise RuntimeError("Use the separate local practice lab and its data folder")
wire = request("/api/chat", {
    "run_id": run_id, "step": 24, "confirm_private": True,
    "messages": [{"role": "you", "text": "Water"}], "inspect_reply": True,
    "max_new_tokens": 8, "seed": 71, "temperature": 0, "use_cache": True,
}, stream=True)
events = [json.loads(line[6:]) for line in wire.splitlines()
          if line.startswith("data: ")]
if len(events) < 3 or any("error" in event for event in events):
    raise RuntimeError("The Chat stream did not record a complete decision")
prompt, *choices, done = events
if not done.get("done"):
    raise RuntimeError("The Chat stream did not finish")
generation = prompt["generation"]
if (generation["run_id"], generation["step"]) != (run_id, 24):
    raise RuntimeError("Chat used a different saved selection")
if prompt["total"] != len(prompt["ids"]) or prompt["window"] <= 0:
    raise RuntimeError("The original context record is inconsistent")
if prompt["dropped"] != max(0, prompt["total"] - prompt["window"]):
    raise RuntimeError("The recorded first window is inconsistent")

choice_index = 0  # Change to another recorded index, if the reply has one.
if not 0 <= choice_index < len(choices):
    raise RuntimeError("That decision was not recorded")
all_ids = prompt["ids"] + [event["token"]["id"] for event in choices[:choice_index]]
first = max(0, len(all_ids) - prompt["window"])
exact = {"step": 24, "expected_revision": generation["revision"],
         "confirm_private": True}
manifest = request(f"/api/runs/{run_id}/model-state", exact)
assert manifest["run_id"] == run_id and manifest["step"] == 24
assert manifest["revision"] == generation["revision"]
retained = {"kind": "ids", "ids": all_ids[first:],
    "tokeniser_sha256": manifest["tokeniser"]["sha256"],
    "supplied_window": {"first": first, "total": len(all_ids)}}
calculated = request("/api/model-prompt/observe", {
    "primary": {**exact, "run_id": run_id}, "input": retained,
    "position": None, "window_policy": "require_fit",
    "view": {"kind": "prediction"},
})
assert calculated["input"]["ids"] == retained["ids"]
assert calculated["primary"]["source"]["revision"] == generation["revision"]
selected = choices[choice_index]["token"]
print("Recorded choice", choice_index, "ID", selected["id"], repr(selected["text"]))
print("Earlier IDs outside this window:", first)
print("Exact retained input IDs:", retained["ids"])
print("This inspection did not train the model or select another output token.")
(practice / "saved-chat-decision.json").write_text(json.dumps({
    "choice_index": choice_index, "recorded_choice": choices[choice_index],
    "recorded_settings": generation, "retained_input": retained,
    "reconstructed": calculated,
}, indent=2) + "\n")
PY
```

The JSON file separates the recorded event from the reconstructed values.
Stop the practice server when finished. Opening the JSON afterwards requires
no running model. It contains that practice input, so treat exports of your own
private conversations as private too.

## Find the implementation

- [Chat's input script, window and streamed events](../server/modellab/chat/routes.py).
- [Native next-token calculation and selection](../server/modellab/model/sampling.py).
- [Protected prompt reconstruction](../server/modellab/inspect/model_prompt_provider.py).
- [Forward calculations and captured values](../server/modellab/inspect/model_prompt_forward.py).

For training rather than inference, follow
[one captured training update](inspect-training-update.md). That lesson adds
targets, loss, gradients and an actual parameter update to the forward pass.
