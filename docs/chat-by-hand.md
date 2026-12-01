# Follow a real Chat reply from Terminal

**Try this:** send the same message to the same saved model twice. First pick
the highest-scoring next piece; then draw a piece from the model's chances.
Save the actual decisions and reconstruct the first calculation.

**Why:** a reply is produced one piece at a time. Training made the saved
weights; this exercise uses those weights without training again. Changing
how a piece is chosen can change the reply even when the weights stay fixed.

## 1. Keep the model and starting text fixed

```mermaid
flowchart LR
  accTitle: Two replies share their starting model and input
  accDescr: One saved checkpoint and the same message feed two separate requests. The first chooses the highest score with temperature zero. The second uses a positive temperature and a fixed random seed. Compare their first decisions before their generated text can diverge.
  M["Same saved weights + tokeniser"] --> A["Reply A: highest score"]
  M --> B["Reply B: draw from chances"]
  I["Same message + initial input"] --> A
  I --> B
  A --> C["Compare the first decision"]
  B --> C
```

The tokeniser converts text to numbered pieces. The model calculates scores
for possible next pieces. Temperature changes the chances used to choose one;
it does not change the saved weights or vocabulary. Here, temperature zero
means choose the highest score. The second request accepts `0.5`, `1` or `1.5`.
Read [the sampling lesson](concepts/sampling.md) for the probability bars and
a worked draw.

## 2. Prepare an actual saved model

Complete **both steps 1 and 2** of
[Run a training lesson in Terminal](run-a-training-lesson.md). Terminal 1
starts a separate practice lab. Terminal 2 runs the full lesson, which creates
the dataset, tokeniser, actual saved steps `0`, `12`, `24`, and `lesson.json`.
Wait for that command to finish successfully. Keep Terminal 1 running.

This exercise uses that public sample-data model. It does not copy whichever
model happens to be selected in your main lab. A 24-update model can produce
unreadable text; the purpose is to inspect the computation, not assume useful
answers.

## 3. Ask twice from Terminal 2

Use **Terminal on the lab computer**, with its working folder at the Model
lab checkout root. If this is a new window, paste the practice folder printed
by Terminal 1 when prompted. The block reads the real run ID from `lesson.json`
and starts the Chat experiment only if that read succeeds:

```sh
printf 'Paste the practice folder from Terminal 1, then press Return: '
IFS= read -r practice
run_id="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$practice/lesson.json")" &&
  python3 examples/lab_chat.py --port 18321 --data-dir "$practice" \
    --run "$run_id" --step 24 --message 'Hello' --temperature 1 \
    --evidence "$practice/chat.json"
```

Use your chosen practice port consistently if it differs from `18321`.
`lab_chat.py` is a complete Python client script. It talks to the local lab
through HTTP; the lab server loads the model and performs generation and
inspection. The script uses Python's standard library, so it needs no new
package installation.

```mermaid
flowchart LR
  accTitle: The Terminal script requests work from the running lab
  accDescr: Terminal two runs the Chat client. It checks the practice server's identity, sends two model requests and records the streamed events. The server performs the calculations. The client writes a new evidence file and asks for a verified reconstruction only when the recorded conditions permit it.
  T["Terminal 2: lab_chat.py"] --> S["Terminal 1: lab server"]
  S --> W["Saved model: calculate + choose"]
  W --> E["Stream actual decisions to client"]
  E --> F["Save chat.json + reconstruction result"]
```

The script checks that the server uses your exact practice folder with network
mode off. Both requests use the same checkpoint, message and seed. Each has
a **24-token experiment budget** so the evidence remains small enough to
inspect. This does not change the ordinary Chat screen's settings. A
`token_limit` stop means the experiment reached that budget; it does not mean
the model decided its answer was finished.

The lab may add role labels to the message before tokenisation. In the
recorded sample run, `Hello` became `You: Hello` followed by a newline and
`Model:`. Its Character tokeniser encoded that complete prompt into 17 IDs.
Read your saved first event for the actual prompt, IDs and retained window.
A token ID belongs to this tokeniser's vocabulary, not to every model.

## 4. Read what actually happened

When the command prints an evidence filename, run this inspection block in
the same Terminal. It reads completed and incomplete experiments from the
saved file. If you chose a different evidence name, use that name in place
of `chat.json`.

```sh
python3 - "$practice/chat.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    evidence = json.load(file)
print("Experiment:", evidence["status"])
print("First-decision comparison:", evidence["comparison"])
for arm in evidence["arms"]:
    print("\nTemperature:", arm["request"]["temperature"])
    print("Stream:", arm["status"], "Stop:", arm["stop_reason"])
    print("Reply:", repr(arm["text"]))
    if arm["error"]:
        print("Stream error:", arm["error"])
        print("Recorded pieces:", [piece["text"] for piece in arm["generated_pieces"]])
    print("Retained input IDs:", arm["initial_retained_ids"])
    print("First decision:", arm["first_decision"])
    reconstruction = arm["reconstruction"]
    print("Reconstruction:", reconstruction["status"])
    if reconstruction.get("error"):
        print("Reconstruction detail:", reconstruction["error"])
    trace = reconstruction.get("result")
    if trace:
        position = trace["position"]
        print("Trace position:", position, trace["tokens"][position])
        operation = trace["steps"][0]
        print("First operation:", operation.get("title", operation["id"]))
PY
```

| Evidence | What it tells you | Why it matters |
| --- | --- | --- |
| `request` | The settings actually sent | Check which condition changed. |
| `initial_retained_ids` | The numbered pieces present before generation | Compare the same input, including any retained context. |
| `revision` | The recorded identity of the saved checkpoint | A replaced file is not silently treated as the same model. |
| `selected_base_prob` | The chosen piece's chance before sampling adjustments | Separate the model's distribution from the selection rule. |
| `selected_adjusted_prob` | Its chance after those adjustments | Explain why a piece was eligible to be chosen. |
| Candidate `logit` and `prob` | Displayed raw score and adjusted chance, both rounded to four decimal places | The raw score feeds the probability calculation. |
| `stop_reason` | Why the recorded stream ended | Distinguish reaching the budget from other endings. |
| `reconstruction` | A fresh calculation for the recorded input and revision | Follow the internal operations using matching saved evidence. |

Each arm's two selected chances describe the piece it actually chose. That
piece can fall outside the displayed candidate list. The stream records a
before-settings probability for the chosen piece only. In the sample run, the
greedy arm chose a space with about 20.45% before settings and 100% after.
The temperature-one arm drew `f` with about 1.86% before settings and 1.86%
after. Read the two rates from your file to see what happened in your run.

The reconstruction calculates the scores from the retained input. In the
sample, it starts with **Token embedding** and follows position 16, the last
retained piece, `:` with ID 8. Read the recorded choice and its adjusted
chance under `first_decision` or in the original stream events.

```mermaid
flowchart LR
  accTitle: After a different choice the next inputs can differ
  accDescr: Both arms begin with identical retained input. If they choose different first pieces, each appends its own choice. The next calculation therefore reads different text. Later differences cannot be attributed to temperature alone while pretending the input stayed identical.
  I["Same initial input"] --> A["Choose piece A → append A"]
  I --> B["Choose piece B → append B"]
  A --> N1["Next input contains A"]
  B --> N2["Next input contains B"]
```

Identical replies are also a valid result. Random draws can pick the same
pieces. This experiment measures what happened rather than guaranteeing a
visible difference.

## 5. Follow it in the browser, or recover from a failure

Open the practice lab at [127.0.0.1:18321](http://127.0.0.1:18321). If you
chose a different practice port, replace `18321` with that port in the browser
address. Select the same run and saved step in **Chat**, then open **Try a
temperature experiment**. Enter `Hello` in **Experiment message**, select `1`
under **Second temperature**, and choose **Run both replies**. Keep the
Terminal's event file for your own comparison. The **Explain this reply** and
**Calculate this token's path** ideas apply to newly recorded browser replies.

A `verified` first-decision comparison means the recorded starting conditions
matched. The experiment can still be `incomplete` if a reply stopped after
its first decision. The script skips reconstruction if either stream is
incomplete or the comparison cannot be verified. If a checkpoint has changed,
select an available saved step and make a new evidence file.

The output file must be new. To repeat with `--temperature 0.5` or `1.5`, use
a different evidence filename such as `chat-second.json`. Keep `chat.json`
to compare runs yourself. If the server stops or a request times out, read
the reported status before deciding to repeat; the script does not silently
send the generation again. Private runs require their normal explicit controls
and are outside this public practice command.

Stop Terminal 1 with **Ctrl-C** when finished. The evidence file contains the
prompt, token IDs, generated text, recorded events and available trace; keep
it with the practice files you want, or remove your own practice folder when
you no longer need it. Read [the client source](../examples/lab_chat.py) for
the exact request, stream and identity checks.
