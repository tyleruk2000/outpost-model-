# Compare two saved tokenisers

Open **Tokenisers → Compare saved tokenisers**. Choose two ready entries, enter
one piece of text and select **Compare**. Both use exactly the text you submitted.
The page shows their actual tokens, IDs, byte spans and decoded text.

This answers **“What does changing the tokeniser change?”** It does not train a
language model or change either saved tokeniser.

```mermaid
flowchart TD
  accTitle: One input, two saved sets of tokenisation rules
  accDescr: Identical submitted text passes through two independently saved tokenisers. Each produces its own tokens and IDs. Decoding each sequence checks what text those IDs preserve.
  X["One submitted text"] --> A["Saved tokeniser A"]
  X --> B["Saved tokeniser B"]
  A --> AI["A's tokens and IDs"]
  B --> BI["B's tokens and IDs"]
  AI --> AD["Text decoded using A's vocabulary"]
  BI --> BD["Text decoded using B's vocabulary"]
```

## Where do those tokens come from?

When you fit a **Character** tokeniser, this lab lists the distinct characters
found in the fitting text. Encoding new text looks up each character in that
saved vocabulary. An unseen character uses the unknown ID. Decoding that ID
produces a replacement character, because the unknown ID does not retain which
unseen character it represented.

A **Whole-word** tokeniser can encode a known word as one token. Spaces and
punctuation stay separate. An unfamiliar spelling or other token outside the
saved vocabulary uses the unknown ID and decodes as `�`. Select an unknown
token in Compare to see the original text that used that ID.

A **Byte-pair** tokeniser starts with byte entries and learns ordered joins from
the fitting text. Encoding new text applies its saved rules. Frequent runs of bytes
may have become one token, but a new spelling can split into smaller tokens.
One Unicode code point can occupy several bytes. A token can start or end
inside a code point and include complete code points too. For example, a
tokeniser fitted on repeated `aé` with one join can use the bytes `61 c3` at
the start of `aê`. The text preview is `a�`, and the exact bytes hold all
of `a` and the first byte of `ê`. Decoding joins the tokens before reading
the complete text. Encoding an excerpt starting with `ê` separately leaves
out the preceding `a`, so that join is unavailable at the new boundary.

The vocabulary was constructed earlier. Typing in **Compare** applies that
vocabulary; it does not add a new word, learn a new join or update model weights.
Try `hello heloo` and select the differing tokens. Their exact boundaries depend
on the particular saved rules, not a universal dictionary of English words.
Open a tokeniser's current catalogue entry to investigate its construction and
saved joins. That entry is read independently and may have changed since the
comparison.

## What to look at

Choose a token in either row. Underlines identify the tokens in the other row
that overlap the same input bytes. A byte-pair token can share only part of a
character with a Character token. **Same bytes, different cuts** lists both
vocabularies, local token IDs and exact byte spans. Byte counts start at zero,
and the end is excluded. An unknown token still points to the original submitted
text. Try adding one space, compare again and see which cuts move.

| Observation | What it tells you | What it does not establish |
| --- | --- | --- |
| Token count | How many IDs encode this particular input. | How accurate a language model will be. |
| Bytes per token | Input UTF-8 bytes divided by output token count. | That every token represents that many bytes. |
| Code points per token | Input Unicode code points divided by token count. | A count of words, or necessarily visible characters. |
| Unknown tokens | Which input tokens the Character or Whole-word vocabulary cannot represent distinctly. | That a BPE token with ID 0 is unknown; BPE has its own ID meanings. |
| Decoded text | What the actual ID sequence reconstructs. | That a model understood the text. |
| Saved revision | The SHA-256 fingerprint of the exact fitted bytes used in this comparison. | That a separately trained model uses the same current catalogue file. |

IDs are labels inside a particular vocabulary. ID 42 in A and ID 42 in B need
not identify the same token. A model's learned embedding and output rows are
indexed by its own vocabulary, so substituting another tokeniser generally
breaks that agreement. Comparing tokenisers is useful before training; swapping
one into a trained model is not a harmless text-format change.
A saved GPT uses the frozen tokeniser recorded with that run. Matching the
current catalogue entry's ID alone leaves the fitted bytes unverified. Compare
their fingerprints when you need to establish that they match.

Empty input has no tokens, so a per-token ratio is undefined. The page says so
instead of inventing a zero average. This interactive comparison accepts up to
120 Unicode code points and 480 UTF-8 bytes to bound its work. It rejects longer
text rather than silently shortening it. This is not the model's context limit.

## Do the comparison from a terminal

Complete the [two-Terminal practice lesson](run-a-training-lesson.md) and leave
its local server running in Terminal 1. In Terminal 2, from the checkout folder,
run the following. It deliberately fits one new BPE tokeniser on that practice
dataset, then compares it with the already fitted Character tokeniser.
If you chose a different port in the practice lesson, replace `18321` in the
first line with that port.

This is a Python client. The server does the fitting and encoding, using this
repository's native implementations. It uses your separate practice folder,
not the normal lab's data. Fitting the new tokeniser does not retrain the
lesson's language model.

```sh
python3 - "$practice" 18321 <<'PY'
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "examples"))
from lab_lifecycle import LocalLab

practice = Path(sys.argv[1]).resolve(strict=True)
evidence = json.loads((practice / "lesson.json").read_text())
lab = LocalLab(int(sys.argv[2]))
system = lab.request("/api/system")
if system.get("network") is not False:
    raise SystemExit("Use the separate local practice lab with network mode off.")
folder = system.get("data_dir")
if not isinstance(folder, str) or Path(folder).resolve() != practice:
    raise SystemExit("The server is using a different folder. Check the practice folder and port.")
bpe = lab.request("/api/tokenisers", {
    "dataset_id": evidence["dataset_id"], "type": "bpe", "vocab_size": 288,
}, admission=True)
while bpe["status"] != "ready":
    if bpe["status"] != "training":
        raise SystemExit(f"The practice tokeniser could not finish fitting: {bpe}")
    time.sleep(0.2)
    bpe = lab.request(f"/api/tokenisers/{bpe['id']}")

choices = {"a": {"id": evidence["tokeniser_id"]}, "b": {"id": bpe["id"]}}
results = []
for text in ["hello heloo", "café 🙂\n", ""]:
    result = lab.request("/api/tokenisers/compare", {"text": text, **choices})
    print("\nInput:", repr(text), result["input"])
    for side in ["a", "b"]:
        arm = result[side]
        choices[side]["expected_revision"] = arm["revision"]
        pieces = arm["pieces"]
        print(side.upper(), arm["type"], "tokens:", len(pieces))
        print("IDs:", [piece["id"] for piece in pieces])
        print("Pieces:", [piece["text"] for piece in pieces])
        print("Byte spans:", [(p["byte_start"], p["byte_end"]) for p in pieces])
        print("Unknown positions:", arm["unknown_positions"])
        print("Decoded:", repr(arm["decoded"]))
        if pieces:
            print("Bytes per token:", result["input"]["utf8_bytes"] / len(pieces))
        else:
            print("Bytes per token: undefined for empty input")
    results.append({"submitted_text": text, "comparison": result})
output = practice / "tokeniser-comparisons.json"
output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nSaved comparison results in the practice folder", output)
PY
```

Each request observes two current catalogue files in one bounded comparison.
Before returning the pair, the server reopens and checks their fitted bytes,
file identities and ready metadata in sequence. If those checks detect a
replacement, disappearance or loss of readiness during the observation, it
refuses the whole pair. Each check describes the file when the lab checked it.

After the first comparison, the script sends both returned fitted-byte
fingerprints with later requests. The same bytes still match if a file is
replaced with a byte-for-byte copy between requests. Changed fitted bytes
require a new selection. The stored vocabulary and rules determine how
each tokeniser splits `hello`.

A successful run prints the location of `tokeniser-comparisons.json` in the
practice folder. Rerunning fits a fresh practice BPE tokeniser and replaces
that result file.

For a fitting process you can change one step at a time, use the
[editable tokeniser lesson](learning-path.md). For standalone projects using
widely used libraries, see [standard tools](standard-tools.md). The lab's
[tokenisation concept guide](concepts/tokens.md) connects vocabulary,
encoding and the model's lookup rows.

## Find the implementation

- [Paired comparison](../server/modellab/tokenisers/compare.py) applies the two
  checked files to identical input and reports exact byte spans.
- [Checked saved reader](../server/modellab/tokenisers/checked.py) bounds reads
  and retains the observed file identities.
- The [Character](../server/modellab/tokenisers/char.py),
  [Whole-word](../server/modellab/tokenisers/word.py) and
  [Byte-pair](../server/modellab/tokenisers/bpe.py) tokenisers implement fitting,
  encoding and decoding.
