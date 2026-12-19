# Export the practice dataset from Terminal

**What you will make:** a ZIP containing the prepared dataset's text, records
and dataset card. **Why:** another program can read the same examples without
running the browser. Exporting a dataset does not export a trained model.

Complete [the Terminal training lesson](run-a-training-lesson.md) first. Keep
its separate practice server running in Terminal 1 and its `practice` variable
set in Terminal 2. Work in the Model lab checkout, on the lab computer.

```mermaid
flowchart LR
  accTitle: A saved dataset becomes a portable copy
  accDescr: Read the actual dataset ID from the completed lesson, ask the same practice server to export it, save the returned ZIP, and inspect the text and records inside. Model weights and the tokeniser are separate artefacts.
  I["lesson.json: actual dataset ID"] --> S["Practice server: package saved data"]
  S --> Z["dataset.zip: portable copy"]
  Z --> R["Read text, records and dataset card"]
```

## Save and run the client

In a text editor, save this code as `practice_export.py` in the practice folder
(the path in `$practice`, outside your checkout), so it leaves no stray file in the
checkout. It uses Python's standard library. It checks that the server is the practice
lab, reads the saved ID, requests its ZIP and writes a new file. This lesson
uses the built-in sample and refuses a private dataset; the browser's Export
tab provides an explicit confirmation for private data.

```python
import http.client
import io
import json
import re
import sys
import zipfile
from pathlib import Path

practice = Path(sys.argv[1]).resolve(strict=True)
target = practice / "dataset.zip"
if target.exists():
    raise SystemExit("dataset.zip already exists; inspect it before exporting again.")
evidence = json.loads((practice / "lesson.json").read_text())
dataset_id = evidence["dataset_id"]
if not isinstance(dataset_id, str) or not re.fullmatch(r"[0-9a-f]{12}", dataset_id):
    raise SystemExit("The lesson does not contain a valid dataset ID.")


def request(path, body=None):
    connection = http.client.HTTPConnection("127.0.0.1", 18321, timeout=30)
    try:
        connection.request("GET" if body is None else "POST", path, body=body,
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        payload = response.read(8 * 1024 * 1024 + 1)
        if response.status != 200:
            raise SystemExit(f"Server returned HTTP {response.status}; no ZIP saved.")
        if len(payload) > 8 * 1024 * 1024:
            raise SystemExit("Response exceeds this small practice script's 8 MiB limit.")
        return payload
    finally:
        connection.close()


system = json.loads(request("/api/system"))
if system["data_dir"] != str(practice) or system["network"] is not False:
    raise SystemExit("This is not the selected local practice lab. Stop and check Terminal 1.")
dataset = json.loads(request(f"/api/datasets/{dataset_id}"))
if dataset["private"] is not False:
    raise SystemExit("This lesson does not export private data. Use the browser's Export tab.")
payload = request(f"/api/datasets/{dataset_id}/export", b"{}")
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    if archive.testzip() is not None:
        raise SystemExit("The returned ZIP failed its integrity check.")
    print("ZIP members:", ", ".join(archive.namelist()))
with target.open("xb") as output:
    output.write(payload)
print("Saved", target, "with", len(payload), "bytes")
```

Run it in Terminal 2:

```sh
python3 "$practice/practice_export.py" "$practice"
python3 -m zipfile -l "$practice/dataset.zip"
```

The fixed address is the separate practice lab. If you chose another port,
change `18321` in the script too. The connection is direct: it does not use
proxy settings or follow redirects. The 8 MiB response limit belongs to this
small sample exercise, not to the dataset export feature as a whole.

The script refuses an existing `dataset.zip`. A failed request does not
produce a successful export. If a disk write is interrupted, an incomplete
file can remain; inspect or remove only that practice file before retrying.

## Look inside without unpacking it

This command reads the ZIP's prepared text and its format record. It does
not extract files into your checkout:

```sh
python3 - "$practice/dataset.zip" <<'PY'
import json
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as archive:
    print("Export format:")
    print(json.dumps(json.loads(archive.read("model-lab-export.json")), indent=2))
    for name in ("train.txt", "validation.txt"):
        text = archive.read(name).decode("utf-8")
        print(f"\n{name}: {len(text)} code points; first 200:")
        print(repr(text[:200]))
PY
```

| Member | What it gives another program |
| --- | --- |
| `README.md` | A dataset card describing the exported examples |
| `model-lab-export.json` | The portable format and split metadata |
| `train.txt`, `validation.txt` | Prepared plain text with the saved split boundaries |
| `train.jsonl`, `validation.jsonl` | Text records with their recorded source information |
| `data/*.parquet` | Typed records in a column-oriented format for data-processing tools |

The original upload is not necessarily present byte for byte: this is the
prepared dataset after the selected extraction and cleaning steps. The saved
splits remain separate. Read the text counts and compare them with **Datasets
→ your practice dataset → View data**. A code-point count is not a token count.

`lesson.json` is the experiment's evidence record. `dataset.zip` contains
examples. A model checkpoint contains learned weights and training state.
A fitted tokeniser has its own vocabulary and rules. Each file serves a
different purpose; sending the ZIP to someone does not give them your model.

When finished, open the printed practice folder in your file manager and
remove `dataset.zip`. That removes the exported copy only. The
practice server still has its dataset until you clean up the practice folder
using the main lesson's instructions.
