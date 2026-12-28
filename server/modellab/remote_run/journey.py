"""The path from training here to running there, as the lab's own list of steps, each with
what this lab's records hold about it (lab-4gh.10, phase 5). Train → Run elsewhere draws it
as its "Where this sits" flow, in recorded mode: the boxes are these steps, in this order, and
each one's state is whether this lab's data folder holds a record that the step has been done.

Local only: it reads the receipts and reports the other parts of this lesson already list
(`mistral_assets.published`, `mistral_runs.list_runs`, `export.list_exports`,
`deploys.list_records`) and no file's bytes besides. Nothing here connects out.

What each record can and cannot say:

- **download**: whether Mistral's 12 files are published in this lab and still match
  their receipt.
- **train**: the finished Mistral runs saved in this lab with at least one saved step. A
  run the memory guard stopped before any update saves nothing and is not counted.
- **export** and **check**: an export is kept only when every check, read back from the
  written files, has passed (`export.py`), so the two count the same exports. Exports of
  the lab's test adapter (`fixture.py`, not a real model) are counted apart from exports of
  a Mistral run.
- **upload**: deploy records that created a fine-tune, counted apart when the lab's
  stand-in for Cloudflare answered (only ever in the browser tests' lab).
- **run**: comparisons are not saved (design, phase 3 as built), so the lab cannot say
  whether one was run; it can only say that none can have been when nothing was deployed.
"""
from . import deploys, export, mistral_assets, mistral_runs

SOURCE = "server/modellab/remote_run/journey.py"

# The steps, in the order the lesson takes them. `where` is the machine the step runs on.
STEPS = (
    dict(id="download", label="Download Mistral 7B", kind="code", where="this_computer",
         does="Fetches the 12 pinned files of the base model, 14.5 GB, from huggingface.co, only when you press "
              "Download, and checks each against its recorded size and SHA-256."),
    dict(id="train", label="Train the adapter", kind="code", where="this_computer",
         does="Runs the Mistral training command you start in a terminal: 12 updates of a rank-8 adapter on "
              "q_proj and v_proj, saved at steps 4, 8 and 12. The base's weights do not change."),
    dict(id="export", label="Write the two files", kind="code", where="this_computer",
         does="Writes one saved step as adapter_model.safetensors (float16) and adapter_config.json, after "
              "checking every recorded rule. Sends nothing."),
    dict(id="check", label="Read them back and check", kind="check", where="this_computer",
         does="Reads the written files back: the two names, the tensor names and shapes, float16, the size "
              "limit, the config, and the round trip. An export is kept only if every check passes."),
    dict(id="upload", label="Send to Cloudflare", kind="code", where="cloudflare",
         does="Sends the deploy plan you were shown, and nothing else, to your Cloudflare account: three "
              "requests that create a fine-tune and upload the two files. Only when you press Send to Cloudflare."),
    dict(id="run", label="Run on Workers AI", kind="model", where="cloudflare",
         does="Sends one prompt three times to Cloudflare's copy of the base with your fine-tune applied, and "
              "times each reply by the lab's clock. Only when you press Run on Workers AI."),
)

EDGES = (
    {"from": "download", "to": "train", "label": "the base on disk"},
    {"from": "train", "to": "export", "label": "a saved step"},
    {"from": "export", "to": "check", "label": "two files"},
    {"from": "check", "to": "upload", "label": "every check passed"},
    {"from": "upload", "to": "run", "label": "a fine-tune on your account"},
)


def _download(data_dir) -> dict:
    found = mistral_assets.published(data_dir)
    if found == "ready":
        return dict(record="done", note="Mistral's files are in this lab and match their receipt.")
    if found == "changed":
        return dict(record="changed", note="Something is in the place of Mistral's files that does not match their receipt.")
    return dict(record="not_done", note="Mistral's files are not in this lab.")


def _train(data_dir) -> dict:
    listed = mistral_runs.list_runs(data_dir)
    saved = sum(1 for run in listed["runs"] if run["steps"])
    if saved:
        return dict(record="done", count=saved,
                    note=f"{saved} finished Mistral {'run' if saved == 1 else 'runs'} with saved steps in this lab.")
    return dict(record="not_done", count=0, note="No finished Mistral run with a saved step in this lab.")


def _exports(data_dir) -> tuple[dict, dict]:
    reports = export.list_exports(data_dir)
    mistral = sum(1 for report in reports if report["source"].get("kind") == "mistral_lora")
    other = len(reports) - mistral
    if mistral:
        words = f"{mistral} {'export' if mistral == 1 else 'exports'} of a Mistral run in this lab"
        found = dict(record="done", count=mistral, other=other, note=words + ".")
        checked = dict(record="done", count=mistral, other=other, note=words + ", each kept only after every check passed.")
    elif other:
        words = (f"Only {other} {'export' if other == 1 else 'exports'} of the lab's test adapter, which is not a real "
                 "model; no export of a Mistral run")
        found = dict(record="test_adapter_only", count=0, other=other, note=words + ".")
        checked = dict(record="test_adapter_only", count=0, other=other, note=words + ".")
    else:
        found = dict(record="not_done", count=0, other=0, note="No export in this lab.")
        checked = dict(record="not_done", count=0, other=0, note="No export in this lab, so nothing has been checked.")
    return found, checked


def _created(record: dict) -> bool:
    """Whether the deploy created a fine-tune (Cloudflare's reply said so), whatever followed."""
    return record.get("created_on_account") is True


def _upload(data_dir) -> tuple[dict, dict]:
    records = [record for record in deploys.list_records(data_dir) if _created(record)]
    real = sum(1 for record in records if not record.get("stand_in"))
    stand_in = len(records) - real
    if real:
        upload = dict(record="done", count=real, other=stand_in,
                      note=f"{real} {'deploy' if real == 1 else 'deploys'} to Cloudflare recorded in this lab.")
        run = dict(record="not_recorded", note="The lab does not save comparisons, so it cannot say whether one was run.")
    elif stand_in:
        upload = dict(record="stand_in_only", count=0, other=stand_in,
                      note=f"Only {stand_in} {'deploy' if stand_in == 1 else 'deploys'} answered by the lab's stand-in for "
                           "Cloudflare; nothing was sent to Cloudflare.")
        run = dict(record="stand_in_only", note="Nothing was deployed to Cloudflare, so nothing has run there.")
    else:
        upload = dict(record="not_done", count=0, other=0, note="No deploy recorded in this lab.")
        run = dict(record="not_done", note="Nothing was deployed, so nothing has run there.")
    return upload, run


def journey(data_dir) -> dict:
    """The steps, the arrows between them and, for each step, what this lab's records hold."""
    found = dict(download=_download(data_dir), train=_train(data_dir))
    found["export"], found["check"] = _exports(data_dir)
    found["upload"], found["run"] = _upload(data_dir)
    steps = [dict(step, **found[step["id"]]) for step in STEPS]
    return dict(source=SOURCE, steps=steps, edges=[dict(edge) for edge in EDGES])
