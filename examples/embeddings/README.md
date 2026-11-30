# Prepare a search corpus in the terminal

Run these commands from the Model lab checkout after installing the lab. They use
the same corpus reader and exact lookup as **Embeddings → Prepare**. Use an empty
folder for the practice data.

```sh
lab_data="$(mktemp -d)"
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" authored
```

Copy the printed `bundle_id` into the next commands.

```sh
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" lookup <bundle_id> BRINE-410
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" export <bundle_id> "$lab_data/field-station.jsonl"
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$(mktemp -d)" import-jsonl "$lab_data/field-station.jsonl"
```

The lookup returns two matching passages from the authored teaching example. The
second lab returns the same corpus and bundle IDs. Use the whole code or passage ID,
or add `--split train`, `--split validation` or `--split final` to limit the lookup.

## Use your own text

Select a directory of UTF-8 Markdown or plain text. Keep related versions in the
same family. Use files at the root for one training family, or a layout like
`train/pumps/priming.md`, `validation/vents/latches.md`,
`final/charts/drying.txt`. Each split has one directory per family. For exact
selection, put a version 1 `sources.json` at the root instead.

```json
{
  "version": 1,
  "source_namespace": "my-notes",
  "source_revision": "first-draft",
  "licence_notice": null,
  "sources": [
    {"path": "notes/pump.md", "family_id": "pumps", "split": "train"},
    {"path": "charts/drying.txt", "family_id": "charts", "split": "final"}
  ],
  "near_matches": []
}
```

Use `preview-local --root <folder>` to see the family assignments and sample byte
ranges. Run `prepare-local --root <folder> --expected-corpus-id <corpus_id>` to
copy the exact previewed corpus. Both commands accept `--max-chunk-bytes` with
512, 768, 1024 or 1536. The default is 768. Add
`--previous-bundle-id <old_bundle_id>` to compare previewed passage identities
with a saved bundle. Exporting copied local text or private labels requires
`--confirm-private`. Export chooses a new file and refuses an existing destination.

Local preparation creates a corpus with no guessed grades. A label-only JSONL
file starts with `{"type":"labels","version":1,"base_bundle_id":"…","corpus_id":"…"}`
and contains the replacement question and judgement rows. Export the example to see
the version 1 row fields. For a new question, `inventory_sha256` is the digest from
`modellab.embeddings.corpus.inventory_digest` over its exact sorted passage IDs.
An explicit no-answer can carry no passage judgements. A changed question or its
grades need a higher `version` and matching `query_version` on its grades. Label-only
imports create a private bundle alongside the base. Question membership and the
passage inventory are tied to the selected corpus ID.

## Stage the pinned Outpost documentation

Stage from a trusted local Outpost checkout that already contains the approved
Git revision.

```sh
uv run --project server --offline --no-sync python examples/embeddings/prepare.py \
  --data-dir "$lab_data" stage-outpost --repo <trusted-local-checkout>
```

Then use `preview-outpost` and
`prepare-outpost --expected-corpus-id <corpus_id>`. The stage copies the exact
selected documents and MIT licence to the lab's own data folder. The browser uses
this recorded copy. The frozen selection keeps direct bodies of approved headings.
The grades distinguish weak heading evidence from reviewed unrelated chunks.

If the lab reports a damaged stage, open the lab data folder you supplied with
`--data-dir`. Move its `embedding_corpora/staged/outpost-docs` folder to a new
backup location outside the lab data folder. Run `stage-outpost` again with
the same lab data folder and the trusted checkout.
