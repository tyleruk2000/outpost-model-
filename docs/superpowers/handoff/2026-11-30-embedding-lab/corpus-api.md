# Phase 4A server interface (frozen shapes)

Base path `/api/embeddings/bundles`. Successful responses have `Cache-Control: no-store`. Status 200 for success, including repeated saves. Lab errors use `{error:{code,message,hint}}`. There are no Git or training requests in this API.

## Common response records

- `Summary { bundle_id, corpus_id, label, private:boolean, source_kind:"authored"|"local"|"outpost_docs", counts:Counts }`.
- `Counts { families, sources, passages, queries, judgements, eligible_training_queries }`. All counts are integers.
- `Detail extends Summary { origin:{namespace,revision:string|null,licence_notice:string|null}, extraction:{version:1,max_chunk_bytes:512|768|1024|1536,overlap_bytes:0}, selection_policy:{version,review_version:string|null,weak_signal:string|null,exclusions:[{reason,count}]}, splits:Record<Split,Counts>, families:[{id,split}], sources:Source[], coverage:{complete,partial,unknown}, answer_statuses:{known_answer,declared_no_answer,undetermined}, judgement_provenance:Partial<Record<EvidenceKind,number>>, near_matches:[{type:"near_match",family_a,family_b,reason}], overlap_check:string }`. Judgements counted in the split of their query.
- `Split = "train" | "validation" | "final"`.
- `Source { id, family_id, split, path, revision:string|null, licence:string|null, byte_sha256, bytes, passages:number, git_blob_oid:string|null }`. Paths are source-relative.
- `Preview = Omit<Detail, "bundle_id"> & { samples:PassageDetail[], comparison:null|{previous_bundle_id,retained_passages,new_passages,removed_passages,invalidated_judgements} }`. Up to three samples. No saved ID.
- `PassageRow { id, source_id, source_path, family_id, split, heading_path:string[], preview, exact_keys:string[] }`. Regular lists use up to 200 characters in `preview`. Exact matches return full bounded passage text in that same field.
- `PassageDetail extends PassageRow { text, text_sha256, ranges:[number,number][], excerpt:{byte_start,byte_end,text}, source_revision:string|null, source_licence:string|null, source_byte_sha256, extraction_version:1 }`. All byte spans are absolute, half-open UTF-8 offsets in the original document. Subtract excerpt.byte_start to offset in the excerpt. Largest excerpt is 4,096 bytes.
- `QuestionRow { id, version:number, corpus_id, family_id, split, text, inventory:"all"|"split", inventory_sha256, coverage:"complete"|"partial"|"unknown", answer_status:"known_answer"|"declared_no_answer"|"undetermined", use:"train_example"|"evaluation", inventory_count, judged_count }`.
- `QuestionDetail extends QuestionRow { answer_source:Evidence|null, judgements:Judgement[], inventory_passage_ids:string[], inventory_passages:PassageRow[], eligible_positive_ids:string[], eligible_negative_ids:string[] }`. Inventory rows are sorted by passage ID. An absent judgement is ungraded, even with a declared no-answer. Eligibility is only supplied for train examples. Weak-heading grade zero is never a usable training negative.
- `Judgement { type:"judgement", query_id, query_version:number, passage_id, grade:0|1|2|3, source:Evidence }`.
- `Evidence { kind:"authored_teaching"|"weak_heading"|"reviewed"|"independent_human", label, note:string|null }`. An imported independent-human declaration is preserved as submitted. It is not checked by the lab. The pinned labels use agent development evidence.
- `Page<T> { items:T[], next_after:string|null }`. Continue strictly after the cursor in the same scope. Start without a cursor.
- `CataloguePage extends Page<Summary> { unavailable:[{bundle_id,error:{code,message,hint}}] }`. It returns healthy summaries alongside unavailable saved IDs. The result limit counts both groups together. Use `next_after` even on pages with zero healthy items. Individual detail and import keep strict integrity checks.

## Operations

| Method and suffix | Input | Success |
| --- | --- | --- |
| GET root (with or without slash) | `?after=<bundle_id>&limit=50`, limit 1–50 | `CataloguePage` |
| POST `/authored` | Empty request | `Summary` |
| POST `/preview` | Selection | `Preview` |
| POST `/prepare` | Selection plus required `expected_corpus_id` | `Summary` |
| POST `/import-jsonl` | Raw UTF-8 NDJSON body, at most 8 MiB; content type `application/x-ndjson` | `Summary` |
| GET `/{bundle_id}` | None | `Detail` |
| GET `/{bundle_id}/passages` | Optional `split`, `source_id`, `after` passage ID, `limit` (1–20, default 20) | `Page<PassageRow>` |
| GET `/{bundle_id}/passages/{passage_id}` | None | `PassageDetail` |
| GET `/{bundle_id}/queries` | Optional `split`, `after` query ID, `limit` (1–20, default 20) | `Page<QuestionRow>` |
| GET `/{bundle_id}/queries/{query_id}` | None | `QuestionDetail` |
| POST `/{bundle_id}/exact-lookup` | `{text,split?}`, text ≤128 UTF-8 bytes | `{bundle_id,mode:"exact_id",matches:PassageRow[]}` |
| POST `/{bundle_id}/export` | `{confirm_private:false}` unless explicitly confirmed for a private bundle | Full canonical NDJSON attachment named `<bundle_id>.jsonl` |

Selection is `{kind:"local",root,max_chunk_bytes?,previous_bundle_id?}` or `{kind:"outpost_docs",max_chunk_bytes?,previous_bundle_id?}`. Default maximum is 768. No extra fields are accepted. `previous_bundle_id` is used for the preview's comparison. The save re-reads inputs and compares `expected_corpus_id`. On a mismatch it returns 409 `corpus_changed` with the current ID and re-preview hint. Use an explicit preview again. Synchronous operations are tracked by the existing reset gate.

Missing pinned stage is 409 `embedding_outpost_not_staged`. Its hint is `uv run --project server --offline --no-sync python examples/embeddings/prepare.py --data-dir <lab-data-dir> stage-outpost --repo <trusted-local-checkout>`. Fixed pin `2ff2e7f16f9c621bedce2c154d15fdc171b2ce92`, MIT. Current scope covers 10 of 91 pinned Markdown files, 34 selected exact heading bodies, 77 files unlisted and four whole files excluded by provenance review. Actual chunk, query, judgement and eligible counts are returned in each preview. Every staged read rechecks the compiled selection and bytes. An existing damaged copy returns 409 `embedding_outpost_stage_damaged` with instructions to move the lab-owned stage to a new backup location outside the lab data folder and rerun the same staging command.

Private export without explicit true returns 409 `embedding_export_confirmation`. A label-only file is `{type:"labels",version:1,base_bundle_id,corpus_id}` followed by query/judgement rows. It always creates a private bundle even when the base is public. Full verified JSONL round trips retain the same bytes and IDs. A stored or newly prepared local corpus is private. A pasted absolute root is absent from all bundle records and responses.
