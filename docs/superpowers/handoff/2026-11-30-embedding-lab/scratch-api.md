# Scratch encoder API contract

Same-origin JSON. All three scratch POST endpoints use strict shapes
and `Cache-Control: no-store`. No nearest-step fallback. Responses carry
`run_id` and those with one step carry `step` and an opaque `revision`.
Use only equality on revision; archive/restore or replacement can change it.
Ordinary API errors are `{error:{code,message,hint}}`.

## Train and Runs

`GET /api/kinds` contains `id:"embedding"`, name "Scratch encoder",
`capabilities:["embed"]`, `explore_panels:["embedding_inspect","embedding_evaluate"]`,
`abilities:[]`, and `settings` with `presets.tiny` and `fields`.
The fields supply the existing name/label/type/default/min/max/help metadata.
`settings.architecture` is `{n_layer:1,n_head:2,n_embd:32,block_size:64,mlp_width:128}`.
The POST /api/runs body is `{kind:"embedding",config:{pair_bundle_id,...settings}}`.
Accepted names and defaults follow. All are optional except pair_bundle_id.

| Field | Default | Accepted |
| --- | --- | --- |
| pair_bundle_id | required | exact saved pair bundle ID |
| preset | tiny | tiny |
| device | cpu | cpu |
| steps | 24 | integer 1–120 |
| checkpoint_interval | 12 | integer 1–120 |
| batch_queries | 2 | integer 1–4 |
| temperature | 0.2 | number 0.05–1 |
| dropout | 0.0 | number 0–0.2 |
| learning_rate | 0.003 | number 0.00001–0.1 |
| seed | 7 | integer 0–2**62 |
| checkpoint_location_id | local | registered named location ID or local |

`POST /api/kinds/embedding/estimate` takes `{config}`, allows an absent bundle
for an incomplete form and returns `{parameters:number|null,device:"cpu",
disk:null|{checkpoints,checkpoint_bytes,bytes_per_checkpoint,snapshots:0,
snapshot_bytes:0,total_bytes},data:null,vocab_size:number|null,
embedding_input_evidence:InputEvidence|null}`. Checkpoint bytes are
conservative estimated counts. When selected, the bundle is verified and
the tokeniser is actually fitted on its training material.

Run settings contain server-owned `embedding_input_evidence` (InputEvidence)
with `version:1, bundle_id, corpus_id, corpus_label, private, source_kind,
source_revision, bundle_sha256, judgements_sha256, eligible_training_queries,
used_training_passages, vocab_size, tokeniser_sha256, fit_sha256,
encodings_sha256, candidates_sha256, train_manifest_sha256, splits`.
Each train/validation/final entry in `splits` has numeric `families, passages,
queries, judgements` and string hashes `inventory_sha256, evidence_sha256`.
Optional named placement adds `checkpoint_location_name` in the run config.
Use ordinary RunInfo checkpoint arrays and control endpoints. `/metrics`
has ordinary `steps`, empty GPT `evals`, and embedding-only
`embedding_evals` refresh rows. `run.step` includes `input_tokens`,
`loss`, `lr`, `grad_norm`, `tokens_per_s`. Loss means contrastive batch
loss. A `run.embedding_eval` row is `{type,run_id,step,revision,splits}`,
with the two counts `examined_queries, known_answer_queries` per present
split. It is a refresh signal; get evidence only from the matching file.
GPT losses endpoint refuses embedding with `ability_unavailable`.

## Evidence types

`Observation` is nullable (missing or invalid measurement). If present it is
`{version:1,step,recipe,splits}`. `recipe` is
`{version:1,metric:"cosine",top_k:3,inventory:"split_intersection",
tie_break:"passage_id",tokeniser_sha256,context:64,batch_rows:32}`.
Keys in splits are train and validation only, and absent when the split is
absent. A split is
`{inventory_sha256,examined_queries,known_answer_queries,judged_pairs,
candidate_pairs,success_at_3:{numerator,denominator,rate},
encoding:EncodingCounts,queries:[{query_id,query_version,inventory_sha256,
inventory_count,judged_count,first_known_answer_rank}]}`. Rate and rank
are nullable. Counts are actual and success uses the full rank.
`EncodingCounts` has numbers `unique_passages,queries,omitted_passage_pieces,
omitted_query_pieces,unknown_passage_pieces,unknown_query_pieces,
invalid_passages,invalid_queries`.

## Inspect

POST `/api/runs/{id}/embedding/inspect`
`{step,input,against?,head?,position?,coordinate?,pad_to?,confirm_private?}`.
Input is `{kind:"text",text}` (0–1024 UTF-8 bytes), `{kind:"query",id}`
or `{kind:"passage",id}`. Integers head 0–1, position 0–63, coordinate 0–31
(default 0), pad_to 1–64. Head and position default to all. Position must
exist in the selected padded or natural primary width. Against is independently
traced at natural width and all positions. Padding is measured on the primary.

Response `{run_id,step,revision,bundle_id,tokeniser_sha256,input,against,
padding,similarity,observation}`. Input and against have `kind,id,text,split,
query_version,source_url,pieces,mask,original_count,kept_count,omitted_count,
unknown_count,vector_status,coordinate,trace`. Non-applicable identity
fields and absent against/source_url are null. Pieces include padded slots,
each `{id,text,kind:"content"|"unknown"|"pad"}`; mask is boolean array.
Vector status is `"valid"|"empty"|"near_zero_norm"`. Coordinate detail is
`{index,sum,count,mean,norm,value}` (actual number used in vector).
Trace is the actual `EncoderTrace.to_json()` (see scratch-math-report), with
batch dimension of length one. Padding is nullable or
`{width,max_abs_difference,tolerance,within_tolerance,unpadded_count,padded_count}`.
Similarity is nullable or `{coordinate,contribution,cosine}`, where
contribution and cosine are nullable for invalid vectors.

## Replay

POST `/api/runs/{id}/embedding/next-update`
`{step,alternate_temperature?,confirm_private?}`, range 0.05–1.
Response `{run_id,step,revision,bundle_id,standard,alternate}`, alternate
nullable. Each update is `{step,loss,input_tokens,grad_norm,learning_rate,
duration_seconds,trace}`. Trace is the actual `UpdateTrace.to_json()` (see
scratch-math-report). Last scheduled step returns 409 `embedding_no_next_update`.
Both arms run on independent clones and never advance the stored run.

## Evaluate

POST `/api/runs/{id}/embedding/evaluate`
`{earlier_step,later_step,query_id,top_k?,confirm_private?}`, strictly
earlier < later, top_k defaults to 3 and is integer 1–10.
Response `{run_id,bundle_id,query,inventory_sha256,inventory_count,judged_count,
known_answer_count,held_back,earlier,later}`. Query is
`{id,version,text,split,coverage,answer_status,source_url}`. `held_back`
is true only for explicit final-split evidence on a finished/stopped run.
Each arm is `{step,revision,observation,first_known_answer_rank,encoding,
invalid_query_reason,unranked_count,rows}`. Rows are
`{passage_id,cosine,rank,grade,seen_in_update,invalid_reason,omitted_count,
unknown_count,source_id,source_path,heading_path,source_url}`, with null
rank/cosine for invalid rows and null grade for ungraded rows. Top-k is a
display slice after ranking the full fixed inventory. Source URLs are the
exact existing Phase 4A passage/query API paths, with identifiers only;
the UI can use the IDs to link into the Prepare UI.

Other codes include `ability_unavailable` (wrong kind), `checkpoint_not_found`,
`checkpoint_changed`, `embedding_unreadable`, `embedding_private_confirmation`,
`embedding_inspection_busy`, `embedding_bundle_missing`,
`embedding_final_requires_settled`, `embedding_query_missing`,
`embedding_passage_missing`, `invalid_request` and storage errors.

Manual text can still be embedded if the live catalogue bundle is unavailable.
In that case Inspect returns no rank observation. Corpus-selected Inspect,
replay, comparison and Continue require the live verified bundle, although
the original source folder can be offline.

## Terminal commands

`examples/embeddings/scratch.py --data-dir <separate-offline-root>` supports
`train --bundle ID`, `resume --run ID`, `inspect --run ID --step N`,
`next-update --run ID --step N` and
`evaluate --run ID --earlier N --later N --query ID`.
Inspect accepts exactly one of optional `--text`, `--query` and `--passage`
and the parallel optional `--against-text`, `--against-query` and
`--against-passage`. With no primary selection it chooses the first eligible
saved training question. Use `--trace-output <new-file>` on Inspect at a
resumable step to write the measured pooling and next-update envelope for
`embedding_numpy.py --trace <file>`. Private reads require
`--confirm-private`; writing that file also requires
`--allow-private-output`. Train accepts `--steps` (alias `--updates`) and
the remaining configurable public setting flags.

## Review correction

The response fields above are unchanged. Inspect rejects an explicitly selected
final query on either side until the run is finished or stopped, with
`embedding_final_requires_settled` (409). It also rechecks the settled status
before returning. Ordinary manual text is usable while the run is active.
Continue reports `embedding_checkpoint_missing` (409) if its latest committed
full file is absent, even with an older file available. A queued Continue records
the same failure if this happens before handover. Standalone Python operations
opening the same offline root concurrently receive `embedding_offline_root_busy`
(409). A missing, mismatched or malformed checkpoint observation is null.
