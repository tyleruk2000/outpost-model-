Task 35 has clear extension points, but file placement needs coordinated changes across storage, datasets, downloads and run persistence. No implementation or tests performed.

| Area | Existing extension point | Implementation consequence |
|---|---|---|
| Locations | `storage.py:181` `archive_setting`; `:145` `archive_status`; `:675` `StorageService`; `storage_routes.py:85` | Extend the single archive setting with a location registry while preserving existing archive markers and transfers. Keep disconnected locations recorded. |
| Read-in-place sources | `datasets/sources.py:69` `FolderSource`; `build_process.py:80` `scan_folder`; `store.py:254` `split_source`, `:276` `iter_source` | Folder readers already leave originals untouched, but produce local prepared records. Persistent external-source references need an explicit representation, recorded split/provenance and identity checking; this is more than adding a form option. |
| Encoded tokens | `datasets/encoded.py:118` `shard_folder`; `:211` `token_source`; `:398` `_record`; `:419` `_write_manifest` | Placement must flow through encoding jobs, manifests, cache lookup and recovery. The current job key excludes destination: `(data_dir, dataset_id, tokeniser_id, split)`. Prevent competing destination choices sharing the wrong job/cache. |
| Batch reads | `datasets/shards.py:93` `TokenSource.open`; `:131` `read`; `:144` `__getitem__` | Small splits use `numpy.fromfile`; larger ones use read-only `memmap`. Report this mode. External mappings need checked identity and explicit unavailable handling rather than automatic regeneration. |
| Downloads | `downloads/records.py:181` `_own`, `:191` `folder_of`; `service.py:276` record creation, `:517` `move_into` | Current records require canonical local paths and descriptor-relative operations. Add a location identifier and owned subdirectory resolution; do not accept arbitrary `file_path` values. Completed-file integrity handoff must remain intact. |
| Saved weights | `training/runs.py:565` `open_step`, `:570` `checkpoint_path`, `:574` `snapshot_path`; `loop.py:313`/`:339` save functions | Existing archive support concerns moving saved payloads. Direct external writes must also cover resume, inspection, snapshots, partial-save cleanup and deletion. Keep local run records available when weights are offline. |

**Timing integration**

- `loop.py:61` isolates batch construction; `train_gpt` separately calls batch creation, device transfers, `training_step`, evaluation and saves.
- `compute_gradients` at line 183 contains forward and backward calls; `update_weights` at line 202 contains clipping and optimiser work. Add optional timing marks without changing their arithmetic or random-number consumption.
- `kinds/base.py:45` `TrainContext` is the injection seam. Its existing `report` writes **metrics**, so phase records need a separate path into `RunStore.append_hardware` (`runs.py:454`).
- `hardware.py:325` `HardwareSampler` already supplies session IDs and periodic recording; `worker.py:731` wires recording and the low-disk guard. Coordinate phase aggregation with this writer and preserve resume/session boundaries.
- Current `tokens_per_s` excludes evaluation and saving. Define chart denominators explicitly: amortised evaluation/save costs cannot silently become part of that existing step measurement.
- `get_batch` reads overlapping input and target windows separately. Logical bytes requested are not physical disk bytes; cache hits and memory-resident splits must not be described as NAS throughput.
- The sampler and low-disk guard currently inspect the local run directory. External checkpoint placement must move the relevant capacity checks to the actual destination.

**UI and experiments**

- Extend `StorageScreen.tsx:13` and `storage/queries.ts:9` with locations, user-triggered benchmarks and unavailable states.
- Reuse `runs/hardwareHelpers.ts` for recorded/live rows; add `WhereTimeGoes` beside `Hardware.tsx:257`.
- `CompareRuns.tsx:288` currently loads runs and losses. Add phase data independently so missing legacy timing does not hide existing comparisons.
- `training/experiments.py:518` builds paired configurations; the catalogue and experiment form need a second-location requirement and placement choices. Retain equal model, data, tokeniser and sampling settings.

**Security and test seams**

- Preserve descriptor anchoring, markers, exclusive publication and `storage.transfer_lock`; a replaced mount path must never be accepted as the original location.
- Benchmarks must create exclusively owned temporary files, clean up only those files, and survive cancellation/disconnection without recursive deletion of user folders.
- Network-mode folder confinement is not present in the inspected server code. Establish a shared path-policy seam for Task 30 rather than claiming its required test already exists.
- Register benchmark/placement workers with `reset_data.py:133` idle protection. Reset removes registry settings, never external contents.
- Extend existing `test_archive_engine.py`, `test_storage_runs.py`, `test_storage.py`, `test_downloads.py`, `test_encoded.py`, `test_shards.py`, `test_hardware.py`, `test_experiments.py` and `test_reset_data.py`.
- High-value tests: renamed/replaced mounts; source tree unchanged after training; destination-aware encoding; slow-reader attribution; timing sums including evaluation/saves; timing-off equivalence; reset racing a benchmark; offline states and legacy missing timings in Storage/Compare.

Task 22 review remains the prerequisite for starting this implementation.
