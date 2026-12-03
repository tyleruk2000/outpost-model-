# Independent whole-attempt storage review

Frozen patch58b964431dcc1e10d9e3a7cf8485342f3c665f367fe1cf09192557bc74b3715c verified; all11 owned hashes match candidate. Manifest38members preserves all37baseline members, every hash matches actualbytes, canonical revisione2b2685db79ca4bbc4a67ce8aa11eaca04bfcc43e62db78aa76fb57bfa40728e verified. No policy edits, root edits, guarded/fullsize/model jobs.

## P2: legitimate native save link window triggers refusal

`server/modellab/fine_tuning/gpt2_attempt_storage.py:39-42` accepts regular files only with st_nlink1. Native Training.save (examples/standard_tools/gpt2_product/training.py132-134) publishes via os.link(temporary,path) then unlinks temporary. A concurrent aggregate watchdog sample during this legitimate two-name inode window raises Unsafe attempt storage entry and can abort a valid training attempt. Independent probe creates real owned temporary checkpoint bytes and uses actual os.link, holding the two names before unlink: budget.check refuses rather than conservatively counting both. Count every regular entry conservatively for accounting; retain strict publisher/reader/cleanup identity and link restrictions where content authority requires them.

## P2: accounting roots not bound to scheduler data root

`gpt2_attempt_storage.py:56-60` checks the two roots match each other and run/op names match lease, but never compares against actual lease.worker.data_dir/store.root. A real TrainingWorker/Gpt2RunLease with a bound operation accepts both trees under a different data root; actual occupied scheduler trees can therefore be omitted from the claimed bound. Bind exact worker/store-owned paths before opening. Synthetic existing fixture lacks data_dir and obscures this missing production binding.

Both independent probes `/private/tmp/test_attempt_storage_review.py` failed1.58s, output `/private/tmp/gpt2-storage-independent-probes.log`. Findings sent to root/author; acceptance awaits fixes.

## Other review and verification

Independent parent joined+public-docstring gate207passed19.29s, log `/private/tmp/gpt2-storage-independent-parent.log`. Optional harmless/tiny supervision/admission/source gate85passed1existing skip4.36s, log `/private/tmp/gpt2-storage-independent-optional.log`. No public-docstring finding.

Reviewed aggregate work-as-temp plus run files, shape/goal reserve, before-constructor/copy/staging and publication checks, shared cumulative scalar peaks, pause_health remaining free of new filesystem scanning, native sampler scanning outside worker condition and short state/lifecycle critical sections. Cleanup waits for actual process exit/native lock release/watchdog join and targets captured staged copies/cache only. Output checkpoints/vectors remain untouched, so failed/uncertain publication sources and prior committed prefix are preserved. Watchdog-self finalisation defers new cleanup to external settlement. Accounting private observation lock is not a scheduler lock. No further actionable finding identified in this frozen candidate.

Scope: comparison remains separately per-child guarded per root ruling, with post-reap staged/cache removal preventing previous-arm inputs/cache accumulation; training attempt aggregation is not claimed for comparison. Final new source identity requires fresh acceptance and observed aggregate peaks; these tests are not actual guarded resource proof.

## Same-reviewer fix1 acceptance

Accepted final storage component with no remaining findings. Fullpatch6988dbde42c272e602d2b316202b7081572b4a1bbd9bfe4b95072525da72ded9, incremental465da30b41d1f29471870ab7a2426a1d94dac3c8b45915d6794ff19da7bc1cd8. Independently verified all11owned hashes, all38manifest members/bytes and retained37baseline union, canonical source26b9b4359ddecb28d0591ba005d49ca443927e917642b4788db8a5d3f963f45a. Root read-only applycheck passes.

Both original probes now pass. Regular hardlink names are each conservatively counted only for metadata accounting; content admission/publication/cleanup checks remain unchanged. Operation/run roots now match actual scheduler data_dir/store.root both at construction and each observation, with explicit rebind refusals. No cleanup, publication or numerical scope expansion in fix1.

Independent parent joined plus public-docstring gate and original probes212passed19.75s (`/private/tmp/gpt2-storage-fix-independent-parent.log`). Independent optional supervision/cleanup/admission gate85passed1existing skip3.77s (`/private/tmp/gpt2-storage-fix-independent-optional.log`), including actual checked_sources. Exact fixes and unchanged reviewed cleanup accepted. Full integrated gates and new frozen-source actual guarded/API/resource proof remain root-owned; no heavy/model work by reviewer.
