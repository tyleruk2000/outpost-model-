# Own Qwen Task2b component3a independent review

Verdict: changes required for two confirmed findings. Review is confined to private filesystem/entrypoint code and pure tests; no actual child, native tokeniser, guard or readiness acceptance.

Original six-file patch `c0652ceff5d7c1e36f5411ac12483932a4ca414b43e726d668446330ec0888fa` and all six reconstructed file-content hashes verified against component3a-hashes.json. Author is now correcting the private working tree; this review describes the frozen original patch.

## P1: descriptor-close uncertainty must stay unresolved

Both OwnedIO.close and PreparationFiles.close retain an fd number after os.close raises, but allow later close retries. A close can have taken effect despite reporting an error. If another file then receives the same number, the retry closes that unrelated file and marks the owner closed=True. This falsely confirms custody and can damage another owner's descriptors. The existing Task1 correction intentionally treats such uncertainty as sticky.

Harmless actual-FD probes for parent and child close the selected descriptor, raise an injected close error, deliberately reopen an unrelated read handle at that number, then retry close. Both retries return success instead of refusing; two RED cases. Record permanent cleanup failure, keep closed/settled false and refuse subsequent descriptor operations before touching potentially reused handles. The final composite must retain this uncertainty rather than converting a later return into settlement.

## P2: output inventory checks are not bound through the actual read

PreparationFiles.read_output validates output types/modes and aggregate bytes before opening the selected output, but does not compare the opened descriptor to that inventory's stamp. Its final recheck covers input/startup files, not the output inventory or total. Two additional RED probes show (a) chmod from0400 to0600 immediately before Folder.open is accepted and (b) growing sibling close.json to a sparse file exceeding8MiB during target open is accepted. The returned selected bytes are unchanged, but the method's declared readonly and whole-output-budget boundary no longer holds.

Capture a checked output inventory with exact stamps and bounds, bind the opened descriptor to the selected stamp (including mode/uid/link/type), and recheck the full linked inventory/stamps and total before returning. Preserve bounded streaming and the caller's separate digest validation.

All four reproductions: `/private/tmp/test_qwen_task2b_c3a_review.py`; latest original-code log `/private/tmp/qwen-task2b-c3a-independent-probes.log`, **4 failed in0.92s**. Files are disposable; sibling budget test uses sparse logical length, not model-sized allocation.

## Verified behaviour and integration conditions

Independent supplied suite: **73 passed in0.26s** using server interpreter, candidate optional/server PYTHONPATH, `--noconftest -o addopts=''` and all eight test_qwen_examples files. Inputs retain nofollow checked ancestry/readonly pins; child duplicates the explicitly supplied directory descriptors and ordinary successful closure preserves caller originals. Startup is bounded/read-only/strict UTF8; role/input hashes and row bindings are checked before optional import. Exact eight-file tokenizer snapshots exclude weights; inputs are separated by role. Child output basenames, byte limits, exclusive rename, readonly fsync and post-publication stamps are explicit. Entrypoint failures omit raw exception text.

Two important deferred launch conditions remain: entrypoint's trusted path insertion does not itself remove ambient sys.path/PYTHONPATH, so component3b must launch with mandatory Python isolation (-I) and source-check its bootstrap; author confirmed that intended contract. Also child OwnedIO.recheck currently calls Folder.anchored, whose O_RDONLY ancestor traversal is the pattern previously denied under strict Darwin GPT2 guard. The future actual guard proof must resolve this with search-only traversal or equivalent checked capability handling; do not grant broad ancestor reads to make it pass. No claim is made here that the child is already sandbox-isolated from sibling heldout files or original weights; that requires the missing3b guard.

Held input/root/current-stop checks and prospective hashes confer no source or current permission authority by themselves. Parent registered construction, uncertain teardown, exact aggregate two-role budgets, real source/runtime approval and immutable completed preparation publication remain3b responsibilities. No root writes, subprocesses, native/tokeniser/model calls, network or broad gates were performed.

## First correction rereview: original probes pass; final callback window remains

Verified full correction patch `1920bbe0287d76cd747bbe069b845b0b4906c71eee9ae85b3a1c6a9dcd193876`, incremental `f448bd0577b8b4509cf9fc341ed485e1f9e438059662dc930c35181d80ae9de8` and all six actual file hashes. Fresh independent run: **84 passed in0.34s**, including all four original probes. Sticky close now refuses retry and future I/O; original output inode/mode and sibling-budget probes refuse. The approved search-only ancestry walk retains handles during its checks, never retries a popped uncertain fd, and conservatively records close uncertainty. CLI refuses nonisolated execution before input access; actual -I startup/source/guard proof remains deferred.

One residual P2 window prevents final acceptance: read_output compares the final output inventory, then calls self.recheck(), which invokes the external current-authority callback and checks only input/startup/ancestry evidence. Mutation during that callback escapes the output check. Independent `/private/tmp/test_qwen_c3a_final_callback_review.py`: **1 failed in0.93s**; a selected output changes from `[]` to `{}` during that final callback while the method returns successfully. Move/repeat the final output inventory comparison after final authority/ancestry recheck, preserving the earlier opened-inode binding. This is the same whole-operation output-pinning finding, not new scope. Author/root notified; no additional confirmed findings.

## Final callback correction — component accepted

Verified final full patch `17067b8329a994baca4966a83ea27febf467e78de12ecd6b38ee05cff29ccf68`, incremental callback correction `85da73f42d393cc2c784df6f048545e01127ab09adffb630b5c9b4147ab1ceab` and all six actual final file hashes. The original output inventory remains checked before the authority callback and is now checked again afterward, with no subsequent callback before return.

Fresh independent run of all eight supplied pure/filesystem files plus all five independent probes: **86 passed in0.34s**. The final callback reproduction now refuses as intended. Both original findings and the residual window are resolved; no remaining actionable finding from this review.

Component3a accepted at bounded filesystem/pure-entrypoint scope at this exact final identity. This does not establish actual isolated interpreter startup, sandbox denial, tokeniser execution, whole-operation custody, current authority issuance, source approval or readiness. Those explicitly remain component3b/root proof obligations. No root/native work performed.
