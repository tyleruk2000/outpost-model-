# Phase 4B scratch encoder arithmetic review

**Verdict.** Changes requested for two numerical checkpoint cases. The encoder, data selection and contrastive objective passed independent specification and numerical review.

## Findings

### Important · A restored AdamW state can report success and produce nonfinite weights

`server/modellab/training/embedding.py:424` accepts any finite, correctly shaped first moment alongside a finite non-negative second moment. `:595` checks the gradient norm, then `:598` mutates the model and AdamW state and `:602`–`:617` report a completed step without validating the resulting weights or moments.

Reproduced with the authored bundle, dropout 0.15 and all other defaults in the current locked environment. Make one real update, snapshot, set `saved["optimiser"]["state"][0]["exp_avg"][1, 0] = torch.finfo(torch.float32).max` and `saved["optimiser"]["state"][0]["exp_avg_sq"][1, 0] = 0`. Restore accepted it. The next update returned step 2, finite loss and finite gradient norm. The token embedding weight at [1, 0] became negative infinity. Restoring the resulting snapshot then raised `checkpoint_unreadable` for its invalid model tensors. An extreme first moment over the tiny AdamW denominator is enough to trigger this after every checked forward/gradient value is finite.

Refuse inconsistent saved moments or refuse the update before reporting success. A resulting nonfinite value should raise the structured unreadable error and leave the last completed model, AdamW state, sample cursor, dropout RNG and metrics available for recovery. A regression should check those state boundaries as well as the error or restore rejection.

### Important · A PyTorch FP64 default makes a scratch run reject its own checkpoint

`server/modellab/training/embedding.py:341`–`:350` leaves AdamW's scalar step slots to PyTorch's lazy initialisation. `:436`–`:443` insists that every scalar step is FP32. The model's explicit FP32 weights do not control that optimiser default.

In a disposable Python process call `torch.set_default_dtype(torch.float64)`, then create a state from the authored training data and complete one update. The checkpoint contains FP32 model weights and a FP64 AdamW step scalar. `restore_embedding_state(data, config, state.snapshot())` raises `checkpoint_unreadable` with “A saved AdamW step or moment is invalid.” The same snapshot route powers replay, so replay fails in the very process and environment that produced the step.

Keep the step slots canonical or explicitly support and validate the scalar representation produced by the shared AdamW implementation. Verify own-snapshot restore and replay under FP64 default with identical next-update weights, losses and optimiser state, and verify that training and inspection preserve the caller's global dtype.

## Independently verified

- The five-file patch reverse-applies in check mode, confirming that the reviewed source matches the frozen patch. The focused Python suite passed 97 tests in 2.75 seconds, including all 17 new numerical tests. I ran from this checkout with explicit `PYTHONPATH`, `UV_NO_SYNC=1`, `UV_CACHE_DIR=/private/tmp/modellab-task28-start-cache` and one CPU thread.
- Inspection confirmed fixed FP32 CPU dimensions, one pre-norm two-head bidirectional block, no prediction head, strict canonical scalar vocabulary and reserved IDs, whole-text train-only fitting, 64-token prefixes, both padding axes, all-empty handling, masked final hidden rows, finite norm and exact invalid zero vectors, bounded traces and actual padding measurement. Ranking uses all 32 coordinates and canonical stable IDs for exact ties.
- Candidate selection uses the reviewed Phase 4A eligibility resolver. Different rows keep independent allowed and positive masks, share one encoding per passage and give unrelated or ungraded cells no probability or gradient. A separate 512-column arithmetic fixture used three positives, 32,823 content tokens and all 512 allowed columns. The real loss 5.156820297241211 matched an independent full denominator calculation at 5.156820485631921.
- I reran the authored control and resume in fresh processes against a new disposable data root. Dropout 0.15 at update 2 reproduced the same short batch, loss 1.7539188861846924, clipping norm 1.6889820654929295, coordinate gradient/change, bitwise equal model and AdamW tensors, equal sampler/dropout RNG bytes and untouched step-1 file hash. Changing temperature preserved the sampled inputs and pre-update cosine. A separate threaded probe compared six concurrent scratch/GPT dropout updates against sequential controls. Losses and weights matched exactly, and GPT's global RNG position matched. The scratch runs included restores and epoch transitions.
- The actual trace reproduced masked pooling and both objective sums in NumPy. The maximum absolute discrepancies were 1.978594809770584e-06 for raw sums, 3.5559589162126315e-08 for other pooling values and 5.5077741367703936e-08 for objective values. The 8,192-ID sizing probe independently reproduced 3,323,600 model/AdamW tensor bytes and a 3,471,325-byte numerical snapshot.
- Fresh-process trace and sizing evidence lives at `/private/tmp/modellab-arithmetic-review.IXbwyG`. All data used in verification was authored, in-memory arithmetic fixtures or disposable output.

The reviewed scope was arithmetic and its five patch files. Outer checkpoint, worker and HTTP work are covered by the integration brief. No product edits were made during this review.
