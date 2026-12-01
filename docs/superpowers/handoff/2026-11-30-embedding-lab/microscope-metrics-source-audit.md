# Metrics source audit for lab-g3c.12

Read with microscope-metrics-brief.md before designing the remaining metric
work. This records the current native sources, not a completed new dashboard.

| Evidence | Current source and meaning | Boundary to retain |
| --- | --- | --- |
| Per-update loss | training/loop.py train_gpt reports run.step.loss from training_step, one actual B by T batch. | Training-mode dropout can be active. It is not the separate evaluation loss. |
| Learning rate | run.step.lr is lr_at for that actual step before AdamW. | Do not substitute the configured peak rate for the scheduled value. |
| Gradient norm | run.step.grad_norm, returned by update_weights/clip_gradients. | Combined norm before clipping; not a weight-change magnitude. |
| Throughput | run.step.tokens_per_s = batch_size * block_size / seconds. Timing begins before batch extraction and ends after training_step. | Excludes the subsequent evaluation/save work. It is not end-to-end run throughput. Check accelerator synchronisation before new hardware claims. |
| Epochs | epoch and epochs_done only when EpochOrder is active. | Random-window sampling is not a recorded sequence of epochs. |
| Evaluation | run.eval.train_loss and val_loss from estimate_loss with a separate fixed evaluation seed. | Both are eval-mode checks; only validation is held back from updates. Preserve ordinary versus guided lesson evaluation recipes. |
| Initial evaluation | Guided lesson writes a stored initial measurement; ordinary fresh save policy stores weights but does not generally measure initial loss. | No fabricated step-zero loss. |
| Storage of metrics | RunStore.append_metric writes metrics.jsonl; read_metrics reads it. Continue/rewind drops later history. | Present the current retained branch, not total work over all discarded attempts. |
| Browser live rows | runs/metrics.ts merges rows by step and removes subsequent rows on rewind; handles events arriving during a fetch. | Reuse this consistency machinery; do not add duplicate append-only state. |
| Hardware | hardware.py HardwareSampler writes run.hardware with step, session, elapsed_s and wall timestamp t. | Session elapsed restarts on a continuation; nearest step is not synchronous attribution to one update. |
| CPU utilisation | process CPU percentage divided by logical core count. | Machine-wide scale for this process; unavailable before sufficient sampling interval. |
| RAM | rss_bytes is lab process RSS; system_free_bytes/system_total_bytes describe the whole machine. | Process RSS includes server/inspection as well as training. It is not weight payload alone or all separate child processes. |
| GPU | CUDA allocated/reserved memory and optional nvidia-smi utilisation/temperature; MPS allocated/driver/recommended memory probes. | CUDA reserved includes allocations; Apple counters can overlap. Missing probe is not zero. No invented Apple GPU utilisation. |
| Disk | disk_free_bytes for the probed disk; run_bytes periodically measured. | Actual measured file size differs from tensor payload and pre-save estimates. |
| Phase timing | training/timing.py PhaseTiming, opt-in, records non-overlapping phase seconds, elapsed, session/start/end steps/read mode/logical bytes. | Explicit device synchronisation adds cost; intervals are not per-step invented observations. Logical requested bytes are not physical disk IO. |

## Safe first additions

Correlate the exact selected checkpoint with actual recorded step coordinates.
No shifting a neighbouring measurement onto a selected save. A summary can state
its actual measured step and whether it precedes/follows the selected checkpoint.
Ordinary step-zero blank measurements need a clear explanation and guide link.

GPT perplexity can be derived as exp(mean cross-entropy in nats per token),
with original loss/scope shown and non-finite overflow unavailable. Do not derive
it for the encoder's contrastive objective. The same tokeniser/input scope is
needed for meaningful comparisons. The existing lossVerdict uses a 0.1 rise from
best and a 0.15 train/validation gap; improve its weak single-point inference
with explicit measured window/scope and thresholds, or use purely descriptive
wording. Neither alone establishes overfitting or factual performance.

Historical tokens processed are not directly stored in each current run.step
row. Do not invent lifetime totals from step * current B * current T across
changed or discarded history. A new explicit writer field can measure actual
positions for future rows; old derived values require documented unchanged
configuration and complete retained-history evidence, otherwise unavailable.
ETA must disclose recent measured window, remaining updates and exclusion of
evaluation/save time if only step throughput is used. Paused/queued/stalled
work gets no active countdown.

Full live update magnitude still needs its explicit opt-in design, bounded
retained-before memory, tied-parameter accounting, supported device policy and
measured overhead. No default tensor clones or inferred gradient-as-update
values. Pure retained-set/checkpoint differences answer a different question.

Public active-work summaries currently describe training/queue/tasks, while
debugger/projection/frequency jobs also have occupied lifetimes. Include these
when designing a truthful busy indicator, so deployment/exit guards can avoid
interrupting explicit inspection work. Status should expose only state/counts,
not private tokens, paths or job capabilities. This is still unimplemented.
