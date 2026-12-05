# Queue proof constructor-observer correction

The previous execution exited1 before TrainingWorker, services or Start: it
looked for construct_owned on gpt2_training, but the actual _segment method
imports that function locally from gpt2_assets. The failed intent and original
helper remain unchanged. Independent audit found no new operation and all993
files in the preceding receipt snapshot unchanged.

This separate v2 selects the real gpt2_assets module at preflight, before any
proof intent or application mutation, and installs/restores the same fail-fast
counter there. No product code changes. All real queue, owned-input replacement,
validator observations, source pins and successor custody checks are unchanged.

SHA256: f3f9c78129ab16824a8ac0681f90b37c7b4d8d5ec93a4158689f526d83f8e79b.
The small exact delta is fix.patch. The added regression invokes the actual
Gpt2Training._segment only through its local imports, then stops at its first
recheck before storage/scheduler/runtime/model work. It observes that the actual
local imported constructor is the counter's sentinel. A second case checks
missing constructor refusal at preflight. Existing17 pure checks plus these2
passed19 in0.20s; the added pair separately passed2 in0.84s.

No v2 queue execution, server, native/model job or owner-data action performed.
Requires independent review and the root's serial lane before execution.
