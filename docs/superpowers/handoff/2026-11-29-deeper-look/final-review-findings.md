# Whole-branch review — 9a0c04d

Independent reviewer: most-capable available model, xhigh reasoning. Package:
`/private/tmp/outpost-deeper-look-whole-branch.diff`, merge base
`f81eca0c830117baf2d169dd4688f445a8f5f110`, 190 commits through
`9a0c04d68abb3f65a86f7bad2539bb9990b85890`.
Verdict: changes required; no Critical finding. Complete actionable list below.
One combined fix wave and one scoped rereview follow.

## Important findings

1. **.28.82 — Required run references.** `training/runs.py:runs_using` checks
   present values only. A damaged GPT config missing `dataset_id` or
   `tokeniser_id` allows deletion despite `trained_on` naming the item. Refuse
   with a structured conflict when a required reference is missing or published
   identities disagree. Preserve custom kinds genuinely omitting lab references.
2. **.28.75 — Completion body bounds.** `openai/routes.py:OpenAIRoute` lets
   FastAPI buffer all enabled completion bodies before validation. Apply the
   same pre-parse byte limit to `/v1/chat/completions` and the Settings alias,
   including chunked bodies without declared length. Return OpenAI-shaped 413;
   preserve authentication and API-off precedence. Explain the resource bound.
3. **.28.74 — Abandoned queued preparation.** `training/worker.py` calls
   `prepare_inputs` without cancellation. Loss of that particular claim,
   stopping/requeueing and shutdown must cancel both split waits promptly.
   Preserve another live waiter using the same encoder.
4. **.28.83 — Actual cache race.** `InferenceView.tsx` labels the first lap
   Cache on even though unmasked GPT forces every request uncached. A real
   three-step probe reported cache_used=false and zero reuse throughout. No
   cache-versus-no-cache verdict may be reported for two uncached runs. With
   positions disabled, do not blame recomputation on changed position embeddings.
   Actual retained first-block keys/values were identical after shifting in that
   probe. Reflect configuration and observed reuse; retain measured counts.
5. **.28.84 — Neuron worker startup.** `inspect/neurons.py` publishes `_current`
   before `Thread.start`. Injected failure strands building state/retry and makes
   shutdown join an unstarted thread. Roll back reservation, give a recoverable
   error, and prove successful retry plus clean shutdown.
6. **.28.85 — Finite neuron storage.** Finite float32 GELU outputs of 70000
   overflow float16 passage rows; detail restores only the peak and returns
   `[70000, inf, inf, inf]`, failing strict JSON. Preserve finite values with
   accurately described representation, or reject with explanatory range error
   before index publication. Previously saved affected rows need a readable
   recovery path too. Never silently clamp or invent values.
7. **.28.72 — Neuron projection meaning/sign.** With final normalisation on,
   `neuron_effect` centres the output column, applies its learned scale, projects
   to token scores and holds the positive divisor at one. With it off it projects
   the raw column. Earlier blocks without residuals have no direct additive path
   to output. Describe the simplified readout, not an actual downstream effect.
   Four-token vocabulary probe put the same four tokens in both raises/lowers,
   with negatives under raises and positives under lowers. Use signed filtering
   and empty states, or accurately label highest/lowest signed projections. Align
   runnable snippet, captions and guide/help with actual arithmetic.

## Actionable minor findings

8. **.28.73 and .86 — Publisher/failure lifetimes.** `datasets/encoded.py`
   retains the closing app's EventBus. Release only that app's registration,
   preserving a replacement app using the same data path. The separate neuron
   failure map also retains errors for removed/replaced checkpoints and can
   label fresh weights at the same step with an obsolete failure. Retire or scope
   errors to checkpoint identity and lifespan.
9. **.28.87 — Remaining conditional explanations.** Embeddings help always
   says output projection shares the token table; Walkthrough help always says
   mask hides later tokens, MLP normalises/adds and final output normalises;
   Layers introduction says every stage adds. GPT source excerpt claims exact
   unit spread and loss of all order information without positions. Surprise
   refusal promises near-zero loss for all unmasked checkpoints before learning
   to copy. Qualify against actual switches, sqrt(variance+epsilon), causal-mask
   order information and observed loss. Never-firing neuron means activation was
   never above zero (includes equality), not always negative. Locations:
   `web/src/content/explain/explore.ts`, `features/explore/Panel.tsx`,
   `server/modellab/model/gpt.py`, `kinds/gpt_kind.py`, `Neurons.tsx`.
10. **.28.88 — Joined bias names.** `SwitchOff.tsx` capitalises later Layer
    names mid-sentence. Preserve standalone labels and the first capital;
    lowercase subsequent names in the sentence.
11. **.28.89 — Dangling downloads root regression.** A real dangling records
    root returned downloads 503, system 200, target still absent. Protect this
    current behaviour with its exact filesystem regression in test_downloads;
    the existing test injects a PermissionError instead.

## Boundaries

All findings above enter the single fix wave; none is waived. The existing
Task28 gates and independent domain reviews support the core learning flow.
The subsequent real OpenAI SDK3.60.0 check supports only the methods listed in
`task-28-client-verification-report.md`. Actual Ollama, CUDA, Windows, physical
phone/NAS and larger-model peak memory remain unverified.

Owner decision .28.25 remains pending. Functional review does not authorise
ISC/Unlicense exceptions to the pasted dependency allowlist. Later programme
projects and the untracked Outpost connection design are outside this wave.
