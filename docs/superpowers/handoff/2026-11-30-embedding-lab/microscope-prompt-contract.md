# Follow an actual prediction
## Proposed contract for lab-g3c.10

This is a read-only design based on the prompt brief, plan task 10 and future
task 13, the reviewed exact-reader/workspace reports, and the native GPT,
sampling and Chat paths. It proposes an incremental CPU inference inspector
in Model microscope. No product, Chat, training or projection file was edited.

## Existing code and the seams

- `model/gpt.py` is the authority for embedding, attention, optional masking,
  every active block and output scores. `GPT.forward` currently always computes
  all heads at each layer and logits at all input positions. Its optional
  `Capture` retains **every** layer's full attention and residual tensors
  regardless of which extras the caller eventually takes. `_keep` detaches
  them and moves to CPU. On CPU it can retain the larger original storage.
  `GPTAdapter.forward` in `kinds/gpt_kind.py` invokes that broad capture when
  any extra is wanted. The Explore service accepts a latest-step fallback,
  crops a long prompt and rounds data. It remains a UI reference.
- Native `CausalSelfAttention.forward` returns the real post-mask softmax
  pattern alongside projection output and key/value. Its attention dropout
  runs after that softmax and is inactive in eval. `Block.forward` returns
  the actual block output. Where an MLP exists, `mlp.fc` outputs pre-GELU and
  the input of `mlp.proj` is post-GELU. The existing `_Recorder` hooks in
  `gpt_kind.py` detach entire module inputs/outputs and remove the hooks in
  a scoped context. Its MLP read calls an additional forward for each
  requested whole trace. The microscope should select a slice during the
  native forward and reuse that forward across the evidence requested.
- `inspect/trace.py` is useful readable teaching text and shape precedent.
  It performs its own walk through the computation, including building
  attention scores, masks and MLP steps. The pinned inspector will read
  the actual native forward. Leave the legacy walkthrough available with
  its existing semantics.
- `checkpoint._observe_selected` provides shared nonblocking admission,
  privacy checks, A/B selection, approved descriptor opens, and final both-source
  revalidation. `_checked_archive` recognises the native container, binds
  manifest, frozen tokeniser, exact revision and a meta-built model schema,
  and provides the same validated bytes to the CPU weights-only decode.
  The existing public observation exposes immutable bounded facts. Extend
  it via one internal evaluator entry point. Keep `Observation`, the
  default decoder, and the mutable registry/cache interfaces intact.
- `tokenisers/prompt.prompt_ids` already implements the one-of text/IDs
  contract. Char and BPE native tokenisers and their checked frozen bytes
  supply the actual input IDs and labels. Arbitrary BPE IDs can decode to
  replacement characters or canonical text which encodes to other IDs.
- `model/sampling.py` owns logits adjustment, stable client-facing
  candidate order, the private seeded generator, exact sampled index and
  the real sliding window. `chat/routes.py` observes the same legacy native
  generation path and normally sends rounded candidates. Opted-in Chat
  retains actual sample-interval evidence. Do not use that rounded stream
  as a raw-logits export.

### Proposed internal reader interface

`with prompt_admission() as observe: observe(data_dir, exact_sources, prepare, evaluate, *, check_stop)`.

Implement this with the existing admission and selection primitives in
`inspect/checkpoint.py`. `prepare(manifest, checked_tokeniser)` validates size,
input, identity, comparison and requested scopes before native tensor decode,
then returns a small immutable calculation plan. The reader owns the
validated `weights` dictionary, its meta schema and construction of the
temporary eval model. Its trusted `evaluate` runs a fixed, internal
`inspect/model_prompt_forward.py` operation on that private model. The
route receives only immutable Python result objects. Public callers
never receive a model, adapter, live hook, token store or raw weight reference.

Extract the existing CPU FP32/keys/shape validation into a private shared
helper if useful. Confirm the 32 MiB feature archive cap against both
descriptor sizes before the first payload read. Then open/decode one
arm at a time. For B, verify the exact manifest and compatible fingerprint
before B materialisation. A completed A measurement stays private and is
discarded on any B failure. Keep bounded final assembly within the read
lease, then recheck both sources and stop before returning the response. If
needed, add an internal finalisation callback before `_observe_selected`'s
existing final recheck. Its ordinary callers retain the existing default. Use the same reviewed
mapping for public source errors to keep paths, location labels and private
filenames out of errors. Run metadata retains the inherited shared-reader
policy tracked in lab-fg3.

The validated meta GPT can be materialised via
`load_state_dict(weights, strict=True, assign=True)` followed by restoring
`head.weight = tok_emb.weight` for tied builds. Do not construct a default
CPU GPT and initialise random weights just to overwrite them. No arbitrary
modules or native object deserialization beyond the approved reader.
Use `requires_grad_(False).eval()` and `torch.inference_mode()`. Release the
archive and decode envelopes before forwarding. Release the model before B
or response serialization even on failure. For any capture fragment, copy or
convert **after** selecting it, so no small tensor retains a larger native
storage.

I tested the materialisation premise in a disposable Python process with the
installed Torch and native one-layer GPT. Assigning known CPU weights to its
meta equivalent left the global CPU RNG unchanged and produced bitwise equal
eval logits in both tied and untied builds. `assign=True` alone **broke
parameter object identity** for the tied table. Explicit re-tying restored
the tie; it left the untied table independent. Treat this as seam feasibility,
with real saved-checkpoint and interleaving tests still required.

## API

Propose strict, versioned POSTs under `/api/model-prompt`. Each request carries
`primary` and optionally `comparison`, using the existing flattened exact
source envelope with required `run_id`, `step`, `expected_revision` and explicit
`confirm_private`. Use the existing run-ID and revision validation. Require
exact affirmative consent independently for each private source. The routes
refuse an implicit latest step, a partial source envelope or a duplicate A/B
source. Authorise and no-store every path including validation and errors.
No prompts, IDs, choices or raw values in URLs, logs, browser persistence or
disk caches.

Common input and scope:
```text
input =
  { kind: "text", text }
  | { kind: "ids", ids, tokeniser_sha256, supplied_window? }
supplied_window = { first, total }  # zero-based absolute stream bounds
window_policy = "require_fit" | "take_suffix"
position = null | integer          # null selects last; otherwise retained-local
```

`require_fit` is default. Text uses A's checked frozen tokeniser once. For
`ids`, validate the frozen hash and each strict integer against A's actual
vocabulary. Use those IDs verbatim. For a deliberate `take_suffix` observation,
crop to the maximum retained context permitted by this feature and both
compatible saves. Echo original count, dropped count, retained range, local
position and its absolute position. Position numbering for the model is local
to the window. A supplied window is metadata about IDs already retained
elsewhere. Verify its arithmetic and context size. Use `require_fit` and the
full already retained window for exact Chat reconstruction. Provide a clear
unavailable state if that actual window is outside inspector limits. Calling a
shorter suffix a new experiment is fine when explicitly chosen.

`POST /api/model-prompt/observe` takes a discriminated `view`:
```text
{kind:"prediction"}
{kind:"attention", layer, head}
{kind:"activations", layer, feature_start?, feature_count?}
```
Require fitting position/layer/head/window against the actual manifest ahead
of model allocation. The result contains:
- schema version, exact manifest identity for each returned arm (run, step,
  revision, format, CPU-evaluation build and frozen tokeniser ID/type/hash);
- input kind, exact retained IDs, local and absolute offsets, selected
  position and checked token labels. Reuse actual native piece labels,
  preserve raw partial UTF-8 bytes as bounded hex where useful, label unknown
  and partial pieces honestly. Return no redundant echo of the submitted
  original text. Contrasting renderings remain explicit.
- CPU FP32 evaluation evidence, recorded build and saved dropout setting
  separately from eval dropout inactive, no cache, actual native scope and
  discriminator-specific data. Both arms are present for an admitted pair.
  Inspection does not produce a chosen output.

A/B comparison uses identical input IDs and position. Require equal native
dimensions (including context, layer/head counts, width, vocab) and effective
build switches (mask, positions, residual, layer norm, MLP and tying) for the
first release. Saved dropout rates may differ since both arms run eval. Match
tokeniser type and frozen raw SHA-256. Different catalogue IDs with the
same validated frozen bytes are a shared ID space. Reject incompatible or
unavailable B instead of falling back to A. Changing the exact selection
requires an explicit new calculation. Different model dimensions may
eventually warrant a separately designed comparison.

### Attention

Record the selected layer/head's one full bounded `[T,T]` native softmax
pattern by selecting the return from `block.attn` inside one model forward.
Report coordinates, selected row, mask mode and visible positions/counts.
The no-cache causal mask satisfies key ≤ query in the native function.
A disabled mask is explicitly absent and all T positions are visible.
Use full matrix probabilities as unrounded raw attention weight values,
row sums as a derived check. Masked cells use a distinct visual treatment,
and their raw native softmax values are available in the numeric table.
Finite zero probabilities on a visible key can also occur by underflow.

Matrix, selected query and connection view use the same returned numeric
array. A shared [0,1] colour scale and reported shape make A/B visual
comparisons honest. Use existing Heatmap keyboard navigation, linked
query/key focus and bounded TableScroll for exact cells. For the connection
diagram show up to 12 nonzero strongest keys with shared width/opacity
meaning and a stable probability-then-key-index order. Return/display the
omitted visible count and mass from the same row; absent edges remain
available in the complete bounded table. Use one inspectable stable
focus order for both views rather than two disconnected keyboard systems.
The connection view depicts a mixing weight, and says where to learn about
separate interventions. A no-mask earlier-position score can depend on
later prompt positions and must be labelled accordingly.

Here raw weight means the exact native **post-softmax value used for mixing in
eval**. If review requires actual pre-softmax QK scores too, the existing
attention module's public return cannot provide them. Add an opt-in recorder
at the native score site immediately before masking. Capture one quantity per
explicit request/arm so the matrix budget still holds. Do not run a second
attention implementation or represent masked negative infinity as a JSON
number. The connection diagram remains tied to the actual mixing weights.

### Activations and selected-token path

Use model-local selected hooks, borrowing the scoped hook cleanup idiom
from `_Recorder`. The hook on the embeddings and the embedding dropout
site measures actual chosen rows and initial block input. Block returns
provide one vector at the selected position for each active layer. A hook
on the actual final norm gives the input/output preceding projection.
For one selected layer, record `ln_1` input/output when it is a LayerNorm,
and the corresponding `ln_2` values only when that layer uses the MLP and
normalisation. Expose MLP selected feature cells both before GELU from
`fc` output and after GELU from `proj` input. Select these slices at hook
time. A norm changed to Identity and a dormant `ln_2` have no learned norm
output in this calculation. Use explicit absence for disabled operations,
along with actual replacement vs addition semantics for the stream.

Every array identifies site, position, precision, total shape, shown
feature offset/count and raw finite values. A compact signed heatmap and
exact numeric disclosure use those same values. The histogram shows
a full captured row or a labelled selected window. If histogram and stats
cover the entire MLP vector while the raw page is sliced, record that scope
separately and count each bin with a reproducible boundary rule shared with
the tensor statistics. Binned distributions must use matched edges for
an A/B overlay, or display separately labelled ranges. Use existing
Histogram/Heatmap/TableScroll and tokens. Before/after here are
intermediate operations within **one inference**, so neither is a
parameter update.

### Predictions and explicit generation

The ordinary prediction row is the actual `logits[0,position,:]` from
GPT.forward. Use FP32 `softmax` over **all V** logits. Return two unrounded
ID-indexed arrays of length V. Top visual candidates and their labels can
use `sampling.candidates`. Order by probability, then raw logit
descending, then ID ascending. For a pair, use the union of up to 12 IDs
from each arm's top list, sorted deterministically by max(A,B) probability,
then max(A,B) logit and ID. Show the measured A and B probability for
each candidate. Sum the original undisplayed probabilities per arm in
64-bit accumulation to report omitted mass. The top portion plus omitted
mass should agree with that arm's whole native row sum.
Do not invent a uniform distribution for step 0.

`POST /api/model-prompt/generate` is a separate explicit action on one
exact save at the last retained position. Uses the exact accumulated IDs.
Options are `{mode:"greedy", steps}` or
`{mode:"sample", steps, seed, temperature, top_k}`. Propose a bounded
decimal seed string, checked against Chat's 0..2⁶³−1 range before converting
to native int. Use explicit temperature ≥ native GREEDY_BELOW for a
seeded draw and `top_k` null or 1..V. Greedy uses native adjustment at
temperature zero, with no top-k, giving the first maximal logit index.
The existing generator still consumes a point on the private one-hot
distribution internally. Its outcome is independent of seed. Native top-k
selection has its own boundary-tie behaviour. The deterministic visual
tie rule does not change that operation or mean every adjusted zero was
excluded. Report the actual adjusted values.

Reuse `sampling.generate(..., use_cache=False, record_draw=True)` on the
disposable local eval model. Add an internal optional per-step observer
to its native loop if needed to receive the actual retained window,
full current logits and actual adjusted vector produced for the choice.
It should be a no-op for all existing callers. Whole-vocabulary base
probabilities use those logits, and chosen ID/probability/interval are from
the native draw. The returned step echoes pre-choice window bounds/IDs,
sampling settings, raw and adjusted distributions, emitted piece, and
exact chosen-ID evidence. When context rolls, the next step uses the real
model context rules and a fresh uncached forward, with exact dropped positions.
A new explicit action may start another seed stream from the accumulated
IDs. Do not call that continuation of the original RNG history. The
initial pair prediction does not start a generation or imply B generated.

## Proposed bounds and lifecycle

| Boundary | Initial proposal |
| --- | --- |
| Request | 32 KiB of streamed JSON before parsing. Text at most 4,096 UTF-8 bytes before native encoding. At most 1,024 supplied int IDs before window selection. Fixed fields only. |
| Saved bytes | At most 32 MiB per source archive, inspected serially. Foundation metadata/ZIP/tokeniser validation remains. At most 2,097,152 unique FP32 parameters (8 MiB). |
| Native computation | B=1, retained T≤128, width C≤192, up to 6 layers/8 heads, V≤2,048. A saved context can be larger, but changing to an inspector suffix is explicit. Preserve Tiny and Small configurations inside the parameter/file budgets. |
| Output | One attention plane per arm, T²≤16,384 cells. One selected token through all blocks and up to 128 selected features per MLP site/page. One full V row each of logits and probabilities per arm. At most 20 token labels per generation step, at most 24 shared prediction bars. |
| Generation | At most 8 explicit new IDs and one save. A proposed forward at index i reads min(T + i, native context) positions. Refuse the action before calculation if any of its requested forwards would read more than 128. Never resume by silently imposing an artificial shorter model context. |
| Work | Estimate each forward as L×((4+8×MLP)×T×C² + 2×T²×C) + T×C×V multiply-adds. Admit at most 600M across the request's one or two arms or all proposed generation forwards. Check before each arm and before expensive work. |
| Serialization | Accept only finite native arrays or typed unavailable causes. Enforce an encoded budget of 1 MiB for observation and 2 MiB for generation before publication. No full-vocabulary piece dictionary in each row; arrays indexed by ID. |
| Parallelism | One process-wide shared saved-reader slot claimed before thread-pool dispatch. A/B loaded serially. No second queue, per-process thread setting changes, model cache or job-record cache in the first slice. |

The rectangular worst-shape upper estimate for one forward is 427,819,008
multiply-adds before the stricter parameter/work caps. Native values are still
larger than output. QKV transient storage is 3TC and a full per-block
attention scores/pattern plane is HT² (up to 131,072 floats per plane).
Allow multiple native temporary planes, MLP intermediates and a complete
T×V logits array. A conservative scratch planning estimate
`6HT² + 32TC + TV` is 1,835,008 FP32 cells at rectangular maxima, before
allocators, model weights, decoder duplicate archives and native library
workspace. It is neither a measured peak nor a hard process limit.
Full input-sized head scoring remains part of native GPT execution.
Selective hooks principally avoid retaining all-layer intermediates.

One full BPE chunk's encoder repeatedly scans remaining pairs. Bounding
UTF-8 bytes before tokenisation bounds that work even if a contribution
ultimately has few tokens. A checked frozen BPE piece is also bounded by the
shared parser. Validate output size after typed assembly rather than
using any raw user-sized dimensions for allocation.

Propose a request-owned `threading.Event` and monotonic deadline, initially
15 seconds. After bounded request receipt, watch ASGI disconnect while a
threadpool worker owns the single lease. Use cancellation/deadline checks
before allocation/decode and between native blocks, between receipt/serialization
boundaries and every generation step. Bind lightweight pre/post hooks
only on the temporary model. A native kernel or OS read is not interruptible
by the event. Keep the slot until the worker settles, discard cancelled output,
and measure real max parsing/forward/cleanup time and memory before release.
Reset uses the existing active-route gate. No reuse of private results by a
server or cross-tab cache. If bounded cooperative cancellation still leaves
too long a resource lease for measured admitted models, escalate to an isolated
CPU child and deadline under a separately agreed seam. Do not add a second
worker architecture in the first patch on assumption alone.

Browser requests start only from an explicit submit or a deliberate
choice to calculate another view/window. Query-row navigation within an
already returned matrix, exact-table disclosure and graph focus are local.
Attach tab state only to the exact pair, prompt IDs, current scope and
privacy/access lifecycle. Abort and discard pending old work on edits,
selection, consent/access changes or unmount. Keep submitted text/IDs and
evidence in mounted tab memory. Clear on unmount or access loss and expire
after 15 minutes as a provisional bound. Reopening a saved step requires
the existing explicit reopen flow for stale revisions. No new activity due
to a view link, help panel or a slider tick on its own.

## Exact Chat compatibility boundary

`chat/inspector.py::revision` is already the same revision function used by
the exact reader, derived from the actual loaded file version and tokeniser
JSON. The current `ChatPointLink` uses a random opaque reference and a
single tab-memory `chatPoint` slot. It takes `decisionWindow` from original
prompt IDs and preceding emitted IDs, before the selected emitted token.
The exact first position is
`max(0, promptIds.length + choiceIndex - context.window)`. Use this range and
the exact pre-choice IDs directly, rather than the decoded prompt or
`idsUpTo` which includes the selected emitted token.

Task 13 can extend the trusted modern Chat generation receipt with the
frozen tokeniser hash from the validated saved bytes (GPT loader already
reads them) and the per-step effective cache/window facts. The existing
receipt includes requested generation settings, revision and chosen-step
fields. Per-step actual `cache_used`, computed/reused positions, candidate
and sample-interval evidence are stronger than the request's `use_cache`
flag, especially at rollover and without causal masking. Existing recorded
choice evidence can stay under the conversation's consent even when the
source can no longer be opened. Reconstruction obeys the exact reader's
fresh authority, scope and revision on every request. If a legacy reply has
no suitable revision, retained IDs or matching frozen tokeniser evidence,
retain the historical display and mark reconstruction unavailable. A future
bridge can separately consider deriving the hash from a manifest pinned to
the identical revision when that archived source has proven frozen inputs.

The first prompt feature has no need to modify Chat, its saved generation
format, Explore handoff or the training debugger. Plan a task-13 opaque
in-memory handoff with exact source and a recorded generation receipt held
separately from this API's evaluation evidence. Display Chat's **recorded**
choice and effective settings beside separately labelled CPU **recalculated**
forward data. Native cached operation order, original device and numerical
precision can differ. A user-requested second save is a counterfactual
using the same retained IDs, not a revision of the original reply.

## Staged implementation and verification

1. **Verified prompt and initial readout.** Own new
   `inspect/model_prompt_{routes,types,forward}.py`, a scoped evaluator seam
   in `inspect/checkpoint.py`, register the route in `app.py` and add a lazy
   prompt tab under the verified Microscope provider once shared ownership is
   released. Reuse route request-size/error plumbing through a configurable
   body limit with the old default retained. A usable first view shows actual
   prompt pieces and a selected prediction with its true full-normalised
   values disclosed. Test exact primary and pair sources, private refusals
   before decode, changed/deleted/replaced B, invalid/coercible IDs, request,
   work, output and lifecycle caps, source replacement during native forward,
   reset/cancellation/next request, and after-release references. Capture
   one real initial full and later snapshot/full CPU authored fixture. Open
   each file directly in an independent CPU reference, set eval and compare
   full logits/softmax plus unchanged RNG and cached/live model state.
2. **Attention matrix and links.** Add the native selected hook and
   accessible two-view UI. Compare captured probability cells, masks,
   full-row sums, omitted mass and connection order to reference native hooks
   on real causal and unmasked builds, heads/layers and both saved states.
   Prove a single native forward per arm. Wire keyboard focus, actual token
   identity, selected query, first/last positions, shared A/B colours and
   alternate exact table.
3. **Activations and layer trace.** Add bounded hooks for actual selected
   intermediates and framework output. Test deliberately switched-off
   positions/norm/residual/MLP/tying, absence semantics, raw BPE labels, one
   native forward, correct pre/post-GELU values and whole-vs-window sizes.
   Compare distributions to independent values/histogram counts, and show
   known stable feature coordinates on narrow/mobile views.
4. **Prediction detail and generation.** Add full A/B candidate tables,
   omitted mass and explicit native generation options. Own only the narrow
   observer seam in `sampling.py` after approval, plus new prompt files.
   Compare outputs and each chosen interval to native generator results from
   independent seeded fixtures, including a real top-k tie, greedy, context
   rollover, noncanonical BPE IDs and zero-use-of-global-RNG. One authored BPE fixture
   should learn an é merge and submit the two original UTF-8 byte IDs, then
   separately a partial byte. The same decoded display may encode to another
   sequence. The existing generation and Chat suites must still pass. Cover non-finite handling,
   rollback at deadline and probability absence. Prove in an authored
   browser at 1440 and 390px in both themes that local readouts agree across
   matrix/table/graph, exact checkpoint switching clears old input evidence,
   explicit generation emits the measured token and no implicit action runs.
   Record measured wall time, process peak RSS and exact fixture/config/code
   scope; these are observations and not hardware parity or performance claims.

Each slice gets its own narrow source list, numerical tests and usable entry
point before root's independent review. Root owns guides, glossary, release and
manual proof of reproducing the exact request on the local server.

## Rulings requested before shared implementation

- Confirm the cooperative thread/deadline design as the first path, subject to
  measured admissible runtime and lock/lease behaviour. Use a child only if
  that evidence or cancellation requirements dictate it.
- Confirm the proposed Tiny/Small caps, strict dimension/build A/B compatibility,
  two-level response limits, and CPU eval reconstruction even when the saved
  weights originated on an accelerator. This is not a reproduction of
  accelerator arithmetic.
- Treat the main raw attention view as unrounded mixing weights. Approve the
  extra native pre-mask score seam only if the review interprets the brief as
  requiring a second quantity.
- Confirm no implicit rolling crop at the feature cap, one-source explicit
  generation and no old Chat replay claims without sufficient recorded evidence.
  Task 13 owns the later handoff and legacy compatibility choice.
- Release `checkpoint.py`, any shared route plumbing, the microscope shell,
  app registration and optional `sampling.py` augmentation after other slices’
  reviewed integrations. Keep GPT model source unchanged for the core if
  temporary scope-selected hooks suffice.

## Root rulings and current ownership

The proposed bounds, CPU eval reconstruction, strict A/B build compatibility,
explicit crop policy and one-source explicit generation are approved for
implementation and measurement. Post-softmax attention weights fulfil the raw
attention requirement; no extra native score recorder is required. The
cooperative worker must retain its admission until it settles and pass measured
latency, disconnect/reset and concurrent-live-training RNG isolation checks.
If those checks show unsuitable blocking, use a separately reviewed child
process seam before release. Do not claim hardware-parity arithmetic.

Start with new-only evaluator/types/tests and standalone UI. Projection owns
checkpoint.py; frequency counting owns app/reset/shared microscope shell.
The optional sampling observer and all shared registration require a later
explicit handover. Root owns manual guide, glossary and README.
