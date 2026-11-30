# Phase 4B scratch model and arithmetic

The arithmetic-only task may start after the reviewed Phase 4A backend; the
controller has recorded that it does not depend on the unfinished Prepare UI.
Integration waits for the complete Phase 4A gates. Build the one-block teaching encoder and its
training calculations in `server/modellab/model/encoder.py` and
`server/modellab/training/embedding.py` with focused numerical tests. The
integration brief owns dispatch, checkpoint storage, Lab and HTTP.
Use PyTorch tensors and elementary layers, with handwritten attention,
pooling and loss. No packaged Transformer, model download or generation.

## Model, vocabulary and masked trace

1. Use `EncoderConfig` with one pre-norm bidirectional block, two heads, width
   32, 64 content token slots, learned token and position tables, Q/K/V
   projections, attention output projection, residuals, a GELU MLP of width
   128 and a final layer norm. Train and evaluate the same weights for queries
   and passages. No causal/prediction head or next-token logits. Keep FP32 CPU
   throughout Phase 4B. Store the config and architecture version.
2. Fit the existing character tokeniser deterministically on prepared **train
   families** before any validation or final text is encoded. Use original
   texts of train passages and selected `train_example` questions, in
   canonical ID order. Fit from the whole text before taking encoder prefixes.
   Save their fit-source IDs, rule/version and digest. The char tokeniser's
   unknown is ID 0. A small encoder-only tokeniser wrapper keeps those IDs,
   reserves PAD as the next ID, and advertises the full size including PAD.
   Cap at 8,192 IDs total (≤8,190 learned characters). Refuse an oversize
   vocabulary with a corpus-specific hint rather than silently remap. PAD
   displays as a labelled padding marker, never occurs in normal text encoding,
   and is distinct from U+FFFD if that character was learned. Store wrapper
   version, canonical character table, pad/unknown IDs and hash. Check widths,
   types, sorted unique Unicode scalar characters and both reserved IDs on
   load before allocating. Existing GPT tokenisers and catalogue stay intact.
3. Encode content using the first 64 character IDs. Right-pad internally with
   explicit boolean mask and int64 IDs. No BOS, EOS or pooling marker. The
   result retains original count, kept IDs/texts, unknown positions and omitted
   suffix count. Report actual clipping for queries/passages in train and
   evaluation evidence. A relevance label describes the full judged passage.
   The model only sees the retained prefix. Long-input quality remains an
   observable teaching limitation. Empty text has no valid token; whitespace
   and unknown characters are valid content and are counted in the mean.
4. Compute scaled dot-product attention `QKᵀ / sqrt(16)` across **both**
   directions. Mask padding keys and zero padding query rows. For an all-empty
   sequence handle its attention rows before softmax, with no softmax over an
   all-minus-infinity row. Explicitly zero padded hidden rows after residual
   and layer-norm stages. Sum and divide by the count of actual mask entries.
   L2-normalise nonzero means; choose a documented tiny epsilon (`1e-12`) and
   return an exact zero vector and `valid:false` for empty or near-zero-norm
   rows. Preserve the measured finite pre-normalisation norm. Do not rank an invalid vector or fabricate cosine. Nonfinite model
   values are a structured unreadable error, not a valid zero vector. Training
   refuses an invalid query/candidate vector and saves its previous step.
5. A bounded opt-in trace returns retained IDs/mask, token and position
   embeddings, block input/output, two actual attention heads or the selected
   head/row, masked final hidden rows, per-coordinate sum, contributing count,
   mean, pre-normalisation norm, and vector. Shapes are explicit. Detach returned
   arrays to CPU. Comparing input alone with its padded copy runs the actual
   model in evaluation mode on both; the trace reports the measured difference
   and uses a stated numeric tolerance, not a constructed equality. A selected
   query/passage coordinate contribution is their product; full-space dot
   product of unit vectors is cosine. Sort scored passage IDs by descending
   finite cosine then ascending stable ID. Preserve exact ties. Zero/empty
   rows carry a reason and no numeric rank.

## One trainable update

- Prepare input from immutable Phase 4A `PairBundle`. Only `use=train_example`
  in the train split enters the sampler. For each query take **all** eligible
  positive IDs and all eligible explicit grade-0 negative IDs from
  `eligible_candidates`. Neither an unrelated query's candidate nor missing
  grade is automatically a negative. Deduplicate the candidate columns by
  passage ID. For a batch, sort the union of the per-query candidate IDs; encode
  each distinct passage once. Build independent `positive_mask[B,C]` and
  `allowed_mask[B,C]` (positive ∪ reviewed negatives). These masks follow
  canonical IDs and need not match across queries. Use every allowed candidate
  for each sampled query, with no extra mining or top-k filtering.
- Compute each query's length-32 vector, reuse the same encoder for passages,
  and compute cosine matrix `S[B,C]`. Let `Z=S/temperature`. Loss per query is
  `logsumexp(Z[allowed]) - logsumexp(Z[positive])`; backpropagate the mean.
  Require each row to have a positive and a usable negative, validate masks
  before softmax, and keep excluded cells masked, not zero logit. For teaching
  return actual probabilities over the allowed row, the sum on its positive
  cells, individual loss and the batch mean. Contrastive loss is negative log
  probability mass on known positives. It is not next-token loss or perplexity.
- Bounded batch of 1–4 queries with a default of 2. Seed a private CPU
  `torch.Generator`; start from sorted query IDs and generate a permutation for
  each epoch. A short end batch stays short. Keep current permutation, next
  index, epoch and generator state. Use full bounded corpus inventory
  (≤512 candidate columns, up to 200 queries) without reducing the denominator
  silently. Encode in an explicit bounded batch or chunks with equivalent order
  and prove any batching optimisation preserves the defined result.
- Use shared `make_optimiser`, named AdamW parameter ordering and actual
  clipping. Default 24 updates, save 0 and every 12, SGD is not an alternative
  mode. Config supports an explicit finite temperature (default 0.2,
  range 0.05–1), AdamW LR (default 0.003), seed (default 7), dropout (default 0,
  supported 0–0.2) and the fixed dimensions. Ordinary model construction uses
  the existing `GLOBAL_RNG_LOCK` plus `torch.random.fork_rng(devices=[])`; seed
  only the CPU default generator within it. Use a separate private dropout
  generator for actual training updates, with its state installed and advanced
  inside that same lock/fork (or a shared equivalent helper takes that local
  state). Restore it without affecting a concurrent GPT or any inspection.
  Evaluation has dropout off and does not touch sampler or dropout state.
- Return real gradient norm, learning rate, loss, input token count, timing and
  optional trace. One selected coordinate is the first query's last retained
  token embedding row, column 0. Record true pre-clipping gradient, optional
  after-clipping gradient, before/after AdamW values and signed change. Use the
  exact same training function for replay, cloning checkpoint model/optimiser
  and sampler/dropout state first. Default and changed-temperature replay use
  separate clones of the same state and identical input IDs/masks/RNG draws.
  Label replay as the next update from the selected saved step. It does not
  advance or overwrite that run. A zero gradient or a zero change is valid.

## First red tests and numeric acceptance

- First tests fail on missing model. A four-ID fixture distinguishes two real
  future-visible positions from a masked position. Verify exact zero attention
  for PAD, no NaN for fully masked rows, changed hidden state when a later
  nonpadding token changes, unit norm for a nonzero mean, zero/invalid for
  empty and allzero means. Compare unpadded, right-padded and mixed batch
  encodings in eval mode. UNK is content, PAD is not. Verify first 64 IDs and
  a held-back Unicode character never added to the vocabulary.
- Independently reproduce the two-positive logsumexp and gradient for a small
  tensor with a very large excluded score. Verify the excluded derivative is
  zero and both positives enter numerator and denominator. Exercise a shared
  passage that is allowed for one query and excluded for another. Test grade 1,
  same-family, unjudged and held-back exclusions via the Phase 4A resolver.
- Use actual tiny CPU training, capture finite gradients and changed weights,
  verify a controlled zero-vector error stops cleanly, and assert independent
  full-space cosine ordering and ID tie-break (include negative scores and
  missing ranks). Replay the next actual update from saved state with dropout
  >0. Assert same batch, clipping, gradient, loss and resulting tensors as the
  following live update in the same environment, and unchanged saved file
  digests. An alternate temperature uses the same batch and initial weight.
- Provide `examples/embeddings/embedding_numpy.py` as a small importable or
  CLI NumPy calculation using the **actual exported trace** (mask, hidden rows,
  vectors and score masks), plus a hand-sized arithmetic example separately
  labelled. Independently reproduce a coordinate mean, norm, cosine,
  both logsumexp terms and loss with stated tolerance. No fake result when
  trace evidence is absent. Use the core locked CPU environment.
