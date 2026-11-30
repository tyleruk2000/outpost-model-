# Phase 4B learner flow — Train, Inspect and Evaluate one scratch encoder

Start after Phase 4A and the Phase 4B backend contracts are frozen. Reuse the
Embeddings Prepare workspace and its existing corpus, label and source inspector.
Own the Train kind chooser and encoder form, embedding states in Runs, and
Embeddings Inspect/Evaluate UI. Use the model/integration briefs, existing
theme tokens, StateViews, keyboard patterns, guides and narrow layout.
No MiniLM, network, Outpost execution or working export controls in this phase.

## Train from the prepared evidence

- Use one main form on Train. Select the model kind by ID. The default remains
  GPT; the encoder link opens `/train?kind=embedding&bundle=<pair-id>`. Resolve
  GPT explicitly in the ordinary and two-run experiment forms. Keep the GPT
  short lesson as its own route. The embedding form loads its bundle catalogue
  and kind data independently of empty, slow or failed GPT datasets/tokenisers.
  Choose a prepared labelled corpus without creating a separate GPT dataset or
  catalogue tokeniser. Unknown or missing selected IDs get an explanation and
  a link back to Prepare, with no hidden substitution.
- Show actual eligible training-query counts, split families, and which
  examples will be positive, reviewed negative or excluded. Link to the
  Phase 4A question/grade evidence instead of copying its source tracing UI.
  Show the fixed Tiny CPU shape and default run settings. Place learning rate,
  seed, dropout, temperature, updates and checkpoint destination in an
  expandable settings section as appropriate. Label the estimate as an
  estimate. Show the actual vocabulary and fitted train-only provenance once
  known. “The same encoder reads a question and each passage. Training changes
  its weights so known matching passages receive more of the allowed score.”
- Before starting, ask which of two genuinely graded answers should get a
  high score and whether an unjudged near match being used as a negative would
  help. Link to its saved judgement. One deliberate action posts kind embedding
  to the existing run admission path. Use the ordinary named weights selector
  and robust start-receipt handling from the short training lesson. Block
  duplicate start, handle a lost receipt as uncertain, show actual queue
  position/status and navigate to that exact Run ID.

## Run dashboard and guard the existing product

- Display kind and chosen corpus in Runs. Use the shared RunHeader, queue,
  pause/resume/stop, continue, archive/restore, hardware and deletion. Show step
  labels as updates and include a saved step zero when present. Show the actual
  contrastive batch loss and measured update trace, with definition relative
  to the known positives. Exact saved-step links go to **Inspect encoder** or
  **Evaluate this encoder** using Run ID and step. Conservatively clear or
  invalidate on storage change or Continue as in the guided GPT lesson.
- The embedding RunView branch avoids the default GPT `LossChart` vocabulary/
  perplexity reading, next-token layer interpretation, sample viewer and GPT
  One step actions. Hide unsupported Chat/One step/Timeline links in
  CheckpointList. The list's GPT validation-loss column uses an explicit
  **Open evaluation** entry for embedding runs. Support direct Timeline or
  One step links with an explanatory embedding destination, without starting
  those reads. Show actual kind-specific checkpoint observations where
  appropriate, addressed by exact revision as below. Do not use a step's
  neighbour's evaluation.
- Chat filters its default and picker to kinds advertising generate; a direct
  embedding Run ID explains the capability and offers its verified inspector.
  Do not silently open a GPT. Explore should open the same encoder inspector
  for an explicit embedding run, with its exact step, and only show supported
  controls. Keep GPT next-piece Compare, odds, logit lens, Surprise and
  perplexity separate. The existing multi-run loss Compare area blocks mixed/
  encoder loss and sample comparison before fetching GPT `/losses`, with
  a link to the appropriate same-encoder saved-checkpoint Evaluate. Preserve
  ordinary GPT and guided two-run features. Direct API attempts use the
  server's structured refusal.

## Inspect actual saved tensors

- Choose the run and a full saved checkpoint. Inside Embeddings keep the
  Prepare/Inspect/Evaluate stage cues, using URLs for IDs/steps only. Start
  with a saved question or passage, with an optional user text field. Show
  tokens → hidden rows → masked mean → unit vector. The token strip clearly
  marks PAD, UNK and any omitted suffix. Use the shared source link for that
  query or passage. No new feature that uploads arbitrary text automatically.
- Offer a head chooser (2 heads, 1 layer), a focused token/row and a small
  numeric table for its true attention weights. A change to input, neighbour,
  head or padding runs the actual bounded inspector deliberately. Show that
  visible later positions can influence the current position. Describe
  attention as recorded calculation. The padding exercise reruns the saved
  model with extra pads and displays measured pooling difference, tolerance,
  and number of contributing rows. A content UNK still contributes. Report
  zero valid tokens or a zero vector as unavailable for ranking.
- Compare one saved question and passage in the same vector space. Select a
  coordinate, show its summed hidden values/count, mean and norm, then the
  product of query and passage vector components and the full cosine. Optionally
  show two selectable coordinates as a labelled 2D projection with a table
  alternative. Rankings always use the full 32-dimensional vectors.
- **Replay the next update** uses the server's isolated clone of a saved
  resumable step. Predict whether the two positives gain mass, then reveal
  true score/mask rows, the allowed distribution, positive mass, loss and one
  actual gradient/AdamW coordinate before and after. Offer an alternate
  temperature replay on an identical batch and initial state using the second
  clone. Both responses carry the saved revision and never advance the run.
  Teach clipped/invalid states and offer a different saved step if the selected
  one is final. For a large matrix, show a labelled visible slice with an
  accessible row/passage picker. No huge page-level horizontal scroller.

## Evaluate real saved ranks

- Choose two exact saved weights (default 0 and latest measured available
  step, with the guided-training provisional default and explicit selection
  rules). Show train or validation questions and a deliberate held-back final
  query action for the chosen pair. Compare the same frozen question and
  fixed candidate list in both arms. Display the actual known-answer rank and
  its change, top-k rows with full cosine, grade or “Ungraded”, and whether
  the passage actually appeared in updates by that step. Label selected
  split, inventory size and judged coverage. Link rows to Phase 4A source/
  judgement detail. A rank can stay the same or get worse.
- Show bounded checkpoint evaluation counts only for verified exact step
  revisions. `run.embedding_eval` is a refresh signal and carries no
  text. Missing measurement remains unavailable. Success@3 shows the
  numerator and denominator. An eligible evaluated query with no known
  answer in its returned top 3 contributes zero; an unlabelled or
  declared no-answer query does not enter the answer denominator. Show
  zero denominator as unavailable, with its count. For incomplete labels
  say “first known answer” and report the observed coverage. No recall
  claim for unjudged passages. A rank list on an explicit no-answer query
  shows similarity, without inferring relevance or abstention.
- Do not show pristine or tuned MiniLM, quantisation or hybrid results until
  those actual workflows exist. Keep a short link to the NumPy/terminal
  exercise and source excerpts that reproduce these measures today.

## Safety, accessibility and actual acceptance

All actions keep prompt text, IDs supplied as text arrays, scores, source
excerpts and consent in view memory. Use run-scoped consent for private
corpus/weights, abort old requests and clear stale evidence when a pair,
prompt, corpus, selected checkpoint, consent, status or placement changes.
Recheck identity on receipts and require explicit retry after invalidation.
Keep exact missing selections, no optimistic nearest frame. Show pending,
empty, unavailable, cancellation, no-answer, wrong-kind and disconnected
states, with keyboard-navigable recovery. Stack at 390 px and check long
UTF-8/padded pieces, long IDs, tables, token focus and both themes. Keep
teaching statements next to the control they explain.

1. Start with failing component tests for direct Train navigation on empty
   GPT catalogues, preserved GPT/embedding kind selection, unsupported Chat/
   Compare handling, contextual Run cards, one admission, real null/missing
   states, private consent, late aborted responses and revision invalidation.
2. Run a real browser journey in a disposable lab. Open the authored bundle
   via Prepare, choose Train, admit one actual CPU embedding run using keyboard,
   wait or use normal Stop/Continue, and inspect real step 0 and later weights.
   Cross-check view values against verified API trace and CLI results. Show
   an actual two-positive mask, measured padding invariance, real replay
   gradient, full cosine and held-back ranking. Check actual observation
   counts, one explicit no-answer, unchanged/worse ranking allowed and
   correct loss language. Test 390 px, desktop and local-only traffic.
3. Outside the app, prepare a corpus, train, fresh-process load and resume via
   `examples/embeddings/scratch.py`, then calculate the same trace via NumPy.
   Exercise a real eligible pinned Outpost-doc bundle once staged and record
   weak supervision counts and held-back ranks separately from authored
   results. Use the core verified CPU environment. Evidence should name
   revision, frozen corpus, model timing/size and omissions. Report what was
   actually run.
4. Update guides, Learning path, glossary, README and bundled source excerpts
   for the completed slice. Phase controller owns scope, independent review,
   full server/web/build/browser gates and commit.
