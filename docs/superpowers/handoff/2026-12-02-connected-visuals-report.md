# Connected teaching visuals

## Follow one real example

- Vocabulary and tokenisation now show the saved token blocks with visible whitespace and keyboard inspection. The vocabulary table shows each ID once and counts its uses. The sequence table preserves order and identifies the final target.
- The target stage uses the existing shifted input and target rows, keyboard position controls and exact access matrix for the verified example.
- The saved architecture diagram follows the displayed input row through parallel token and position lookups, the repeated Transformer block, final normalisation and vocabulary scores. Dashed routes show where incoming rows are added back. The diagram follows the saved switches for position, normalisation, the causal mask, residual connections, feed-forward layers, dropout and shared output weights. The manifest supplies the total parameter count and byte count. The matrix shapes use its dimensions and the native GPT definitions.
- Token and position rows now share a signed heatmap with their sum. The exact-coordinate table is available through a disclosure.
- The attention view charts each signed query–key product. The selected key carries through the recorded scale, mask, probabilities and mixing weight. A keyboard-selectable heatmap compares the recorded row before and after dropout. Exact product, mask and value-mix tables remain available. The optional feed-forward neuron shows its signed products, bias and actual values before and after GELU.
- Scores and chances share a candidate table with the target marked. The raw-score bars show signs around zero. An optional worked example recalculates the target’s softmax from the returned scores using browser arithmetic and labels the returned model chance separately.
- AdamW shows the actual saved value, decay term, adaptive term and stored result for the first selected weight. Exact moments and the recorded arithmetic remain available. Loss, gradients and changed weights continue to use the existing captured heatmaps.
- The post-update view puts the same token IDs on a shared chance scale and labels the switch from training to evaluation. Where training used dropout, the label identifies that second difference. Generation shows the actual greedy choices as sequential piece cards with exact inputs and probabilities in a table.

These are presentation changes. The lesson’s evidence reads and deliberate action controls supply all displayed values. Architecture shapes describe the displayed row and the saved build. The diagrams describe native GPT operations, with no additional model execution.

## Chat and Knowledge-base lab

Measured Chat replies show the retained server process RSS samples using the existing keyboard-readable line chart. A dashed line marks a recorded baseline when one exists. The chart uses elapsed wall milliseconds and decimal megabytes. The table keeps original byte counts and timestamps. Later samples kept as an aggregate stay in their existing summary. The table and notes continue to identify sampled peak, unavailable final readings and overlapping work.

The Knowledge-base views already show source span maps, signed retrieval bars, actual 2D and 3D PCA, separate encoder spaces, coordinates, relevance and comparison tables. Chat already shows sampling chances, the recorded random draw, retained context and candidate scores. Those visuals remain available through their existing flows.

## Verification

- `pnpm test src/features/follow src/features/chat/InferenceMeasurements.test.tsx` in `web` passed 20 tests across six files. The focused cases cover repeated dictionary IDs, actual architecture dimensions and residual connections, the target’s score and chance, masked attention products, model prediction comparison and keyboard reading of original RSS samples.
- `pnpm typecheck` in `web` passed. The parent batch owns the final build, full suites and browser checks at 1440px and 390px. This presentation increment still needs that browser verification and independent review.
