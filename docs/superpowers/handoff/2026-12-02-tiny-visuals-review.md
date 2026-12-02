# Independent review of the Tiny laboratory visuals

I traced the diagram and displayed values to the native GPT and Tiny capture. The lesson has one batch row and one attention head. The selected token’s embedding index uses the captured ID as the row. The position table uses the zero-based input position. Changing position preserves the selected feature within the table. The attention matrix uses query rows and key columns from the captured pattern and mask. The prediction bars use `position × vocabulary size + token ID` for both passes, with the same scale across positions. The paired arrays come from the same inputs on either side of the recorded AdamW update. Tiny has zero dropout.

Step 0 gets its vocabulary labels from the bounded tokeniser already in the training worker. This occurs before the first update and needs no forward pass. The trace and receipt retain the existing size and identity checks. An older step 0 trace without vocabulary labels still shows token IDs.

The review found three display issues, fixed in `TinyVisualsTensor.tsx`.

- The gradient histogram now names the clipping stage of its data in the heading and chart description.
- Exact weight and moment readings preserve a stored signed zero. The keyboard heatmap readout and the exact table agree.
- Weight heatmaps announce zero-based rows and columns or a vector index, matching the exact table. Captured input positions retain their existing human-facing numbering.

The focused Tiny web tests passed eight cases and web typecheck passed. The focused Tiny server suite passed 12 tests using the project’s installed Python. The default `uv` invocation could not create a lock in the user cache. No shared build or browser session was used for this review. Browser verification belongs to the parent batch.
