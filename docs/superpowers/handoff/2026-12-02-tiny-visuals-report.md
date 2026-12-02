# Tiny laboratory visual inspection

Tiny now opens saved evidence with an interactive diagram and a weight heatmap. The diagram follows the native one-block model through the embedding sum, attention and its first skip connection, the feed-forward network and its second skip connection, and the final normalisation, tied output projection and softmax. Opening a node selects its saved tensor or leads to the matching view. Dimensions come from saved arrays. At step 0, the diagram and initial weights are available and the forward views explain how to obtain a capture.

A captured step compares the before and after weight cells on one signed scale and draws their difference on a separate signed scale. Gradients use the same scale before and after clipping. Histograms count the complete selected weight or clipped gradient array. The exact paginated tables expose every recorded value, including the AdamW moments and their update arithmetic. Coordinates start at zero.

The selected input position follows the captured training window through embedding rows, attention, activations and predictions. The token table uses the actual input ID and preserves the selected feature when the position changes. Older saves without vocabulary text still show token IDs. The attention chart uses the saved mask, and its cell readout gives query and key positions, the weight when visible and the saved score before masking. The prediction bars compare the same candidate in both passes on a fixed scale across positions. They show the largest chances, the true token and any additional selected token. The exact table has all vocabulary entries.

The diagram and inspector sit side by side where there is room and stack on narrow screens. Canvas cells support arrow keys and Enter as well as pointer selection. The exact tables, statistics and arithmetic are behind disclosures in the default view. Selecting data on this screen operates on the loaded recording.

## Checks

- Four visual component tests first reproduced missing or unlinked evidence. They now verify starting-weight navigation, shared and separate colour scales, the actual causal mask, keyboard cell selection, and the saved input ID through embeddings and prediction.
- `pnpm --dir web test src/features/tiny` passed 7 tests.
- `pnpm --dir web typecheck` passed.
- The batch coordinator owns the native browser journey and independent review. They remain pending from this handoff.
