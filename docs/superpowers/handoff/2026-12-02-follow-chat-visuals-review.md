# Follow and Chat visual evidence review

Reviewed the Follow stage evidence, model diagram, attention and neuron arithmetic, prediction charts, and associated tables. Compared the displayed data and formulas with the native capture and the saved model contract. Checked the Chat resident memory chart against the sampled readings and the table.

Follow’s diagram derives dimensions and enabled operations from the saved architecture. The embedding rows use one signed scale. The attention values share the same scale before and after dropout, including when dropout raises a used weight above one. The product panels distinguish browser products, the reconstructed float32 dot product and the recorded scaled score. The before-and-after prediction chart uses the same token IDs and scale across both passes and describes the dropout difference when applicable. Its exact table exposes the printed comparison without relying on colour.

The Chat chart uses elapsed wall time and converts recorded bytes to decimal megabytes. Keyboard navigation and the exact table can read the retained samples. Readings beyond the sample limit remain in the separately labelled range summary. CPU and memory figures state their server-process scope.

## Corrections

- Follow’s linear attention legend showed the numerical range but did not explain the blank cells. The chart now shows a matching “Masked position” swatch when the recorded query has any excluded key. The exact table and keyboard readout use the same recorded mask. A regression check first failed at the missing legend, then passed with the fix, and confirms the legend disappears on a query with no exclusions.
- The architecture disclosure now reads “Weight shapes and storage”. It contains dimensions, copy counts and the recorded byte total.

The focused Follow and Chat measurement command passed 20 tests in six files. TypeScript checking and the whitespace check passed. No further blocking issue was found in this source review. Rendered checks and the shared build are tracked by the batch coordinator.
