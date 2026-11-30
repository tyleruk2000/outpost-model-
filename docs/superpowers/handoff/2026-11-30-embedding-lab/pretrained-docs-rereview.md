# Pretrained encoder learner chapter correction

**Approved.** The diagram and wording corrections resolve all prior findings. No new required changes.

- The scratch and pretrained diagrams now each show two inputs to training. The scratch character table determines the vocabulary row count and the numbered examples, and separate randomly initialised weights start training. The pretrained path preserves the tokeniser and row IDs while the copied weight values can change. The first diagram has fixed question and passage text as an explicit encoder input. The adaptation diagram keeps the original weights available for the final comparison.
- The pooling diagram now puts markers and length handling before the encoder, then shows hidden rows reaching a configurable pooling rule and normalisation. The padding prose correctly distinguishes a special padding token from a boundary marker that can participate. The saved-vector quiz requires the vector to be saved. The layer prose scopes its claims to the Transformer calculation and asks readers to interpret a recorded trace, with a distinct intervention needed for a claim about one head. The comparison refers to coordinate count, avoiding confusion with Euclidean length.
- The guide describes the calculation and comparison method without implying a working new layer control or claiming actual MiniLM measurements.

Static checks confirmed eight top-down diagrams with accessible titles and descriptions, existing local chapter links, clean whitespace and one Guides registration. The revised diagrams' browser rendering remains for the controller's amended check. No model, data or product files were changed in this review.
