# A learning-first transformer laboratory

**Approved by the owner, 2 December 2026.** The current guided-evidence batch supplies some of the readers and diagrams below. The three-mode redesign is approved work; implementation is tracked separately. The reference brief is *Outpost Model Trainer — Educational UI/UX Redesign*. Section numbers below follow that brief.

## What am I looking at?

The owner asked for a teaching standard across the whole lab. Every graph, heatmap, diagram and table must explain what its data means, how it was obtained, why the operation exists and which observation deserves attention. A task such as “pick a cell” is only the interaction. Its answer belongs next to the selected cell. Put the plain-language interpretation before the raw visual and offer more detail in place.

| Question the visual answers | What the learner sees |
| --- | --- |
| What is this, and where did it come from? | Name the object in everyday language, the dataset, saved model, capture or measurement that supplied it, and the input and selection used. Identify a measured, derived, estimated or illustrative result. |
| How do I read it? | Name each axis, its unit, the population and any visible subset. Explain what a dot, line, edge, node, row, column, cell, colour or size encodes in this particular visual. Give the colour range and direction, with a text equivalent. |
| What did the model or tool actually do? | Show the selected input, operation and output in words and numbers. Where the operation uses weights, show the matching weights, bias if present, individual products and total or a drill-down to the complete calculation. Name any rounding or omitted terms. |
| Why does it do this? | State what needs the result next. Link to that consumer with the selected source and coordinate intact. For a chart of observations, explain what comparison or decision its measures support. |
| What matters here? | Point to one observable feature of the present selection, such as which earlier occurrence received the largest mixing weight in this row and its percentage. State the denominator, ties and missing evidence as applicable. Explain the limit of the observation, such as what other operations also affect the prediction. |

**Example for the Q/K/V heatmap.** Start with the learner’s actual sentence and highlighted occurrence. Explain that each row describes a token position and each column is a numerical feature produced from that position’s current input by a learned transformation. Identify the block, head, query/key/value group and whether the input has been normalised. Query and key features help form matching scores. Value features carry the numbers combined using the resulting mixing weights.

Selecting a query cell must name the readable piece, position and feature, reveal its input vector and that feature’s column or row of learned coefficients according to the stored layout, and show the dot product plus any bias beside the captured result. Carry this exact query into the score against a selected key. Explain the distinction between stored weights and temporary activations that depend on the sentence. A diverging palette encodes negative and positive numbers with magnitude relative to its stated scale. It carries no judgement about good or bad values, importance to the final answer, or whether the model understood a word. The learner can verify the observation onwards in the score or value calculation. The rendered explanation substitutes real selected values from the record for every quantity.

**When data is absent.** Explain which measurements are available and why a further conclusion would require another observation. A catalogue of weights can still explain a learned projection when no activation was captured. Show the selected example’s projected value only when an authorised, matching observation or explicit calculation supplies it.

## The first minute

A learner opens **Learn**. The first question is **“What follows this piece in the training text?”** They choose an existing model and open a verified training example. Returning within an authorised visit restores the same example and stage.

1. Show the actual readable passage above the fold. Highlight the selected occurrence of a piece. Show enough neighbouring text and positions to identify it even when the same piece occurs twice.
2. Invite the learner to choose the next piece. **Reveal the answer** highlights the following piece in the source and connects it to the expected answer for the selected position. A guess is a learner action, distinct from a model prediction.
3. Explain the result in one sentence. The next piece in the training text supplied the answer. Show the input row shifted by one position only after that relationship is visible.
4. **Next** follows the selected occurrence into the vocabulary and its lookup row. Keep the sentence and highlighted occurrence in place. A short link to **How was this calculated?** reveals the corresponding operation in Explore or the exact operands in Inspect.
5. When a prediction exists, place the model’s highest-chance piece and the actual next piece beside one another. Show the chance assigned to the actual piece. Let a capture or a deliberate calculation supply these numbers.

The actual passage may be a fragment or include whitespace, an unknown piece or bytes spanning a Unicode character. Use a verified continuous decode where available. Otherwise present the retained pieces and IDs and explain the limitation. Preserve real spaces and line breaks.

With no usable example, offer to open an existing verified example or initialise a Tiny model. Initial weights can already be inspected. Explain which action supplies an input, prediction or captured update. Missing original source text, a changed file, missing capture and expired permission each need their own explanation.

## One example, three ways to read it

| Mode | The learner’s question | First thing on screen | Next action |
| --- | --- | --- | --- |
| **Learn** | What does this operation do for the piece I selected? | One question, the actual example, one diagram and one result in words. | Move one operation forward or back, replay available evidence, or open the calculation. |
| **Explore** | Where does that result go? | The active component highlighted in the configured transformer. Incoming and outgoing connections have names and shapes. | Choose a block, head, token, neuron or vocabulary entry. Follow one connection to its consumer. |
| **Inspect** | Which exact numbers produced this result? | The matching source, coordinate and operation, with exact inputs and output. | Change representation, read the full table or distribution, compare saves, export or open the source. |

Keep existing deep links working. The existing general Explore page has a wider purpose, including recorded Chat. Nest these three choices within the model workspace and give incoming links a specific mode and operation. Preserve a direct route to the existing expert panels.

Every lesson answers what the operation is, why it exists, what went in, what happened, what came out and what uses the result next. Each ends with a brief takeaway about the selected example. Mathematical detail belongs beside the operands it explains.

## What can be reused

| Existing surface | Available today | Integration or missing work |
| --- | --- | --- |
| Follow one example | An 18-stage sequence, a verified saved training window or batch, row/position selection, token and position vectors, predictions, feature arithmetic and a separate isolated update. | Make its active example the Learn starting point. Split broad layer and training stages into independently revisitable lessons. Add operation playback and highlight the same operation on the map. |
| Tiny laboratory | Captured source pieces, expected targets, per-position losses, before/after predictions, parameter values, gradients and AdamW moments. Its teaching ribbon and Q/K/V, attention and feed-forward diagrams use actual values. | Make the real example the default after opening a capture. Move its current default weights view behind Inspect. Reuse the selected token and parameter when modes change. |
| Model microscope | Verified manifest, selected component and head, prompt observations, token frequencies, PCA embeddings and cosine neighbours, tensor windows, paired differences, distributions, metrics and saved-step playback. | Associate the existing readers with the Learn stage and Explore selection. The microscope’s tab memory currently belongs to this workspace. Keep the expert controls intact. |
| Guides and source views | Glossary definitions, first-use links within Guides, numerical explanations, source extracts and manual workflows. | Offer simple, technical and mathematical explanations in place. Link to the complete guide or source on request. |
| Chat, Knowledge and Coding laboratory | Immutable recorded-reply choices, document snapshots and comparison receipts, and a separate local Python editor/debugger. | Add relevant entry and return links at the end of a lesson. Preserve each tool’s execution, privacy and provenance boundaries. |

Relevant implementation entry points are [Follow](../../../web/src/features/follow/FollowScreen.tsx), [stage evidence](../../../web/src/features/follow/StageEvidence.tsx), [Tiny evidence](../../../web/src/features/tiny/TinyEvidence.tsx), [Tiny capture](../../../server/modellab/tiny/capture.py) and the [model microscope](../../../web/src/features/microscope/MicroscopeScreen.tsx).

## Keeping the learner’s selection honest

Extend the existing bounded lesson session to describe the learner’s active selection. Use the current source-specific readers and immutable records for the numbers.

- Keep the run, original saved step and revision, any comparison revision, frozen vocabulary fingerprint, and the identity of the example or prompt. For a training window, retain the verified split, offset and row. For an explicit prompt, retain the verified IDs and window boundaries. A typed sentence has no training target unless a separately identified source supplies one.
- Keep the selected token occurrence and its local and original positions, operation, block, head, query/key, feature or parameter coordinate where applicable. Display a clear distinction between ordinal labels for people and zero-based coordinates in raw tables. Preserve only selections valid for the next representation.
- Keep a pinned comparison attached to its original source, coordinate, evidence type and deadline across all three modes. Make removal explicit and clear invalidated pins together with the parent evidence. Changing the active cell leaves a valid pin at its original coordinate.
- Distinguish a stored checkpoint, a capture from an actual Tiny update, an isolated update on a copy, a newly calculated evaluation and an event from an original reply. Name which weights and inputs each visual used. A captured training pass can have dropout and a batch. A reconstructed inference pass has different conditions.
- A mode switch presents existing authorised evidence. It sends **zero POST requests** and starts zero calculations, training updates, generation jobs or file operations. A missing operand offers a named action, such as **Calculate this prompt**. Bind its response to the exact source and selection and ignore late results after either changes.
- A deliberate compatible primary-save change may carry the original prompt IDs and deadline. Clear the old outputs and check the frozen vocabulary and supported input shapes before reuse. A different tokeniser requires a fresh, explicit encoding. An unrelated run, changed consent scope or access generation, expired receipt or replaced source invalidates the affected evidence.
- Keep the current 15-minute limit for tab-retained evidence and preserve earlier receipt deadlines. Mode changes and cursor movements do not extend these deadlines. Keep private text, token IDs and consent out of URLs and persistent browser storage.
- A historical save may have weights but no captured activations. Show available evidence and the operation needed for a new calculation. A new calculation remains distinguishable from the original training or generation event.

Reuse the protections in the [Follow session](../../../web/src/features/follow/session.ts), [saved-state reader](../../../web/src/features/microscope/modelState.ts) and [Chat receipt](../../../web/src/features/chat/chatHandoff.ts).

## Proposed learning sequence

Keep direct entry to every lesson. A learner can also follow this route in order, with their chosen example and position visible throughout.

1. **Training data.** Read one actual window and reveal where its next-piece targets came from.
2. **Tokenisation.** Connect the visible pieces, punctuation and whitespace to the exact encoding used for the run.
3. **Vocabulary.** Locate a selected ID in the frozen dictionary and inspect its recorded training frequency where available.
4. **Token embeddings.** Read the selected piece’s learned row. Individual columns are numerical features without assigned English meanings.
5. **Position embeddings.** Follow one column through token value plus position value. Compare two occurrences of the same ID when the example contains them.
6. **Transformer architecture.** Locate the selected row in the configured sequence of blocks and see which operations have trainable parameters.
7. **Self-attention.** Select a query occurrence and trace the labelled incoming connections for one actual head.
8. **Queries, keys and values.** Select one projected feature and reveal its input values, weights, optional bias and products.
9. **Causal attention.** Follow query/key scores through scaling, masking and softmax. Follow a selected value feature into the weighted sum. Show the configured mask status.
10. **Feed-forward networks.** Follow a token through expansion, GELU and projection. Select a neuron to see its own operands.
11. **Residual connections.** Add one incoming feature and one transformed feature and follow the updated stream.
12. **Normalisation.** Inspect the selected row before and after centring, scaling and the learned transformation. The map keeps the native execution order even when lessons are revisited in a different order.
13. **Output projection and logits.** Select a candidate and work through the dot product that gives it a raw score.
14. **Softmax and prediction.** Compare scores and their full-vocabulary probabilities. Distinguish highest chance, actual draw and expected answer.
15. **Loss.** Put the model’s chance of the expected token on the cross-entropy curve and connect individual losses to the actual reduction.
16. **Backpropagation.** Follow the dependency path from loss towards one parameter. Introduce the derivative and chain rule using named quantities.
17. **Gradients.** Read the captured local sensitivity of loss to the selected parameter. Distinguish calculation, clipping and application.
18. **Optimisation.** Follow the actual AdamW update on that parameter, including its rate, moments, weight decay when applicable, and observed change.
19. **Repeated training.** Compare the same example across verified saves. Distinguish movement of weights, training loss and held-back performance.
20. **Inference and generation.** Follow one recorded decision or deliberately generate a new one. See the chosen ID appended and the retained window for the next decision.

## Evidence and capability audit before instrumentation

Tiny’s captures already include token and position lookups, block input/output, combined Q/K/V projections, scaled attention scores, the mask, attention probabilities, mixed values, MLP inputs and outputs, final normalised stream, logits and probabilities. Training captures include targets, per-position loss, parameter gradients before and after clipping, saved parameter and optimiser values, and the repeat prediction. Only request fields available in that particular capture version.

The Follow debugger already supplies selected-head query/key products, the scale, excluded keys, probabilities before dropout, the weights used to mix values, selected-neuron products and optimiser arithmetic. Normal microscope checkpoints independently provide parameter/catalogue facts, while its explicit prompt reader provides input-specific evaluation results.

For each new diagram, enumerate its operands and verify their source identity, precision, layout and availability. Reconstruct simple arithmetic from matching captured inputs and weights. Examples include a dot product, feature addition, a weighted value sum, a GELU point and a vocabulary score. Show the calculated result beside the recorded native output and explain precision differences.

Derive normalisation statistics using the implementation’s actual feature axis, variance convention, epsilon, learned scale and shift. Follow residual operands after any configured dropout. A missing post-dropout operand cannot be inferred reliably from the pre-dropout value. Features the selected build disables should show the actual pass-through.

Only add a bounded capture when a requested intermediate cannot be read or reproduced faithfully. Operation-level backward values for a selected chain-rule example are a candidate. A parameter’s final gradient alone cannot identify all intermediate derivatives. Capture one chosen path or sample with a documented budget and lifetime.

Keep separate illustrations for the shape of GELU, the cross-entropy curve, a two-dimensional loss landscape or a learning-rate comparison. Mark the mathematical function, a hypothetical model and an observed model point distinctly. To measure a real loss landscape, state the two chosen directions, fixed example and assessment conditions. Any genuine rerun is an explicit isolated experiment.

Compare the capture-enabled and ordinary model paths on identical disposable inputs and seeds. Verify outputs, gradients and updated weights to their stated numerical tolerance, RNG behaviour and bounded storage. Reading, playing or switching modes must leave the save untouched. [Native GPT implementation](../../../server/modellab/model/gpt.py) · [Follow arithmetic reader](../../../web/src/features/follow/ArithmeticReadout.tsx)

## Requirements and acceptance

Each numbered item below refers to the owner’s brief. “Available” describes reusable pieces in the current code. The next column describes work still needed to deliver the full requirement.

| § | Available | Proposed addition and acceptance check |
| --- | --- | --- |
| 1 · Teaching principles | Existing stage explanations, selected-cell readouts and guides. | Lead with the real example and a question. Learners can say what a selected value does before revealing its numerical table. Distinguish source evidence, derivations and illustrations. |
| 2 · Three modes | Follow, architecture and inspector panels exist independently. | Learn, Explore and Inspect share one source and selection. All 20 lessons have an independent entry, a real example, a visual, optional mathematics and a takeaway. Switching to Inspect and back preserves the learner’s place. |
| 3 · Overview | The manifest and catalogue expose dimensions, unique parameters and bytes. Training readers expose recorded progress and loss. | Explain vocabulary, context, width, blocks, heads, feed-forward width, component counts, memory, progress and processed examples where recorded. A separate configuration preview recalculates supported dimensions and counts without changing the current model. Explain how scale and data differ from a production LLM. |
| 4 · Follow the Data | A verified example, stage list, token cursor and manual stage navigation. | Accept a training example or an explicit sentence. Connect every forward operation to its diagram, shape, purpose and trainable operands. Play, pause, previous, next, speed and reset move the reading cursor only. The token stays selected. |
| 5 · Tokenisation | Verified encoded rows, dictionary, target rows and frequency reader. | Connect boundaries, IDs, unknowns, usable context, frequency and embedding row by the frozen tokeniser identity. Check both character and byte-pair examples, including incomplete byte pieces. |
| 6 · Token embeddings | Stored rows, checkpoint comparison, embedding projection and cosine neighbours. | Token-labelled rows, feature-labelled cells and a two-token comparison use exact values. Show initialisation/changes and disclose the limits of semantic conclusions from a tiny corpus or a two-dimensional projection. |
| 7 · Position embeddings | Follow and Tiny have token, position and combined values. | Highlight one element-wise addition, then compare token order or repeated occurrences. The position-disabled case shows the unchanged token row. |
| 8 · Architecture | Existing map, collapsible component descriptions, shapes, parameter counts and exact array links. | Group input, attention, feed-forward and prediction operations. Highlight the active operation, trainable arrays, transient values and skip paths. A component opens its meaning, input/output, mathematics and learning behaviour. Test two blocks and disabled features. |
| 9 · Self-attention | Linked percentages, named connections, exact attention rows and head selection. | Show which value rows contribute to the selected query and the resulting contextual representation. The graph, matrix and table agree on their query, key, head and full-row weight. Explain the limits of attributing a prediction to attention alone. |
| 10 · Q/K/V | Tiny separates projected groups and works through individual components. | Bind group boundaries, head slices and shapes to the actual configuration. The query, key and value labels explain learned numerical roles. Reconstruct a chosen feature against the before-update projection and optional bias. |
| 11 · Causal attention | Saved mask, scaled scores and Follow’s query/key arithmetic. | Step through the dot product, division by the square root of head width, mask and full-row softmax. Explain the scale. A blocked cell shows exclusion and zero probability. A mask-disabled build can use later keys. |
| 12 · Weighted values | Tiny and Follow expose value rows, mixing weights and mixed results. | For one output feature, show each product and their sum. Show omitted terms for a windowed display. Apply the actual post-dropout mixing weights for a captured training pass. |
| 13 · Feed-forward network | Tiny has selectable feature nodes and actual incoming products. | Navigate expansion, activation and projection. Add the GELU curve with the selected pre-/post-GELU point. Demonstrate shared weights across positions and explain the difference from attention mixing across positions. |
| 14 · Normalisation and residuals | Relevant native stages and capture boundaries are present. | Chart each selected input/output distribution and show the mean, variance, epsilon and affine terms. Work one residual addition from matching operands. Test add, replace and normalisation-off configurations. |
| 15 · Projection and probabilities | Saved vocabulary scores, chances, target, actual draws and sampling controls. | Show one vocabulary row’s score, weight tying where present, and the next-token probabilities over the whole vocabulary. Separate the training distribution from the inference distribution after temperature and filtering. |
| 16 · Training examples | The targets reader verifies actual rows and their split. | Connect the shifted rows to the sentence. Explain window, batch, step, epoch, splits and the selected trainer’s padding or masking behaviour. Check the batch boundary and expected ID for a selected position. |
| 17 · Training-step replay | Saved Tiny updates, isolated debugger captures and before/after predictions. | Step from the actual input through prediction, target, loss, backward pass and update. Replay uses the existing receipt. Compare the same input before/after and allow a worse result. A checkpoint-only save explains unavailable stages. |
| 18 · Loss | Captures have per-position probabilities, losses and batch loss. | Place the actual expected-token chance on the negative-log-probability curve. Connect included positions and the trainer’s true reduction to batch loss. A zero or rounded displayed chance must retain its source precision/limitation. |
| 19 · Backpropagation | Parameter gradients, clipped gradients and selected update arithmetic. | Explain derivatives and the chain rule, then follow one measured path where captured. Label the gradient statistic used to colour components. Offer a separate illustrative two-dimensional landscape and worked gradient-descent example. |
| 20 · Optimiser | Parameter snapshots, AdamW counter, moments, rate and update. | Join before value, gradient, optimiser adjustment, change and after value at the same coordinate. A low/moderate/excessive-rate demonstration identifies its illustrative or isolated source and never changes the selected run. |
| 21 · Evolution | Saved-step timeline, training/validation metrics, optional weight movement, rate, projections and fixed-input comparison. | Compare available accuracy, gradients, throughput, tokens/examples processed, attention, embeddings and predictions across named saves. Show missing observations as gaps. Use held-back evidence to discuss overfitting, memorisation, convergence and generalisation. |
| 22 · Heatmaps | Shared heatmap, exact tables, histograms, paired windows and selected-coordinate links. | Every matrix names its question, shape, axes, applicable batch/position, source, units, range, colour meaning, minimum, maximum and mean over a specified population. A selection names the actual token/component/feature and offers its calculation. Offer vector, table, distribution and before/after views where meaningful. |
| 23 · Terminology | A shared glossary and automatic first-use links in Guides. | Make terminology searchable and available in the workspace. Provide plain, technical and mathematical explanations with defined variables bound to actual cells. Introduce indexing, shapes, broadcasting, products and vectors at first use. |
| 24 · Layout | Existing tokens, navigable panels, tables with scoped scrolling and expandable diagrams. | Use the top bar for model/save/status, modes and deliberate training controls. Place lessons, architecture and glossary in the left rail, the selected visual in the centre, and its explanation in the right inspector. Use the timeline for recording or operation playback. On a phone, disclose each secondary region on demand. Test keyboard, both themes, reduced motion, full-screen figures and 390 px without horizontal page overflow. |
| 25 · Instrumentation | Existing verified readers, native model code, bounded traces and checksums. | Audit availability for each operation before adding hooks. Check optional capture for unchanged numerical behaviour, bounded cost, failure cleanup and old-record compatibility. Cite the saved revision or native implementation at the calculation. |
| 26 · Verification | Existing native comparison, route, keyboard and browser fixtures. | Test source identity, cell arithmetic, labels, shape variants, replay immutability and no execution on navigation. Observe a first-time learner completing the acceptance exercise below and record where explanations fail. |

## Across the application

Apply the visual teaching standard to existing pages as well as new model lessons. The three modes belong to model workspaces. A resource chart or a storage table can explain its data in place using the same standard. These are initial audit targets. A complete panel-by-panel audit remains to be performed.

| Surface to audit | First question its selected data should answer |
| --- | --- |
| Datasets, tokenisers and n-gram | Which actual source segment or transition was counted? Give split, vocabulary, boundary, units, denominator, unknown pieces and any truncation relevant to this display. Link a selected count to its contributing example where available. |
| Train, Runs and recorder | What was measured at this step? Distinguish a training-batch loss, a validation aggregate, an estimate and a saved checkpoint. Explain gaps and which conditions make two recordings comparable. |
| Tiny, Follow, model microscope and general Explore | Which named piece and operation produced this value? Join the actual input, stored weights, output and consumer. For a parameter comparison, identify both revisions and the actual difference at the shared coordinate. |
| Embeddings | Which vocabulary row does this point represent, and how was its location computed? Label the projection and reference fit. For a neighbour rank, show its distance or similarity measure and its source vectors. Discuss how projection can distort distances. |
| Chat and recorded replies | At this decision, which prefix and saved model produced the displayed chances? Distinguish raw scores, sampling adjustments and the actual draw. Quantify omitted probability when known. Load receipts under their original access conditions. |
| Knowledge and retrieval | Why was this passage shown, and which text actually entered the prompt? Name the query, retrieval evidence, score or rank meaning, selected source revision and supplied excerpt. Bound conclusions about why a particular reply changed. |
| Coding laboratory and worked guides | What does this highlighted variable, array row, plot or example program represent? Identify its source and current execution step. Trace one real input to an output in that execution. Label illustrative exercises and deliberate runs. |
| Resources, Downloads, Storage and Settings | What was measured, over which interval and in which units? Distinguish readings, configuration limits, estimates, queue statuses and unavailable samples. For a storage table, name its scope and which sizes contribute to the total. |
| Learning index, Map and access/status displays | Explain what each relationship, state, count and progress indicator means and where it came from. Describe what evidence marks a lesson or operation as visited, available or complete when the interface claims it. |

Delivery starts with a route and visual inventory. Record the component, learner question, supplying fields, missing explanation, misleading inference to avoid and an acceptance check on a real selected item. Include charts, static figures, matrices, numeric cards, tables and small-screen alternatives. Capture loading, empty, stale or unavailable data where appropriate. Reuse headings, legends, selected-value readouts and disclosure controls. Each surface supplies its own provenance and interpretation.

Track outstanding work as linked Beads issues by route or visual family with a link back to this design. Each issue needs the observed gap, concrete example, source of its numbers, keyboard/mobile checks, and an independently verifiable completion condition. Keep an inventory entry open until the visual itself passes, even when a shared component has shipped.

## Incremental delivery

1. **One complete example in Tiny and Follow.** Deliver the common selection, mode controls and first task. Follow a token from its real source to a prediction, compare with its target and inspect one actual update. Keep weights and raw arrays one deliberate choice away. Check the mode round trip, expiry and zero-execution navigation.
2. **One complete block.** Join Q/K/V, scaling, mask, probabilities, weighted values, MLP, residuals and normalisation to the corresponding architecture selection. Add the missing worked cells and plots after the capability audit. Verify every displayed product against the native fixture.
3. **General saved models and the full course.** Extend the same interface to normal microscope selections, multiple layers/heads and disabled components. Complete all 20 lessons, the model overview, vocabulary explorer, glossary levels, training evolution and supported configuration previews.
4. **Adjacent experiments.** From inference, open the existing recorded Chat reply at its exact decision. From the distinction between training and context, open Knowledge’s changed-note experiment and compare its document receipts and fixed model identity. From an operation, open the corresponding source or NumPy exercise in the Coding laboratory. Running edited code stays an explicit action in its own local runner. Return to the originating lesson where its evidence is still authorised.
5. **Whole-application rollout.** Work through the visual inventory in bounded batches, starting with datasets and tokenisers that feed the lesson, then training and run charts, followed by the remaining families above. A shared explanation component can ship once one selected item works through two different real readers. Each route still needs its own source and teaching review.
6. **Acceptance with a new learner.** Ask them to explain why the highlighted piece has an embedding, select an allowed attention connection and follow a weighted value into the next stage. Have them locate the actual target, its probability and loss, distinguish a gradient from an update, then find one weight before and after. Ask what the axes, colours and a selected number mean, where its inputs came from, which following operation consumes it, and what remains unknown. Repeat the reading exercise on an unfamiliar visual outside the model workspace. Finally ask which actions changed weights, which changed context and which just replayed a record. Record their answers before offering hints. A passing numerical test cannot establish understanding.

## As built: the three modes on the Model microscope (lab-ulh, 28 December 2026)

The owner's decision of 28 December 2026 made this the one follow-up to the Tiny slice, for the Microscope screen only. Each decision below arranges what the screen already read; no new measurement or server route was added.

- **The modes were already there; the address was not.** The Microscope has had Learn, Explore and Inspect since the guided-evidence batch (`SavedModelLesson.tsx`): Learn explains the chosen stage with the save's own sizes and the retained prompt if there is one, Explore draws the stage in the saved build (`ArchitectureEvidence`), and Inspect gives the save's exact identity and settings and opens the chosen view. The mode was held in the screen alone and lost on reload or in a shared link. Reason for not redefining them: their content already matches the table above, and existing tests pin it; the task was to make them behave as Tiny's do.
- **The mode is in the address as `?mode=`.** It is left out when it is the default, which is what the screen did before: Learn for the nine stages, Inspect for a view (Architecture, Saved tensors and the rest). An older link therefore opens as it always did, and an unknown value reads as the default and is removed. Reason: Tiny omits its default (Learn) in the same way.
- **The position is the stage (`?panel=`), already in the address.** Tiny's position is a token in its captured example. The Microscope's only token position is the one in a typed prompt, which is kept out of the address on purpose (with the prompt and its token IDs, see `withoutUnknownParameters`) and expires after 15 minutes, so a position without its prompt would mean nothing. The stage is the place in the reading that survives a reload.
- **Switching sends no request and keeps the selection.** A mode change replaces the history entry (no new Back step, as Tiny) and keeps the entry's saved frame, as a stage change does, so the verified save is not read again; the run, step, comparison, stage and any retained prompt stay. Tested in `MicroscopeScreen.test.tsx` and in `model-microscope.spec.ts` against a real saved model.
- **A view opens in Inspect, whatever mode the stages were read in.** The view links leave the mode out. Reason: in Learn or Explore a view's panel is hidden behind the explanation, so carrying the mode would open a view that shows nothing of itself. A step or comparison change keeps the mode; a run change starts again, as before.
- **Learn leads through the stages in order.** Learn now ends with **Previous stage** and **Next stage** (with the stage's name, and "Stage 4 of 9"), the same as choosing the stage's tab. Both buttons stay in place at either end, marked unavailable rather than removed, so focus never falls off the page. Explore and Inspect are unchanged, apart from two sentences in Explore that read "positions. enters" and "position.." and now read "What enters the selected stage:" and "What this stage produces:".
- **Focus.** A mode button keeps focus across the switch. **Show the saved architecture map** (in Learn or Explore on the Architecture view) goes away once Inspect shows the map, so focus moves to the map's container rather than being lost.
- **States.** Loading, error and empty states come before the mode choice and are the same in every mode; the mode choice appears only once the save is verified. Tested with a mode in the address.
- **Checked** at 1440 and 390 px in both themes, at normal and twice the text size, and with the sans-serif font set to Verdana at twice the size: no page scroll at 390 px in any mode, on the stages and on the Architecture view.
- **Not changed.** Reloading a Microscope address whose history entry carries a saved frame shows "Saved history entry expired" with **Reopen step**, with or without a mode: the frame record is held in memory, and this change did not touch it. A new tab or a shared link opens the address, mode included.

**Decision for the owner.** Confirm whether to start with this Tiny-and-Follow slice and a real training-window question as the default. The owner has requested the visual teaching standard throughout the lab. Confirming the first implementation slice establishes its order and starting example. Each subsequent surface has its own evidence and learner checks.
