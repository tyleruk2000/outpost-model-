# Explain the controls where the learner uses them

The owner explicitly requested a whole deployed-app audit and implementation
of descriptions and small help controls, citing Dataset View data's training
and validation selector and the text preparation diagram. This extends the
authorised beginner learning work. The owner has delegated implementation
choices and asked for questions only where necessary; no missing product
decision blocks this work.

## Intended experience

Explain unfamiliar terms, settings, numbers and process stages at their point
of use. The first view stays concise and visual. A short visible description
states the immediate purpose. A small, labelled help control opens deeper
context: what it is, why it matters, what the current lab actually does,
how a real system uses the idea, what to inspect next, and an exact guide link.
The help must work with keyboard, click and touch; never rely on a hover title.

For example, Dataset View data must explain training and held-back validation
beside the selector, while preserving the selected split, paging and source
highlighting. Pipeline's Extract/Clean/Split/Save stages need their purpose,
actual input/output, examples and real-world implications. Preserve the true
differences between newly split documents, preserved imported splits, legacy
conversion, mixed sources and unknown historical evidence.

## Implementation choices

Use the existing React application, design tokens, native disclosures or
small semantic buttons with in-flow help panels. Reuse one accessible help
pattern and typed definitions rather than constructing a tooltip system.
Long text belongs in expanded panels. Keep obvious actions discoverable and
avoid icon clutter or inserting interactive elements inside another button,
link or input label. A control must retain its correct accessible name.

An always-visible wall of definitions would repeat the current readability
problem. Hover-only hints would hide information from keyboard and touch
users. The chosen pattern combines a short visible cue with optional depth.

## Coverage and truth

Audit every deployed navigation route and its meaningful tabs/detail states:
Datasets, Tokenisers, Train, Runs/compare/experiments/one-step/timeline,
Explore, Chat, N-gram, Embeddings, Learning path, Guides, recorder,
Downloads/tasks, Storage, Map, Resources and Settings. Use a coverage ledger
with exact component and control references, observed and source-only states,
existing adequate explanations, gaps, fixes and tests. Do not claim a hidden
state was visited when it was only inspected in source.

No backend behaviour or new training job is required by the help itself.
Opening help must not fetch data, install tools, change settings or start work.
Never describe expected, hypothetical or illustrated values as measurements.
New terminology gets glossary entries. User data stays out of committed
screenshots; test using authored fixtures. Live Outpost remains untouched.

## Acceptance

Keyboard opening/closing, Escape where implemented, focus retention, clear
expanded state, safe local links, both themes and desktop plus390px layout.
Use targeted component tests and real private-fixture browser interaction;
run repository gates before release. An independent agent reviews each
group and the root checks the final cross-page coverage ledger. Update README
with representative actual screenshots and links once verified.

## Owner additions: vocabulary, training and the saved model

The owner added visual vocabulary exploration and detailed training/runtime
memory teaching to this batch. Teach the relationship between source text,
fitted vocabulary, IDs and model rows using real saved rules. Add accessible
length-distribution bars and a selected-piece construction diagram; preserve
revision guards and do not label historical merge counts as current frequency.

Training setup should visualise the selected architecture and show exact
unique weight storage (dtype × unique values), the named training-tensor
subtotal, and saved-file estimates separately. Runtime needs weights plus
inputs/intermediates/cache/runtime overhead; a weights figure is not a total
RAM requirement. Show measured process/device readings separately and explain
the shared-memory Mac case without adding overlapping counters. Trace the
forward calculation, error, gradients and update visually, with direct links
to actual saved-run evidence.

Saved-model exploration should expose actual named parameter shapes, dtype,
unique counts, tied aliases and bounded numeric windows with matching heatmaps
and clearly scoped distributions. Weights are stored learned values; activations
are computed for an input. Reuse exact-step loading, private/archive safeguards,
CPU-only read-only inspection and file-version checks. No arbitrary file paths.

The owner asked whether disk can replace training/runtime memory and requested
a setting if supported. Audit actual code first. Explain disk storage,
memory-mapped input data, OS swap and explicit weight/optimiser offloading as
different mechanisms. Do not expose a cosmetic disk-as-RAM switch, promise a
fit from a weight subtotal, or change the computer's swap settings. If the
current engine cannot safely offload, state that limitation locally and file a
detailed follow-up with real implementation and verification requirements.
