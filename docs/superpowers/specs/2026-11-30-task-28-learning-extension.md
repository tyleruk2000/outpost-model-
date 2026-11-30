# Task 28 learning completion: design decisions

This extends the approved Deeper look Task 28 brief with the owner's explicit
requests for learning from zero, extensive visual explanations, real calculations
and a practical path outside the app. The owner authorised routine design choices
and asked that questions be left until the end. These implementation choices are
the controller's decisions, not a new approval attributed to the owner. Build only
after Tasks 30 and 31; later programme applications still need their own design.

## The learning experience

Keep the existing application and visual tokens. Each screen should answer what
it is for, what the person should do first, what that action reads or changes,
where its result comes from and how to interpret it. Offer a small experiment
and a question to check understanding. Put the first explanation near the control;
use expandable detail for the complete mechanism, arithmetic and code. Distinguish
configured defaults, estimates, measured values, actual run choices and missing
information. Do not describe training, validation and task evaluation as the same
thing. Describe each tokeniser's real behaviour without changing existing models.

Every diagram explains a process or displays actual returned values. Empty labs
show an honest path to obtaining a checkpoint. Do not invent token IDs, weights,
loss curves, embedding coordinates or benchmark figures to fill the page. The
existing toy neuron and illustrative token-ID flow are replaced. Concept diagrams
with words and arrows remain appropriate.

## Guides from the same files

A lazy-loaded Guides area renders the README, CONTRIBUTING, THIRD-PARTY and every
reader document under docs, excluding the working material under docs/superpowers
from its contents. Keep one source of text. Support headings and stable duplicate
anchors, tables, fenced code with copy, lists, images, local document/source links,
search, grouped contents and an on-page contents list. Every screen links to its
guide and each guide links back to its relevant screen. First glossary mentions
link to their definitions without rewriting code blocks, existing links or headings.

Use a maintained Markdown parser for the full documents rather than extending the
small ExplainPanel parser into another language implementation. The controller's
choice is react-markdown with GitHub-flavoured Markdown; verify and pin installed
versions. Keep raw HTML disabled and preserve safe URL filtering. A separate lazy
renderer serves Guides and the Learning path, keeping ExplainPanel's small entry
bundle. Mermaid may render locally bundled conceptual box diagrams, with strict
security, no external assets, locally themed colours, and a text description/source
alternative. Load its heavier code only when a document contains a diagram.

Only build-bundled, known document/source/image paths may be opened. No arbitrary
server filesystem reader. Explicitly linked technical evidence can open as bundled
source without putting working reports in the learner's main contents. External
images must not cause automatic network access. External links are a deliberate
reader action. Search and navigation work offline, by keyboard and at 390 px.

Primary library references checked 30 November:
[react-markdown](https://github.com/remarkjs/react-markdown) documents its safe
URL defaults and component/plugin extension points;
[Mermaid usage](https://mermaid.js.org/config/usage) documents strict rendering
with HTML labels encoded and click behaviour disabled. These are integration
constraints, not substitutes for checking the built page.

## One real neuron, then a layer

Select an accessible saved GPT, its step, a prompt, a token position, a layer and
one MLP neuron. Return its actual normalised input vector, full weight row, bias,
products, sum, actual linear result and GELU output. Use the saved model's own
modules and a request-local Capture, without mutating weights or installing shared
hooks. Show a flow from inputs through weighted contributions to the result, with
an inspectable chart and complete table. Then explain how all neurons form a
layer and how the MLP projects back into the residual stream. Changing the prompt
is the first experiment. The learner does not need invented slider values.

A dedicated calculation route avoids widening every active-neuron response. The
server opens the selected checkpoint through existing adapters and validates the
same context/ID/position bounds as inspection. An attention-only model has no MLP
and gets an explanation instead of a fabricated neuron. Calculation and standalone
reproduction must agree with the real module within stated floating-point tolerance.

## Outside the app

Add a small independent standard-tools example and guide: local text documents,
a document-level holdout, an actual trained subword tokeniser and causal language
model, saved files, a fresh-process reload, measured evaluation and generation.
Use an isolated pinned environment; do not add these libraries to the teaching
server. Run the example with tiny settings and record exactly what was exercised.
A second small adapter example preserves the loaded model's tokeniser. Explain
where a compatible pretrained checkpoint can replace the locally saved one.
No gated model download or upload is required for the verified example.

Explain the distinct purposes of scratch training, fine-tuning, embeddings,
retrieval, inference and task evaluation. The existing lab can teach shared
mechanisms without pretending to implement the later tuning/embedding products.
The export guide records the measured GGUF incompatibilities. More data, a bigger
configuration and more compute are requirements to reason about, not guarantees
of a useful model. Keep personal learner details out of reader documentation.
