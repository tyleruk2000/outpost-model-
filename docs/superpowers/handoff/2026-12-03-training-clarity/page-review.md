# Teaching quality: entry-page review

Owner request: remove vague, repetitive or decorative material and make each
page explain what its evidence means, why it matters and what to do next.
This review is tracked by `lab-sf8.13.10`; it is not a declaration that every
saved-model, error, guide chapter or interaction state has been reviewed.

## Method and limits

Root opened all 25 main route/kind entries in actual Chromium at 1440 × 950
against the tenth live release. Browser plugin was unavailable. Reads were
allowed; writes and external requests were blocked. No owner data was changed.
All 25 main regions rendered without page errors or horizontal overflow. The
guard blocked the existing GPT estimate and Explore inspection POST requests;
those missing calculations are a deliberate audit limit, not product defects.
Visible text, headings, action destinations and first-viewport screenshots were
captured privately under `/private/tmp/modellab-page-review`. Owner text is not
copied into this report or screenshots committed to the repository.

This pass read each entry's visible content. It is not a full visual assessment
of every off-screen panel. The current fixes use separate disposable runs for
real calculations and keyboard, narrow-width and theme verification. Remaining
saved-detail, empty/error and instructional-diagram checks stay explicit below.

## Findings by entry

| Entry | What the first reading communicates | Action / remaining check |
| --- | --- | --- |
| Datasets | Text preparation precedes learning; sample and ZIP actions are visible. | Explain that HF and local sources share one list; added in this increment. Audit full viewer and failed preparation separately. |
| Tokenisers | Text becomes IDs used for a lookup. | Intro omitted the available whole-word option; corrected. Saved vocabulary and unfamiliar-piece explanations still need the deep-state pass. |
| Train: GPT | Training predicts, measures error and adjusts numbers. | Current field explanations repeat definitions without choice consequences. `.8` covers all controls; `.6` brings post-training memory before Start. |
| Train: scratch embedding | Opens with field-station story and an unfamiliar model name. | `.8` names the embedding model explicitly and explains controls. `.9` connects own documents to prepared training relationships. |
| Train: MiniLM | Assets and prepared pairs are required, but “encoder” is assumed. | `.8` explains pretrained embedding adaptation and required inputs. Keep readiness checks explicit. |
| Runs | Records and saved steps have a clear purpose. | Deep review must distinguish missing validation from zero error and explain comparisons for different kinds. |
| Explore | Prompt → model → next-piece chances is clear. | Initial inspector calculation was blocked by this audit. Revisit actual model/attention states, legends and raw-cell explanations on a disposable run. |
| Chat | Repeated next-piece generation is clear. | Retain selected-reply identity and real context; assess fresh/captured reply views and resource scopes separately. |
| Tiny | Initialisation and capture actions are distinct. | `.7` removes the fixed network drawing from the primary evidence and shows what changed; lesson/Explore retain it. |
| Coding laboratory | Bundled example, input/target table and Python editor are visible. | Distinguish the bundled walkthrough from edited source and real run output in the deep pass; never imply static values came from arbitrary edited code. |
| Follow one example | Saved model and example selection precede a lesson. | Technical terms “next recorded batch” and “first token offset” need context at selection. Check session expiry and saved-window provenance. |
| Learning path | First action leads to a real Tiny experiment. | Change “starting network” to “starting weights” to match the new default. Deep lesson-by-lesson review remains. |
| Guides | Searchable reading catalogue. | Check chapter promises against actual actions, especially naming and initial/default states. Catalogue coverage is not chapter verification. |
| N-gram | Explicit counting process, actual history definition and count purpose. | Review saved-model probability and smoothing tables, unknown inputs and held-back results. |
| Embeddings Prepare | Field-station example dominates; own data hidden after catalogue. | `.9`: make own data and training routes obvious; explain encoder = embedding model. |
| Embeddings Inspect | “No scratch encoder yet” assumes the very concept being taught. | `.9`: plain model names and direct next action; saved encoder/MiniLM readers need later deep-state review. |
| Embeddings Evaluate | Same naming problem; recorded example and local setup differ. | `.9` fixes entry terminology. Deep pass must distinguish a saved public example from a newly measured evaluation. |
| Knowledge-base lab | Four stages show documents → retrieval → input → answer. | “Short encoder preset (48 / 8)” is unexplained at entry; explain the units and purpose before asking for a choice. Review no-RAG comparison and source/error states. |
| Model microscope | Empty-state run selection has a next action. | Stage tabs expose technical nouns before their purpose. Check each stage with a real checkpoint and absent evidence. |
| Outpost recorder | Outpost, Ollama and recorder roles are stated. | Three adjacent explanations repeat the same flow; keep one short explanation with the real architecture and deepen on demand. |
| Downloads and tasks | Current work and no-work states are clear. | Generic source/transfer/local-files lesson precedes actual status; reduce the repeated orientation while preserving source and failure guidance. |
| Storage | Disk scope and location meaning are explicit. | Generic training-to-storage lesson adds height before disk information. Keep scope warnings beside numbers and defer background. |
| Map | Clearly labelled static application structure. | Inspect the selected model-type wording: text generation is not every model's job. Keep static structure distinct from activity evidence. |
| Resources | External/local destinations and checked date are explained. | “Choose topic → find resource → compare” repeats obvious navigation. Replace with compact purpose and useful task-based links. |
| Settings | API access consequences and reset purpose are explicit. | Generic API lesson should not bury settings. Retain security and deletion consequences at the relevant actions. |

## Acceptance standard for follow-up changes

- An entry answers **what can I do with my own data?** before a named example.
- Each diagram answers a concrete question. Label static structure, actual
  measurements, examples and unavailable evidence; colour alone is insufficient.
- Explain the operation using the selected input, then define the technical term.
  A glossary definition alone does not explain its role in the experiment.
- Keep one concise orientation; put detailed background on demand near its action.
  Do not remove the depth the owner asked for or replace it with vague slogans.
- Read-only exploration must not start training or external work. Preserve model,
  checkpoint, example and privacy selections across the explanation.
- A follow-up needs actual saved and empty/error states, keyboard interaction,
  desktop and 390 px views, relevant tests and an independent review. Record
  which states were observed and which still require a check.
