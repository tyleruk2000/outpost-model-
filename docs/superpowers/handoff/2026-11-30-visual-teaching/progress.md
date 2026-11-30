# Visual teaching and Chat explorer

Owner-authorised follow-up on main, 30 November 2026. Tickets: `lab-74c` (desktop teaching review) and `lab-qax` (actual Chat reply walkthrough). This builds on the completed learning-clarity batch; it does not reopen the embedding or other later-project designs.

## Reading and interaction design

The first screen should answer what this page does, why it matters and what to try. Keep essential definitions visible. Show processing in reading order, with labelled arrows and concrete inputs and outputs. Keep the full explanation and code available in clearly labelled keyboard-operable disclosures. Colour supplements labels; it must not be the only way to understand a diagram. Avoid automatic animation. Existing controls and data stay real; illustrative diagrams must not imply measured results.

Desktop is the primary target: 1694 × 1181 (the owner's screenshot), 1440 × 900 and 1920 × 1080. Also retain the existing 390-pixel layout requirement. Review content and actual controls, not just whether the page overflows.

## Work and review plan

1. Shared LearningGuide/LearningFlow: compact definition, visual process and first action; retain examples and fuller teaching on demand.
2. Shared ExplainPanel: input → operation → output, with separate explanation and Python disclosures.
3. Review each main navigation route and representative populated detail pages. Correct local barriers that shared changes cannot fix, including Train controls, experiment catalogue, learning path, resource instructions and tokeniser introduction.
4. Improve Runs' chart reading key and Explore's diagram legend, retaining exact scale definitions.
5. Implement Chat's actual per-token walkthrough (`lab-qax`): preserve generation settings, record the sampled draw without consuming an additional draw, and reconstruct internals only against the same checkpoint revision and exact preceding token context. Distinguish recorded evidence from reconstruction. Keep private inputs out of URLs; inspect only on deliberate request.
6. Independent code review, focused tests, all repository gates, isolated browser journeys, then deploy a frozen reviewed snapshot to the existing local/LAN service without changing its data.

## Baseline evidence

Private copied test data and a completed four-step real checkpoint; no owner data writes. Twelve routes at 1694 × 1181, zero browser errors. Datasets table began at 624 px, Tokenisers table at 702 px, Explore prompt at 697 px. Train's dataset selector began at 1210 px, below the viewport. Datasets' guide was 461 px tall and its explanation 649 px tall.

Baseline: `/private/tmp/modellab-desktop-before-TKyS34`. An intermediate shared-component browser pass covered 48 page/viewport combinations without browser errors or horizontal overflow. It moved the Datasets table to 358 px and Explore prompt to 412 px. These are intermediate measurements, not the final release checks.

## Status

Implementation and route review in progress. No claim of final verification or completed Chat implementation yet. Final file ownership, route coverage, independent review and release evidence will be recorded here before deployment.

## Review findings resolved during this batch

- Compact guides initially hid their basic definitions. Added short visible definitions of datasets, tokenisers, training, runs, checkpoints and Chat.
- A Markdown opening sentence could be split inside formatting. Keep any formatted opening paragraph intact.
- Runs' optional marker explanation could be empty without checkpoints or a vocabulary count. The scale explanation now remains available in that state.
- The visual line key used two equal-width samples. Its vector and share samples now differ; labels and the complete scale definition remain available.
- The first complete server run found five archive/external-storage regressions (2,404 passed, five skipped). On macOS, statting a descriptor alias can report a different device from statting the actual open file. Version capture now uses the exact descriptor read by the checkpoint loader. Storage, neuron-lesson and Chat regression tests passed; the full final server rerun is pending.
- Chat links must work over ordinary home-network HTTP, keep conversation inputs out of URL history even when edited/resubmitted, and label ordinary Explore as a fresh calculation. Independent review checked these separately from the revision-bound Chat trace.

## Coverage and boundaries

The browser route inventory includes Datasets and its overview/data views; Tokenisers and a ready tokeniser; Train and guided experiments; Runs and a populated run; comparison and timeline empty states; the real one-step view; Explore and its walkthrough; Chat; N-gram lab; Learning path; Guides and a walkthrough article; Downloads; Storage; Map; Resources; Settings; Outpost recorder. Source readers deliberately show source, while articles render diagrams and navigable headings. Checks use copied fixtures and do not modify the owner's datasets, live Outpost or Ollama.

Independent secondary-page checks cover keyboard disclosures, Map layer selection, guide search, and larger long-form reading text. The preserved detail remains available; this pass does not claim that every possible model, dataset or article state has been visually exercised.

## Final verification

- Complete server suite: **2,409 passed, five skipped**, 183.09 seconds. Frozen candidate log: `/private/tmp/modellab-visual-server-final.log`. Checked final server files against the frozen hashes after the run.
- Complete interface suite: **1,062 passed** across 86 files. Type checking and production build passed. Logs: `/private/tmp/modellab-visual-{web,typecheck,build}-final.log`.
- Browser journeys: 20 passed in the complete run; the two guide journeys initially expected the README to contain no diagram. Moved the lazy-loading check to the prose-only index and added an actual rendered-diagram check. Both corrected journeys passed in light and dark themes. No product fix was needed for this test expectation. Logs: `/private/tmp/modellab-model-assets-browser-cux00cwq/browser.log` and `/private/tmp/modellab-visual-guide-browser-final.log`.
- Final desktop review: **100 route/viewport combinations**, 25 routes at 1694×1181, 1440×900, 1920×1080 and 390×844. Zero browser errors or horizontal overflow. Keyboard checks passed for disclosures and actual saved-text/token viewing. Measurements and screenshots: `/private/tmp/modellab-desktop-final-4iDJcI`.
- At 1694×1181, Datasets' table moved from y624 to y358; Tokenisers' table from y702 to y358; Train's dataset control from y1210 to y463; Explore's prompt from y697 to y412. The core page guide is 195 px tall. These are layout measurements on copied fixtures, not performance claims.
- Real Chat browser checks used a saved four-step test GPT, including sampled chances, interval marker, calculation navigation, private-memory handoff and refresh expiry. The README's new Chat screenshot shows that actual fixture, not an invented reply. Updated Datasets and Train screenshots also use copied sample data.
- Independent reviews covered shared guides, explanations, secondary pages, Train, root chart/tokeniser changes and both Chat server and interface. The archive regression and all reported review findings were resolved.

Implementation is complete and reviewed. Deployment uses the frozen built candidate and preserves the owner's data. Outpost and the stopped Scotty service are unchanged. `lab-uop` remains a separate resource-report follow-up; later model projects are not part of this batch.

## Local rollout

Released implementation commit `bec6ee4` from the verified snapshot. The owner service is running on `http://127.0.0.1:8321` and `http://192.168.1.232:8321`. A real home-network browser opened Datasets, Train and Chat at 1694×1181 with zero errors or horizontal overflow; local HTTP returned 200. The check performed no dataset changes or message generation. Existing data was preserved. Tickets `lab-qax` and `lab-74c` are closed.

## Follow-up: why each stage exists (`lab-c6h`)

The owner requested another review with a reason at every stage. Added short visible purpose statements to all shared LearningFlow stages: the eleven page guides, twelve lessons, tokeniser detail, paired experiments, checkpoint calculations, n-gram fitting and probabilities, storage locations and Outpost passage collection. The nested training diagrams and Chat decisions also explain purpose. Chat's detailed calculation view has an exhaustive mapping for all 21 actual trace operations, including disabled-residual alternatives. `FlowStep.why` is required so future callers cannot silently omit the explanation.

Independent review checked all trace IDs against the server, the architecture switches and the gradient/update explanations. It corrected Chat wording that could have implied training scores only one position at once, and clarified that loss measures prediction penalty rather than a distance to a correct model. Reasons stay beside their stages without requiring hover or an extra disclosure. README and the dataset screenshot were refreshed. Verification and local rollout are recorded below after completion.

Follow-up verification: 2,409 server tests passed (five skips); 1,062 interface tests passed; type checking and production build passed. All 22 browser journeys passed. The 100 route/viewport review again reported zero errors and zero horizontal overflow. Sources: `/private/tmp/modellab-why-{server,web,types,build}.log`, `/private/tmp/modellab-model-assets-browser-s8gop_u8` and `/private/tmp/modellab-desktop-why-j8wVFQ`. Product files were compared with the tested candidate before committing.
