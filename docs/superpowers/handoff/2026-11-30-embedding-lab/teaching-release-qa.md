# Frozen teaching release browser QA

The production build and all 28 browser checks passed. The candidate was `/private/tmp/modellab-teaching-release-wmy9y2b7`, base `d1d24990d6a41469a2f267408dd233fce293689f` plus the release manifest's overlay. The Browser plugin was unavailable. The repository's Playwright Chromium tested the production build at 1440 × 1050 and 390 × 844 in both light and dark. Each theme and width combination ran all seven flows below.

## Findings

- The new Dataset split help introduces accessible names containing “Dataset split”. Existing substring selectors consequently matched the select, help button and help region. The exact select label worked for all browser checks. The controller's test-only correction adds `{ exact: true }` to two selectors in `e2e/dataset-viewer.spec.ts` and one in `e2e/saved-tokeniser-origin.spec.ts`. A source search confirmed all three use the exact form. The full repository e2e gate is separate from this browser matrix.
- The bundled README dataset image shows only the help copy, while the alt text refers to the saved text viewer. It loads correctly. The fresh capture includes the help, selector, split diagram and authored text in one image. The screenshots below are outside source and available for review.

## Production browser checks

| Surface | Observed result |
| --- | --- |
| Guides → Chat from Terminal | Keyboard open from the index focused the new guide heading. All three diagrams loaded. The run command copied byte-for-byte as rendered. The client source link reached `/guides/source/examples/lab_chat.py`, focused the heading and showed the actual Python. The parent Chat and generation guide linked back to the lesson. |
| Guide → MLflow tracking | Direct route rendered the new lesson. All three diagrams and the comparison image loaded. The viewer command copied byte-for-byte as rendered. Both manual-training anchors led to their intended focused sections. The `record.py`, `serve.py` and optional-project README links opened the corresponding bundled source views. |
| Guide → Spark | Both added diagrams loaded with the active theme's ink token. The complete-script link opened the implementation with `spark_rows`. Spark linked to the data-platform guide, which linked back to Spark and into the MLflow lesson. |
| Guides → Model lab README | New saved vocabulary, split-help and MLflow comparison assets decoded after scrolling their lazy-loading slots into view. |
| Dataset → View data | Keyboard Enter opened split help and Escape closed it and returned focus to the help button. Opening and closing help preserved the Training choice and its exact saved text. Selecting Validation loaded the expected held-back text and wording. Pipeline opened by keyboard and showed the splitting explanation. |
| Tokeniser → Browse the saved vocabulary | Keyboard Enter opened the saved vocabulary. Bar tracks shared the same origin and width, with proportional fill widths. Space selected a byte length and kept its focus. Enter on the saved ID displayed the actual join operands and recorded pair count. Clearing the filter reset the pressed state. |
| Train → Memory and saved files | The causal GPT estimate showed the nominal full-context cache payload. Keyboard Enter expanded the explanation, including backing-storage and working-memory caveats. The displayed exact weight multiplication held, and the fresh desktop capture shows 122,624 × 4 = 490,496 bytes. The native training-data selector exposed “Read token windows from disk” and accepted the mapped choice. |

The route and rendered heading checks passed, and there was no Vite error overlay or document-width overflow on the checked surfaces. The final browser run logged zero console warnings or errors, uncaught page exceptions, HTTP error responses or out-of-origin browser connection attempts. Browser routing allowed only the private loopback origin. The server also logged no exceptions or HTTP errors.

## Source and recorded evidence checks

- Chat guide flags, output field names, sampling budget, comparison and reconstruction status handling were checked against `examples/lab_chat.py` and the reviewed command report. The report's recorded same-model sample supports the 17 retained prompt IDs, first decision percentages and position 16. The browser rendered the lesson and source, and this QA did not generate replies.
- The MLflow guide and optional project README were checked against `record.py`, `serve.py`, the comparison acceptance receipt and the final correction report. The sequence uses the practice lesson, manual paired request and optional environment. The report confirms the labels, 24-update pair, measured metric values, display rounding and local-only viewer configuration. The guide's screenshot rendered in Model lab. The external MLflow viewer was not started during this integrated QA.
- Spark's `spark_rows` and worker configuration match the selection, order, iterator, two local worker threads, SQL shuffle partitions and disabled adaptive execution explained in the guide. The written result is separately checked and has a receipt. The shuffle diagram labels the example as illustrative, and the guide distinguishes it from measured Spark plan or per-task evidence. No Spark process was launched.
- The FP32 and nominal cache arithmetic match `server/modellab/kinds/memory.py`. The training data reader opens NumPy mappings in read-only mode per `server/modellab/datasets/shards.py`. This QA selected the option and verified its teaching UI without starting training.
- Eleven literal shell blocks parsed with `/bin/sh -n` across the Chat, MLflow and Spark lessons and optional MLflow README. Their 27 local file destinations existed. The browser checked the learner-facing route links above. External official-documentation URLs were not visited.

## Evidence

- Build log at `/private/tmp/modellab-teaching-release-browser-build.log`. Command from the frozen candidate was `pnpm --dir web build` and it exited zero.
- Browser log at `/private/tmp/modellab-teaching-release-qa-browser-verified.log`, with 28 pass lines and `PROBLEMS []`. Reproduction script at `/private/tmp/modellab-teaching-release-qa.cjs`.
- Server log at `/private/tmp/modellab-teaching-release-browser-server.log`. It confirms clean shutdown of the owned loopback process after the run. Explicit candidate `PYTHONPATH`, network mode off and the confirmed fresh `/private/tmp/modellab-teaching-browser-data-*` folder kept this check isolated. The fixture was a newly authored river notebook, a real private dataset and a byte-pair tokeniser fitted in that temporary lab. No owner data or services were used.
- `/private/tmp/modellab-teaching-release-qa-assets/dataset-split-help.png` shows the viewer, opened help and saved text.
- `/private/tmp/modellab-teaching-release-qa-assets/vocabulary-overview.png` shows aligned length tracks and the selected length.
- `/private/tmp/modellab-teaching-release-qa-assets/vocabulary-construction.png` shows the actual selected six-byte rule and count.
- `/private/tmp/modellab-teaching-release-qa-assets/train-memory-expanded.png` shows the expanded memory explanation. This evidence capture used a taller 1440 × 1500 viewport to fit the full panel.

No production source or bundled images were changed for this check. Rendered coverage was repository Chromium on this Mac, including a mobile-sized viewport. The controller owns the separate full server, web and repository e2e gates.
