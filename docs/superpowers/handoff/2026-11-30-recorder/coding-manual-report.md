# AI-assisted coding manual and reader corrections

This integrates `lab-4gh.3.6` and the reader corrections from
`lab-4gh.3.7.1` through `lab-4gh.3.7.4` on base `4d4f16d`.
The final nine-file private candidate passed independent reader review.
In the repository, the chapter and the six corrected chapter bodies are
byte-for-byte copies. The reviewed index has one additional chapter row.
The 15 new glossary entries retain their reviewed wording and have unique
names and aliases in the glossary.

## Delivered material

[AI-assisted coding](../../../real-world/ai-assisted-coding.md) is chapter
10 of the existing [real-world manual](../../../real-world/README.md).
The nine copyable prompts cover scope, implementation, diagnosis, diff
review and verification as well as the three audit patterns. The two
labelled flowcharts show permission and evidence flow, and the difference
between active work and durable saved state.

- The integration audit follows Datasets into the API, current worker,
  saved dataset, task board, reload and export/reset rules. Its read-only
  example at `e4338e3` names the stable dataset ID, the derived
  `dataset_build:<dataset id>` key and the per-attempt worker object.
  Cancellation saves a retryable status. A late failure from the earlier
  attempt leaves the retry's saved result alone. The existing server test
  checks that order. The web reconnect examples report the assertions
  actually present. Datasets shows a Failed row and Downloads makes
  a fresh `/api/tasks` read.
- The codebase health audit traces the effect of one prospective wording
  change. The server creates the cancellation error, DatasetDetail shows
  its message, hint and code, and DatasetBuild supplies the controls.
  The web component test checks a mocked sentence. The server cancellation
  test is the place to verify changed server wording.
- The product-quality audit follows the person's task into loading, empty
  and error states, keyboard focus, narrow layouts, useful teaching and
  supported claims. It distinguishes verified defects, usability
  judgements and hypotheses. Its hypothetical Tasks wording example is
  based on the actual dataset link and controls. The reader's optional
  suggestion to name and hold open the active row is deferred, leaving
  the approved example intact.

The manual index offers a small trained-model route and a model-free
finder route. It distinguishes Ollama chat, Outpost's built-in encoder
and the optional local embedding server. The RAG curl example includes
the POST header required by the pinned guard and points to the numbered
`text` and source `citations` in the response. The evaluation lesson
fails unsupported guesses, accepts clarification when its rubric asks
for it, specifies the preceding follow-up turns, and controls overlap
and passage-count comparisons separately. It describes the printed
Outpost reply excerpt as up to 230 characters.

The capstone has an exact additional fixture row and query for two facts,
with source order and a hand-written supported answer. A separate dated
register fixture changes from Available to Booked for the same item and
booking date. The training lesson computes one eight-window step from
four microbatches. The system overview names the exact Chat to Explore
action and the token ID or text fallback. The serving lesson illustrates
queue wait, visible text and decode time within one request. The optional
embedding ranking exercise remains future work in `lab-lf3`.

## Review and verification

The initial [reader review](manual-quality-review.md) found three factual
problems in the existing chapters and an identity/state problem in the
coding chapter. Scoped re-review confirmed their correction and identified
the component attribution, q06 evidence rubric and console excerpt
refinements. A final reader approved the product-quality amendment and
all nine candidate hashes. The released chapter hash starts
`ae68ebc2a7ad`; the approved glossary additions hash starts
`9d25cc3dc6c7`. Private comparison patches, manifests and source and
toy-example logs are under `/private/tmp/modellab-coding-patterns-guide/`.

The private verification ran the six original finder cases, the
two-fact case before and after adding its source, and two follow-up
search rewrites. It also checked the fixture dates and the microbatch
and timeline arithmetic. Outpost API and evaluator details were
read from pinned source at `2ff2e7f1`. The calls remained
unexecuted. The new review pattern's actual screen path was checked
against Model lab source. Private Markdown validation checked 99
local links and matched 16 flowcharts against the Guides input rule.

Focused repository checks covered these entry points.

- `.venv/bin/python -m pytest tests/test_docs.py -q` from `server/`. All 21 checks passed.
- `pnpm exec vitest run src/features/guides/catalogue.test.ts src/features/guides/GuideMarkdown.test.tsx src/features/guides/Guides.test.tsx`
  from `web/`. All 21 checks in three files passed.
- `git diff --check` passed for tracked edits. The new chapter and
  handoff report passed a whitespace check. Content comparison
  confirmed the approved prose and unique glossary insertions.

The existing Guides source catalogue already covers the chapter's
dataset-store link. Integration only adds one reader catalogue path,
which resolves to `/guides/real-world-ai-assisted-coding`. The controller
owns the full suites, built app and browser verification, and the commit.

## Rendered verification

A separate Chromium check built a private archive of `4d4f16d` plus the ten
completed manual integration files. It excluded the concurrently changing recorder
interface. The index and all ten chapters passed in light and dark at 1440×900 and
390×844. Each profile rendered 22 accessible diagrams; all nine prompt blocks
copied their exact displayed text by keyboard. Chapter and outline navigation
focused the destination, and the narrow diagram/code regions responded to arrow
keys. Both existing Guides browser cases passed. There were no page/console errors,
warnings, off-machine requests or horizontal page overflow. The long reader retains
vertical scrolling. These checks used the installed Playwright browser because the
Browser plugin was unavailable.

Exact overlay hashes, commands, measurements and screenshots are recorded in
`/private/tmp/modellab-coding-manual-browser-report.md` and
`/private/tmp/modellab-coding-manual-browser.1LYvJIKU/`. The controller visually
inspected the phone product-quality section and desktop dataset-flow diagram.
All private test ports and processes were stopped. The main working tree still
requires its combined full gates after the recorder UI is stable.
