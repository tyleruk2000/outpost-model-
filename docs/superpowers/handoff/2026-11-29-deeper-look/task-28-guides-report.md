# Task 28, part A — Guides

The work began at `d577b5c`. This report covers the reader, catalogue and flowcharts. The
controller owns the full suite, publication and integration of screen-help links.

## Reader

- The main navigation opens grouped Guide contents and searches the bundled
  documents by words in their paths and bodies. The grouped catalogue covers the
  README, contributing guide, third-party notices and every reader Markdown file
  below `docs/`.
- Each reader has an on-page contents list. GitHub-style anchors account for
  repeated headings and headings containing inline Markdown. Keyboard navigation
  focuses the requested heading, source line or new guide title. Markdown tables
  and source panes contain their own sideways scrolling at phone width.
- The Guide reader and Learning path share
  `GuideMarkdown({ text, sourcePath })`. Screen help can use
  `guideHref(sourcePath, anchor?)` and `guideForScreen` from `guideSlugs.ts`
  without importing reader documents or Markdown dependencies.
- Relative links use the source document's repository path. The app serves
  bundled images and an explicit list of source files, with GitHub-style line
  ranges in the source view. Only the two working Markdown files directly linked
  by reader guides are included as source. They are absent from the contents.
  A missing guide, source or image has an explained state. Code blocks copy the
  original indentation and report a clipboard failure accessibly.
- Markdown HTML, unsupported schemes, encoded traversal and external images
  are discarded or shown as unavailable text. External web links require a
  reader action. Links to the documented default lab address use the reader's
  current lab origin.
- Mermaid loads for flowchart fences and renders using strict security settings,
  the Dagre layout and the active lab's colours and system font. Diagram source
  and author-provided text alternatives are available. Configuration directives,
  asset nodes and HTML are rejected before drawing. Generated SVG is displayed
  as a local image.

## Licence accounting

The registry and published packages gave react-markdown 10.1.0, remark-gfm
4.0.1, remark-parse 11.0.0, unified 11.0.5, Mermaid 12.4.0 and @types/mdast
4.0.4 as MIT. Shipped source maps and installed licence files confirm Dagre
7.0.14, KaTeX 0.18.10, roughjs 4.6.6 and Khroma 2.1.0 are MIT. Khroma gives
MIT in its licence file. DOMPurify 3.5.0 offers Apache-2.0 or MPL-2.0 and the
notices select Apache-2.0.

Mermaid's upstream install graph includes ELK 0.12.2 (EPL-2.0 or
GPL-3.0-or-later). The version-scoped pnpm override removes it. A clean
`pnpm install --frozen-lockfile` contained no ELK package and compiled the
reader. The Vite dependency resolver includes Mermaid flowcharts and Dagre;
it excludes the other diagram definitions, their generated parser and the
unused ELK, grid, swimlane and CoSE layouts. The built JavaScript source maps
contain zero source paths from the ELK or CoSE engines.

The licence decision remains open. github-slugger 2.0.0 and Mermaid's
@ungap/structured-clone 1.4.0 both use ISC and are present in the runtime
bundle. ISC is permissive and already used by the lab's D3 stack, but these
new required packages fall outside the newer handoff's MIT/BSD/Apache list.
Mermaid also installs additional ISC D3 modules and D3's permissively
licensed transitives, including delaunator and internmap (ISC) and
robust-predicates (Unlicense). Delaunator, internmap and robust-predicates
were absent from the shipped source maps. The licence exception remains for
the controller to resolve with the owner.

## Verification

- The initial targeted tests failed while the reader imports were absent.
  The renderer tests exercise headings, GFM tables, lists, task lists,
  footnotes, glossary linking, code copy, known images, safe URL handling and
  the rejected diagram state. Reader tests cover the full catalogue, body-text
  search, empty results, focus, known source lines and missing source. The
  latest focused reader and renderer run passed all 13 tests.
- The corpus test uses the same parser and routing rules as the web reader
  to resolve actual documents, source files, images and section links. The
  separate server test compares the grouped manifest with the repository.
  At this checkpoint the manifest contains three Part C reader files awaiting
  a parallel update. The corpus run passes the inventory check and reports
  four missing destinations, all to `chat-and-generation.md`,
  `standard-tools.md` or `storage-and-timing.md`. The combined Python docs
  and catalogue run reports 20 passes and two failures for those same files.
  Rerun both after the documents arrive.
- Built Chromium used the real temporary lab at 390 px in both themes.
  The two Guides journeys passed again in 5.4 seconds with external requests blocked, no browser
  errors, keyboard search and navigation, image decoding, clipboard copy,
  source line selection and a theme-coloured flowchart. The first visual check
  led to a fix for stretched diagrams and a clipped desktop title. A second
  desktop and 390 px visual check confirmed native-size readable diagrams and
  the visible desktop title. The temporary Python servers were stopped.
- `pnpm typecheck` and a clean `pnpm build` passed. The largest diagram chunk
  measured 436.29 kB and the main app entry measured 433.00 kB, with no size
  warnings in the measured production build. The non-diagram browser journey
  did not fetch Mermaid. In development, Vite returned 200 for the imported
  README and 403 for an unlisted repository file. A fresh installation without
  ELK also drew the real flowchart through the Vite development server with
  external requests blocked. Development prebundles Mermaid's CommonJS
  dependencies through the same flowchart-only resolver.

## Review corrections for lab-hny.28.33–35

- Source files draw each line as a block. The source pane holds the longest
  line and scrolls horizontally within the screen. Chromium reproduced the
  old failure at 390 px, where the tops of lines 8–12 did not increase.
  Both themes now check increasing row positions, visible first and last
  selected lines, focus on line 8, and bounded pane and page widths. The
  two browser journeys passed in 5.6 seconds, and the lab shut down.
- A cold, isolated Learning path test run previously collected zero tests
  because Vite declined the glossary import. The allowlist adds the exact
  architecture, glossary and learning path files. Isolated uncached and
  normal runs each collected and passed all three tests. A fresh Vite
  server returned 200 for those three files and 403 for an unlisted working
  spec and an unlisted server source file.
- Paths for nested screens follow the app's registered route shapes and
  preserve queries and fragments. A link to the default lab address uses the
  current installation's origin. Readable API paths open with ordinary
  browser GET navigation. The documented POST-only examples use commands,
  and Markdown renders a POST hint if one is authored as a link. The tests
  failed before the fix and now distinguish native navigation from router
  navigation and reject unknown paths and encoded traversal.
- The complete Guides and isolated Learning path group passed 20 tests after
  the Part C guides and heading references were in place. The source list
  includes the example README and configuration and the linked storage and
  chat code. The Python docs and catalogue group passed 22 tests. Typecheck
  and build passed with no chunk warnings. The optional standard-tools
  notices are in `THIRD-PARTY.md`.
  The licence decision for the new Guides package dependencies remains
  tracked in lab-hny.28.25.

### Second check of API destinations

The reader opens the network-mode model list, prepared dataset samples and
saved neuron layers as readable GET links. Their three Markdown tests failed
before the correction. The browser reads its API path inventory from
`guideApiPaths.json`. A new server test compares that inventory with all
50 registered GET endpoints in the app's network-mode OpenAPI metadata,
using a temporary data folder without starting a listener. It also failed
before the three routes were added. The existing rules for POST commands,
unknown paths and encoded traversal still apply.

After the correction, all 20 focused Guides tests, both Python Guides tests
and the TypeScript check passed. The full application gates remain with the
controller.
