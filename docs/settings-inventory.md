# Settings inventory

A working record for developers, not a learner guide. It lists every control in the web
app and says, for each, what it does in the code and how much of the owner's rule it met
on 5 December 2026: "I don't want a setting that doesn't explain exactly what it does."
The tables below are that audit, as it was read; the mechanism that came out of it is
described first.

## The mechanism, and what is still to do

- **The registry.** `web/src/content/controls/` holds one explanation per control id, in
  one file per feature (`train.ts` first, ids starting `train.`), gathered by `index.ts`
  for the app. The type (`types.ts`) makes every part of the rule a required field:
  `short` (what it changes, naming the mechanism), `up` and `down` or `choices`,
  `defaultValue` and `defaultWhy`, `range`, `term` (checked against `docs/glossary.md`;
  `null` with a `noTermReason` for a name the lab made up), `measured` (recorded, live or
  the server's own text) or `notMeasured` with the reason, and `source`. A button that
  acts has `does`, `undo`, `connectsOut` and `source`. `web/src/content/controls/README.md`
  says how to write and wire an entry, and which files each agent may touch.
- **One component.** `web/src/components/ControlHelp.tsx`, built from `ContextHelp`: the
  short line always visible and read with the control through `aria-describedby`, the
  rest one action away in the in-flow `ContextHelp` panel (keyboard, click and touch;
  Escape returns focus; no fetch). `<Explained id="…">` wraps a field and sets
  `data-explain` (or `data-action` for a button that acts) on the element that spreads
  its argument. It replaced pattern H1 (`settingGuidance`/`ControlAdvice`, deleted); the
  server's own field text, which H1 used to hide, is shown under "The server says" where
  an entry points to it (context length, gradient clipping, the break-it switches). The
  glossary link for a term is worked out when a panel opens, from the app's own copy of
  the glossary.
- **The drift tests, per feature.** `web/src/content/controls/controls.test.ts` runs
  `scripts/settings_inventory.mjs` over `web/src` and, for each feature on its own
  (`CONTROLS_FEATURE=<feature>` runs one), holds one rule: every control, every
  acting button and every link that downloads or exports is linked to a registry entry,
  or is a button exempted with a counted reason in `exempt/<feature>.json`. A link acts
  when it has `download`, is marked `data-action`, or is an `<a>` whose address names an
  export or a download (`…/export`, `?download=`); it stays a real link, so it can be
  opened, copied and middle-clicked. It also fails on a missing or empty field, a term
  missing from the glossary, a label that differs from the control's, a lazy short line,
  a missing source file, a recorded number its document does not hold, a default's reason
  with no source, an unused entry, or a stale `registry/<feature>.json`. Each feature's
  entry file is loaded separately, so one that does not compile fails only its own
  feature. `web/src/test/explained.ts` (`expectEveryControlExplained`) is the render-time
  half: each screen's test checks that every linked control on the page is described by
  its own drawn help and named as its entry (or, for one of several alike controls, as
  its label followed by its row). `server/tests/test_controls_registry.py` checks every
  model kind's server-defined fields against all `registry/*.json`: each is explained,
  and the entry's label, default, limits and choices agree with the server.
- **Shared components explained by their callers.** `TokenStrip`, `BarList` and
  `SignedBars` mean something different on each screen, so a caller that lets a token or
  row be chosen passes a literal id (`explain`, `action`) or, for a row that only selects,
  `noExplain` with a reason. The script records each call site (`PASSED_LINKS`), so the
  drift test checks every caller.
- **What "acts" means to the script.** A button's click handler is read as code, without
  comments or string text. It acts when a function it calls, or the handler itself, has
  an acting verb in its name (save, start, delete, send, export, reset, mutate and the
  like; a React state setter does not count, nor does what it is given), or another name
  in it starts with one. A tab, disclosure or `navigate(` button is left out only when its
  handler does not act and, for a disclosure or navigation, calls nothing but state
  setters, `navigate` and focus; anything else needs an entry or a reason.
- **Where it stands (5 December 2026, evening).** No control is pending: the pending lists,
  their ceilings and the draft texts are gone. The registry holds **816 entries: 498
  settings and 318 actions**, in 25 features. **311 buttons are exempt** (304 keys in
  `exempt/*.json`): 82 view, 76 selection, 65 paging, 56 navigation, 32 disclosure. The
  script finds 1,151 records (`--counts` gives the split by folder); 793 control and button
  records are linked to an entry, 24 of them at the call site of a shared component. A
  spot check of 45 exemptions across 14 features against their handlers found each only
  shows, pages, selects, discloses or navigates; reading from the lab's own server to show
  something (a status, a preview, a deletion preview) is counted as showing.
- **Method, honestly.** Every entry was written from the source: the control, through
  `web/src/api`, to the line in `server/modellab` where the value takes effect. On
  5 December every screen this machine can reach was also walked in a real browser (see
  "Browser walk" below): that checks that each linked control shows its line, opens its
  help by keyboard and fits at 390 px, and how the screen reads. It does not check that
  the wording is true; that is still the source review's job. Screens that need the Mac's
  GPT-2 or Qwen files, MiniLM assets, Docker, Ollama, network mode or a network download
  were reached only in their empty or unavailable state, or not at all; the walk says which.

The rest of this record is the audit as read on 5 December, kept for the line-by-line
findings that the remaining screens will be explained from. The help pattern names
(H1 to H9) and the gaps describe the app before the mechanism above.

## Browser walk (5 December 2026)

**Method.** The web app was built (`pnpm --dir web build`; once before the fixes below and once after) and served by its own
server on a spare loopback port with a temporary data folder, as the end-to-end suite does;
the owner's lab and `data/` were not used. Real small fixtures were made through the app's
own API: two datasets of authored text, a character tokeniser, two Tiny GPT runs (6 and 3
steps), a bigram model, a Tiny laboratory run, a knowledge snapshot, search and answer
comparison, and a debugger capture. Playwright scripts (kept outside the repository) opened
each state at 1440 px and 390 px, in the Light and Dark themes, with every `<details>`
opened, and for every visible element with `data-explain` or `data-action` checked: (a) its
`aria-describedby` names a visible short line inside the `ControlHelp` for the same id;
(b) the help button opens by Enter, the panel shows the detail, Escape closes it and focus
returns to the button (Light theme, both widths); (c) the page is no wider than 390 px with
help closed and with each help open; (d) the short line is not clipped, off screen or over
its control; (e) the control's accessible name is its entry's label (or a choice, or the
label followed by what tells it apart). It also listed every visible interactive element
with no link and no `data-no-explain`. Full-page screenshots at both widths were read by eye.

**Totals.** 119 screen states were reached, each at 1440 px and 390 px, in the Light and Dark
themes (the lesson pages, the microscope stages and the knowledge Ollama state in Light only). 375 registry ids were seen live (the theme switch aside), about 5,600 control
checks in all, and about 2,300 help panels were opened by keyboard. On the build after the
fixes below, every visible linked control had its own visible short line, every help opened
with Enter and closed with Escape back to its button, and no state scrolled sideways at
390 px with help closed or open. The checks that still flag something are listed in the
table as accepted, with the reason. The fixes added seven entries to the counts under "Where it stands"
(four Tiny laboratory buttons, one Explore button, one debugger button and the coding
laboratory's editor, which the inventory script now sees as the wrapper `PythonEditor`),
and gave a button's entry an optional `technical` field, shown as "In detail", so its
visible line can stay one or two sentences.

**What was found and done.**

| Screen / state | Reached? | Controls found live | Problems found | Fixed / ticket |
|---|---|---|---|---|
| Datasets list and detail (Overview, View data, Statistics, Build report, Pipeline, Export) | Yes | 10 | None | – |
| New dataset: each of the 10 source types, Hugging Face tab, cleaning steps, processor, private mark | Yes | 42 | Make dataset's line was a 9-line paragraph; Cancel stretched to that height; at 390 px the two squeezed side by side; checkbox lines started under the box, not the label; Read this passage's line was 354 characters | Fixed: `bbe5442` (layout), `436cf0a` (lines) |
| Tokenisers: list, detail, new (character and byte-pair), compare | Yes | 13 | Make tokeniser's line was 374 characters | Fixed: `436cf0a` |
| Train: GPT, embedding, MiniLM, experiments, lesson | Yes | 47 | None in the controls. `/api/schedule/preview` answered 404 on this server: the schedule preview is being built by other work | Not this walk's |
| Fine-tuning (saved lab model; local GPT-2 without its files) and chat tuning setup | Form and unavailable states only | 13 | None | – |
| Runs: list, run page, one-step, timeline, compare of two runs | Yes | 25 | None | – |
| Explore, every panel opened | Yes | 40 | First checkpoint / First saved step against the last changed name with one help; per-part buttons (Switch off …, Copy … as a list, attribution bars) are named for their part, not exactly the entry label | Fixed: `d4b53df`. Per-part names accepted: one help for alike buttons, each name says which part |
| Chat: empty, sampling opened, after a reply | Yes | 17 | Send and Run both replies stretched across the column | Fixed: `bbe5442` |
| N-gram lab: fit form, saved model | Yes | 21 | None | – |
| Embeddings: start, field-station example, own documents; inspect and evaluate empty | Partly (no trained encoder) | 9 | None | – |
| Knowledge: stages 1 to 4 with the native GPT, Ollama chosen, practice, changed note | Yes (Ollama not running) | 39 | Pin answer model, Preview model input and Compare answers stretched across their columns (they read as text boxes); Temperature and the two Generate lines were paragraphs | Fixed: `bbe5442`, `436cf0a` |
| Tiny laboratory: new, initialised, step 0 open, a captured update, a checkpoint-only step | Yes | 22 | Open and Inspect buttons changed name (six names) with one help each (lab-12e item 6); capture line 549 characters | Fixed: `8997bba` |
| Microscope: 9 stages, 8 views, the debugger before and after a capture | Yes | 44 | Debugger fields in 9 narrow columns, lines wrapping a few words at a time; Capture next update / Run a new capture shared one help; Play's line drawn below the timeline, away from its button; opening Learning controls and weight charts at 390 px made the page 622 px wide; Play / Pause is one toggle with one help | Fixed: `e0d56b7`, `e86b7b2`. Play / Pause accepted as one toggle |
| Coding laboratory, runner off | Yes | 5 | The Python editor (drawn by CodeMirror) had no explanation: the inventory script cannot see it | Fixed: `14df64a`. The check still flags its line as overlapping because CodeMirror's text element is taller than its scroll box; the screenshot shows the line clear below the editor |
| Learning path (16 lessons, one per `## ` section of docs/learning-path.md), Follow one example, Guides and a guide | Yes | 18 | None | – |
| Recorder: setup screen live; the other views through the end-to-end suite's protocol fixtures | Setup live; rest with fixtures | 7 live | None. Export exact capture and both Download exact request / response bytes are real links (`<a href>`, `data-action`, line linked) and each produced a download in Chromium at 390 and 1280 px, Light and Dark (lab-12e item 7) | Confirmed |
| Downloads (empty), Storage, Map, Resources, Settings | Yes | 16 | Add location and Test speed stretched across the column; Test speed's line was 445 characters | Fixed: `bbe5442`, `5f3c567` |
| Every screen | – | – | Explore's Surprise rows (`BarList`) carry no `data-no-explain` in the page: their exemption is recorded at the call site, so the walk's unmarked-control check lists them | Accepted: the drift test covers the call site |
| Every screen | – | – | The theme switch's line takes three small lines in the header at 1440 px; the New dataset form's own "Choose by where the text is now" help repeats Source type's line | Not changed; noted for a later tidy |

**Not reached, and why.**

- **Fine-tuning a local GPT-2 and chat tuning past setup:** need the Mac's GPT-2 and Qwen
  model files, which this disposable data folder does not have; their forms were reached in
  the unavailable state.
- **MiniLM adaptation runs and MiniLM search:** need the MiniLM assets; the form was reached.
- **Embeddings inspect and evaluate with a trained encoder:** no encoder was trained in the
  walk; their empty states were reached.
- **Anything that talks to Ollama:** the knowledge Ollama model list and pins, practice
  answers, changed-note pins, and the recorder's real sessions. Ollama was not running.
- **Coding runner (Run, Debug, step buttons, console):** needs Docker and
  `MODELLAB_CODING_RUNNER=1`; the editor and unlock form were reached.
- **Recorder beyond its setup screen, live:** needs Docker and Ollama; reached only with the
  end-to-end suite's protocol fixtures.
- **Access (sign-in) page:** shown only in network mode; this server ran locally.
- **Downloads with items, Hugging Face, web address, public text and website sources past
  their forms:** would connect out; the forms were reached and nothing was fetched.
- **Storage with a second location and a speed result, the settings reset confirmation,
  deletions:** not pressed, to keep the walk from writing 256 MB or deleting.

## How this was counted

- **Date:** 5 December 2026, read on `main` while it moved from `9850bed` to `aedcd46`
  (other work was committing at the same time).
- **Script:** `node scripts/settings_inventory.mjs` (table and counts per feature folder),
  `--json` (one sorted JSON array, for a test or a diff), `--counts` (counts only). It is
  deterministic: two runs on unchanged code print byte-identical output. It parses every
  `.tsx` file under `web/src`, leaving out `*.test.tsx` and `web/src/test/`, with the OXC
  parser that Vite already installs through rolldown, so it adds no dependency. (The
  installed `typescript` 7 package has no JavaScript compiler API, so the TypeScript
  compiler could not be used.)
- **What it collects:** native `<input>`, `<select>` and `<textarea>`; any element with
  `role` switch, slider, checkbox, radio, radiogroup, combobox, spinbutton or listbox; every
  `<button>` and `role="button"`; and uses of the project's own control components. For each
  it records file, line, enclosing component, a label (from `label`, `aria-label`,
  `aria-labelledby`, an enclosing or `htmlFor` `<label>`, visible text, `title`,
  `placeholder`), the type, `aria-describedby`, and for buttons a guess at whether it only
  navigates or discloses.
- **Control components treated as controls** (the `WRAPPERS` list in the script, found by
  listing components that render a native control and are used from another component):
  `GenerationSettings`, `PrivateModelConsent`, `SettingRow`, `FolderPicker`,
  `CheckpointPicker`, `ModelPicker`, `NumberField` (three separate local definitions, in
  the microscope and runs), `SourceField`, `StepSelect`, `OccurrenceSelect`, `SplitSelect`,
  `EncoderInputPicker`, `SavedQuestionPicker`, `Scrubber`. Components that draw a whole
  form (`TrainForm`, `PromptForm`) are not wrappers; their fields are recorded where they
  are drawn.
- **Script output on this date:** 1,071 records: 433 control records (native, role and
  wrapper uses, including the native element inside a wrapper) and 638 buttons, 190 of
  which the script flagged as likely navigation or disclosure.

  | Folder | Controls | Buttons | Buttons flagged nav |
  |---|---|---|---|
  | app | 0 | 1 | 0 |
  | components | 7 | 5 | 2 |
  | features/access | 4 | 1 | 1 |
  | features/chat | 16 | 14 | 19 |
  | features/coding-laboratory | 3 | 8 | 0 |
  | features/datasets | 56 | 38 | 18 |
  | features/downloads | 3 | 13 | 1 |
  | features/embeddings | 45 | 28 | 12 |
  | features/explore | 25 | 31 | 19 |
  | features/fineTuning | 15 | 15 | 1 |
  | features/follow | 12 | 10 | 3 |
  | features/guides | 1 | 1 | 0 |
  | features/knowledge | 49 | 54 | 25 |
  | features/learn | 13 | 12 | 9 |
  | features/learning | 2 | 5 | 0 |
  | features/map | 0 | 1 | 0 |
  | features/microscope | 50 | 74 | 37 |
  | features/ngram | 15 | 14 | 0 |
  | features/recorder | 9 | 14 | 1 |
  | features/runs | 39 | 28 | 14 |
  | features/settings | 4 | 5 | 0 |
  | features/storage | 6 | 12 | 4 |
  | features/tiny | 19 | 20 | 15 |
  | features/tokenisers | 9 | 16 | 8 |
  | features/train | 26 | 14 | 0 |
  | features/tuning | 5 | 14 | 1 |
  | **total** | **433** | **448** | **190** |

- **Classification by reading:** every one of the 1,071 records was then read and followed
  through `web/src/api` into `server/modellab` to the line where the value takes effect.
  Each record ends in one of four places below: a Settings table, a Buttons table, an
  Excluded list, or a Not-a-control list (with the reason). A check confirmed that every
  `file:line` from the script appears in this file. Where one source line draws several
  settings (the Train form draws the fields the server defines in `kinds/*.py`, the
  cleaning options are drawn in a loop, the debugger fields are drawn in a loop), the table
  has one row per setting. That is why there are more settings rows (479) than control
  records.
- **Coverage:** **source only, throughout.** No screen was rendered for this step; the app
  and the browser were not started. A screen's "Reached" line says how the route and
  component chain were worked out from `web/src/app/routes.tsx` and the components. The
  browser walk above came after this audit and is reported separately.
- **Line numbers** are as read on 5 December. Other work was editing `features/chat`,
  `features/microscope`, `e2e/` and `server/tests/` at the same time, so lines there may
  already have moved; re-run the script to find them again.
- Server paths in the tables are relative to `server/modellab/` unless they start with
  `server/`; web paths are relative to `web/src/`.

## How to read the tables

Columns a to f are the owner's six requirements, judged **at the point of use**: visible
beside the control, or one step away in a help control attached to it (a `ContextHelp`
"?", a `<details>` beside it, or `aria-describedby` text). A screen-level `ExplainPanel` or
a Guide counts at most as partly.

- **a** What it changes, in plain words, naming the real mechanism.
- **b** What happens when it goes up and when it goes down, including the cost (memory,
  time, quality), drawn from the code.
- **c** The default **and why** that default was chosen. A prefilled value alone is at most P.
- **d** The allowed range and what happens at the limits.
- **e** The real-world name shown at the point of use; `·g✓` when `docs/glossary.md` has an
  entry (heading or alias) for that term, `·g✗` when it has none.
- **f** A measured effect on this machine shown at the point of use. `–` when the repository
  holds no measurement for it.

Codes: **Y** yes, **P** partly, **N** no, **–** does not apply (for example b for a
client-side search box). **Fully explained** means a to e are all Y or –, and f is Y or –.

Buttons that act have their own tables: what the button does in the code, whether the
point of use says what it will do, whether it says if the result can be undone, and
whether it connects out of the machine (and whether that is stated).

**Button exclusion rule.** Left out of the Buttons tables, and listed under Excluded:
pure navigation (links, `navigate()`), tabs (`role="tab"`), disclosures (`aria-expanded`,
show or hide, open or close a panel), paging (next or previous page, load more of a list
already fetched), view-only zoom and replay, and choosing which saved item, row or token to
show when that changes nothing saved and starts nothing. A step-through button that runs a
computation on the server is not excluded: it acts.

**Help pattern names used in the Notes** (defined with their files in the summary):
H1 `settingGuidance`/`ControlAdvice`, H2 server field text, H3 `field__help` line tied by
`aria-describedby`, H4 `ContextHelp`, H5 `ExplainPanel`, H6 `VisualReading`, H7 `title` only,
H8 inline prose beside the control without an aria link, H9 `LearningFlow` diagram beside a
form.

Screens are ordered by priority: training, datasets, tokenisers, sampling and settings,
storage and network, then the rest. Each slice ends with its own tally.


<!-- group: g1-training -->
Paths: web paths are relative to `web/src/`; server paths are relative to `server/modellab/`. Source only: nothing here was seen rendered.

Reached (all Train screens): `app/routes.tsx` `train/*` → `features/train/TrainScreen.tsx:54` routes `chat-tuning`, `fine-tune`, `lesson`, `experiments`, `*` (the form). The model kind comes from `?kind=` (`TrainScreen.tsx:73`). Every GPT field row is drawn from the server's field list (`kinds/gpt_kind.py:176-480` `FIELDS`, sent by `GET /api/kinds`, `kinds/routes.py:28`) through one loop (`features/train/TrainForm.tsx:363` → `SettingRow`), so one script row stands for many settings; each setting has its own row below.

Common facts for the GPT form (`/train`):
- Start sends `POST /api/runs` (`features/train/queries.ts:36` → `training/routes.py:102`); the server re-checks each field (`kinds/gpt_kind.py:481` `_check_field`, `:931` `validate`) and the client checks as typed (`features/train/form.ts:40` `parseField`).
- Explanation at the point of use is H1 for every GPT field: `SettingRow.tsx:63` picks `settingGuidance.ts` and so never shows the server's own `help`/`too_low`/`too_high` (H2, `SettingRow.tsx:57-62`) for any GPT or encoder field. The server texts that carry measured numbers (`gpt_kind.py:226-233` context, `:283-292` clipping) are therefore not shown anywhere on the form.
- The range "min to max" is shown beside each numeric label (`SettingRow.tsx:41`, H-range); what happens at the limit is shown only as a refusal after typing ("At least 1.", `form.ts:56-57`). So d is P for numeric fields.
- The default is the prefilled value (`form.ts:35` `initialValue`); no row says why that default was chosen. The GPT architecture defaults are the Tiny preset (comment `gpt_kind.py:174-175`, "so a first run finishes in about a minute on a CPU"), which the preset advice reaches only indirectly ("Tiny: Start here…", `TrainForm.tsx:386`). So c is P throughout.
- Measurements exist in `docs/experiments.md` (break-it switches, warm-up, clipping, learning rate, heads, width/depth, context, tokeniser, overfitting with dropout and steps). Only the break-it switches show theirs at the point of use (`BreakIt.tsx:64-69`).

## Train: a run of your own, GPT (`/train` → kind GPT, default)
Reached: router `train/*` → `TrainScreen` `Route path="*"` (`TrainScreen.tsx:65`) → `TrainSettings` → `GptSettings` → `TrainForm` (`TrainScreen.tsx:156`). Shown only when at least one dataset is ready (`TrainScreen.tsx:143`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model kind | select | `features/train/TrainScreen.tsx:95` | client: sets `?kind=`, swaps form (`TrainScreen.tsx:82-86`); kind sent as `NewRun.kind` → `training/routes.py:113` | gpt (`TrainScreen.tsx:73`) | gpt, embedding, minilm (`TrainScreen.tsx:74`) | Y | Y | Y | Y | P·g✓ | – | n1 |
| Dataset | select | `features/train/TrainForm.tsx:220` | `config.dataset_id` → token files built from it, `training/worker.py:164` | newest ready (`TrainForm.tsx:118`) | ready datasets only; splits ≥ context+1 tokens, `kinds/gpt_kind.py:953-962` | Y | P | P | P | Y·g✓ | N | n2 |
| Tokeniser | select | `features/train/TrainForm.tsx:238` | `config.tokeniser_id` → `training/worker.py:127` `read_ready_tokeniser` | first ready for dataset (`TrainForm.tsx:120`) | ready tokenisers of that dataset (`TrainForm.tsx:119`) | Y | Y | P | Y | Y·g✓ | N | n3 |
| Model preset (Tiny/Small/Medium) | button group (aria-pressed) | `features/train/TrainForm.tsx:379` | client: fills n_layer, n_head, n_embd, block_size, learning_rate (`TrainForm.tsx:151`); presets `model/gpt.py:69-73`, `kinds/gpt_kind.py:44` | Tiny values match fields | 3 presets | Y | Y | P | Y | Y·g✓ | – | n4 |
| Layers (`n_layer`) | text (numeric) | `features/train/TrainForm.tsx:302` | blocks stacked, `training/loop.py:119` → `model/gpt.py` GPTConfig | 2 (`model/gpt.py:70`) | 1–12, `kinds/gpt_kind.py:196`, `:481` | Y | Y | P | P | Y·g✓ | N | n5 |
| Attention heads (`n_head`) | text (numeric) | `features/train/TrainForm.tsx:302` | `training/loop.py:120`; width must divide, `kinds/gpt_kind.py:947` | 2 | 1–16, plus width % heads = 0 (`form.ts:76`) | Y | Y | P | Y | Y·g✓ | N | n6 |
| Width (`n_embd`) | text (numeric) | `features/train/TrainForm.tsx:302` | `training/loop.py:121` → embedding and every layer's size | 64 | 8–1024 | Y | Y | P | P | P·g✓ | N | n7 |
| Context length (`block_size`) | text (numeric) | `features/train/TrainForm.tsx:302` | window length, `training/loop.py:122`, `:786` `get_batch` | 64 | 8–1024; both splits ≥ block_size+1 (`kinds/gpt_kind.py:953`) | Y | Y | P | Y | Y·g✓ | N | n8 |
| Dropout | text (numeric) | `features/train/TrainForm.tsx:302` | `nn.Dropout(config.dropout)`, `model/gpt.py:201`, `:323`, `:390`; off in `.eval()` | 0.0 (`kinds/gpt_kind.py:235`) | 0–0.5 | Y | Y | P | P | Y·g✓ | N | n9 |
| Batch size | text (numeric) | `features/train/TrainForm.tsx:302` | windows per step, `training/loop.py:786` `get_batch(…, batch_size, …)`; also eval `loop.py:298` | 32 (`kinds/gpt_kind.py:243`) | 1–512; epochs needs ≥ 1 batch of sequences (`gpt_kind.py:966`) | Y | Y | P | P | Y·g✓ | – | n10 |
| Training steps | text (numeric) | `features/train/TrainForm.tsx:302` | loop bound, `training/loop.py:767` `while completed < steps` | 500 (`gpt_kind.py:250`) | 1–100,000 | Y | Y | P | P | P·g✓ | N | n11 |
| Learning rate | text (numeric) | `features/train/TrainForm.tsx:302` | AdamW lr, `training/loop.py:641`; schedule `loop.py:788` → `training/schedule.py:11` | 0.003 (`gpt_kind.py:44`, `:257`) | 1e-5–0.1 | Y | Y | P | P | Y·g✓ | N | n12 |
| Warm-up steps | text (numeric) | `features/train/TrainForm.tsx:302` | `lr_at(…, warmup_steps)`, `training/loop.py:788` → `training/schedule.py:11` | 50 (`gpt_kind.py:265`) | 0–10,000; 0 turns off | Y | Y | P | Y | Y·g✓ | N | n13 |
| Weight decay | text (numeric) | `features/train/TrainForm.tsx:302` | AdamW groups, `training/loop.py:139-150` (via `:641`) | 0.1 (`gpt_kind.py:273`) | 0–1; 0 turns off | Y | Y | P | Y | Y·g✓ | – | n14 |
| Gradient clipping | text (numeric) | `features/train/TrainForm.tsx:302` | `clip_gradients(model, grad_clip)`, `training/loop.py:253` (fn `:158`) | 1.0 (`gpt_kind.py:283`) | 0–100; 0 turns off | Y | Y | P | Y | Y·g✓ | N | n15 |
| Seed | text (numeric) | `features/train/TrainForm.tsx:302` | `torch.manual_seed` and batch generator, `training/loop.py:636`, `:642`, `:738`; eval seed `:297` | 0 (`gpt_kind.py:294`) | 0–2³¹−1 | Y | Y | Y | P | Y·g✓ | – | n16 |
| Sampling | select | `features/train/TrainForm.tsx:266` | `EpochOrder` when "epochs", `training/loop.py:749-750`; else random starts `loop.py:785` | random (`gpt_kind.py:301`) | random, epochs (`gpt_kind.py:125`); epochs needs ≥ 1 batch (`:966`) | Y | Y | P | P | Y·g✓ | – | n17 |
| Evaluate every | text (numeric) | `features/train/TrainForm.tsx:302` | `if step % eval_interval == 0` → `evaluate`, `training/loop.py:825-827` | 50 (`gpt_kind.py:317`) | 1–100,000 | Y | Y | P | P | P·g✓ | – | n18 |
| Save every | text (numeric) | `features/train/TrainForm.tsx:302` | full checkpoint when `step % checkpoint_interval == 0`, `training/loop.py:829-830` | 250 (`gpt_kind.py:325`) | 1–100,000 | Y | Y | P | P | P·g✓ | – | n19 |
| Save starting weights | checkbox | `features/train/TrainForm.tsx:249` | step-0 save, `training/loop.py:135`, `:764` | on (`gpt_kind.py:332`) | on/off | Y | Y | P | – | Y·g✓ | – | n20 |
| Snapshot every | text (numeric) | `features/train/TrainForm.tsx:302` | `save_snapshot` when `step % snapshot_interval == 0` and no checkpoint, `training/loop.py:831-834` | 0 = off (`gpt_kind.py:341`) | 0–100,000 | Y | Y | P | Y | P·g✓ | – | n21 |
| Sample prompt | textarea | `features/train/TrainForm.tsx:285` | encoded and continued at each evaluation, `training/loop.py:305`, `:312` | "\n" (`gpt_kind.py:350`) | non-empty (`gpt_kind.py:500`, `form.ts:48`); tail kept if longer than context | Y | Y | N | Y | P·g✓ | – | n22 |
| Device | select | `features/train/TrainForm.tsx:266` | `resolve_device`, `training/worker.py:317-327`; Auto → CPU under 1,000,000 parameters (`worker.py:303`) | auto (`gpt_kind.py:357`) | auto + devices this machine has (`TrainForm.tsx:258`); `device_unavailable` on start | Y | Y | Y | P | Y·g✓ | – | n23 |
| Measure training phases | checkbox | `features/train/TrainForm.tsx:249` | `PhaseTiming` when set, `training/loop.py:755` | off (`gpt_kind.py:368`) | on/off | Y | Y | P | – | P·g✓ | – | n24 |
| Measure weight updates | checkbox | `features/train/TrainForm.tsx:249` | weight copy and compare each step, `training/loop.py:735`, `:794`; budget `training/worker.py:340-341` | off (`gpt_kind.py:374`) | on/off; CPU and ≤ 64 MiB arrays (`worker.py:341`) | Y | Y | P | P | P·g✓ | – | n25 |
| Training token files | select | `features/train/TrainForm.tsx:207` | token files under that location, `training/worker.py:165` | local (`gpt_kind.py:381`) | local or a connected registered folder; `gpt_kind.py:498` | Y | Y | P | P | Y·g✓ | – | n26 |
| Training data loading | select | `features/train/TrainForm.tsx:266` | `token_read_mode`, `training/worker.py:194-196`; auto maps above 16 MiB (`datasets/shards.py:57`) | auto (`gpt_kind.py:387`) | auto, mapped | Y | Y | P | Y | N·g✓ | – | n27 |
| Checkpoints and snapshots (location) | select | `features/train/TrainForm.tsx:207` | save folder, `training/worker.py:349` `location_root` | local (`gpt_kind.py:398`) | local or connected registered folder; `gpt_kind.py:498` | Y | Y | P | P | P·g✓ | – | n26 |
| No position embeddings | checkbox | `features/train/BreakIt.tsx:48` | `use_position`, `model/gpt.py:388` | part kept (`gpt_kind.py:164`) | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |
| No causal mask | checkbox | `features/train/BreakIt.tsx:48` | `use_causal_mask`, `model/gpt.py:194` | kept | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |
| No residual connections | checkbox | `features/train/BreakIt.tsx:48` | `use_residual`, `model/gpt.py:324` | kept | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |
| No layer norm | checkbox | `features/train/BreakIt.tsx:48` | `use_layer_norm`, `model/gpt.py:301` | kept | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |
| No MLP | checkbox | `features/train/BreakIt.tsx:48` | `use_mlp`, `model/gpt.py:322` | kept | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |
| No weight tying | checkbox | `features/train/BreakIt.tsx:48` | `tie_weights`, `model/gpt.py:400` | kept | on/off | Y | Y | Y | – | Y·g✓ | Y | n28 |

Notes:
- n1: H1 `ControlAdvice` at `TrainScreen.tsx:103` with `modelKindGuidance` (`settingGuidance.ts:264-268`); GPT says "Start here". Real-world names "GPT", "embedding model" shown; "GPT" has no glossary entry (`model kind` does).
- n2: H1 `settingGuidance.ts:13-17`. Unready datasets listed with links (`datasets/DatasetPickerOptions.tsx:14`). The minimum split size appears only in the context-length technical detail (`settingGuidance.ts:90`) and as a refusal. Measured overfitting of a small dataset (`docs/experiments.md` "Overfitting a tiny dataset") not shown.
- n3: H1 `settingGuidance.ts:19-24` (character, whole-word, byte-pair). Measured characters against byte pairs (`docs/experiments.md` "Characters against byte-pair tokens") not shown.
- n4: H1 `TrainForm.tsx:384-389`; preset values only in a hover `title` (H7, `TrainForm.tsx:379`). Why the Tiny values are the field defaults is not said.
- n5: H1 `settingGuidance.ts:69-73`. Measured "wide against deep" (1.79 against 2.03) not shown.
- n6: H1 `settingGuidance.ts:74-79` incl. divisibility. Measured one head against four not shown.
- n7: H1 `settingGuidance.ts:80-85`. Label "Width"; the usual names (embedding dimension, d_model) are not shown; `n_embd` is only in the glossary.
- n8: H1 `settingGuidance.ts:86-91`. The server text with the measured 1.86 against 1.89 (`gpt_kind.py:226-233`) is hidden by H1.
- n9: H1 `settingGuidance.ts:51-55`. Measured dropout effect (overfitting experiment) not shown.
- n10: H1 `settingGuidance.ts:93-97`. No measurement of batch size alone exists.
- n11: H1 `settingGuidance.ts:57-61`. Overfitting at 1,500 steps measured, not shown. Label "Training steps"; "iterations" not shown.
- n12: H1 `settingGuidance.ts:99-103` incl. warm-up and cosine decay to a tenth. Measured "too high"/"too low" not shown.
- n13: H1 `settingGuidance.ts:104-108`. Measured "No warm-up" (2.38 against 1.78) not shown.
- n14: H1 `settingGuidance.ts:109-114`.
- n15: H1 `settingGuidance.ts:115-120`. Measured clipping (three steps in four; higher loss in two of three seeds) is in the server text `gpt_kind.py:286-292` but hidden by H1.
- n16: H1 `settingGuidance.ts:121-125`: "There is no better seed number" (why any default is fine). Upper limit shown only as range text.
- n17: H1 `settingGuidance.ts:126-130`. The server `look_for`/`why` for sampling (`gpt_kind.py:307-313`) are not shown for this row (only break-it switches show `look_for`).
- n18: H1 `settingGuidance.ts:131-135`. Cost of one evaluation (2 × 20 batches, `training/lesson.py:7`, used `loop.py:281`) is in the hidden server text (`gpt_kind.py:321`) only.
- n19: H1 `settingGuidance.ts:44-49` ("savedChecks"). Disk cost appears in the Estimate panel (`features/train/Estimate.tsx`), an estimate, not a measurement.
- n20: H1 `settingGuidance.ts:137-141`; links under the box (`TrainForm.tsx:250-253`).
- n21: H1 `settingGuidance.ts:142-147`; "About 20 across the run" helper button (`TrainForm.tsx:319`). 0 = off is stated.
- n22: H1 `settingGuidance.ts:148-153` incl. empty refusal; whitespace-only text described (`TrainForm.tsx:293-297`). Why "\n" is the default is not said.
- n23: H1 `settingGuidance.ts:154-159` ("Auto: Start here") and `autoReason` line (`TrainForm.tsx:273-277`). Unavailable devices are hidden, not explained.
- n24: H1 `settingGuidance.ts:160-164`. Usual name ("profiling", "phase timing") not shown.
- n25: H1 `settingGuidance.ts:165-170`, technical: 64 MiB. CPU requirement stated.
- n26: H1 `settingGuidance.ts:171-175` and `:26-30`; "Manage storage locations" link (`TrainForm.tsx:214`). Disconnected folders are disabled options.
- n27: H1 `settingGuidance.ts:176-181`. The real name "memory mapping" is only in the hidden server text (`gpt_kind.py:389`); glossary has "memory mapping".
- n28: Break-it switches: intro states the default and why (`BreakIt.tsx:31-33`), H1 per switch (`settingGuidance.ts:183-212`) and "Measured result and why" details with the measured numbers (`BreakIt.tsx:64-69`, from `gpt_kind.py:410-480`). Fully explained.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Start training / Add to the queue | `features/train/TrainForm.tsx:417` | `POST /api/runs`, `training/routes.py:102` → `admit_run` | Y | N | No / – | `TrainForm.tsx:403-404` "starts a run, updates the weights and opens Runs"; stopping or deleting a run not mentioned |
| About 20 across the run | `features/train/TrainForm.tsx:319` | client: sets Snapshot every to steps/20 (`form.ts:133`) | Y | – | No / – | label is the effect |

## Train: embedding model from scratch (`/train?kind=embedding`)
Reached: `TrainScreen.tsx:82` → `features/train/EmbeddingTrainForm.tsx`. Settings sit inside a closed `<details>` "Training settings" (`EmbeddingTrainForm.tsx:160`). Fields come from `kinds/embedding_kind.py:99-108` (`EncoderSettings`, `training/embedding_input.py:24-38`); preset and device are fixed (`EmbeddingTrainForm.tsx:28`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Saved corpus | select | `features/train/EmbeddingTrainForm.tsx:50` | `pair_bundle_id` → `training/embedding_input.py:73-76`, corpus loaded for training | none (must choose) | saved bundles; must have eligible training questions (`:133`) | Y | Y | – | P | P·g✓ | – | n29 |
| Training question | select | `features/train/EmbeddingTrainForm.tsx:231` | client only: which saved question's grades to read (`:220`) | prime-brine-pump or first (`:217`) | eligible training examples | Y | – | N | – | – | – | n30 |
| Updates (`steps`) | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | loop bound, `training/embedding_loop.py:101` | 24 (`training/embedding_input.py:31`) | 1–120 (`:31`) | Y | Y | P | P | P·g✓ | – | n31 |
| Checkpoint interval | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | save when `step % interval == 0`, `training/embedding_loop.py:108` | 12 (`:32`) | 1–120 | Y | Y | P | P | P·g✓ | – | n31 |
| Questions per update (`batch_queries`) | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | `_sample(sampler, batch_queries)`, `training/embedding.py:575` | 2 (`:33`) | 1–4 | Y | Y | P | P | N·g✓ | – | n32 |
| Training temperature | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | divides cosine in contrastive loss, `training/embedding.py:591` | 0.2 (`:34`) | 0.05–1 | Y | Y | P | P | P·g✓ | – | n33 |
| Dropout | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | `EncoderConfig(…, dropout)`, `training/embedding.py:317` | 0.0 (`:35`) | 0–0.2 | Y | Y | P | P | Y·g✓ | – | n31 |
| Learning rate | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | `make_optimiser(model, lr, WEIGHT_DECAY)`, `training/embedding.py:318`; constant | 0.003 (`:36`) | 1e-5–0.1 | Y | Y | P | P | Y·g✓ | – | n31 |
| Random seed | text (numeric) | `features/train/EmbeddingTrainForm.tsx:184` | weights, question order, dropout, `training/embedding.py:317`, `:321-322` | 7 (`:37`) | 0–2⁶² server; client caps at 2⁵³−1 (`EmbeddingTrainForm.tsx:111`) | Y | Y | Y | P | Y·g✓ | – | n34 |
| Checkpoint location | select | `features/train/EmbeddingTrainForm.tsx:175` | `checkpoint_destination`, `training/worker.py:257`; check `training/embedding_input.py:69` | local (`:38`) | local or connected registered folder | Y | Y | P | P | P·g✓ | – | n26 |

Notes:
- n29: H1 `bundleGuidance` (`settingGuidance.ts:32-36`) at `EmbeddingTrainForm.tsx:60`. Real name "pair bundle"/"labelled corpus": "corpus" has a glossary entry.
- n30: H3 `EmbeddingTrainForm.tsx:234`. Changes only what is read; why that question is first is not said.
- n31: H1 encoder map (`settingGuidance.ts:220-240`), plus "Start with the shown Tiny CPU settings" (H3, `EmbeddingTrainForm.tsx:162`). Range shown (`SettingRow.tsx:41`). The server `description` texts (`embedding_input.py:31-38`) are hidden by H1. Settings are inside a closed disclosure.
- n32: Label "Questions per update"; the usual term (batch size) is not shown.
- n33: H1 `settingGuidance.ts:232-236`. "Temperature" shown; "contrastive loss" / "InfoNCE" not named at the control (glossary has both "temperature" and "contrastive loss").
- n34: H1 `scratchSeed` (`settingGuidance.ts:242-246`). Client and server maximum differ.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Start encoder training / Add encoder to the queue | `features/train/EmbeddingTrainForm.tsx:202` | `POST /api/runs` kind embedding, `features/train/EncoderAdmission.tsx:57` → `training/routes.py:102` | P | N | No / – | queue place stated (`:205`); no line says what Start creates |

## Train: adapt a pretrained embedding model (`/train?kind=minilm`)
Reached: `TrainScreen.tsx:84` → `features/train/MiniLMTrainForm.tsx`. Fields from `kinds/minilm_kind.py:38-45` (`training/minilm_input.py:44-57`); settings are passed to the separate interpreter (`training/minilm_loop.py:97`) and used in `examples/embeddings/minilm/adapt.py:47-59`, `:91-97`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Saved pair bundle | select | `features/train/MiniLMTrainForm.tsx:35` | `pair_bundle_id` → prepare/start (`MiniLMTrainForm.tsx:76`, `training/minilm_input.py:326`) | none | saved bundles | Y | Y | – | P | P·g✓ | – | n29 |
| Updates (`steps`) | number | `features/train/MiniLMTrainForm.tsx:99` | loop bound, `training/minilm_loop.py:162` | 12 (`training/minilm_input.py:51`) | 1–120 | Y | Y | P | P | P·g✓ | – | n35 |
| Checkpoint interval | number | `features/train/MiniLMTrainForm.tsx:99` | save when `step % interval == 0`, `training/minilm_loop.py:171` | 6 (`:52`) | 1–120 | Y | Y | P | P | P·g✓ | – | n35 |
| Questions per update | number | `features/train/MiniLMTrainForm.tsx:99` | `_sample(sampler, batch_queries)`, `examples/embeddings/minilm/adapt.py:91-97` | 2 (`:53`) | 1–4 | Y | Y | P | P | N·g✓ | – | n32 |
| Training temperature | number | `features/train/MiniLMTrainForm.tsx:99` | contrastive temperature in `examples/embeddings/minilm/adapt.py` | 0.2 (`:54`) | 0.05–1 | Y | Y | P | P | P·g✓ | – | n33 |
| Learning rate | number | `features/train/MiniLMTrainForm.tsx:99` | AdamW, constant schedule (`training/minilm_input.py:66`) | 0.00002 (`:55`) | 1e-6–0.001 | Y | Y | P | P | Y·g✓ | – | n35 |
| Dropout | number | `features/train/MiniLMTrainForm.tsx:99` | `_configure_dropout`, `examples/embeddings/minilm/adapt.py:165` | 0.1 (`:56`) | 0–0.2 | Y | Y | P | P | Y·g✓ | – | n35 |
| Random seed | number | `features/train/MiniLMTrainForm.tsx:99` | question order and dropout, `examples/embeddings/minilm/adapt.py:85-86` | 7 (`:57`) | 0–2⁶² (client caps 2⁵³−1, `:97`) | Y | Y | Y | P | Y·g✓ | – | n36 |
| Checkpoint location | select | `features/train/MiniLMTrainForm.tsx:107` | `training/worker.py:375` `location_root` | local (`:50`) | local or registered (offline ones listed, "· Offline") | Y | Y | P | P | P·g✓ | – | n26 |
| Confirm local use of this private pair bundle | checkbox | `features/train/MiniLMTrainForm.tsx:120` | `confirm_private` in config (`:76`); required for private bundles | off | on/off; shown only for private bundles | Y | Y | N | – | – | – | n37 |

Notes:
- n35: H1 encoder map; "Start with the shown settings…" (H8, `MiniLMTrainForm.tsx:93`). Range text from `SettingRow.tsx:41`. The H1 learning-rate text says the rate stays fixed, which matches `minilm_input.py:66`.
- n36: H1 `minilmSeed` (`settingGuidance.ts:248-252`).
- n37: H1 `privateBundleGuidance` (`settingGuidance.ts:38-42`). Why it starts unchecked is not said.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Check training input | `features/train/MiniLMTrainForm.tsx:128` | `miniLMApi.prepare` → `training/minilm_input.py:326` (prepare in the separate interpreter) | Y | – | No / – | H3 `MiniLMTrainForm.tsx:126` |
| Start MiniLM run / Queue MiniLM run | `features/train/MiniLMTrainForm.tsx:129` | `POST /api/runs` kind minilm (`EncoderAdmission.tsx:57`) | Y | N | No / – | `:126` "saves the run in Runs" |

## Train: guided experiments (`/train/experiments`)
Reached: `TrainScreen.tsx:64` → `TrainSettings experiments` → `features/train/Experiments.tsx` (`TrainScreen.tsx:155`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dataset | select | `features/train/Experiments.tsx:386` | `dataset_id` of both runs, `POST /api/experiments` (`features/train/queries.ts:47` → `training/routes.py:338`) | first ready | ready datasets | Y | P | Y | P | Y·g✓ | P | n38 |
| Tokeniser | select | `features/train/Experiments.tsx:404` | baseline `tokeniser_id` (`Experiments.tsx:234`) | a character one when ready (`:419-421`) | ready tokenisers of dataset | Y | P | Y | Y | Y·g✓ | P | n38 |
| The baseline's tokeniser (characters) | select | `features/train/Experiments.tsx:188` | `tokeniser_id` for the tokeniser comparison (`:226-235`) | shared pick or first character one | character tokenisers only | Y | N | P | Y | Y·g✓ | P | n39 |
| The variant's tokeniser (byte pairs) | select | `features/train/Experiments.tsx:188` | `variant_tokeniser_id` (`:236`) | first byte-pair one | byte-pair tokenisers only | Y | N | P | Y | Y·g✓ | P | n39 |
| Second token location | select | `features/train/Experiments.tsx:276` | `variant_location_id` (`:235`) → variant reads tokens there | first connected folder (`:218`) | connected registered folders | Y | N | N | P | P·g✓ | – | n40 |

Notes:
- n38: H3 `Experiments.tsx:419-420`, `:421-423`. Each entry has "Compare settings and results" details with the measured look-for text (`:288-300`); the measured numbers themselves come from the catalogue, one step away in a disclosure, so f is P.
- n39: `missing` text explains each kind (`:262`, `:270`); no help id.
- n40: H3 `Experiments.tsx:281`. What the comparison measures is in the entry's details.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Run both | `features/train/Experiments.tsx:284` | `POST /api/experiments`, `training/routes.py:338` (baseline then variant queued) | Y | N | No / – | `:424-431` says what queues and when |

## Train: short training experiment (`/train/lesson`)
Reached: `TrainScreen.tsx:57-62` → `features/train/TrainingLesson.tsx`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Saved dataset | select | `features/train/TrainingLesson.tsx:96` | `dataset_id` → `POST /api/training-lesson/runs`, `training/routes.py:129` | none (or saved/catalogue choice) | ready datasets | Y | – | P | P | Y·g✓ | – | n41 |
| Saved tokeniser | select | `features/train/TrainingLesson.tsx:104` | `tokeniser_id`, same route | none | ready tokenisers fitted on that dataset | Y | Y | N | Y | Y·g✓ | – | n41 |

Notes:
- n41: H3 `TrainingLesson.tsx:110` and `:114` (tokeniser kinds named). The lesson's fixed recipe is set server-side (`training/lesson.py`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Start short training run | `features/train/TrainingLesson.tsx:120` | `POST /api/training-lesson/runs`, `training/routes.py:129` | P | N | No / – | page lede (`TrainScreen.tsx:58`) says what it does |

## Train: fine-tune a saved model (`/train/fine-tune`, origin "Saved lab model")
Reached: `TrainScreen.tsx:56` → `features/fineTuning/FineTuning.tsx:10` (no `origin`) → `NativeFineTuning`; result panel `NativeFineTuningResult` when `?child=` is set (`NativeFineTuning.tsx:48`). Number fields appear only after a successful preview (`:90-92`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Parent run | select | `features/fineTuning/NativeFineTuning.tsx:41` | `run_id` → preview/start, `fine_tuning/native_routes.py:35`, `:40` | none | saved GPT runs (others refused, `:30`) | P | – | – | P | P·g✓ | – | n42 |
| Saved step | select | `features/fineTuning/NativeFineTuning.tsx:42` | `step`/`format` of the parent weights copied to child step 0 | none | saved steps of that run | P | – | – | P | P·g✓ | – | n42 |
| New dataset | select | `features/fineTuning/NativeFineTuning.tsx:43` | `dataset_id` for the child run, `fine_tuning/native.py:190` | none | ready datasets (unready disabled) | P | – | – | P | Y·g✓ | – | n42 |
| Allow private text for this preview | checkbox | `features/fineTuning/NativeFineTuning.tsx:86` | `confirm_private` on preview (`:77`) | off | shown only when private | Y | Y | N | – | – | – | n43 |
| Updates | number | `features/fineTuning/NativeFineTuning.tsx:95` | child `steps`, `fine_tuning/native.py:401` → `training/loop.py:767` | 25 (`:56`) | 1–1,000 (`fine_tuning/native.py:41`, `:64`) | N | N | P | P | P·g✓ | – | n44 |
| Learning rate | number | `features/fineTuning/NativeFineTuning.tsx:95` | `fine_tuning/native.py:401` → `training/loop.py:641`, `:788` (warm-up 0, `native.py:192`) | 0.001 (`:56`) | 1e-5–0.01 (`native.py:42`) | N | N | P | P | Y·g✓ | – | n44 |
| Seed | number | `features/fineTuning/NativeFineTuning.tsx:95` | `fine_tuning/native.py:401` → `training/loop.py:636` | 0 (`:56`) | 0–2³¹−1 (`native.py:43`) | N | N | P | P | Y·g✓ | – | n44 |
| Allow private sources for this new run | checkbox | `features/fineTuning/NativeFineTuning.tsx:98` | `confirm_private` on start (`:71`) | off | shown only when private | Y | P | N | – | – | – | n43 |
| Later child save | select | `features/fineTuning/NativeFineTuningResult.tsx:37` | client: which child step B is compared with step 0 (`:23`, `:57`) | latest save | child saves after 0 | Y | – | P | – | – | – | n45 |
| Allow private child weights for this comparison | checkbox | `features/fineTuning/NativeFineTuningResult.tsx:62` | `confirm_private` for `observeStep` (`:55-57`) | off | shown only when private | P | N | N | – | – | – | n43 |

Notes:
- n42: Page flow (`NativeFineTuning.tsx:35-36`, H8) says a separate run starts from the selected weights with a fresh AdamW; no per-control help.
- n43: Explanation for the preview consent is H8 `NativeFineTuning.tsx:87` (reads weights and text; child inherits privacy). The start and comparison consents have only their labels.
- n44: No help per field. Limits come from the preview (`fine_tuning/native.py:284-285`) into HTML `min`/`max` only, not visible text; "within the shown limits" (`:96`) refers to limits that are not shown. Context: `:97` (CPU, batch size). No up/down effect, no reason for 25 / 0.001 / 0.
- n45: H8 `NativeFineTuningResult.tsx:38`.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Preview new text | `features/fineTuning/NativeFineTuning.tsx:88` | `observeStep` then `POST /api/fine-tuning/native/preview`, `fine_tuning/native_routes.py:35` | P | – | No / – | reads only |
| Start new learning run | `features/fineTuning/NativeFineTuning.tsx:99` | `POST /api/fine-tuning/native/runs`, `fine_tuning/native_routes.py:40` | Y | P | No / – | `:97` "The parent stays unchanged"; child removal not mentioned |
| Stop child run | `features/fineTuning/NativeFineTuningResult.tsx:35` | `runAction(id,'stop')` → `training/routes.py:238` | P | P | No / – | `:33` "Continue in Runs resumes this child" |
| Verify before and after | `features/fineTuning/NativeFineTuningResult.tsx:63` | reads steps 0 and B, `observeStep` (`:55-57`) | Y | – | No / – | `:66` |

## Train: fine-tune a local GPT-2 model (`/train/fine-tune?origin=local`)
Reached: `FineTuning.tsx:10` (`origin=local`) → `features/fineTuning/Gpt2FineTuning.tsx`; saved-run panel with `?gpt2_run=` (`Gpt2FineTuning.tsx:35` → `Gpt2FineTuningResult.tsx:46`). Fields appear only after preparation.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Local model source | select | `features/fineTuning/Gpt2FineTuning.tsx:30` | `source_id` for scan/admit, `fine_tuning/gpt2_routes.py:50`, `:56` | none | configured sources (`gpt2_routes.py:44`) | P | – | – | P | P·g✓ | – | n46 |
| Prose dataset | select | `features/fineTuning/Gpt2FineTuning.tsx:31` | `dataset_id` for prepare, `fine_tuning/gpt2_routes.py:62` | none | ready, fingerprinted datasets | P | – | – | P | Y·g✓ | – | n46 |
| Allow private files for this scan / admission / preparation / new run (×4) | checkbox | `features/fineTuning/Gpt2FineTuning.tsx:95` | `confirm_private` per action (`:60-64`) | off; cleared after each action (`:59`) | shown only when private | P | N | N | – | – | – | n47 |
| Updates | number | `features/fineTuning/Gpt2FineTuning.tsx:104` | `steps` → `fine_tuning/gpt2_training.py:406-411` (goal, config) | 3 (`:42`) | 1–40 (`fine_tuning/gpt2_contracts.py:248`, client `:52`) | N | N | P | P | P·g✓ | – | n48 |
| Learning rate | number | `features/fineTuning/Gpt2FineTuning.tsx:104` | `learning_rate` → `fine_tuning/gpt2_training.py:407`; LoRA AdamW recipe `fine_tuning/gpt2_checkpoint.py:19` | 0.005 (`:42`) | 1e-6–0.01 (`gpt2_contracts.py:249`) | N | N | P | N | Y·g✓ | – | n48 |
| Seed | number | `features/fineTuning/Gpt2FineTuning.tsx:104` | `seed` → `fine_tuning/gpt2_training.py:406` | 42 (`:42`) | 0–2,147,483,647 (`gpt2_contracts.py:250`) | N | N | P | N | Y·g✓ | – | n48 |
| Allow private … for this read / comparison / continuation (×3) | checkbox | `features/fineTuning/Gpt2FineTuningResult.tsx:98` | `confirm_private` per action (`:76`) | off; cleared after each action (`:75`) | shown only when private | P | N | N | – | – | – | n47 |
| Saved state to compare | select | `features/fineTuning/Gpt2FineTuningResult.tsx:105` | `step` for `POST …/gpt2/compare`, `fine_tuning/gpt2_routes.py:68` | none | committed steps > 0 | Y | – | – | – | – | – | n49 |
| Fixed prompt | textarea | `features/fineTuning/Gpt2FineTuningResult.tsx:106` | `prompt` scored in both states, `fine_tuning/gpt2_routes.py:68` → `fine_tuning/gpt2_comparison.py` | empty | non-empty (`:74`) | Y | N | – | P | P·g✓ | – | n49 |

Notes:
- n46: H8 `Gpt2FineTuning.tsx:25-26` ("Selecting a source or dataset does not scan, prepare or train"; no download).
- n47: Labels only. What a private read exposes is not said here.
- n48: No help per field; limits only as HTML `min`/`max`. H8 `:103` (fresh AdamW, original unchanged) and `:105` ("up to 41 states", 900-second limit). The fixed recipe (rank 4, alpha 8, batch 4, weight decay 0.01, `gpt2_checkpoint.py:19`) is not shown.
- n49: H8 `Gpt2FineTuningResult.tsx:107` ("used to measure next-token probabilities in both states. No reply is generated").

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Scan local model | `features/fineTuning/Gpt2FineTuning.tsx:95` | `POST …/gpt2/scan`, `fine_tuning/gpt2_routes.py:50` | P | – | No / Y | `:26` "No model is downloaded here"; scan meaning after result (`:100`) |
| Admit this model | `features/fineTuning/Gpt2FineTuning.tsx:95` | `POST …/gpt2/admit`, `gpt2_routes.py:56` | N | N | No / Y | effect only shown afterwards (`:101`) |
| Prepare prose targets | `features/fineTuning/Gpt2FineTuning.tsx:95` | `POST …/gpt2/prepare`, `gpt2_routes.py:62` | P | – | No / Y | step list `:24` |
| Start new GPT-2 run | `features/fineTuning/Gpt2FineTuning.tsx:95` | `POST …/gpt2/runs`, `fine_tuning/gpt2_run_routes.py:36` | Y | P | No / Y | `:103`, `:105` |
| Stop job | `features/fineTuning/Gpt2FineTuning.tsx:109` | `POST …/jobs/{id}/stop`, `gpt2_routes.py:80` | Y | – | No / – | `:109` explains the difference from leaving the page |
| Stop GPT-2 run | `features/fineTuning/Gpt2FineTuningResult.tsx:100` | `POST …/jobs/{id}/stop` or `runAction(stop)`, `training/routes.py:238` (`:97`) | P | P | No / – | continuation explained at `:110` |
| Read saved states | `features/fineTuning/Gpt2FineTuningResult.tsx:103` | `POST …/gpt2/runs/{id}/saved`, `fine_tuning/gpt2_run_routes.py:41` | P | – | No / – | reads only; script flagged as navigation |
| Compare saved states | `features/fineTuning/Gpt2FineTuningResult.tsx:108` | `POST …/gpt2/compare`, `gpt2_routes.py:68` | Y | – | No / – | `:107` |
| Continue towards N updates | `features/fineTuning/Gpt2FineTuningResult.tsx:110` | `POST /api/runs/{id}/continue` | Y | N | No / – | `:110` |
| Stop comparison | `features/fineTuning/Gpt2FineTuningResult.tsx:112` | `POST …/jobs/{id}/stop` | P | – | No / – | |

## Train: fine-tune a chat model (`/train/chat-tuning`)
Reached: `TrainScreen.tsx:55` → lazy `features/tuning/ChatTuning.tsx`; saved-run panel when a run is selected (`SavedRun`, `ChatTuning.tsx:93`); held-back replies in `ChatTuningEvidence.tsx:42`. The recipe has no tunable hyperparameters (fixed, stated at `ChatTuning.tsx:87`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Allow this fixed model download | checkbox | `features/tuning/ChatTuning.tsx:72` | enables the download button (`:73`) | off | on/off; cleared after use | P | N | N | – | – | – | n50 |
| Training device | select | `features/tuning/ChatTuning.tsx:76` | device for check and start, `POST /api/chat-tuning/devices/check` (`tuning/chat_run_routes.py:10`) and `/runs` (`:15`); run device `training/worker.py:331-332` | cpu (`ChatTuning.tsx:50`) | cpu, mps (`chatTuningApi.ts:4`), only checked ones eligible | P | N | N | P | Y·g✓ | – | n51 |
| Prepared training case | select | `features/tuning/ChatTuning.tsx:83` | client: which prepared row to read (`:55`) | first prepared row | prepared rows | P | – | – | – | – | – | n52 |
| Saved step | select | `features/tuning/ChatTuning.tsx:111` | which step's evidence is read, `tuning/chat_run_routes.py:27` | none | saved steps | P | – | – | – | P·g✓ | – | n52 |
| Held-back case | select | `features/tuning/ChatTuningEvidence.tsx:44` | client: which case's replies to show | first case | comparison cases | Y | – | – | – | P·g✓ | – | n52 |

Notes:
- n50: The download source is shown nearby (H8 `ChatTuning.tsx:67`: "Source: Hugging Face, Qwen/Qwen3-0.6B…") and byte size (`:66`); the checkbox itself does not say it connects out. "Hugging Face" and "Qwen" have no glossary entry.
- n51: H8 `ChatTuning.tsx:75` explains the device check; no up/down or default reason (CPU against MPS).
- n52: Reading selectors; H8 `ChatTuning.tsx:111` area and `ChatTuningEvidence.tsx:43` explain the cases.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Use a verified local copy | `features/tuning/ChatTuning.tsx:70` | `POST /api/chat-tuning/assets/use-local`, `tuning/chat_assets_routes.py:15` | P | – | No / – | |
| Download the training model | `features/tuning/ChatTuning.tsx:73` | `POST /api/chat-tuning/assets/download`, `tuning/chat_assets_routes.py:20` → `https://huggingface.co/…` (`tuning/chat_assets.py:363`) | Y | N | Yes, huggingface.co / P | source named at `:67`, not on the button or checkbox; notice after (`:73`) |
| Check training device | `features/tuning/ChatTuning.tsx:77` | `POST /api/chat-tuning/devices/check`, `tuning/chat_run_routes.py:10` | Y | – | No / – | `:75` |
| Prepare authored examples | `features/tuning/ChatTuning.tsx:80` | `POST /api/chat-tuning/prepare`, `tuning/chat_assets_routes.py:25` | Y | – | No / – | `:79` |
| Start training | `features/tuning/ChatTuning.tsx:88` | `POST /api/chat-tuning/runs`, `tuning/chat_run_routes.py:15` | Y | N | No / – | recipe stated `:87` |
| Stop waiting | `features/tuning/ChatTuning.tsx:90` | client: aborts the request (`:61`) | P | – | No / – | the notice after says the server may continue (`:61`) |
| Stop | `features/tuning/ChatTuning.tsx:107` | `runAction(id,'stop')` → `training/routes.py:238` | Y | Y | No / – | `:107` "Stop takes effect at a completed update boundary. Continue uses the latest verified save" |
| Pause | `features/tuning/ChatTuning.tsx:107` | `runAction(id,'pause')` → `training/routes.py:224` | P | P | No / – | |
| Resume paused training | `features/tuning/ChatTuning.tsx:107` | `runAction(id,'resume')` → `training/routes.py:231` | Y | – | No / – | |
| Continue from latest save | `features/tuning/ChatTuning.tsx:107` | `runAction(id,'continue')` | Y | – | No / – | `:107` |

### Excluded
Navigation, tabs, disclosures, paging, re-reads and client notice resets: 16 rows — `features/fineTuning/FineTuning.tsx:10` (×2, origin switch, aria-pressed, sets `?origin`), `features/fineTuning/Gpt2FineTuning.tsx:32` (refresh: re-reads), `features/fineTuning/Gpt2FineTuningResult.tsx:51` (refresh), `features/fineTuning/NativeFineTuningResult.tsx:29` (refresh), `features/train/EmbeddingTrainForm.tsx:63` (load more: paging), `features/train/MiniLMTrainForm.tsx:45` (paging), `features/train/EncoderAdmission.tsx:136` (clears notice), `features/train/EncoderAdmission.tsx:146` (re-reads Runs), `features/train/EncoderAdmission.tsx:149` (clears notice), `features/train/TrainingLesson.tsx:129` (clears notice), `features/tuning/ChatTuning.tsx:41` (stage selector, view only), `features/tuning/ChatTuning.tsx:71` (refresh readiness: re-read), `features/tuning/ChatTuning.tsx:113`, `features/tuning/ChatTuning.tsx:114`, `features/tuning/ChatTuning.tsx:116` (reopen current evidence: re-read).
Not a control: 3 rows — `features/train/TrainForm.tsx:363` (SettingRow wrapper; each GPT field counted above), `features/train/EmbeddingTrainForm.tsx:173` (SettingRow wrapper; fields counted above), `features/train/MiniLMTrainForm.tsx:98` (SettingRow wrapper; fields counted above).

## Tally for slice g1-training
- Controls (settings rows): 85; fully explained: 6 (the six break-it switches); partly: 79; none (a–e all N or –): 0.
- Per screen: `/train` GPT 34 (6 full); `/train?kind=embedding` 10 (0); `/train?kind=minilm` 10 (0); `/train/experiments` 5 (0); `/train/lesson` 2 (0); `/train/fine-tune` saved model 10 (0); `/train/fine-tune?origin=local` 9 (0); `/train/chat-tuning` 5 (0).
- Buttons that act: 31; stating what they do Y 18, P 12, N 1 (Admit this model); stating undo where lasting: Y 1, P 5, N 9 of 15 lasting actions; connecting out: 1 (Download the training model → huggingface.co), stated only partly (source line nearby, not on the control).
- Excluded: 16; not a control: 3; unclassified: none. Server-driven expansion: 34 + 8 + 7 settings come from 3 loop rows.
- Gaps worth priority:
  - No GPT or encoder setting says why its default was chosen; the Tiny-preset reason exists only as a server code comment (`kinds/gpt_kind.py:174-175`).
  - H1 hides the server's own field text, including the only measured numbers for context length and gradient clipping (`kinds/gpt_kind.py:226-233`, `:286-292`); measured results for warm-up, learning rate, heads, width/depth, tokeniser and dropout (`docs/experiments.md`) are not shown at the controls (only on Guided experiments).
  - Limits are shown as "min to max" but not what happens at each limit, except where H1 mentions 0 (warm-up, decay, clipping, snapshots).
  - Fine-tune (saved and GPT-2) Updates, Learning rate and Seed have no explanation at all and their limits are invisible HTML attributes; the copy refers to "the shown limits".
  - Labels that hide the standard term: Width (d_model), Questions per update (batch size), Training data loading (memory mapping), Evaluate/Save/Snapshot every (interval), Training temperature (contrastive temperature).
  - Private-use consents (7 checkboxes) rarely say what the server will read; the model download consent does not say it connects to Hugging Face on the control itself.
  - Encoder settings are inside a closed disclosure; `SettingRow` H2 fallback is now dead code in this group.
- Help patterns seen: H1 42 controls — `SettingRow.tsx:63` (26 GPT, 8 embedding, 7 MiniLM fields), `BreakIt.tsx:62` (6), `TrainScreen.tsx:103`, `TrainForm.tsx:384`, `EmbeddingTrainForm.tsx:60`, `MiniLMTrainForm.tsx:42`, `:114`, `:124`; range span `SettingRow.tsx:41`; H2 0 (fallback `SettingRow.tsx:57-62` never reached); H3 `TrainForm.tsx:250`, `:274`, `:294`, `:330`, `EmbeddingTrainForm.tsx:162`, `:234`, `MiniLMTrainForm.tsx:126`, `Experiments.tsx:281`, `:419-423`, `TrainingLesson.tsx:110`, `:114`; H4 `ChatTuning.tsx:115` (saved comparisons, not a control); H5 `TrainScreen.tsx:122-127` (training_loop, learning_rate, snapshots, break_it, experiments); H7 `TrainForm.tsx:379` (preset values); H8 `NativeFineTuning.tsx:35-36`, `:87`, `:97`, `NativeFineTuningResult.tsx:38`, `Gpt2FineTuning.tsx:25-26`, `:103`, `:105`, `Gpt2FineTuningResult.tsx:107`, `:110`, `ChatTuning.tsx:67`, `:75`, `:79`, `:87`, `:107`, `MiniLMTrainForm.tsx:92-93`; "Measured result and why" details `BreakIt.tsx:64-69`.


<!-- group: g3-datasets -->
## New dataset form (`/datasets` → New dataset, Try the built-in sample or Import ZIP)
Reached: `routes.tsx` `datasets/*` → `DatasetsScreen.tsx:13` index → `DatasetList` → `features/datasets/DatasetList.tsx:99` renders `NewDatasetForm` when a draft is open (New dataset, Try the built-in sample, Import ZIP; also `/datasets?new=upload`). Source forms sit in `Sources.tsx` tabs "Files, text and websites" / "From Hugging Face", then the Source type select. Confirmed from source; not seen rendered.

Server entry for every setting here: `POST /api/datasets` `server/modellab/datasets/routes.py:68`, body model `NewDataset` `routes.py:35`, then `create_dataset` → `builds.py` (planning `builds.py:185`–`260`, build `builds.py:1201`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Name | text | `features/datasets/NewDatasetForm.tsx:95` | dataset's display name, `routes.py:39` → `create_dataset` `routes.py:100` | empty; "My first dataset" with the sample (`NewDatasetForm.tsx:26`) | required; server ≥1 char `routes.py:39`, no maximum | P | – | N | P | N·g✓ | – | n1 |
| Source type | select | `features/datasets/Sources.tsx:241` | client only: picks which source form is drawn (`Sources.tsx:253`–`261`); each sends a different `type` (`server/modellab/datasets/sources.py:304`) | Folder; Upload for Import ZIP; Built-in sample for Try (`Sources.tsx:201`) | 10 kinds `Sources.tsx:17` | Y | P | N | Y | N·g✗ | – | n2 |
| Compose Unicode characters (NFC) | checkbox | `features/datasets/DatasetCleaning.tsx:42` (step `nfc`) | `normalise_nfc` `cleaning.py:131`, applied `cleaning.py:286` | off | on/off; server `StepName` `cleaning.py:66` | Y | N | P | – | Y·g✗ | – | n3 |
| Remove control characters | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`control_characters`) | `remove_control_characters` `cleaning.py:139` | off | on/off | Y | N | P | – | N·g✗ | – | n3 |
| Remove byte-order marks and selected zero-width characters | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`invisible_characters`) | `remove_invisible_characters` `cleaning.py:149` | off | on/off | Y | N | P | – | P·g✗ | – | n3 |
| Collapse white space | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`whitespace`) | `collapse_whitespace` `cleaning.py:160` | off | on/off | Y | P | P | – | N·g✓ | – | n3, n4 |
| Drop exact duplicate passages | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`exact_duplicates`) | 16-byte BLAKE2 hash set, drops repeats `cleaning.py:291`–`298` | off | on/off; memory cap `REMEMBERED_BYTES` `cleaning.py:62` | Y | P | P | N | N·g✓ | N | n3, n4, n5 |
| Drop short passages | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`min_length`) | `is_too_short` `cleaning.py:172`, `cleaning.py:300` | off | on/off | Y | N | P | – | N·g✗ | – | n3 |
| Drop near-duplicate passages | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`near_duplicates`) | MinHash signatures of five-word shingles, `_NearDuplicates` `cleaning.py:236`–`249` | off | on/off; memory cap `cleaning.py:62` | Y | N | P | N | N·g✗ | N | n3, n5 |
| Filter passages by writing system | checkbox | `features/datasets/DatasetCleaning.tsx:42` (`language`) | `script_share` `cleaning.py:185`, drop `cleaning.py:307` | off | on/off | Y | P | P | – | N·g✗ | – | n3, n4 |
| Minimum characters per passage | number | `features/datasets/DatasetCleaning.tsx:45` | `min_chars` → `cleaning.py:301` | 20 (client `:45`, server `cleaning.py:91`) | 1–10,000 client `:45`, server `cleaning.py:91` | P | N | N | N | N·g✗ | – | n6 |
| Minimum estimated share of five-word groups in common | number | `features/datasets/DatasetCleaning.tsx:47` | `threshold`: drop when similarity ≥ it `cleaning.py:249` | 0.8 (client `:48`, server `cleaning.py:92`) | 0.5–1 client `:48`, server `cleaning.py:92` | P | N | N | N | N·g✗ | – | n6 |
| Writing system | select | `features/datasets/DatasetCleaning.tsx:51` | `script` → `script_share` `cleaning.py:185` | Latin (first option; server `cleaning.py:93`) | latin, cyrillic, greek (client and `cleaning.py:93`) | P | P | N | Y | N·g✗ | – | n7 |
| Minimum share of letters in this writing system | number | `features/datasets/DatasetCleaning.tsx:53` | `min_share`: drop when share < it `cleaning.py:308` | 0.5 (client `:54`, server `cleaning.py:94`) | 0–1 client, server `cleaning.py:94` | P | N | N | N | N·g✗ | – | n6, n7 |
| Split processor (Python / Apache Spark) | radio ×2 | `features/datasets/DatasetProcessor.tsx:54`, `features/datasets/DatasetProcessor.tsx:60` | `processor` `routes.py:45` → `use_spark` `builds.py:1201`; Spark job `spark.py:110`; checks `builds.py:1596` | Python (`NewDatasetForm.tsx:30`, `routes.py:45`) | python/spark; Spark disabled when unavailable or a source is unsupported (`DatasetProcessor.tsx:61`, `:30`) | Y | P | P | Y | Y·g✓ | N | n8 |
| Mark this dataset private | checkbox | `features/datasets/NewDatasetForm.tsx:114` | `private` `routes.py:42`/`:107`; export refused without consent `export_routes.py:160`; model inspection needs consent `inspect/model_targets.py:174`, `:409` | off; on when an Outpost passage is added (`NewDatasetForm.tsx:38`, `routes.py:107`) | on/off | P | P | N | – | Y·g✓ | – | n9 |
| Source location (folder) | select | `features/datasets/Sources.tsx:41` | `location_id` → `source_folder` `builds.py:208`–`214` (`linked.py`) | "Folder on this machine" | registered connected locations; disconnected disabled `Sources.tsx:45`; server pattern `sources.py:78` | P | N | N | P | N·g✗ | – | n10 |
| Original files | select | `features/datasets/Sources.tsx:52` | `storage_mode`; copy counted and copied `builds.py:489`, in place stays linked `linked.py:54` | Read in place (first option; `builds.py:214`) | in_place, copy (`sources.py:79`); only with a location `builds.py:217` | Y | P | N | Y | N·g✗ | – | n10 |
| Folder (path, or folder picker in network mode) | text / picker | `features/datasets/Sources.tsx:62`, `features/datasets/Sources.tsx:60` | `path` → `_check_local_source` `builds.py:219`; scanned `build_process.py:80` | suggested Outpost guides folder (`routes.py:33`, `routes.py:165`) | required; must exist on the lab computer `builds.py:219` | Y | – | P | P | N·g✗ | – | n11 |
| Extra extension | text | `features/datasets/Sources.tsx:76` | `extensions`, read as plain text besides the defaults `sources.py:84`; scan `builds.py:314` | none | `^\.[a-z0-9_+-]{1,16}$` client `Sources.tsx:37`; server `sources.py:91` | N | N | N | N | N·g✗ | – | n12 |
| CSV column or JSON-lines field | text | `features/datasets/SourceFields.tsx:16` (used `Sources.tsx:84`, `RemoteSource.tsx:61`, `UploadSources.tsx:72`) | `text_column` `sources.py:61` → `builds.py:699`, `:718` → `extract.py:250` | "text" (`sources.py:61`; placeholder only) | ≤200 chars client and server `sources.py:61`, name check `sources.py:64` | P | – | P | N | Y·g✓ | – | n13 |
| Title (paste text) | text | `features/datasets/Sources.tsx:145` | `TextSource.title` `sources.py:109` (document name) `builds.py:351` | none | required, ≤200 characters and 800 bytes, `pasted_title` in `GET /api/limits` (`text_limits.py PASTED_TITLE`; counted on the page and in `sources.py TextSource`) | P | – | – | P | – | – | |
| Text (paste text) | textarea | `features/datasets/Sources.tsx:147` | `TextSource.text` `sources.py:110`, read `builds.py:500` | none | required; ≤50,000,000 UTF-8 bytes, `pasted_text` in `GET /api/limits` (`text_limits.py PASTED_TEXT`), counted on the page (`TextLimitNote`) and in `sources.py TextSource`; whole request ≤51 MB `routes.py BODY_LIMIT`, server only | P | – | – | N | – | – | n14 |
| Starting web address | url | `features/datasets/Sources.tsx:150` | `start_url` → `check_start` `site.py:77`; `crawl` `build_process.py:133`, `site.py:310` (connects out) | none | required, ≤2000 (client and `sources.py:256`); same host only `sources.py:258` | P | – | – | P | N·g✗ | – | n15 |
| Path prefix | text | `features/datasets/Sources.tsx:151` | only links under it are followed `site.py:81`, `site.py:320` | "/" (client `:151`, server `sources.py:257`) | required, ≤2000; no `?` or `#` `site.py:82` | Y | P | N | N | N·g✗ | – | n15 |
| Maximum pages | number | `features/datasets/Sources.tsx:152` | stops the crawl `site.py:333`, `site.py:339` | 200 (client `:152`, server `sources.py:259`) | 1–2000 client, server `sources.py:259`, `site.py:318` | P | N | N | N | N·g✗ | – | n15 |
| Outpost source | select | `features/datasets/Sources.tsx:187` | client only: address (MCP) form or local-folder form (`Sources.tsx:192`–`195`) | Connect by address | 2 options | P | – | N | Y | P·g✓ | – | n16 |
| Outpost address | text | `features/datasets/OutpostMcpSource.tsx:122` | `POST /api/datasets/outpost-mcp/connect` `outpost_mcp_routes.py:75` → `_call` `:53` (connects out to Outpost) | empty | ≤256; supported local address only (client `canonicalEndpoint`, server `outpost_mcp_routes.py:26`) | Y | – | – | P | Y·g✓ | – | n16 |
| Search words (Outpost) | text | `features/datasets/OutpostMcpSource.tsx:134` | `search_library` `outpost_mcp_routes.py:83` | empty | ≤200; up to 30 results, six at a time | Y | – | – | Y | – | – | |
| Outpost data folder (path or picker) | text / picker | `features/datasets/Sources.tsx:157` | `read_outpost` `datasets/outpost.py:359` | none | required | Y | – | – | N | – | – | |
| Notes export inside the folder | text | `features/datasets/Sources.tsx:158` | `notes_export` → `_notes` `outpost.py:367` | none (optional) | ≥1 char if given `sources.py:274` | P | – | N | N | N·g✗ | – | |
| Exported dataset folder (path or picker) | text / picker | `features/datasets/Sources.tsx:162` | `ExportSource` `builds.py:659` (`export_read.py`) | none | required; must hold an export marker | Y | – | – | N | – | – | |
| ZIM archive path | text | `features/datasets/Sources.tsx:166` | `read_zim` `outpost.py:439` (runs zimdump) | none | required, local file `builds.py:231` | P | – | – | N | Y·g✓ | – | |
| Choose articles by | select | `features/datasets/Sources.tsx:168` | exactly one selection `outpost.py:374` | Article count | 3 options | P | N | N | Y | N·g✗ | – | |
| Article count | number | `features/datasets/Sources.tsx:173` | `article_count` `outpost.py:439` | 100, the server's suggestion (`datasets/limits.py ZIM_ARTICLE_COUNT`, `GET /api/limits`); a request with no selection is refused | 1–2000 from `GET /api/limits`, page and `sources.py ZimSource` | P | N | N | N | – | – | n17 |
| Title prefix | text | `features/datasets/Sources.tsx:174` | `title_prefix` `outpost.py:439` | none | ≤512 characters and 2,048 bytes, `zim_title` in `GET /api/limits` (`text_limits.py ZIM_TITLE`), page and `datasets/limits.py zim_selection_problem` | P | N | – | N | – | – | |
| Article titles, one per line | textarea | `features/datasets/Sources.tsx:176` | `titles` `outpost.py:379` | none | 1–2000 titles (`datasets/limits.py ZIM_TITLE_COUNT`), each ≤512 characters (`zim_title`), page and server | P | – | – | N | – | – | |
| Choose files | file | `features/datasets/UploadSources.tsx:59` | `POST /api/uploads` `routes.py:114` → `receive_upload` `uploads.py:137` | none | ≤50 MB each, client `UploadSources.tsx:32`, server `sources.py:20` | Y | – | – | Y | – | – | n18 |
| Include (ZIP member) | checkbox per file | `features/datasets/ArchiveUpload.tsx:64` | `members` → `POST /api/uploads/{id}/archive` `routes.py:138` → `import_archive` `archive_uploads.py:58` | readable non-CSV/JSONL files selected (`ArchiveUpload.tsx:27`) | 2,048 entries, 16 MiB a file, 64 MiB in all (`ArchiveUpload.tsx:71`; `formats.py`) | Y | – | Y | Y | Y·g✓ | – | full |
| Text column for selected ZIP files | text | `features/datasets/ArchiveUpload.tsx:72` | `text_column` on each imported upload `ArchiveUpload.tsx:41` → `extract.py:250` | empty | required when a CSV/JSONL is selected; ≤200 | Y | – | – | N | P·g✓ | – | |
| Web address | url | `features/datasets/RemoteSource.tsx:59` | size check `POST /api/downloads/check` `downloads/routes.py:97`; fetch `builds.py:246`, `fetch.py:470` (connects out) | empty | required, ≤2000 (`sources.py:141`); address check `builds.py:247` | Y | – | – | P | – | – | n19 |
| Public text | select | `features/datasets/RemoteSource.tsx:68` | `PublicSource` → `public_text(id)` `builds.py:241` | first listed | catalogue `routes.py:176` | Y | – | N | Y | – | – | |
| Allow this download of N bytes | checkbox | `features/datasets/RemoteSource.tsx:91` | sends `confirmed_bytes` (`RemoteSource.tsx:50`, `:53`); server refuses a file over 50 MB without it `builds.py:241`–`243` | off | shown only when a download is needed | Y | P | – | Y | – | Y | n20 |
| Search Hugging Face datasets | search | `features/datasets/HubSource.tsx:83` | `GET /api/hub/datasets` `routes.py:289` → `hub.search` `hub.py:307` (huggingface.co) | empty | ≤200 | Y | – | – | P | Y·g✗ | – | n21 |
| Configuration (Hub) | select | `features/datasets/HubSource.tsx:124` | reopens detail `GET /api/hub/datasets/{id}` `routes.py:297` (connects out); sent as `config` | the preview's configuration | Hub's list | N | – | N | Y | Y·g✓ | – | n21, n22 |
| Split (Hub) | select | `features/datasets/HubSource.tsx:130` | as above; sent as `split` | first split of the configuration | Hub's list | N | – | N | Y | Y·g✓ | – | n21, n22 |
| Columns (Hub) | checkbox per column | `features/datasets/HubChoice.tsx:55` | `columns`, joined one per line `hub_rows.py:89` | first usable text column (`HubChoice.tsx:13`) | 1–20, client `:56`, server `sources.py:196` | Y | P | N | Y | Y·g✗ | – | |
| Text limit (bytes) | number | `features/datasets/HubChoice.tsx:77` | `max_bytes`: stop taking rows `hub.py:874`, `hub.py:897` | min(50 MB, dataset cap) `HubChoice.tsx:14`; server 50 MB `sources.py:197` | 1–cap client `:25`, server `sources.py:206` | Y | P | N | Y | N·g✗ | – | n23 |
| Between rows | select | `features/datasets/HubChoice.tsx:83` | `join` between rows `hub.py:874` | Blank line (`HubChoice.tsx:17`, `sources.py:198`) | blank line, new line, space, custom | N | N | N | P | N·g✗ | – | n24 |
| Row separator | textarea | `features/datasets/HubChoice.tsx:89` | custom `join` | empty | ≤100 (client and `sources.py:198`) | P | N | – | Y | N·g✗ | – | n24 |
| Download limit (bytes) | number | `features/datasets/HubChoice.tsx:96` | `confirmed_bytes` ceiling `hub.py:788`–`796`; refused below first file `hub.py:716` | min(split's download, cap) `HubChoice.tsx:15` | first file size–split download, client `:26`; server ≥1 `sources.py:199` | Y | P | N | Y | N·g✗ | P | n23 |
| Allow the lab to download up to N bytes | checkbox | `features/datasets/HubChoice.tsx:101` | client gate for sending `confirmed_bytes` (`HubChoice.tsx:28`, `:34`) | off | — | Y | – | – | Y | – | P | |

Notes:
- n1: Only "(required)". No note that the name is a label only and the id is generated.
- n2: H8 `Sources.tsx:246` and H4 `Sources.tsx:247` ("choosing a source") give when to use each kind. Real-world name (data source, ingestion) not given.
- n3: All eight sit inside a collapsed `<details>` "Cleaning steps" (`DatasetCleaning.tsx:30`) with H8 `DatasetCleaning.tsx:33` (none selected keeps text as read: why off is the default is implied, hence c P) and H4 `DatasetCleaning.tsx:34` (one worked example: white space then duplicates). Labels name the operation; no per-step help. Order rule "in the order shown" `:33`. Results per step appear only afterwards in the Build report.
- n4: H4 `DatasetCleaning.tsx:37` gives one trade-off each for white space (code indentation), repeats (frequency) and the script filter (mixed scripts).
- n5: Memory cost measured (about 110 bytes per kept passage for exact, 640 for near; 1 GB limit), `cleaning.py:58`–`63`, `docs/data-pipeline.md:393`; not shown. Terms deduplication (g✓), MinHash, shingle, Jaccard similarity (g✗) not named.
- n6: Label only; `min`/`max` attributes only. Nothing says what raising or lowering does (for example 1.0 drops only near-identical passages; 0 for share drops nothing; a passage with no letters is always kept, `cleaning.py:308`).
- n7: H3 `DatasetCleaning.tsx:55`: rough filter, languages sharing an alphabet both pass. Not aria-linked.
- n8: H8 `DatasetProcessor.tsx:52`, H3 `:58`, `:65` (aria-describedby), limits `:67`–`69`, status `:70`, guide link `:75`. Java start-up time stated without a figure; the Build report measures elapsed and processor time after a build (`docs/data-pipeline.md:260`–`269`). Why Python is the default is implied ("the lab's usual split").
- n9: H8 `NewDatasetForm.tsx:116` explains the memorisation risk, not the mechanism (export and inspection need a confirmation). The automatic default for Outpost passages is not explained.
- n10: H3 `Sources.tsx:54`–`55` (shown once a location is chosen) explains in place against copy; `<details>` `Sources.tsx:56` says what training will read. Disk cost of a copy not stated.
- n11: H3 `Sources.tsx:64`–`73`, aria-describedby `:63`, lists the formats read; the suggested default is explained only when missing (`:71`). In network mode a `FolderPicker` (`Sources.tsx:60`) replaces the text field.
- n12: No explanation. Nothing says that files with these extensions are read as plain text.
- n13: ExplainPanel `datasets_sources` (`content/explain/start.ts:97`) says the chosen field decides which words enter: P. The default "text" appears only as a placeholder.
- n14: The 50 MB limit is counted on the page and in the server (lab-15p, 18 December 2026); the 51 MB request limit is the server's only.
- n15: H8 `Sources.tsx:153`: reads robots rules, follows links on the same host under the path, check terms and copyright. Time cost (polite interval and robots delay, `site.py:232`), link depth limit 8 (`site.py:27`) and byte allowance not stated.
- n16: H3 `Sources.tsx:193`, `OutpostMcpSource.tsx:109`, `:126` (names Model Context Protocol), `<details>` with LearningFlow `OutpostMcpSource.tsx:111`.
- n17: 100 is the server's suggestion, which the form fills in; the server itself has no default (one of three choices required).
- n18: H8 `UploadSources.tsx:57` (50 MB, ZIP contents) and `Sources.tsx:259` (sends copies to the lab computer).
- n19: H3 `Sources.tsx:254`, `RemoteSource.tsx:76`, `:94`: the check and Make dataset contact the host. 50 MB one-go limit and background download not stated before the check.
- n20: After a check the form shows the host's size, the dataset limit, free disk on this machine and the reserve (`RemoteSource.tsx:83`–`86`): f Y.
- n21: H8 inside the label `HubSource.tsx:86` (search sends words to Hugging Face; opening a result asks the Hub). Changing Configuration or Split also contacts the Hub (`HubSource.tsx:126`, `:130`); not stated beside them. "Hugging Face Hub" has no glossary entry.
- n22: A Hub "split" (train/test on the Hub) is not the lab's training/validation split; the lab splits the chosen rows again (`store.py:129`). Nothing says so; the shared word invites confusion.
- n23: H8 inside the label `HubChoice.tsx:79`, `:93`, `:99`, disk line `:104`–`106` (free space after planned writes, reserve): f P for the download limit.
- n24: Label only. The rows' separator becomes text the model trains on; not stated.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Remove (source row) | `features/datasets/NewDatasetForm.tsx:102` | client: drops the draft entry | Y | N | No | |
| Make dataset | `features/datasets/NewDatasetForm.tsx:123` | `POST /api/datasets` `routes.py:68` → `create_dataset` | P | N | Yes for web address, public text, Hub and site sources (`builds.py:246`, `site.py:310`, `hub.py`) / Y `NewDatasetForm.tsx:118` | b1 |
| Cancel (draft) | `features/datasets/NewDatasetForm.tsx:126` | client: discards the draft (`DatasetList`) | P | N | No | b2 |
| Try locations again | `features/datasets/Sources.tsx:49` | refetch registered locations | Y | – | No | |
| Add extension | `features/datasets/Sources.tsx:80` | client: adds to `extensions` | Y | – | No | |
| Remove .ext | `features/datasets/Sources.tsx:81` | client: removes from `extensions` | Y | – | No | |
| Add source (folder, text, site, Outpost folder, export, ZIM) | `features/datasets/Sources.tsx:179` | client: adds a source to the draft | P | P | No now; a site is crawled at Make dataset / Y `Sources.tsx:153` | |
| Remove (uploaded file) | `features/datasets/UploadSources.tsx:65` | aborts the upload, drops it from the list; the server's temporary upload stays | P | N | No | b3 |
| Add source (uploads) | `features/datasets/UploadSources.tsx:73` | client: adds uploads to the draft | P | P | No | |
| Retry ZIP preview | `features/datasets/ArchiveUpload.tsx:49` | `GET /api/uploads/{id}/archive` `routes.py:130` | Y | – | No | |
| Select all readable files | `features/datasets/ArchiveUpload.tsx:56` | client selection | Y | – | No | |
| Clear selection | `features/datasets/ArchiveUpload.tsx:58` | client selection | Y | – | No | |
| Add N selected files | `features/datasets/ArchiveUpload.tsx:75` | `POST /api/uploads/{id}/archive` `routes.py:138` → `import_archive` `archive_uploads.py:58` | Y `ArchiveUpload.tsx:52` | N | No | |
| Check Spark setup again | `features/datasets/DatasetProcessor.tsx:73` | refetch `GET /api/datasets/processors` `spark.py:110` | Y | – | No | |
| Add Hub source | `features/datasets/HubChoice.tsx:107` | client: adds to the draft | P | P | Not now; at Make dataset / Y `NewDatasetForm.tsx:119` | |
| Search the Hub | `features/datasets/HubSource.tsx:88` | `hub.search` `hub.py:307` | Y | – | Yes, huggingface.co / Y `HubSource.tsx:86` | |
| (Hub result id) | `features/datasets/HubSource.tsx:93` | opens detail `hub.py:272` and the dataset viewer | P | – | Yes, huggingface.co and datasets-server / Y `HubSource.tsx:86` | |
| Connect | `features/datasets/OutpostMcpSource.tsx:129` | `outpost_mcp_routes.py:75` | Y `:126` | – | Yes, the Outpost address / Y | |
| Search (Outpost) | `features/datasets/OutpostMcpSource.tsx:139` | `outpost_mcp_routes.py:83` | Y `:137` | – | Yes, Outpost / Y | |
| Cancel request | `features/datasets/OutpostMcpSource.tsx:142` | client abort | Y | – | No | |
| (Outpost result) | `features/datasets/OutpostMcpSource.tsx:150` | `POST …/read` `outpost_mcp_routes.py:88`; saves the reply as a local passage upload | P `:145` | P `:177` | Yes, Outpost / P | b4 |
| Cancel request (preview) | `features/datasets/OutpostMcpSource.tsx:163` | client abort | Y | – | No | |
| Add passage | `features/datasets/OutpostMcpSource.tsx:172` | client: adds the saved receipt to the draft | Y | P | No | |
| Next six results | `features/datasets/OutpostMcpSource.tsx:182` | next search page `outpost_mcp_routes.py:83` | P | – | Yes, Outpost / Y `:137` | |
| Check download size | `features/datasets/RemoteSource.tsx:77` | `POST /api/downloads/check` `downloads/routes.py:97` | Y `:76` | – | Yes, the host / Y `Sources.tsx:254` | |
| Add source (web) | `features/datasets/RemoteSource.tsx:95` | client: adds to the draft | Y `:94` | P | At Make dataset / Y `:94` | |

Notes:
- b1: The screen-level ExplainPanel `datasets_sources` (`content/explain/start.ts:96`) says what pressing Make dataset does; nothing beside the button. A made dataset can be deleted later; not stated. The 10% validation share it holds back is not stated anywhere on the form (see the gaps).
- b2: Uploads already sent stay as temporary files (`NewDatasetForm.tsx:109` mentions this only for drafts).
- b3: Aborting does not delete an upload that has arrived.
- b4: The result button looks like a disclosure (`aria-expanded`) but it reads the passage from Outpost and saves a copy locally.

### Excluded
Navigation, tabs, disclosures, paging, opening forms: 20 rows — `features/datasets/AllSavedText.tsx:97` (disclosure; reads the splits), `features/datasets/DatasetBuild.tsx:80` (Keep dataset: closes the confirmation), `features/datasets/DatasetBuild.tsx:85` (Delete dataset: opens the confirmation, listed under detail), `features/datasets/DatasetList.tsx:31`, `features/datasets/DatasetList.tsx:91`, `features/datasets/DatasetList.tsx:92` (open the new-dataset form), `features/datasets/DatasetOrigins.tsx:29` (show more rows), `features/datasets/DataViewer.tsx:50` (copies text into the tokeniser's Try it box; saves nothing), `features/datasets/DataViewer.tsx:90` (go to the selected token), `features/datasets/DataViewer.tsx:171`, `features/datasets/DataViewer.tsx:178`, `features/datasets/DataViewer.tsx:188` (paging), `features/datasets/DataViewer.tsx:237` (disclosure), `features/datasets/HubSource.tsx:111` (back), `features/datasets/NewDatasetForm.tsx:142` (reopens the upload tab), `features/datasets/PipelineConversion.tsx:70` (opens the removal confirmation), `features/datasets/PipelineConversion.tsx:79` (Keep text files: closes it), `features/datasets/Sources.tsx:220` (tabs), `features/datasets/Stats.tsx:52`, `features/datasets/Stats.tsx:54` (paging).
Not a control: 1 row — `features/datasets/SourceFields.tsx:12` (the input inside the `SourceField` wrapper; each use is a row above).

## Dataset detail (`/datasets/:id`, views Overview, View data, Statistics, Build report, Pipeline, Export via `?view=`)
Reached: `DatasetsScreen.tsx:14` → `DatasetDetail.tsx:71` (views), `:91`–`96`; actions `DatasetDetail.tsx:110` → `DatasetBuild.tsx` `DatasetActions`. Source only.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dataset split (View data; also the tokeniser's dataset viewer) | select | `features/datasets/DataViewer.tsx:211` | which split is read `GET /api/datasets/{id}/data` `routes.py:248` → `pages.read_page` `pages.py:143` | Training (`DataViewer.tsx:202`) | train, val (`routes.py:248`) | Y | Y | N | Y | Y·g✓ | – | n25 |
| Word or phrase (Statistics) | text | `features/datasets/DatasetSearch.tsx:37` | `POST /api/datasets/{id}/search` `routes.py:254` → `search.search` `search.py:239` (case-insensitive substring) | empty | ≤200 client; server `TextSearch` `routes.py:224` | Y | – | – | P | N·g✗ | – | n26 |
| Search in (Statistics) | select | `features/datasets/DatasetSearch.tsx:40` | `split` `routes.py:226` | Training text | train, val | P | – | N | Y | P·g✓ | – | |
| Export this private dataset (Export) | checkbox | `features/datasets/DatasetExport.tsx:98` | `confirm_private` `export_routes.py:33`; refusal `export_routes.py:160` | off | private datasets only | Y | Y | P | – | Y·g✓ | – | n27 |
| New folder on the lab computer (Export) | text | `features/datasets/DatasetExport.tsx:107` | `folder` `export_routes.py:32` → `export_dataset` `export_routes.py:153` | empty | ≤4096 (client and server); new folder in an existing writable one | Y | – | – | P | N·g✗ | – | n28 |

Notes:
- n25: H3 `DataViewer.tsx:215` (aria-describedby, text `DatasetTeaching.tsx:6`–`9`) and H4 `DatasetSplitHelp` `DataViewer.tsx:209` (`DatasetTeaching.tsx:11`). Neither says the validation split is the last 10% of each document (`store.py:43`, `store.py:129`).
- n26: H8 `DatasetSearch.tsx:28`: sequence of characters, ignoring case, matches inside words.
- n27: Warning `DatasetExport.tsx:95` tied by aria-describedby: H3.
- n28: H3 text sits inside the label (`DatasetExport.tsx:109`), so it joins the field's name rather than its description.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Cancel build | `features/datasets/DatasetBuild.tsx:72` | `POST /api/datasets/{id}/cancel` `routes.py:205` | P | N | No | b5 |
| Retry build | `features/datasets/DatasetBuild.tsx:75` | `POST …/retry` `routes.py:212` → `retry_dataset` | P | – | Yes when the sources are on the web / N | b5 |
| Confirm deletion | `features/datasets/DatasetBuild.tsx:81` | Was `DELETE /api/datasets/{id}` `routes.py:198` → `store.py:582`; since 6 December 2026 the shared preview and confirmation, `/api/deletions/dataset/{id}` (`deletion_kinds.py`, same `delete_dataset`) | Y `DatasetBuild.tsx:79` | Y | No | |
| Search text | `features/datasets/DatasetSearch.tsx:44` | `search.py:239` | Y | – | No | |
| Search next part | `features/datasets/DatasetSearch.tsx:65` | next cursor `search.py:239` | Y `:51` | – | No | |
| Download ZIP | `features/datasets/DatasetExport.tsx:103` | `POST …/export` `export_routes.py:153`, browser download | Y `:91` | – | No | |
| Save to folder | `features/datasets/DatasetExport.tsx:111` | same, writes a folder on the lab computer | Y `:91`, `:109` | N | No | |
| Convert to Parquet (Pipeline) | `features/datasets/PipelineConversion.tsx:59` | `POST …/convert` `routes.py:268` → `store.py:691` | Y `:53` | P (text files kept `:69`) | No | |
| Confirm removal (Pipeline) | `features/datasets/PipelineConversion.tsx:80` | `DELETE …/old-files` `routes.py:278` → `store.py:860` | Y `:77` | Y ("permanently") | No | |
| Tokenise this page/excerpt (tokeniser viewer) | `features/datasets/DataViewer.tsx:48` | encodes the shown text with the tokeniser (`originEncodeQuery`) | P `:44`–`46` | – | No | |

Notes:
- b5: Labels only. A cancelled build becomes "failed" and can be retried; not stated. Retry fetches web sources again.

## Tally for slice g3-datasets
- Controls (settings rows): 58; fully explained: 1 (ZIP Include); partly: 56; none (a–e all N): 1 (Extra extension)
- Per screen: `/datasets` new dataset form 52 rows, 1 full; `/datasets/:id` 5 rows, 0 full; `/tokenisers/:id` dataset viewer 1 row, 0 full
- Buttons that act: 36; stating what they do Y 24, P 12; lasting effects 10, undo stated Y 2 (Confirm deletion, Confirm removal), P 2 (Outpost result, Convert), N 6; connecting out: 9 buttons (Make dataset, Retry build, Search the Hub, Hub result, Connect, Search, Outpost result, Next six results, Check download size), stated for 8 (not Retry build); the Hub Configuration and Split selects also connect out, not stated beside them
- Excluded: 20; not a control: 1; unclassified: 0
- Gaps worth priority: cleaning numeric options (min characters, near-duplicate threshold, script share) have no up/down, default or limit text; the 10% validation share is fixed in code (`store.py:43`) and shown nowhere; measured duplicate-step memory not shown; Hub Configuration/Split contact Hugging Face and "split" clashes with the lab's split; site crawl page limit lacks time and depth cost; Extra extension unexplained; Private's default and mechanism unexplained; glossary lacks NFC/Unicode normalisation, near-duplicate detection (MinHash, shingles), script/language filter, web crawl/robots.txt, Hugging Face Hub, text column, separator, file extension, storage location
- Help patterns seen: H3/H8 `field__help` about 30 times, aria-linked only at `Sources.tsx:63`, `DatasetProcessor.tsx:55`, `:62`, `DataViewer.tsx:211`, `DatasetExport.tsx:98`, `NewDatasetForm.tsx:124`; H4 ContextHelp 3 (`DatasetCleaning.tsx:34`, `Sources.tsx:247`, `DatasetTeaching.tsx:12` used at `DataViewer.tsx:209`, `DatasetDetail.tsx:56`); H5 ExplainPanel 4 (`NewDatasetForm.tsx:146`, `HubSource.tsx:140`, `DatasetExport.tsx:118`, `DatasetDetail.tsx:126`); new H9 LearningFlow in `<details>` (`OutpostMcpSource.tsx:112`, `components/LearningFlow.tsx`); plain `<details>` notes `Sources.tsx:56`, `ArchiveUpload.tsx:71`, `DatasetCleaning.tsx:30`

## Tokeniser dataset viewer (`/tokenisers/:id` → View dataset as tokens)
Reached: `features/tokenisers/TokeniserDetail.tsx:113` → `TokeniserDataViewer` `DataViewer.tsx:234` → `OriginPage`. Source only. (The split select there is the row `DataViewer.tsx:211` above.)

| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Excerpt from this page | select | `features/datasets/DataViewer.tsx:127` | client only: slices the page text that is shown and encoded (`DataViewer.tsx:110`–`112`) | Whole page | page segments | P | – | N | Y | N·g✗ | – | |


<!-- group: g4-tokenisers-learn-ngram -->
Paths in this fragment are relative to `web/src/` for the web app and to `server/modellab/` for the server. In a–e, "–" means not applicable and counts as met (a pure view selector has no cost, default rationale or industry name worth stating). Server lines are where the value takes effect.

## New tokeniser (`/tokenisers` → "New tokeniser" pressed, or `/tokenisers?dataset=<id>`)
Reached: `app/routes.tsx` `tokenisers/*` → `TokenisersScreen.tsx:18` index → `TokeniserList.tsx:134` renders `NewTokeniserForm` after `TokeniserList.tsx:72` or when `?dataset=` is set. Source only for the rendered layout.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dataset | select | `features/tokenisers/NewTokeniserForm.tsx:83` | picks the dataset whose training split is fitted: `tokenisers/store.py:301` → `_train_on_dataset` `store.py:304` (word reads first 1,000,000 chars `store.py:51`, BPE 50,000,000 `store.py:49`) | `?dataset=` or newest usable (`NewTokeniserForm.tsx:57`) | usable datasets only (`:54`); server `using_dataset` refuses a missing one | P | – | N | P | Y·g✓ | – | n1 |
| Tokeniser type | radio ×3 | `features/tokenisers/NewTokeniserForm.tsx:118` | chooses the class: `store.py:288` (`TOKENISER_CLASSES`), then `char.py`, `word.py:82`, `bpe.py:107` | byte-pair (`NewTokeniserForm.tsx:35`) | char / word / bpe; server refuses others `store.py:289` | Y | P | N | Y | Y·g✓ | N | n2 |
| Vocabulary size (byte-pair) | number | `features/tokenisers/NewTokeniserForm.tsx:137` | merges learned = size − 256: loop `bpe.py:132`, early stop `bpe.py:136-137` | 1,024 (`tokenisers/queries.ts:67`, `bpe.py:24`) | 257–8,192: input min/max `:141`, server `bpe.py:50` | Y | N | N | Y | Y·g✓ | N | n3 |
| Maximum vocabulary size (whole-word) | number | `features/tokenisers/NewTokeniserForm.tsx:137` (same input, word type) | keeps the size − 1 most frequent tokens plus unknown ID 0: `word.py:91` | 1,024 (`queries.ts:68`, `word.py:13`) | 2–8,192: input `:141`, server `word.py:19` | Y | N | N | P | Y·g✓ | – | n4 |

Notes:
- n1: Only the label "Dataset" and `NewTokeniserForm.tsx:128` ("learns its own vocabulary from the selected dataset's training split", H8). The fitting prefix limits (1 M / 50 M characters) are not stated here; `TokeniserDetail.tsx:~110` states them after the fact. Unavailable datasets are listed by `UnavailableDatasets`.
- n2: H3: each option has `aria-describedby` text (`NewTokeniserForm.tsx:19-21`, rendered `:124`) plus an example strip. Costs (vocabulary rows, embedding weights) are not stated; `settingGuidance.ts` `tokeniserGuidance` says "A larger vocabulary takes more weights" but only on Train. Why byte-pair is preselected is not said. Measurement exists, not shown: `docs/experiments.md:425` (character vs 1,024-entry byte-pair, validation loss per character 1.89 vs 2.45 at end, 1.68 at best). H5 ExplainPanels `tokens_char`/`tokens_word`/`tokens_bpe` sit at screen level (`TokeniserList.tsx:37-39`).
- n3: H3 `field__help` `NewTokeniserForm.tsx:151-154`: range, "256 bytes come first, plus one entry per learned merge", "may stop sooner if no pair occurs twice". Nothing on what a larger or smaller vocabulary costs (embedding table rows, output scores, rarer tokens); the server's own field text for Train says it (`kinds/gpt_kind.py:187` too_high) but is not shown here. Default 1,024 not labelled; the reason "suits a small dataset" appears only in the server refusal hint `bpe.py:55`. The only measurement is at 1,024 (`docs/experiments.md:430`), no size sweep.
- n4: Same H3 line: "including the unknown ID. The remaining entries go to the most frequent eligible tokens". What happens to rarer words (they become the unknown ID) is not said at the size field; only the type text mentions the unknown token.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Make tokeniser | `features/tokenisers/NewTokeniserForm.tsx:159` | POST `/api/tokenisers` `tokenisers/routes.py:95` → `store.py:272`; saves a tokeniser, byte-pair fits in a child process `store.py:343` | P | N | No / N | Saved result appears in the list; no deletion path named |

## Compare tokenisers (`/tokenisers/compare`)
Reached: `TokenisersScreen.tsx:19`. Source only for the entry link.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Tokeniser A / Tokeniser B | select ×2 | `features/tokenisers/compare/TokeniserCompare.tsx:91` | pins each saved tokeniser and its revision: `tokenisers/compare.py:96` | A from `?a=`, B empty (`TokeniserCompare.tsx:32`) | ready tokenisers; a vanished one is shown disabled | P | – | N | P | Y·g✓ | – | n5 |
| Text to compare | textarea | `features/tokenisers/compare/TokeniserCompare.tsx:103` | encoded by both: `compare.py:123`, checked `compare.py:159`, `:165` | empty (`:33`) | 120 code points, 480 UTF-8 bytes (`compare/compareApi.ts:4-5`; server `compare.py:23`, `lesson.py:11`) | P | – | – | Y | – | – | n6 |

Notes:
- n5: Label only. Options show type, id and entry count.
- n6: H3 `aria-describedby` `TokeniserCompare.tsx:107-108` gives the limit and its reason. What the comparison shows is left to the results.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Compare | `features/tokenisers/compare/TokeniserCompare.tsx:111` | POST `/api/tokenisers/compare` `compare.py:201`; read-only | P | – | No / N | |
| Reload both and compare | `features/tokenisers/compare/TokeniserCompare.tsx:122` | clears revision pins, compares again (`TokeniserCompare.tsx:64`) | P | – | No / N | shown only after `tokeniser_compare_changed` |

## Tokeniser detail (`/tokenisers/:id`)
Reached: `TokenisersScreen.tsx:20` → `TokeniserDetail.tsx` `Workbench` (`:103` FittingInputCheck, `:123` EncodeBox, `:126` TokeniserOrigin, `:131` VocabTable when the vocabulary is opened, `:140` MergeReplay for byte-pair).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Confirm checking the private training text locally | checkbox | `features/tokenisers/FittingInputCheck.tsx:70` | sends `confirmed`; server refuses without it: `tokenisers/fitting_input.py:454` | off (`FittingInputCheck.tsx:46`) | shown only for private input | Y | P | N | – | – | – | n7 |
| Text to tokenise | textarea | `features/tokenisers/EncodeBox.tsx:155` | POST `/api/tokenisers/{id}/encode` `tokenisers/routes.py:132` (via origin query `queries.ts:122`) | starter text from the page | no length limit stated; `EncodeRequest` `routes.py:31` has none | P | – | P | N | P·g✗ | – | n8 |
| Merges used | range | `features/tokenisers/MergeReplay.tsx:57` | client only: applies the first N saved merges to the text (`tokenisers/bpe.ts`) | 0 (`MergeReplay.tsx:24`) | 0 to merges learned; output shows "N of total" | Y | – | – | Y | Y·g✓ | – | n9 |
| Find a token | search | `features/tokenisers/VocabTable.tsx:167` | client only: filters the vocabulary rows (`VocabTable.tsx:34`), first 300 shown (`:17`) | empty | any text or ID | P | – | – | P | – | – | n10 |

Notes:
- n7: Label states the permission; the disabled Verify button shows the effect. Why it is needed (private text is read) is in the section note `FittingInputCheck.tsx:65` only partly.
- n8: H8 `EncodeBox.tsx:139` "New text uses the same saved IDs". The fuller explanation ("Typing here does not retrain…", `EncodeBox.tsx:143-149`) is in the non-origin branch, which the detail page does not use (`TokeniserDetail.tsx:123` always passes `origin`). Glossary has no "encoding" entry.
- n9: H8 `MergeReplay.tsx:46` "This replays rules already learned; it does not train again." Fully explained as a view control.
- n10: Placeholder "text or id" only.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Verify fitting text | `features/tokenisers/FittingInputCheck.tsx:76` | POST `/api/tokenisers/{id}/fitting-input/verify` `routes.py:108` → `fitting_input.py:460`; read-only | Y | – | No / N | note `FittingInputCheck.tsx:65` |
| Find this text in the current training split | `features/tokenisers/TokeniserOrigin.tsx:101` | POST `/api/datasets/{id}/search` (`tokenisers/queries.ts:152`); read-only | Y | – | No / N | |
| Start search again | `features/tokenisers/TokeniserOrigin.tsx:109` | same search from the first part | P | – | No / N | after `search_page_changed` |
| Reload saved tokens | `features/tokenisers/TokeniserOrigin.tsx:251` | refetches the saved tokens after the tokeniser changed | P | – | No / N | alert above says why |

## Learn: text and tokenisation (`/learn?lesson=text-and-tokenisation`)
Reached: `app/routes.tsx` `learn` → `features/learn/LearningPath.tsx:111` (lesson from `?lesson=`) → `:143` `TokeniserLesson`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Practice text | textarea | `features/learn/TokeniserLesson.tsx:98` | POST `/api/tokenisers/lesson` `tokenisers/routes.py:63` → BPE with at most 6 merges `tokenisers/lesson.py:149` and a character tokeniser; nothing saved | example text (`tokenisers/methodExample.ts`) | 1–120 characters: client `learn/tokeniserLessonApi.ts:45`, server `lesson.py:11` | Y | – | P | Y | P·g✓ | – | n11 |
| New text | textarea | `features/learn/TokeniserLesson.tsx:174` | same endpoint with `text`: encodes with both fitted tokenisers | example new text | 1–120 characters, as above | Y | – | P | Y | Y·g✗ | – | n12 |
| Choose from all N counted pairs | select | `features/learn/TokeniserLessonReplay.tsx:42` | client only: selects a recorded pair to highlight | first pair | the recorded pairs (shown when more than 6) | P | – | – | Y | – | – | view selector |
| Fitting step | range | `features/learn/TokeniserLessonReplay.tsx:177` | client only: chooses a recorded fitting round | current stage's round | 0 to rounds; value text "Step n · after n join rules" | Y | – | – | Y | – | – | view selector |
| Inspect a source group (count stage) | select (`OccurrenceSelect`) | `features/learn/TokeniserLessonReplay.tsx:190` | client only: chooses which source group to trace | first group | the recorded groups | P | – | – | Y | – | – | wrapper defined `TokeniserLessonTrace.tsx:48` |
| Inspect a source group (vocabulary stage) | select (`OccurrenceSelect`) | `features/learn/TokeniserLessonSteps.tsx:44` | as above | first group | as above | P | – | – | Y | – | – | |

Notes:
- n11: H3 `aria-describedby` hint `TokeniserLesson.tsx:100` gives the limit and count; the stage "Why?" line `:17` and `<details>` "What does fitting do?" `:131-134` state the mechanism and that nothing is saved. The six-merge cap (`lesson.py:10`) is stated only during replay. "Practice text" is the lab's word for a training corpus; "fit" has a glossary entry.
- n12: H3 hint `:176`, intro `:168`, `<details>` `:182-185`. Glossary lacks "encoding".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Run lesson / Fit edited practice text | `features/learn/TokeniserLesson.tsx:104` | POST `/api/tokenisers/lesson` `routes.py:63`; nothing saved | Y | – | No / N | `<details>` `:133` says nothing is saved |
| Use an accent and emoji example | `features/learn/TokeniserLesson.tsx:107` | client: replaces the practice text (`:84`) | P | N | No / N | typed text is lost without warning |
| Encode both ways | `features/learn/TokeniserLesson.tsx:179` | POST `/api/tokenisers/lesson` with `text`; read-only | Y | – | No / N | |

## Learn: neurons and neural networks (`/learn?lesson=neurons-and-neural-networks`)
Reached: `LearningPath.tsx:151` → `features/learn/CheckpointLesson.tsx` `CheckpointLesson` → `RunExperiment` → `Experiment` (needs a saved GPT run).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Run | select | `features/learn/CheckpointLesson.tsx:160` | chooses the run whose weights are read: POST `/api/runs/{id}/neurons/calculation` `inspect/routes.py:253` | first GPT with MLP and saved steps (`:153`) | all runs; unsuitable ones explained after choosing (`:170-177`) | P | – | N | P | Y·g✓ | – | n13 |
| Saved step | select | `features/learn/CheckpointLesson.tsx:115` | `step` → `inspect/neuron_lesson.py:23` resolves the checkpoint | latest saved step (`:105`) | the run's saved steps | P | – | N | P | P·g✓ | – | n14 |
| Prompt | textarea | `features/learn/CheckpointLesson.tsx:118` | tokenised and cut to the context: `neuron_lesson.py:30` | empty (required) | truncated to the model's context (stated only in the result, `:30`) | Y | – | – | P | N·g✗ | – | n15 |
| Token position | number | `features/learn/CheckpointLesson.tsx:122` | position whose input vector is read: `neuron_lesson.py:48` | blank = last token | min 0; max only refused by server | P | – | P | P | N·g✗ | – | n16 |
| Layer | number | `features/learn/CheckpointLesson.tsx:124` | `neurons._check_layer` `neuron_lesson.py:29`, block `:32` | 0 | min 0; max (layers − 1) stated only in the result `:31` | P | – | P | P | Y·g✓ | – | n16 |
| Neuron | number | `features/learn/CheckpointLesson.tsx:126` | weight row `fc.weight[neuron]` `neuron_lesson.py:49`; refused out of range `:34` | 0 | min 0; max only in the refusal | P | – | P | N | Y·g✓ | – | n16 |

Notes:
- n13: Intro `CheckpointLesson.tsx:158` "Choose a saved model and type a short prompt. This reads its weights…" (H8).
- n14: Label only; "checkpoint" not named.
- n15: Intro `:158`. Glossary has no "prompt" entry (only "sample prompt", "system prompt").
- n16: One H8 note `:128` for all three: "leave the position blank to inspect the final token. Layer zero is the first block. Neuron zero is its first hidden neuron." Ranges appear only after a successful calculation (`:30-31`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Calculate | `features/learn/CheckpointLesson.tsx:129` | POST `/api/runs/{id}/neurons/calculation` `inspect/routes.py:253` → `neuron_lesson.calculate`; read-only | Y | – | No / N | |

## Shared lesson controls (`features/learning`): `/learn/follow`, `/tiny-laboratory`, `/microscope`
Reached: `ReadingPlayback` at `features/follow/FollowScreen.tsx:318` (`/learn/follow`) and `features/tiny/TinyCourse.tsx:93` (`/tiny-laboratory`); `TrainingExample` at `FollowScreen.tsx:257` and `features/tiny/TinyEvidence.tsx:189`; `ReadingModes` at `FollowScreen.tsx:256`, `TinyEvidence.tsx:180`, `features/microscope/MicroscopeScreen.tsx:535`. State within each screen: source only.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Time per lesson | select | `features/learning/ReadingPlayback.tsx:17` | client only: delay before the next lesson page (`ReadingPlayback.tsx:12`) | 5 seconds (`:6`) | 2, 5, 10, 20 seconds | P | N | N | Y | – | – | n17 |
| Your choice | select | `features/learning/TrainingExample.tsx:37` | client only: the learner's guess, compared on reveal (`:43`) | none chosen | the tokens in this window | Y | – | – | Y | P·g✓ | – | n18 |

Notes:
- n17: Label only; the comment `:3` ("moves only through already-open lesson pages") is not shown.
- n18: Heading "What follows this token in the training text?" `:28`; "training target" appears only after reveal `:44`.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Play lessons / Pause lessons | `features/learning/ReadingPlayback.tsx:16` | client: starts a timer that advances the lesson page (`:7-14`) | P | – | No / N | |

## N-gram lab: fit (`/ngram`)
Reached: `app/routes.tsx` `ngram/:modelId?` → `features/ngram/NgramLab.tsx` → `FitModel`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dataset | select | `features/ngram/FitModel.tsx:66` | `ngram/service.py:184` opens the dataset; both splits encoded `service.py:199-205` | first ready (`FitModel.tsx:27`) | ready datasets; split sizes `ngram/limits.py:3-4` checked `service.py:204` | P | – | N | P | Y·g✓ | – | n19 |
| Tokeniser | select | `features/ngram/FitModel.tsx:69` | `read_lesson_tokeniser` `service.py:185`; vocabulary sets the table width | first available (`:30`) | ready, same dataset, ≤ 8,192 entries (`:29`, `limits.py:6`); others disabled with reason | P | – | N | Y | Y·g✓ | – | n19 |
| Token storage | select | `features/ngram/FitModel.tsx:73` | where encoded splits are written: `service.py:184` reserve, free-space check `:188`, `encoded.token_source(location_id)` `:201` | lab data folder (`:20`, `ngram/routes.py:28`) | local or a connected registered location; pattern `routes.py:28` | N | P | N | P | N·g✓ | – | n20 |
| Model order | select | `features/ngram/FitModel.tsx:77` | history length: validated `ngram/core.py:192`, used `core.py:224`, generation `routes.py:175` | bigram (`:21`, `routes.py:29`) | 2 or 3 (`routes.py:29`, `core.py:192`) | Y | P | N | Y | Y·g✓ | N | n21 |
| Smoothing amount | number | `features/ngram/FitModel.tsx:80` | alpha in `(count + alpha) / (total + alpha × V)`: `core.py:80`, `core.py:97`; checked `core.py:151-160` | 1 (`:22`, `routes.py:30`) | > 0 and alpha × V finite (`routes.py:30`, `core.py:158`, `service.py:195`); input says min 0 | Y | P | P | N | P·g✓ | – | n22 |

Notes:
- n19: H8 `LearningFlow` "What fitting saves" `FitModel.tsx:49-56` and `:57`. Limits in `<details>` "How much fits in this lesson?" `:88-92`.
- n20: Label "Token storage" and a link to Storage `:83`; the 8 MiB free-space need is in the `<details>` `:91`. Glossary has `token_location_id` and "training token files", but neither name is shown.
- n21: Option text "one preceding token" / "two preceding tokens" (`:78`) and `LearningFlow` `:52`. Cost (more distinct histories, more memory) is only in screen-level H5 `ngram_fit` (`content/explain/training.ts:10`). Measurement exists, not shown: `docs/concepts/ngram-baseline.md:148` (order-3 fits, peak memory 105 MiB vs 957 MiB by vocabulary).
- n22: H8 `FitModel.tsx:82`: "Each possible next token gets this much added to its count. Start with 1. A larger amount pulls the chances closer together." Smaller is not described; no reason for 1; 0 is refused silently (Fit counts disabled, `:34`) although `min="0"`. "Add-k smoothing" and "alpha" are the real names (glossary has both) and appear only in the guide `docs/concepts/ngram-baseline.md:41`.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Fit counts | `features/ngram/FitModel.tsx:84` | POST `/api/ngram/fit` `ngram/routes.py:95` → `service.py` `_fit` `:181`; saves a count model and encoded splits | Y | P | No / N | delete exists below; `<details>` `:91` says stopping discards the partial table |
| Cancel fit / scoring | `features/ngram/JobProgress.tsx:94` | POST `/api/ngram/jobs/{id}/cancel` `routes.py:105` | P | P | No / N | stated for fit only (`FitModel.tsx:91`) |

## N-gram lab: saved model (`/ngram/:modelId`)
Reached: `NgramLab.tsx:130` picker navigates to `/ngram/<id>` → `SavedModel` → `InspectCounts` and `HeldBackScores`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Saved model | select | `features/ngram/NgramLab.tsx:130` | navigates to `/ngram/<id>` (`NgramLab.tsx:107`) | none | saved models; missing and unavailable ones labelled | P | – | – | Y | – | – | view selector |
| Prompt | textarea | `features/ngram/InspectCounts.tsx:168` | tokenised for lookup and generation: `ngram/routes.py` `_prompt`, `inspect` `:122` | empty | 4,096 UTF-8 bytes (`limits.py:11`, `routes.py:41`) | Y | – | – | Y | N·g✗ | – | n23 |
| Candidate token ID | number | `features/ngram/InspectCounts.tsx:170` | token whose count is read: `routes.py:128-131` | blank = likeliest | 0 to V − 1 (`:170`; server `routes.py:129`) | Y | – | Y | Y | P·g✓ | – | n24 |
| Seed | number | `features/ngram/InspectCounts.tsx:182` | seeds a private CPU generator `core.py:285` | 0 (`:89`, `routes.py:48`) | −2⁶³ to 2⁶⁴ − 1 (`routes.py:48`); not stated | P | – | N | N | Y·g✓ | – | n25 |
| Temperature | number | `features/ngram/InspectCounts.tsx:183` | `adjust(logits, temperature)` `core.py:311` | 1 (`:90`, `routes.py:49`) | ≥ 0 (`routes.py:49`, `core.py:266`) | Y | P | P | P | Y·g✓ | – | n25 |
| Top-k | number | `features/ngram/InspectCounts.tsx:184` | keeps the k highest counts `core.py:306-308` | blank = all | 0 to V (`:184`; server ≤ 8,192 `routes.py:50`) | P | N | P | P | Y·g✓ | – | n25 |
| New tokens | number | `features/ngram/InspectCounts.tsx:185` | number of draws `core.py:286` | 256 (`limits.py:21`) | 1–4,096 (`routes.py:51`, `limits.py:13`) | P | P | N | Y | P·g✓ | – | n26 |
| Draw in the last batch | number | `features/ngram/InspectCounts.tsx:198` | client only: which draw to read | last draw | 1 to draws | P | – | – | P | – | – | view selector |
| GPT run (reference) | select | `features/ngram/HeldBackScores.tsx:102` | reference for `evaluate` `routes.py:110` → `evaluation.evaluate_saved` `evaluation.py:167` | first eligible (`HeldBackScores.tsx:78`) | eligible runs; others listed with reasons (`:55-72`, `:99-101`) | P | – | N | Y | P·g✓ | – | n27 |
| Saved step (reference) | select | `features/ngram/HeldBackScores.tsx:104` | reference `step` for the same call | latest saved step (`:80`) | the run's saved steps; memory limits in `<details>` `:108-110` | P | – | N | P | P·g✓ | – | n27 |

Notes:
- n23: H8 `InspectCounts.tsx:169` (empty, too long, uses the IDs of completed text) and the intro `:166-167`. Glossary has no "prompt" entry.
- n24: H8 `:171` "Leave blank for the likeliest token, or enter any ID from 0 to V − 1".
- n25: One H8 paragraph `:188` for the four fields: temperature 1 uses fitted chances, lower favours likely tokens, zero chooses the likeliest, blank top-k keeps all, each request starts from the seed. Higher temperature, what top-k 0 means (also keeps all, `core.py:306`), seed range and why 0 are not stated. The same four controls in `components/GenerationSettings.tsx` are another implementation (other group).
- n26: H8 `:189`: limit 4,096 "bounding CPU work and the stream size", "Try 1 first". Default 256 unexplained. Glossary entry is "maximum new tokens".
- n27: H8 `HeldBackScores.tsx:96-97`: choose a GPT with the same dataset and tokeniser; Runs charts answer a different question. "Checkpoint" not named.
- The private-data consent control in `InspectCounts.tsx:190` (`consent.notice`, `components/PrivateModelConsent.tsx`) is inventoried with `components`.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Reload saved models | `features/ngram/NgramLab.tsx:135` | refetches GET `/api/ngram/models` `routes.py:70` | P | – | No / N | |
| Export model | `features/ngram/NgramLab.tsx:71` | GET `/api/ngram/models/{id}/export` `routes.py:86`; browser saves `ngram-<id>.json` | Y | – | No / N | H8 `:75` and H4 ContextHelp `:76` |
| Delete model | `features/ngram/NgramLab.tsx:72` | opens the confirmation (`:72`) | P | Y | No / N | confirmation text `:82` |
| Confirm deletion | `features/ngram/NgramLab.tsx:84` | Was DELETE `/api/ngram/models/{id}` `routes.py:80`; since 6 December 2026 the shared preview and confirmation, `/api/deletions/ngram-model/{id}` (`deletion_kinds.py`) | Y | Y | No / N | "This permanently removes this model" `:82` |
| Inspect counts | `features/ngram/InspectCounts.tsx:172` | POST `/api/ngram/models/{id}/inspect` `routes.py:122`; read-only | Y | – | No / N | |
| Continue text | `features/ngram/InspectCounts.tsx:190` | POST `/continue` `routes.py:159`, streamed draws; needs private consent `routes.py:167` | Y | – | No / N | `:189` "leave the table and its held-back score unchanged" |
| Stop | `features/ngram/InspectCounts.tsx:191` | aborts the stream (`:158`); server stops with the connection | P | – | No / N | discard stated only after stopping |
| Inspect this draw’s counts | `features/ngram/InspectCounts.tsx:202` | POST `/inspect` with the draw's history | Y | – | No / N | |
| Return to the original prompt | `features/ngram/InspectCounts.tsx:203` | client: clears the generated text and draws (`:98-102`) | P | N | No / N | generated text lost without warning |
| Score N-gram | `features/ngram/HeldBackScores.tsx:92` | POST `/evaluate` `routes.py:110`; first 128 targets `evaluation.py:17`; nothing saved | Y | – | No / N | `:93` |
| Compare on the same targets | `features/ngram/HeldBackScores.tsx:106` | same with a GPT reference; loads its weights | Y | – | No / N | limits `<details>` `:108` |

## Excluded
Navigation, tabs, disclosures, paging, view selection: 39 rows —
`features/learn/TokeniserLesson.tsx:125` (stage nav), `:151`, `:153`, `:155`, `:156`, `:163`, `:164`, `:191`, `:192`, `:199`, `:200` (all move between already-computed stages); `features/learn/TokeniserLessonReplay.tsx:26` (select pair), `:82` (select step), `:182`, `:183` (step paging), `:224` (select group); `features/learn/TokeniserLessonTrace.tsx:120` (select token); `features/learning/ReadingModes.tsx:11` (Learn/Explore/Inspect view mode, tab-like, purpose line shown); `features/learning/ReadingPlayback.tsx:18` (Restart reading: back to page 0); `features/learning/TrainingExample.tsx:33` (select position), `:39` (reveal answer, disclosure); `features/tokenisers/EncodeBox.tsx:115` (read selected token); `features/tokenisers/MergeReplay.tsx:54`, `:68` (paging); `features/tokenisers/NewTokeniserForm.tsx:162` (Cancel closes the form); `features/tokenisers/TokeniserDetail.tsx:120` (View dataset as tokens, disabled offline placeholder); `features/tokenisers/TokeniserList.tsx:72` (New tokeniser opens the form); `features/tokenisers/TokeniserOrigin.tsx:130`, `:131` (search paging), `:136` (close search), `:164`, `:170`, `:174` (follow a token), `:210` (back to parent); `features/tokenisers/VocabTable.tsx:105` (inspect an ID); `features/tokenisers/VocabularyOverview.tsx:137` (length filter bar), `:150` (clear filter), `:184` (inspect operand); `features/ngram/NgramLab.tsx:85` (Keep model closes the confirmation).

Not a control: 1 row — `features/learn/TokeniserLessonTrace.tsx:48` (native select inside the `OccurrenceSelect` wrapper; counted at `TokeniserLessonReplay.tsx:190` and `TokeniserLessonSteps.tsx:44`).

## Tally for slice g4-tokenisers-learn-ngram
- Controls (settings rows): 39 (38 source lines; the vocabulary-size input is two rows, byte-pair and whole-word); fully explained: 2 (`MergeReplay.tsx:57`, `TokeniserLessonReplay.tsx:177`, both view controls); partly: 37; none: 0.
- Per screen: `/tokenisers` new form 4 (0 full); `/tokenisers/compare` 2 (0); `/tokenisers/:id` 4 (1); `/learn` tokenisation 6 (1); `/learn` neurons 6 (0); shared lesson controls 2 (0); `/ngram` fit 5 (0); `/ngram/:modelId` 10 (0).
- Buttons that act: 25; stating what they do (Y): 14, partly 11; stating undo where lasting (5 lasting: Make tokeniser, Use example, Fit counts, Delete, Confirm deletion, Return to prompt, Cancel): Y 2, P 2, N 3; connecting out: 0 (none state that they stay local).
- Excluded: 39; not a control: 1; unclassified: none.
- Gaps worth priority: (1) tokeniser vocabulary size has no up/down cost, no default reason and no measurement, while Train's `tokeniserGuidance` and the GPT field text already hold the cost text; (2) tokeniser type: default unexplained and the measured character vs byte-pair result (`docs/experiments.md:425`) not shown; (3) N-gram smoothing: smaller values, the >0 limit (input says min 0) and the names "add-k"/"alpha" missing; (4) N-gram sampling fields share one paragraph, miss higher-temperature effect, top-k 0, seed range and default reasons, and duplicate `GenerationSettings` instead of reusing it; (5) token storage select has no explanation beyond its label; (6) neuron lesson position/layer/neuron ranges appear only after a successful calculation; (7) "prompt" and "encoding" lack glossary entries.
- Help patterns seen: H3 ×5 (`NewTokeniserForm.tsx:118`, `:151`; `TokeniserCompare.tsx:107`; `TokeniserLesson.tsx:100`, `:176`); H8 ×12 (`NewTokeniserForm.tsx:128`; `FittingInputCheck.tsx:65`; `EncodeBox.tsx:139`; `MergeReplay.tsx:46`; `CheckpointLesson.tsx:128`, `:158`; `FitModel.tsx:57`, `:82`; `InspectCounts.tsx:169`, `:171`, `:188-189`; `HeldBackScores.tsx:96`); H4 ×1 (`NgramLab.tsx:76`, on an action, not a setting); H5 ×8 (`TokeniserList.tsx:37-39`, `TokeniserDetail.tsx:248-252`, `FitModel.tsx:93`, `InspectCounts.tsx:177`, `HeldBackScores.tsx:114`); `<details>` beside a form ×5 (`TokeniserLesson.tsx:131`, `:182`; `FitModel.tsx:88`; `HeldBackScores.tsx:108`; `OtherTokenisers.tsx`); `LearningFlow` as explanation ×1 (`FitModel.tsx:49`); H1, H2, H6, H7: none on controls in this group.


<!-- group: g6-chat-settings-storage -->
## Settings (`/settings`)
Reached: `app/routes.tsx:152` → `features/settings/SettingsScreen.tsx:118`; `ResetData` rendered at `SettingsScreen.tsx:181`. Model list and test message appear only when the chat API is on (`SettingsScreen.tsx:166`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Chat API | switch | `features/settings/SettingsScreen.tsx:153` | `PUT /api/settings {openai_api}` → `settings.py:131`; every `/v1` route refused with 403 when off, `openai/routes.py:169` | off (`settings.py:29`) | true/false, strict bool `settings.py:121` | Y | P | N | – | P·g✗ | – | n1 |
| Model | select | `features/settings/SettingsScreen.tsx:107` | client only: chooses the `model` name sent by the test message (`SettingsScreen.tsx:28`); server resolves `lab-<run>` to latest save, `openai/routes.py:468` area | first listed name (`SettingsScreen.tsx:82`) | names from `GET /v1/models` | Y | – | N | P | P·g✗ | – | n2 |
| Message (test) | textarea | `features/settings/SettingsScreen.tsx:47` | sent as one user message, `max_tokens: 32`, to `/v1/chat/completions` (`SettingsScreen.tsx:28-34`) → `openai/routes.py:468` | "The rain fell on" (`SettingsScreen.tsx:21`) | non-blank; 32 new tokens fixed | Y | – | N | P | N·g✗ | – | n3 |
| Type DELETE MODEL LAB DATA to confirm | text | `features/settings/ResetData.tsx:70` | must equal the phrase; sent with preview token to `POST /api/settings/reset` (`reset_data.py:189,193`) | empty | exact phrase, client `ResetData.tsx:75`, server `Literal` `reset_data.py:189` | Y | – | – | Y | – | – | n4 |

Notes:
- n1: Risk text `SettingsScreen.tsx:146-150` (H3, aria-describedby `chat-api-risk`) says what switching on allows for each network mode. Nothing says what "off" does (403 on `/v1`) or why off is the default (reason only in `settings.py:6-11`). The real name, "OpenAI-compatible chat API", is not shown at the switch (only in the ExplainPanel topic `chat_api`, `SettingsScreen.tsx:182`, H5). Glossary has `chat completion` and `api` but no "chat API"/"OpenAI-compatible API".
- n2: ContextHelp "model names" `SettingsScreen.tsx:101-105` (H4) plus note `:110` (H8) explain that a lab name follows the latest save. Why the first name is pre-selected is not said.
- n3: Bullets `SettingsScreen.tsx:49-51` (H3, described by `testEffect` on the button) state 32 tokens and that weights stay fixed. The default message's purpose is not stated.
- n4: `ResetData.tsx:52-53,67` state exactly what is deleted and kept and that it cannot be undone.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Send test message | `features/settings/SettingsScreen.tsx:54` | POST `/v1/chat/completions` or `/api/settings/chat/completions` (`:28`, `:113`) → `openai/routes.py` generation | Y (`:49-51`) | – | No (loopback to the lab itself) / N | private-model consent via `usePrivateModelConsent` `:20` |
| Preview deletion | `features/settings/ResetData.tsx:56` | GET `/api/settings/reset-preview` issues an expiring token (`reset_data.py:176-184`) | Y (`:52-53`) | – (reads only) | No / N | |
| Permanently delete lab data | `features/settings/ResetData.tsx:75` | POST `/api/settings/reset` (`reset_data.py:193`), then reloads | Y (`:52,62-67`) | Y ("cannot be undone", `:52`) | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 2 rows — `features/settings/ResetData.tsx:74` (Keep my data: closes the preview), `features/settings/SettingsScreen.tsx:87` (Refresh model names: re-reads the list, changes nothing).
Not a control: 0 rows.

## Storage (`/storage`)
Reached: `app/routes.tsx:140` area (`storage` route) → `features/storage/StorageScreen.tsx`; renders `ArchiveSetting`, `LocationsPanel` and one `StoredItem` (`StorageItemRow.tsx`) per item; each run row renders `RetentionPreview` (`StorageItemRow.tsx:112`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Archive folder | text | `features/storage/ArchiveSetting.tsx:38` | `PUT /api/settings {archive_dir}` → `settings.py:137-145` → `storage.py:186-198` (checks, writes marker) | none ("No archive folder set") | absolute, outside data folder, writable; server `storage.py:193-198`; client non-blank `:34` | Y | P | N | Y | Y·g✓ | – | n5 |
| Location name | text | `features/storage/LocationsPanel.tsx:98` | sent with path to `POST /api/storage/locations` (`locations.py:305`); display name only | empty | 1–100 chars; client `maxLength={100}` `:98`, server `locations.py:295` | P | – | – | N | – | – | n6 |
| Folder on the server | text | `features/storage/LocationsPanel.tsx:100` | registers the folder identity in settings (`locations.py:305-330`); later chosen for tokens, weights, downloads | empty | 1–4096 chars, server `locations.py:296`; must exist on server | Y | – | – | P | P·g✗ | – | n6 |
| Proposed limit in bytes | text (numeric) | `features/storage/RetentionPreview.tsx` (form) | POST `/api/runs/{id}/retention/preview` (read-only) or `/propose` (holds the list for 60 s) with `limit_bytes` → `training/retention_preview_routes.py`, plan `training/checkpoint_retention.py plan_retention`; recorded only by Confirm and apply (`training/retention_policy.py write`) | empty, or the recorded limit; run default keep-all (`checkpoint_retention.py KeepAllPolicy`) | positive integer, client regex + `maxLength 16`; server `gt=0, le=2**53-1` | Y | Y | Y | Y | Y·g✓ | P | n7 |
| Keep the final full checkpoint | checkbox | `features/storage/RetentionPreview.tsx` (form) | `keep_final` protects the finished step's checkpoint (`checkpoint_retention.py plan_retention`); a finished run keeps all full checkpoints anyway (D3, `retention_eligibility.py`) | on | bool | Y | Y | Y | – | Y·g✓ | – | n7 |

Notes:
- n5: `ArchiveSetting.tsx:30-31` (H8) say what the folder is for, its requirements and that a shared drive is slower. No reason for having none by default. Heading "Archive location" matches glossary.
- n6: `LocationsPanel.tsx:81` and `:102` (H8) explain a location and what adding records. Length limits not stated. "Storage location" has no glossary entry (NAS does).
- n7: Updated 6 December 2026 (checkpoint retention step 11). The panel "Saved files and their limit" opens with what a full checkpoint and a snapshot hold and that nothing is removed on its own; every setting and button has a registry entry (`content/controls/storage.ts`). Sizes are measured at preview time; removed sizes are the lengths measured just before each removal (`retention_apply.py`). Removal works only on a data folder the owner enrolled by hand; elsewhere the panel says so and shows the command. Updated 18 December 2026: the "Keep the starting save" checkbox is gone. Step 0 is always kept (`checkpoint_retention.py plan_retention`, matching `retention_retire.Approval`, which refuses step 0); the form says so in text and always sends `keep_initial: true`. A recorded `keep_initial: false` still loads and changes nothing.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Save archive folder | `features/storage/ArchiveSetting.tsx:41` | `PUT /api/settings` → `storage.py:186` checks and marks disk | Y (`:30`) | P (Clear exists; not stated) | No / N | |
| Clear archive folder | `features/storage/ArchiveSetting.tsx:42` | `archive_dir: null` → `settings.py:90-92` | N | N | No / N | effect on already archived runs not stated |
| Add location | `features/storage/LocationsPanel.tsx:101` | `POST /api/storage/locations` `locations.py:305` | Y (`:102`) | P (Forget exists) | No / N | |
| Test speed of {name} | `features/storage/LocationsPanel.tsx:111` | `POST …/benchmark` writes/reads a 256 MB file (`locations.py:25,386-407`) | Y (`:102`) | – | No / N | |
| Forget {name} | `features/storage/LocationsPanel.tsx:113` | `DELETE /api/storage/locations/{id}` `locations.py:365` | P (notice after: "Its files are kept", `:70`) | N | No / N | effect stated only afterwards |
| Archive / Restore | `features/storage/StorageItemRow.tsx:103` | `POST /api/runs/{id}/archive|restore` `storage_routes.py:125-132` | P (`ArchiveSetting.tsx:31`) | P (Restore is the reverse; not stated at button) | No / N | |
| Confirm deletion | `features/storage/StorageItemRow.tsx:124` | Runs, uploads, tokenisers and datasets through `/api/deletions/{kind}/{id}` (runs since 18 December 2026, `deletion_run_kinds.py`; the others since 6 December 2026) | Y (`:119-122`) | Y ("permanently") | No / N | |
| Preview this limit | `features/storage/RetentionPreview.tsx` (form) | preview only, `retention_preview_routes.py preview` | Y | – (nothing changes) | No / Y | |
| Check continued training | `features/storage/RetentionPreview.tsx` | `POST …/retention/check` → `retention_check.py check`, `retention_continue.py verify` (fresh CPU process, read-only, proof held 60 s) | Y | Y (nothing changes) | No / Y | refused for finished, MPS/CUDA, training or unenrolled runs |
| Check again, reading private text | `features/storage/RetentionPreview.tsx` | same, `confirm_private: true` | Y | Y | No / Y | shown only after the server refuses for private text |
| Review removal | `features/storage/RetentionPreview.tsx` | `POST …/retention/propose` → `retention_confirmation.py propose` (holds the list 60 s) | Y | Y (Keep the files) | No / Y | |
| Turn the limit off | `features/storage/RetentionPreview.tsx` | `propose` with Keep all, then the same confirmation | Y | Y | No / Y | |
| Confirm and apply | `features/storage/RetentionPreview.tsx` | `POST …/retention/apply` → `retention_apply.py apply`, `retention_retire.py _retire` | Y (the question names each file and the total) | Y ("cannot be brought back") | No / Y | removes only the confirmed files, stops at the first change |
| Finish the interrupted removal | `features/storage/RetentionPreview.tsx` | `POST …/retention/settle` → `retention_retire.py recover` | Y | Y | No / Y | settles exactly the one recorded removal |
| Finish the save records | `features/storage/RetentionPreview.tsx` | `POST …/retention/finish-records` → `retention_publication.py reconcile_held` | Y | Y (nothing to undo) | No / Y | finishes only records whose save still matches; removes no file |

### Excluded
Navigation, tabs, disclosures, paging: 8 rows — `features/storage/StorageItemRow.tsx:105` (Delete: opens confirmation), `features/storage/StorageItemRow.tsx:125` (Keep it), `features/storage/RetentionPreview.tsx:75` (Show more), `features/storage/RetentionPreview.tsx:131` (Preview saved files: disclosure that reads), `features/storage/RetentionPreview.tsx:187` (Check current files again: re-read), `features/storage/RetentionPreview.tsx:188` (Close), `features/storage/LocationsPanel.tsx:119` (Refresh locations), `features/storage/StorageScreen.tsx:33` (Refresh storage).
Not a control: 0 rows.

## Downloads and tasks (`/downloads`, `/downloads/:id`)
Reached: `app/routes.tsx` `downloads` → `features/downloads/DownloadsOverview.tsx:26` (`DownloadSettingsPanel`), lists `DownloadLists.tsx`; `downloads/:id` → `DownloadDetail.tsx:169` (`DownloadControls`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Location for new downloads | select | `features/downloads/DownloadSettings.tsx:38` | `PUT /api/downloads/settings {download_location_id}` → `downloads/routes.py:67,72`, stored `records.py:501-503` | lab data folder (`:38`) | `local` or 32-hex id, server `routes.py:67`; disconnected disabled `:42` | Y | N | P | P | N·g✗ | N | n8 |
| Downloads at once | select | `features/downloads/DownloadSettings.tsx:49` | worker slots `downloads/service.py:707`; queue forecast `plan.py:41` | 2 (`records.py:46`) | 1–8; client options `:51`, server `routes.py:68` | Y | P | N | P | N·g✗ | – | n8 |
| Shared speed limit (kB/s) | number | `features/downloads/DownloadSettings.tsx:55` | ×1000 → `rate_limit_bytes_per_second` (`:33`) → `RateLimiter` `service.py:199,484` | blank = unlimited (`records.py:46`) | ≥16 kB/s or blank; client `min=16` `:55`, server `ge=MIN_RATE_LIMIT` `routes.py:69`, `records.py:61` | Y | P | P | Y | Y·g✓ | – | n8 |

Notes:
- n8: Help lines `DownloadSettings.tsx:46-47,59-60` (H3; the location line is not aria-linked, H8). None says why the defaults (2 slots, no limit, lab folder) were chosen, or the cost of more slots. Location speed measurements exist on Storage (`LocationsPanel.tsx` Measurements) but are not shown here. ContextHelp `TaskList.tsx:65` and `DownloadDetail.tsx:137` (H4) explain downloads in general, not these fields.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Save settings | `features/downloads/DownloadSettings.tsx:58` | `PUT /api/downloads/settings` `routes.py:72` | P | – | No / N | |
| Pause all | `features/downloads/DownloadSettings.tsx:84` | `POST /api/downloads/pause-all` `routes.py:82` | N | P (Resume all beside it) | No / N | |
| Resume all | `features/downloads/DownloadSettings.tsx:85` | `POST /api/downloads/resume-all` `routes.py:87` → fetcher | Y | – | Yes, to each source (`downloads/fetcher.py`) / Y (`:82`) | |
| Pause / Resume / Retry | `features/downloads/DownloadControls.tsx:78` | `POST /api/downloads/{id}/{action}` `routes.py:139-154` | N | N | Resume and Retry: yes, to the source / N | |
| Cancel download / Remove from history (confirm) | `features/downloads/DownloadControls.tsx:110` | `POST …/cancel` `routes.py:149` or `DELETE` `routes.py:159` | Y (`:106-107`) | P (says what is removed; not "cannot be undone") | No / N | |
| Confirm removal (set-aside) | `features/downloads/DownloadLists.tsx:56` | `DELETE /api/downloads/set-aside/{id}` `routes.py:126` | Y (`:50`) | P | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 8 rows — `features/downloads/DownloadControls.tsx:82` (opens confirmation, aria-expanded), `features/downloads/DownloadControls.tsx:113` (Keep), `features/downloads/DownloadLists.tsx:48` (opens confirmation), `features/downloads/DownloadLists.tsx:52` (Keep record), `features/downloads/DownloadLists.tsx:81`, `features/downloads/DownloadLists.tsx:83` (paging), `features/downloads/DownloadPlan.tsx:47` (select a queue item to view), `features/downloads/DownloadSettings.tsx:45` (Try locations again: re-read).
Not a control: 0 rows.

## Access token sign-in (network mode, any route)
Reached: `app/Layout.tsx:165` renders `AccessPage` in place of the lab when a token is required (network mode, `server/modellab/access.py:128-146`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Access token | password | `features/access/AccessPage.tsx:33` | `POST /api/access` → `access.py:163-189` compares (`:116`) and sets an httponly cookie | empty | non-blank; server bounded compare | Y | – | – | – | Y·g✓ | – | n9 |

Notes:
- n9: `AccessPage.tsx:30` and the "Where do I find the token?" details `:39-41` (H8). ExplainPanel `network_access` `:42` (H5).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Open lab | `features/access/AccessPage.tsx:35` | signs in, sets session cookie `access.py:189` | Y (`:30`) | – | Connects to the lab server on another computer, which the page states (`:30`) / Y | |

## Shared-folder picker (network mode, on `/datasets` source forms)
Reached: `features/datasets/Sources.tsx:60,157,162` render `FolderPicker` only in network mode; source only for the exact dataset tab (owned by the datasets group).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Shared folder | select | `features/access/FolderPicker.tsx:30` | lists `GET /api/browse?path=` (`access.py:199-200`); fills hidden `path` field submitted by the source form | "Choose a shared folder" | server-configured roots only (`access.py:194`) | Y | – | – | P | N·g✗ | – | n10 |
| Subfolder | select | `features/access/FolderPicker.tsx:42` | moves the browse path (`:23-26`) | "Stay in this folder" | listed subfolders only | P | – | P | Y | – | – | n10 |

Notes:
- n10: `FolderPicker.tsx:34` `field__help` line without an id or aria link (H8).

### Excluded
Navigation, tabs, disclosures, paging: 1 row — `features/access/FolderPicker.tsx:46` (Up one folder: moves the listing).
Not a control: 1 row — `features/access/FolderPicker.tsx:47` (hidden input carrying the chosen path).

## Chat (`/chat`)
Reached: `app/routes.tsx` `chat/*` → `features/chat/ChatScreen.tsx:118` → `ChatView`; `TemperatureExperiment` at `ChatView.tsx:196`; `ReplyWalkthrough` (with `CalculationSteps`) at `ChatView.tsx:190`; `PortableReplyImport` at `ChatScreen.tsx:45`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Run | select (CheckpointPicker) | `features/chat/ChatView.tsx:127` | `run_id` of `POST /api/chat` → model loaded `chat/routes.py:139` | chosen by `chooseRun` (`explore/state`) | runs with a saved step (`explore/CheckpointPicker.tsx:22`) | P | – | N | P | P·g✓ | – | n11 |
| Checkpoint (or snapshot) | select (CheckpointPicker) | `features/chat/ChatView.tsx:127` | `step` of `POST /api/chat` → `load_adapter` `chat/routes.py:139` | latest saved step | saved steps only (`CheckpointPicker.tsx:46`) | P | N | P | Y | Y·g✓ | N | n11 |
| Temperature | number (GenerationSettings) | `features/chat/ChatView.tsx:133` | `temperature` → `model/sampling.py:106-116` (divides scores before softmax; below threshold greedy) | 1 (`ChatView.tsx:32`) | 0–100; client clamps `components/GenerationSettings.tsx:60`, server `chat/routes.py:66`, `sampling.py:43` | P | P | N | N | Y·g✓ | P | n12 |
| Top-k | number (GenerationSettings) | `features/chat/ChatView.tsx:133` | `top_k` → `model/sampling.py:93-97` | 0 = keep all (`ChatView.tsx:32`) | ≥0; no client max in Chat (no `vocabSize`); server `chat/routes.py:67` | Y | P | P | P | Y·g✓ | – | n12 |
| Maximum new tokens | number (GenerationSettings) | `features/chat/ChatView.tsx:133` | `max_new_tokens` loop bound, `chat/routes.py:150,179` | 500 (`ChatView.tsx:32`) | 1–500; client clamps `GenerationSettings.tsx:93`, server `chat/routes.py:54,64` | Y | Y | Y | P | Y·g✓ | – | n12 |
| Seed | number (GenerationSettings) | `features/chat/ChatView.tsx:133` | `seed` → `torch.Generator().manual_seed` `model/sampling.py:259`; reply n uses seed+n−1 | 0 (`ChatView.tsx:32`) | 0 to MAX_SAFE−1,000,000 client `ChatView.tsx:30`; server `chat/routes.py:68` | Y | P | N | N | Y·g✓ | – | n12 |
| Measure native inference for new replies | checkbox | `features/chat/ChatView.tsx:141` | `measure_inference` → `ReplyMeasurement` `chat/routes.py:108,495-513` | off | bool, strict `routes.py:108` | Y | N | N | – | N·g✗ | – | n13 |
| Inspect reply tokens | checkbox | `features/chat/ChatView.tsx:162` | client only: `plain` hides token view and candidates (`ChatView.tsx:57,186`) | off (`ChatView.tsx:57`) | bool | N | – | N | – | – | – | n14 |
| Your message | text | `features/chat/Composer.tsx:37` | appended to the script and sent with the whole conversation, `POST /api/chat` `chat/routes.py:482` | empty | non-blank; no stated length limit | Y | – | – | P | N·g✓ | – | n15 |
| Experiment message | text | `features/chat/TemperatureExperiment.tsx:244` | same message sent twice at temperature 0 and the second temperature (`temperatureExperimentModel.ts:21-28`) | empty | ≤160 chars `temperatureExperimentModel.ts:7`, counter `:248` | Y | – | – | Y | – | – | |
| Second temperature | select | `features/chat/TemperatureExperiment.tsx:253` | `temperature` of the second request (`temperatureExperimentModel.ts:28`) → `sampling.py:116` | 1 (`TemperatureExperiment.tsx:144`) | 0.5, 1, 1.5 (`temperatureExperimentModel.ts:8`) | Y | P | N | Y | Y·g✓ | P | n16 |
| Calculation | select | `features/chat/CalculationSteps.tsx:36` | client only: which traced calculation is shown | step 1 | trace steps | Y | – | – | – | P | – | view selector; purpose text `CalculationSteps.tsx:45` |

Notes:
- n11: Labels only ("Run", "Checkpoint"). "(latest)" marks the newest step. Nothing says an earlier save gives the weights as they were then, or links its loss. Run losses exist in Runs (not shown).
- n12: One shared paragraph `ChatView.tsx:131` (class `field__help`, not aria-linked, H8) covers all four; seed also has `seedHelp` (H3, `GenerationSettings.tsx:122-126`); max new tokens has `:140` and `:151`. No default reasons except max new tokens. Limits are clamped silently while typing (`GenerationSettings.tsx:60,74,93,116`). The temperature experiment below (`ChatView.tsx:196`) is the only measurement on this machine, not linked to the field.
- n13: `ChatView.tsx:145` says what is recorded; the overhead of measuring is not stated.
- n14: Label only; does not say it is display-only (the reply is recorded the same way, `useConversation.ts:71`).
- n15: Help `Composer.tsx:58-59` (H3). Context-window truncation explained in `ContinuationNotice` ExplainPanels (H5), not at the field.
- n16: The intro `TemperatureExperiment.tsx:231` and fixed-settings line `:258` (H8). Running it produces a measured comparison (`:268`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| New conversation | `features/chat/ChatView.tsx:147` | clears the conversation held in the page (`ChatView.tsx:100`) | N | N (cannot be undone; not stated) | No / N | |
| Send | `features/chat/Composer.tsx:54` | `POST /api/chat` streaming `chat/routes.py:482` | Y (`Composer.tsx:59`) | – | No / N | |
| Stop | `features/chat/Composer.tsx:50` | aborts the stream (`useConversation.ts:54`) | P (`ChatView.tsx:151`) | – | No / N | |
| Retry | `features/chat/Transcript.tsx:130` | resends the last message (`ChatView.tsx:109`) | N | – | No / N | |
| Calculate this token’s path | `features/chat/ReplyWalkthrough.tsx:125` | `POST /api/chat/inspect-token` `chat/inspector.py:111` | P | – | No / N | |
| Run both replies | `features/chat/TemperatureExperiment.tsx:260` | two `POST /api/chat` (`temperatureExperimentModel.ts:21-28`) | Y (`:258-259`) | – | No / N | |
| Stop (experiment) | `features/chat/TemperatureExperiment.tsx:261` | aborts both requests | N | – | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 15 rows — `features/chat/CandidatesPanel.tsx:77`, `features/chat/CalculationSteps.tsx:41`, `features/chat/CalculationSteps.tsx:42`, `features/chat/InferenceMeasurements.tsx:53`, `features/chat/InferenceMeasurements.tsx:55`, `features/chat/ReplyContextPanel.tsx:58`, `features/chat/ReplyContextPanel.tsx:61`, `features/chat/ReplyWalkthrough.tsx:91`, `features/chat/ReplyWalkthrough.tsx:93`, `features/chat/ReplyWalkthrough.tsx:96` (Play back: opens playback view), `features/chat/ReplyWalkthrough.tsx:97`, `features/chat/ReplyWalkthrough.tsx:98`, `features/chat/TemperatureExperiment.tsx:98` (disclosure), `features/chat/Transcript.tsx:125` (Explain this reply: selects a reply to view), `features/chat/Transcript.tsx:127` (navigate to Explore).
Not a control: 0 rows.

## Chat, returning or imported reply (`/chat?reply=…`) and reply file import (`/chat`)
Reached: `ChatScreen.tsx:46` → `HistoricalChat.tsx:20,28` (`RecordedChatConsent`, `PortableReplyExport`); `PortableReplyImport` `ChatScreen.tsx:45`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Use this private model (imported reply) | checkbox (PrivateModelConsent) | `features/chat/RecordedChatConsent.tsx:25` | records consent for the run (`confirmImportedChatModel`); later requests send `confirm_private`, checked `chat/routes.py:116` | unchecked | bool | Y | P | P | – | N·g✓ | – | n17 |
| Use this private model (already allowed) | checkbox (PrivateModelConsent) | `features/chat/RecordedChatConsent.tsx:29` | clearing revokes and removes the retained reply (`revokeChatHandoff`) | checked | bool | Y | Y | – | – | N·g✓ | – | n17 |
| I understand this file contains the conversation | checkbox | `features/chat/PortableReplyActions.tsx:28` | client only: enables download | unchecked; resets after download (`:19`) | bool | Y | – | – | – | – | – | `:27` |
| Reply JSON file | file | `features/chat/PortableReplyActions.tsx:87` | client only: read locally, parsed `readPortableReply` | none | ≤2 MiB, JSON (`:52`, `:85`) | Y | – | – | Y | – | – | `:85` |
| I have permission to open and read this file | checkbox | `features/chat/PortableReplyActions.tsx:93` | client only: enables Open | unchecked | bool | Y | – | – | – | – | – | `:85` |

Notes:
- n17: `components/PrivateModelConsent.tsx:44` shows the warning text (H3, aria-describedby). The term "private dataset" is in the glossary but not named as such on the box.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Download reply JSON | `features/chat/PortableReplyActions.tsx:31` | saves a local file through the browser (`:15-17`) | Y (`:27`) | – | No / N | |
| Open reply JSON | `features/chat/PortableReplyActions.tsx:95` | reads the file locally and opens it in this tab (`:72-75`) | Y (`:85`) | – | No / Y ("reads the file locally") | script guessed nav; it acts |

## Recorded reply playback (`/explore`, opened from a Chat reply)
Reached: `features/explore/RecordedExplore.tsx` renders `ReplyPlayback` when the chat hand-off panel is "playback" (`RecordedExplore.tsx:104`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Speed | select | `features/chat/ReplyPlayback.tsx:60` | client only: playback pace | 1× (`ReplyPlayback.tsx:18`) | 0.5×, 1×, 2× | Y | P | N | Y | – | – | `:55` |
| Manual mode | checkbox | `features/chat/ReplyPlayback.tsx:64` | client only: stops autoplay, disables Play and Speed | follows reduced-motion preference (`:19`) | bool | N | N | N | – | – | – | reason for default not stated |
| Reply token | select | `features/chat/ReplyPlayback.tsx:72` | client only: which recorded step is shown (`:47-50`) | selected step | recorded steps | P | – | – | Y | P | – | view selector |

### Excluded
Navigation, tabs, disclosures, paging: 9 rows — `features/chat/ReplyPlayback.tsx:57` (Play/Pause: client animation), `features/chat/ReplyPlayback.tsx:58` (Stop playback), `features/chat/ReplyPlayback.tsx:70`, `features/chat/ReplyPlayback.tsx:76`, `features/chat/ReplyPlayback.tsx:80` (phase steps), `features/chat/ReplyPlayback.tsx:93`, `features/chat/ReplyPlayback.tsx:94`, `features/chat/ReplyPlaybackEvidence.tsx:61`, `features/chat/ReplyPlaybackEvidence.tsx:63` (paging).

## Outpost recorder (`/recorder`; `?view=ask`; `?view=captures`)
Reached: `app/routes.tsx` `recorder` → `features/recorder/RecorderScreen.tsx`; views by `?view=` (`RecorderScreen.tsx:44-46,62-63`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Installed Ollama model tag (Set up) | text | `features/recorder/RecorderSetup.tsx:103` | `model` of `POST /api/recorder/start` (`recorder/routes.py:47-56,134`) → `runtime.py:645-648`, configured in Outpost `runtime.py:718` | verified Qwen3 tag when verified (`:52`), kept per session tab | server regex, no `..`, `//`, `:cloud` (`routes.py:53-55`) | Y | – | P | P | P·g✗ | – | n18 |
| Allow Outpost to offer supported tools | checkbox (Set up) | `features/recorder/RecorderSetup.tsx:104` | `tools_enabled` → Outpost `tools.enabled` `recorder/runtime.py:716-718` | off (`:48`) | bool | Y | P | N | – | P·g✓ | – | n18 |
| Filename (Ask) | text | `features/recorder/RecorderQuestion.tsx:35` | `name` of `POST …/documents` (`recorder/routes.py:93-102,159`) | empty | `.txt/.md/.markdown`, client `:30`, server `routes.py:101` | Y | – | – | Y | – | – | `:33,36` |
| Document text (Ask) | textarea | `features/recorder/RecorderQuestion.tsx:37` | `text` imported into the isolated Outpost library | empty | ≤1,048,576 UTF-16 units, client `maxLength` `:37`, server `routes.py:106-107` | Y | – | – | N | – | – | limit not stated |
| Conversation (Ask) | select | `features/recorder/RecorderQuestion.tsx:47` | `conversation_id` of `POST …/turns` (`routes.py:75-90,149`) | New conversation | existing ids, server `routes.py:86-89` | P | – | P | – | – | – | n19 |
| Search the isolated library for this question (Ask) | checkbox | `features/recorder/RecorderQuestion.tsx:50` | `use_library` of the turn (`routes.py:77`) | on (`:17`) | bool | Y | Y | N | – | P·g✓ | – | n19 |
| Question (Ask) | textarea | `features/recorder/RecorderQuestion.tsx:52` | `text` of the turn sent to Outpost | empty | ≤16,000, client `:24,52`, server `routes.py:83` | P | – | – | N | – | – | limit not stated |
| Recorded turn (Inspect) | select | `features/recorder/CaptureDetail.tsx:81` | client only: which saved turn is shown (URL params) | setup | saved turns | Y | – | – | – | – | – | `:85,90` |
| Capture (Inspect) | select | `features/recorder/CaptureDetail.tsx:162` | client only: which saved session is shown | newest | saved captures | P | – | – | – | – | – | heading only |

Notes:
- n18: `RecorderSetup.tsx:95-96,105` (H8). Why the curated Qwen3 tag is pre-filled is partly stated (`:60`). "Model tag" has no glossary entry; "tool call" does.
- n19: `RecorderQuestion.tsx:51` (H8) changes with the box: on, Outpost searches; off, history can still carry information. Why library search is on by default is not stated.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Download Qwen3 0.6B and Ollama / Check or restore / Retry | `features/recorder/RecorderSetup.tsx:87` | `POST /api/recorder/model-assets` `routes.py:120` → `model_assets.py` | Y (`:60-67`) | – | Yes, internet (Ollama registry, Docker Hub) / Y (`:66`) | |
| Cancel model download | `features/recorder/RecorderSetup.tsx:85` | `POST …/model-assets/{id}/cancel` `routes.py:127` | P | Y (`:83` retry reuses files) | No / N | |
| Prepare | `features/recorder/RecorderSetup.tsx:102` | `POST /api/recorder/prepare` `routes.py:115` → `runtime.py:251` builds images | Y (`:95`) | – | May download build dependencies / Y (`:95`) | |
| Start | `features/recorder/RecorderSetup.tsx:107` | `POST /api/recorder/start` `routes.py:134` → containers with `--pull=never` `runtime.py:478` | Y (`:96`) | P (Stop setup) | No (offline isolated networks) / Y (`:58,96`) | |
| Check | `features/recorder/RecorderSetup.tsx:108` | `POST /api/recorder/check` `routes.py:139`; probes inside isolated networks (`worker.py:209-217`) | P (`:35`) | – | Probes try public HTTP/DNS from inside the isolated network expecting them blocked / P (`:25`) | |
| Stop setup | `features/recorder/RecorderSetup.tsx:109` | `POST /api/recorder/stop` `routes.py:144` | Y (`:111`) | P | No / N | |
| Import document | `features/recorder/RecorderQuestion.tsx:38` | `POST …/documents` `routes.py:159` | Y (`:33`) | N | No / N | |
| Ask Outpost | `features/recorder/RecorderQuestion.tsx:54` | `POST …/turns` `routes.py:149` | P | – | No (local Ollama) / P (`RecorderSetup.tsx:58`) | |
| Test an empty library | `features/recorder/RecorderQuestion.tsx:59` | same, `use_library: true` | Y (`:58`) | – | No / N | |
| Stop reply | `features/recorder/RecorderScreen.tsx:60` | `POST …/turns/{tid}/cancel` `routes.py:154` | Y (`:59`) | – | No / N | |
| Confirm deletion (capture) | `features/recorder/CaptureDetail.tsx` `CaptureActions` | Was `DELETE /api/recorder/sessions/{sid}`; since 18 December 2026 the shared preview and confirmation, `/api/deletions/recorder-session/{sid}` (`deletion_kinds.py`, same `RecorderService.delete`) | Y (the preview lists the capture folder, files and size) | Y (control help: "It cannot be undone") | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 4 rows — `features/recorder/CaptureDetail.tsx:91` (evidence stage), `features/recorder/CaptureDetail.tsx:101` (pick exchange to view), `features/recorder/CaptureDetail.tsx:127` (Delete capture: opens confirmation), `features/recorder/CaptureDetail.tsx:132` (Keep capture).

## Coding laboratory (`/coding-laboratory`)
Reached: `app/routes.tsx` `coding-laboratory` → `features/coding-laboratory/CodingLaboratory.tsx`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Local session key | password | `features/coding-laboratory/CodingLaboratory.tsx:302` | key admitted by the runner bridge (`coding_laboratory/bridge.py:27`) | empty | non-blank | P | – | – | – | N·g✗ | – | n20 |
| Open Python file | file | `features/coding-laboratory/CodingLaboratory.tsx:307` | client only: replaces editor text (`:308-316`) | none | ≤32 KiB, `.py` (`:312`) | P | – | – | N | – | – | limit only in the error |
| Breakpoint line | number | `features/coding-laboratory/CodingLaboratory.tsx:319` | toggles a line in `breakpoints`, sent with Debug to `bridge.py:87` | empty | min 1 (`:319`) | Y | – | – | P | Y·g✓ | – | `:321` |

Notes:
- n20: How to get the key is stated only when execution is disabled (`CodingLaboratory.tsx:296-297`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Unlock runner | `features/coding-laboratory/CodingLaboratory.tsx:303` | sends the key to the bridge (`bridge.py:27`) | P | – | No / N | |
| Download Python file | `features/coding-laboratory/CodingLaboratory.tsx:306` | local browser download | Y (`:284`) | – | No / N | |
| Toggle breakpoint | `features/coding-laboratory/CodingLaboratory.tsx:320` | client breakpoint list | Y (`:321`) | Y (toggle) | No / N | |
| Run Python | `features/coding-laboratory/CodingLaboratory.tsx:325` | `POST /control/run` `bridge.py:87`; fresh container `--network=none`, 180 s (`coding_laboratory/session.py:9,15`) | Y (`:330`) | – | No (no network in container) / N | |
| Debug Python | `features/coding-laboratory/CodingLaboratory.tsx:326` | same with breakpoints | Y | – | No / N | |
| Step into / Step over / Continue | `features/coding-laboratory/CodingLaboratory.tsx:327` | debugger commands `bridge.py:87` | P | – | No / N | |
| Stop | `features/coding-laboratory/CodingLaboratory.tsx:329` | ends the session and container | P (`:330` working files lost) | – | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 1 row — `features/coding-laboratory/CodingLaboratory.tsx:299` (Check runner: re-reads status).

## Tally for slice g6-chat-settings-storage
- Controls (settings rows): 48 (from 50 script control rows: the CheckpointPicker use is split into Run and Checkpoint, GenerationSettings into four fields; the native elements inside those wrappers are in g5 files); fully explained: 8; partly: 38; none: 2 (Inspect reply tokens, Manual mode).
- Per screen: `/settings` 4 (1 full: reset phrase); `/storage` 6 (0); `/downloads` 3 (0); access sign-in 1 (1); folder picker on `/datasets` 2 (0); `/chat` 12 (1: experiment message); `/chat?reply` and reply import 5 (3: export consent, reply file, permission); recorded playback in `/explore` 3 (0); `/recorder` 9 (2: filename, recorded turn); `/coding-laboratory` 3 (0). Maximum new tokens is closest to full (a–c Y, d P).
- Buttons that act: 45; stating what they do Y 27, P 12, N 6; of 19 that change something lasting, 4 state whether it can be undone (reset, storage deletion, cancel model download, toggle breakpoint); connecting out: 5 (Resume all, per-download Resume/Retry, model download, Prepare, recorder Check probes) — stated 3, partly 1 (Check), not stated 1 (per-download Resume/Retry).
- Excluded: 48 buttons (navigation, disclosure, paging, view selection, re-reads); not a control: 1 (hidden input); unclassified: none.
- Gaps worth priority: retention limit form (no statement of purpose, effect of raising/lowering, default keep-all reason, limits); Chat generation settings (temperature mechanism, defaults, silent clamping, no limits stated); Chat API switch (no "off" behaviour, no default reason, no real name); download settings (no default reasons or slot cost; per-download Resume/Retry connect out unstated); Forget location and Clear archive state effects only afterwards or not at all; Inspect reply tokens and Manual mode labels only; recorder text limits not stated.
- Help patterns: H3 field__help + aria-describedby: 6 (`SettingsScreen.tsx:146`, `:49`, `Composer.tsx:58`, `TemperatureExperiment.tsx:247`, `DownloadSettings.tsx:59,60`, `GenerationSettings.tsx:122`, `PrivateModelConsent.tsx:44`); H4 ContextHelp: 4 (`SettingsScreen.tsx:101`, `StorageScreen.tsx:44`, `DownloadDetail.tsx:137`, `TaskList.tsx:65`); H5 ExplainPanel: 6 (`SettingsScreen.tsx:182`, `AccessPage.tsx:42`, `StorageScreen.tsx:67`, `LocationsPanel.tsx:127`, `DownloadsOverview.tsx:28`, `DownloadDetail.tsx:277`); H8 inline prose: most rows (e.g. `ChatView.tsx:131,140,145`, `ArchiveSetting.tsx:30-31`, `RecorderSetup.tsx:95-96,105`, `RecorderQuestion.tsx:51`, `FolderPicker.tsx:34` — class `field__help` without aria link); H7 title-only: none.


<!-- group: g2-runs-tiny -->
Scope: `web/src/features/runs` and `web/src/features/tiny` (135 rows from `scripts/settings_inventory.mjs`). Paths below are relative to `web/src/` unless they start with `server/`. All source only: nothing was rendered.

Type tags: `·view` marks a control that changes only what is shown in the browser (nothing sent, saved or computed on the server). For `·view` rows, b, c and e are marked `–` when the control has no cost and no technical name worth teaching; a and d still apply.

## Runs list (`/runs` → index)
Reached: `app/routes.tsx` `runs/*` → `features/runs/RunsScreen.tsx:19` `RunList`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Compare run {id} | checkbox·view | `features/runs/RunList.tsx:75` | client only: adds the run to the selection for Compare (`RunList.tsx:229`) | off (`RunList.tsx:229`) | encoder runs get no box (`RunList.tsx:74`) | P | – | – | P | – | – | n1 |

Notes:
- n1: H8 live note "Choose at least two runs to compare their losses, settings and samples" (`RunList.tsx:249`). Does not say encoder runs cannot be compared here.

### Buttons that act
None.

## Run page (`/runs/:id`)
Reached: `RunsScreen.tsx:21` `RunView` → `RunHeader` (`RunView.tsx:281`), `LossChart` (`RunView.tsx:237`), `SampleViewer` (`RunView.tsx:258`), `LayerStats` (`RunView.tsx:262`), `WhereTimeGoes` (`RunView.tsx:311`), `TrainingLessonResult` (`RunView.tsx:295`, only for training-lesson runs), `DeleteRun` (`RunView.tsx:330`). Screen-level H5: `RunSection` topics (`RunView.tsx:234-310`), `RunExplanations` (`RunView.tsx:332`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Confirm continuing with private training data | checkbox | `features/runs/RunHeader.tsx` | sends `confirm_private: true` with Continue (`runs/queries.ts:66`); server refuses private MiniLM and private native fine-tuning continuation without it, `server/modellab/training/worker.py` `start` | off, reset after continue | shown when the run's `continue_confirmation` (`server/modellab/training/continue_confirmation.py`) is set (lab-zd9) | P | N | N | – | N·g✓ | – | n2 |
| Log scale | checkbox·view | `features/runs/RunCharts.tsx:174` | client only: `logY` on `LineChart` (`RunCharts.tsx:187`) | off (`RunCharts.tsx:118`) | on/off | N | N | – | – | N·g✓ | – | n3 |
| Sample at evaluation | range·view | `features/runs/SampleViewer.tsx:77` | client only: which saved evaluation sample is shown (`SampleViewer.tsx:28`) | latest (`SampleViewer.tsx:28`, null = latest) | 0 to evaluations−1 | Y | – | – | Y | – | – | step and loss shown beside it (`:86`) |
| Parameter | select·view | `features/runs/LayerStats.tsx:105` | client only: parameter whose weight and gradient norms are charted (`LayerStats.tsx:57`) | `defaultParameter(names)` (`LayerStats.tsx:57`) | recorded parameter names | P | – | N | Y | N·g✓ | – | n4 |
| Evaluation: step N | range·view | `features/runs/LayerStats.tsx:121` | client only: which evaluation's layer statistics are shown (`LayerStats.tsx:56`) | latest (`:56`) | 0 to evaluations−1 | Y | – | – | Y | – | – | |
| Inspect a group of steps | range·view | `features/runs/WhereTimeGoes.tsx:100` | client only: which group of timed steps the breakdown shows (`WhereTimeGoes.tsx:70`) | null → default bin (`:70`) | 0 to bins−1, disabled under 2 (`:101`) | Y | – | – | P | N·g✓ | Y | n5 |
| Earlier checkpoint | select (StepSelect) | `features/runs/TrainingLessonResult.tsx:199` | step sent as `earlier` to `POST /api/runs/{id}/training-lesson` (`TrainingLessonResult.tsx:137`), compared in `server/modellab/inspect/training_lesson.py:321` | step 0 (`TrainingLessonResult.tsx:57`) | saved checkpoints; must be before the later (`:208`) | Y | N | P | Y | N·g✓ | – | n6 |
| Later checkpoint | select (StepSelect) | `features/runs/TrainingLessonResult.tsx:201` | `later` in the same request, `training_lesson.py:321` | latest when settled (`:57`, null then chosen) | saved checkpoints after the earlier | Y | N | N | Y | N·g✓ | – | n6 |
| Text to continue | textarea | `features/runs/TrainingLessonResult.tsx:207` | prompt both checkpoints read, `training_lesson.py:41` | empty (`TrainingLessonResult.tsx:68`) | 1–1,024 UTF-8 bytes: client `:17,:70`, server `training_lesson.py:26,:51` | P | – | N | Y | N·g✗ | – | n7 |

Notes:
- n2: label only. The page does not say what is private, what reading it does, or that the box clears after each continue. "Private dataset" has a glossary entry; "private pair bundle" does not.
- n3: the reading key (`RunCharts.tsx:177-181`) explains the axes, not what a log scale does to the curve.
- n4: H5 only (`RunSection topic="gradients"`, `RunView.tsx:260`). Names are raw PyTorch parameter names (`tok_emb.weight`); no plain description beside the select.
- n5: H8 reading text above (`WhereTimeGoes.tsx:97`) and after (`:103`); the run's measured phase timings are the content, so f is Y.
- n6: H3 field__help only when fewer than two saves exist (`TrainingLessonResult.tsx:192`); status lines for invalid order (`:206-208`). No statement of what the comparison computes beside the selects; the LearningFlow above (`:180`) describes the run.
- n7: H3 `TrainingLessonResult.tsx:211` gives the byte count and limit, and "Try the phrase you chose before training". No glossary entry for "prompt".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Pause | `features/runs/RunHeader.tsx:97` (called `:129`) | `POST /api/runs/{id}/pause` (`runs/queries.ts:68`) → `server/modellab/training/worker.py:1803` sets paused after the current step | Y (`RunHeader.tsx:107`) | Y (Resume, `:107`) | No | |
| Resume | `RunHeader.tsx:97` (called `:130`) | `POST …/resume` → `worker.py:1811` | Y (`:107`) | – | No | |
| Stop | `RunHeader.tsx:97` (called `:131`) | `POST …/stop` → `worker.py:1820`: save a checkpoint and stop after the step; a queued run leaves the queue | Y (`:107`, `:120`) | P (Continue offered after; not said beside Stop) | No | |
| Continue from step N / Start again from step 0 | `RunHeader.tsx:97` (called `:134`) | `POST …/continue` (`queries.ts:66-68`) → `server/modellab/training/routes.py:245` `carry_on` → `worker.py:989` `start(resume=True)`: rows and snapshots after that checkpoint are dropped (`worker.py:995-997`) | P (label gives the step) | N (dropping later rows and snapshots is not stated) | No | n8 |
| Delete the snapshots | `features/runs/DeleteRun.tsx:118` | opens the confirmation (`DeleteRun.tsx:124`) | Y | Y (confirm text `:197`) | No | opens a confirm step |
| Delete this run | `features/runs/DeleteRun.tsx:129` | opens the confirmation (`:135`) | Y | Y (`:170`) | No | opens a confirm step |
| Delete the run | `features/runs/DeleteRun.tsx` | Was `DELETE /api/runs/{id}`; since 18 December 2026 the shared preview and confirmation, `/api/deletions/run/{id}` (`deletion_run_kinds.py`) → `worker.py` `TrainingWorker.delete` → `runs.py` `RunStore.delete` removes the folder and any archive copy | Y (the preview lists the folder, files and size, and names any archive or named-location copy) | Y "It cannot be undone." (`:170`) | No (archive is a storage location) | |
| Keep it | `features/runs/DeleteRun.tsx:181` | cancels the confirm, nothing sent (`DeleteRun.tsx:89`) | Y | – | No | cancel of an action |
| Delete N snapshots | `features/runs/DeleteRun.tsx` | Was `DELETE /api/runs/{id}/snapshots`; since 18 December 2026 `/api/deletions/run-snapshots/{id}` (`deletion_run_kinds.py`) → `worker.py` `TrainingWorker.delete_snapshots` | Y (the preview lists the steps, files and measured size) | Y (`:197`) | No | |
| Keep them | `features/runs/DeleteRun.tsx:217` | cancels, nothing sent | Y | – | No | |
| Compare saved steps | `features/runs/TrainingLessonResult.tsx:214` | `POST /api/runs/{id}/training-lesson` (`:137`) → `server/modellab/inspect/routes.py:205` → `training_lesson.py:321`; reads two checkpoints, writes nothing | P (heading `:189`, intro `:178`) | – | No | |
| Cancel comparison | `features/runs/TrainingLessonResult.tsx:215` | aborts the request (`clear`) | Y | – | No | |

Notes:
- n8: the code comment (`RunHeader.tsx:77`) says carrying on drops rows after the checkpoint; the page does not. H8 run-header note (`RunHeader.tsx:107`) covers Pause, Resume and Stop only.

## Compare runs (`/runs/compare?ids=…`) and guided experiment (`/experiments/:id`)
Reached: `RunsScreen.tsx:20` `CompareRuns` → `CompareView` (`CompareRuns.tsx:416`) → `LossSection` (`:356`), `Samples` (`:364`); `SavedModelComparison` when exactly two runs (`CompareRuns.tsx:323`) → `ComparedPrompts` (`SavedModelComparison.tsx:191`), `MatchedValidation` (`:195`). `/experiments/:id` reuses `CompareView` (`features/runs/ExperimentPage.tsx:354`) without `offerTerminalLesson`, so it shows the loss and sample controls but not the saved-model comparison. `ComparedPrompts` and `MatchedValidation` are also drawn on `/train/fine-tune` (`features/fineTuning/NativeFineTuningResult.tsx:67-68`; listed by the training group). Screen-level H5: `ExplainPanel topic="compare_runs"` (`CompareRuns.tsx:419`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Across: Steps | radio·view | `features/runs/CompareRuns.tsx:102` | client only: x axis by step (`CompareRuns.tsx:84`) | selected (`:77`) | – | Y | – | – | – | N·g✓ | – | n9 |
| Across: Tokens seen | radio·view | `features/runs/CompareRuns.tsx:106` | client only: x axis by batch × context per step (`:84`, note `:126`) | off (`:77`) | disabled when a run lacks tokens per step (`:106`) | Y | Y | – | P | N·g✗ | – | n9 |
| Evaluation step | range·view | `features/runs/CompareRuns.tsx:263` | client only: which evaluation's samples are shown for each run (`:250`) | latest (`:250`) | 0 to steps−1 | Y | – | – | Y | – | – | |
| Saved step for A / B | select | `features/runs/SavedModelComparison.tsx:48` | which save `observeStep` opens (`SavedModelComparison.tsx:150`, `features/microscope/modelState.ts:46`) → `server/modellab/inspect/model_state_routes.py:53` | latest save (`SavedModelComparison.tsx:90-91`) | the run's checkpoints and snapshots (`runs/savedComparison.ts:8`) | P | N | N | Y | N·g✓ | – | n10 |
| Text for both models | textarea | `features/runs/ComparedPrompts.tsx:169` | `input.text` to `POST /api/model-prompt/observe` for each model (`ComparedPrompts.tsx:126`), encoded per vocabulary, `server/modellab/inspect/model_prompt_forward.py:124` | empty (`ComparedPrompts.tsx:111`) | 1–4,096 bytes: client `maxLength` `:169` (characters, not bytes), server `model_prompt_types.py:13,:49`, `model_prompt_forward.py:122` | Y | – | N | P | N·g✗ | – | n11 |
| Allow each model to keep the end if the text exceeds its limit | checkbox | `features/runs/ComparedPrompts.tsx:171` | `window_policy` `take_suffix` vs `require_fit` (`ComparedPrompts.tsx:122`); server crops the start or refuses, `model_prompt_forward.py:126-128` | off (`:112`) | on/off | Y | P | N | Y | N·g✓ | – | n12 |
| What to compare | select | `features/runs/ComparedPrompts.tsx:175` | chooses the `view` sent: prediction, attention(layer, head) or `vocabulary_logit` operation (`ComparedPrompts.tsx:119-121`) | Next-token chances (`:113`) | 3 options | P | – | N | Y | N·g✓ | – | n13 |
| Position in A / B | number (NumberField) | `features/runs/ComparedPrompts.tsx:42` | `position` in the request (`:122`); server picks that retained token, `model_prompt_forward.py:131-135` | blank = last retained token (`:22`, `:43`) | 0 to min(128, context)−1 (`:42`); server refuses outside retained tokens `:132` | Y | – | Y | Y | N·g✗ | – | n14 |
| Layer index in A / B | number (NumberField) | `features/runs/ComparedPrompts.tsx:45` | `view.layer` for attention (`:119`) | 0 (`:22`) | 0 to n_layer−1 (`:45`) | P | – | N | P | N·g✓ | – | n14 |
| Head index in A / B | number (NumberField) | `features/runs/ComparedPrompts.tsx:46` | `view.head` for attention (`:119`) | 0 (`:22`) | 0 to n_head−1 (`:46`) | P | – | N | P | N·g✓ | – | n14 |
| Vocabulary ID in A / B | number (NumberField) | `features/runs/ComparedPrompts.tsx:48` | `coordinate` of the `vocabulary_logit` operation (`:120`) | 0 (`:22`) | 0 to vocab_size−1 (`:48`) | P | – | N | P | N·g✓ | – | n14 |
| Maximum preceding tokens | number | `features/runs/MatchedValidation.tsx:134` | `history` sent to `POST /api/model-prompt/score-matched` (`MatchedValidation.tsx:113`, `microscope/prompt/promptApi.ts:333`) → `server/modellab/inspect/model_prompt_scoring.py:36,:129` | min(limit, 16) (`MatchedValidation.tsx:84`) | 1 to min(128, both contexts) (`:83`, `:135`); server `model_prompt_scoring.py:36,:77` | P | N | N | P | N·g✗ | – | n15 |
| Maximum held-back targets | number | `features/runs/MatchedValidation.tsx:137` | `targets` in the same request, `model_prompt_scoring.py:37,:119` | 16 (`MatchedValidation.tsx:85`) | 1–32 (`:138`); server `MAX_MATCHED_TARGETS`, cost cap `model_prompt_scoring.py:82-86` | P | N | N | P | N·g✓ | – | n15 |
| Validation target | select·view | `features/runs/MatchedValidation.tsx:42` | client only: which scored target's history and losses are shown (`:42-55`) | first example | scored targets | Y | – | – | Y | N·g✓ | Y | shows the measured losses for the chosen target |

Notes:
- n9: H4 ContextHelp "comparing loss" (`CompareRuns.tsx:94-97`) says switching changes only the x axis; H8 note (`:123-127`) explains tokens seen. "Tokens seen" has no glossary entry.
- n10: H8 intro (`SavedModelComparison.tsx:173-175`). Does not say what Verify reads, or the difference between checkpoint and snapshot beside the select (the facts list after verifying says "Full checkpoint" or "Weights-only snapshot", `:65`).
- n11: H8 intro (`ComparedPrompts.tsx:167`): "encodes the text with each saved vocabulary and uses fixed weights with dropout off". The 4,096-byte limit is not shown; `maxLength` counts UTF-16 units, so a multi-byte text can pass the client and be refused by the server.
- n12: label states the mechanism in plain words. Does not say the start is dropped, or that without it a long text is refused (`model_prompt_forward.py:127`). "Context window" has a glossary entry but is not named.
- n13: option labels only; no help on what each view reads.
- n14: H8 line "Indices start at 0. Leave a position blank to use the last retained token." (`ComparedPrompts.tsx:183`). Range is in `min`/`max` only, not shown as text.
- n15: H8 intro (`MatchedValidation.tsx:130`). No statement of cost (server multiplies forward passes, refuses past a compute cap `model_prompt_scoring.py:82-86`) or why 16. "Matched validation" has no glossary entry; "context length" exists.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Verify saved GPT models | `features/runs/SavedModelComparison.tsx:185` | `observeStep` for each side (`:150`) → `server/modellab/inspect/model_state_routes.py:53`; opens and checks saved weights, writes nothing | P (intro `:173`) | – | No | |
| Compare this input | `features/runs/ComparedPrompts.tsx:187` | two `POST /api/model-prompt/observe` (`:136-140`) → `server/modellab/inspect/model_prompt_routes.py:45` | Y (`:167`) | – | No | |
| Stop reading | `features/runs/ComparedPrompts.tsx:188` | aborts the requests (`clear`, `:104`) | Y | – | No | |
| Score the matched validation prefix | `features/runs/MatchedValidation.tsx:141` | `POST /api/model-prompt/score-matched` (`:113`) → `model_prompt_routes.py:55` → `model_prompt_scoring.py:119-129` | Y (`:130`) | – | No | |
| Stop scoring | `features/runs/MatchedValidation.tsx:142` | aborts (`clear`) | Y | – | No | |

## One training step (`/runs/:id/one-step`)
Reached: `RunsScreen.tsx:22` `OneStep` → `Controls` (`OneStep.tsx:218`), `Steps` (`:207`) → `WeightPicker` (`OneStepStages.tsx:225`, inside the update stage). Lede: "A real training step … on the CPU, in memory, without changing the run." (`OneStep.tsx:181`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Start from | select | `features/runs/OneStep.tsx:253` | `step` in `POST /api/runs/{id}/one-step` → `server/modellab/training/routes.py:272` → `one_step.py:505`: fresh weights seeded as the run (`one_step.py:451-459`) or a full checkpoint | fresh weights (URL default, `oneStepHelpers.ts`) | full checkpoints; snapshots listed disabled (`OneStep.tsx:262`) | Y | N | N | Y | N·g✓ | – | n16 |
| Batch seed | text | `features/runs/OneStep.tsx:270` | `seed`: step k's batch from a generator seeded `seed + k`, else the run's own next batch (`one_step.py:517-520,:568`) | empty = the run's own batch (`:269`) | 0 to 2^53−1 client (`OneStep.tsx:230`); server 0 to 2^62 (`routes.py:63`) | Y | N | P | P | N·g✓ | – | n17 |
| Which weight: largest gradient | radio | `features/runs/OneStepStages.tsx:246` | `weight: "largest"`: the weight whose gradient before clipping is largest (`one_step.py:109`, `:598`) | selected (`OneStepStages.tsx:227`) | – | Y | – | N | – | N·g✓ | – | n18 |
| Which weight: a weight of my choosing | radio | `features/runs/OneStepStages.tsx:249` | enables the parameter and index fields | off | – | Y | – | – | – | – | – | |
| Parameter | select | `features/runs/OneStepStages.tsx:256` | `weight.parameter` (`OneStepStages.tsx:239`); checked `one_step.py:128-143` | the shown update's parameter (`:228`) | the model's parameters with shapes | P | – | – | Y | N·g✓ | – | n18 |
| Index (per dimension) | number | `features/runs/OneStepStages.tsx:267` | `weight.index` (`:239`); server `bad_weight` if out of range (`one_step.py:143`) | 0 (`:233`) | "0 to size−1" in the label (`:266`) | P | – | – | Y | N·g✗ | – | n18 |

Notes:
- n16: option text names what each start is; the empty state (`OneStep.tsx:200`) explains why a snapshot cannot be a start. No note that a later checkpoint has already-trained weights and AdamW state, or of time cost.
- n17: label says empty means the run's own batch; H3 only for errors (`OneStep.tsx:276`). Nothing says a seed changes which windows are drawn (`seed + k`), or that the browser limit is lower than the server's.
- n18: H8 none beside the picker; the update stage around it shows the AdamW arithmetic. "Index" of a tensor has no glossary entry.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Use this batch | `features/runs/OneStep.tsx:285` | re-requests one step with the seed (`:247`) → `one_step.py:505`; in memory only | P | Y (lede `:181`: without changing the run) | No | |
| New batch | `features/runs/OneStep.tsx:289` | seed + 1, one step (`:288`) | P | Y (`:181`) | No | |
| The run's own batch | `features/runs/OneStep.tsx:293` | seed null, one step (`:292`) | Y | Y (`:181`) | No | |
| Start again with one step | `features/runs/OneStep.tsx:344` | after `too_many_steps`, `steps: 1` → new request | Y | – | No | |
| Show the weight with the largest gradient | `features/runs/OneStep.tsx:349` | after `bad_weight`, `weight: "largest"` → new request | Y | – | No | runs server computation, so not excluded |
| Step again | `features/runs/OneStep.tsx:366` | `steps + 1` (max 20: `oneStepHelpers.ts:16`, `one_step.py:69`) → takes one more step in the kept session (`one_step.py:525`) | P (limit shown at 20 only when reached, `OneStep.tsx:374`) | Y (`:181`) | No | |
| Back to the first step | `features/runs/OneStep.tsx:370` | `steps: 1` → new request | Y | – | No | recomputes |
| Show this weight | `features/runs/OneStepStages.tsx:280` | `weight` choice → new request (`OneStepStages.tsx:237-240`) | Y | – | No | recomputes |

## Timeline (`/runs/:id/timeline`)
Reached: `RunsScreen.tsx:23` `Timeline` → `TimelineBody` → `Scrubber` (`Timeline.tsx:387`), attention `PromptForm` (`Timeline.tsx:442` section), surprise `PassageForm` (`Timeline.tsx:476`). H5 section topics `timeline_map`, `timeline` (`Timeline.tsx:420,442,475`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Speed | select·view (Scrubber) | `features/runs/Scrubber.tsx:128` | client only: playback rate (`Scrubber.tsx:17`) | 1× (`Timeline.tsx:270`) | 0.5×, 1×, 2×, 4× | P | – | – | Y | – | – | |
| Step | range·view (Scrubber) | `features/runs/Scrubber.tsx:141` | client only: which covered step every view shows | first/last covered (`Timeline.tsx:268`) | covered steps, at most 60 (`server/modellab/inspect/timeline.py:44`) | Y | – | – | P | N·g✓ | – | n19 |
| Prompt | text | `features/runs/Timeline.tsx:172` | `text` for `POST /api/runs/{id}/timeline/attention` (`timelineHelpers.ts:265`) → `server/modellab/inspect/routes.py:284` → `timeline.py:219` | `defaultPrompt(run, preview)` (`Timeline.tsx:264`) | non-empty (`Timeline.tsx:173`); context limit server side | P | – | N | N | N·g✗ | – | n20 |
| Layer | select | `features/runs/Timeline.tsx:182` | `layer` for the attention row, `timeline.py:265`; checked `timeline.py:200-216` | 0 (`Timeline.tsx:266`) | 0 to n_layer − 1 (shown from 0 since 6 December 2026) | P | N | N | Y | N·g✓ | – | n20 |
| Head | select | `features/runs/Timeline.tsx:194` | `head`, `timeline.py:265` | 0 | 0 to n_head − 1 (shown from 0 since 6 December 2026) | P | N | N | Y | N·g✓ | – | n20 |
| Passage | textarea | `features/runs/TimelineViews.tsx:217` | `text` for `POST …/timeline/surprise` (`timelineHelpers.ts:325`) → `routes.py:306` → `timeline.py:432` | training text's opening, else the default prompt (`Timeline.tsx:267`) | up to 512 tokens (`timeline.py:49,:449-458`), stated (`TimelineViews.tsx:236`) | P | Y | P | Y | N·g✗ | – | n21 |

Notes:
- n19: Scrubber help is the keyboard handling (`Scrubber.tsx:100-110`); the 60-step thinning is explained in the changed-steps note (`Timeline.tsx:410`) only when the list changes.
- n20: section lede (`Timeline.tsx:442`) "One head's attention from one token of a prompt, step by step". Nothing beside the fields says which token is followed. (Since 6 December 2026 the layers and heads are shown from 0, as the server counts them.)
- n21: H3 `TimelineViews.tsx:236` "Up to 512 tokens: every step reads the whole passage" (cost and limit). "Surprise" has a glossary entry; "passage" and "prompt" do not.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Follow | `features/runs/Timeline.tsx:173` | sets the prompt → new attention request (`timelineHelpers.ts:265`) | P | – | No | |
| Score at every step | `features/runs/TimelineViews.tsx:220` | sets the passage → surprise request (`timelineHelpers.ts:325`) | Y (`TimelineViews.tsx:236`) | – | No | |
| Use the training text's opening | `features/runs/TimelineViews.tsx:224` | resets the passage to the preview and scores it | Y | – | No | |
| Read the map again with a new reference | `features/runs/Timeline.tsx:373` | resets cached frames and refetches `GET …/timeline/vocab-map` (`Timeline.tsx:362-364`, `routes.py:293`) | P (`Timeline.tsx:371`) | – | No | recomputes, not excluded |
| Follow the next-token chances | `features/runs/TimelineChances.tsx` `ChancesPanel` | reads `POST …/timeline/chances` for the attention prompt: the last step chooses five candidates, then the same IDs at every covered step, 12 a request (`TimelineChances.tsx` `chancesSource`, `inspect/timeline.py` `chances`) | Y (section lede) | – | No | read only when asked; added 19 December 2026, not in the 5 December walk |
| Read the timeline again | `features/runs/Timeline.tsx:401` | rereads the run's step list (`readSteps(true)`) | P | – | No | |
| Read the new steps / Read the updated steps | `features/runs/Timeline.tsx:414` | adopts the changed step list (`readSteps(false)`) | Y (`:406-410`) | – | No | |

## Tiny laboratory (`/tiny-laboratory`)
Reached: `app/routes.tsx` `tiny-laboratory` → `features/tiny/TinyLaboratory.tsx:308`; with no run open, `NewModel` (`:338`); with a run, `SavedRun` (`:337`) → `TinyEvidence` (`:289`) → `TinyCourse` (Learn mode, `TinyEvidence.tsx:198`) or the Explore/Inspect workspace (`TinyEvidence.tsx:201-243`). No ExplainPanel; teaching is inline (H8) and the "How to read this save" disclosure (`TinyEvidence.tsx:244`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Explanation depth | select·view | `features/tiny/TinyLaboratory.tsx:329` | client only: `depth` passed to the evidence views (`TinyLaboratory.tsx:289`) | Beginner (`:309`) | Beginner, Technical, Developer | N | N | – | Y | – | – | n22 |
| Lesson run | select·view | `features/tiny/TinyLaboratory.tsx:331` | client only: opens a saved tiny run or the new-model form (`:313`) | New tiny model (`:309`) | saved tiny runs | P | – | – | Y | – | – | option text gives dataset, tokeniser, steps |
| Training text | select | `features/tiny/TinyLaboratory.tsx:88` | `dataset_id` in `POST /api/tiny-laboratory/runs` (`:81`, `:86`) → `server/modellab/tiny/routes.py:48` → `service.py:125` | authored recipe (`:72`) | usable datasets (`:90`) | P | N | P | Y | N·g✓ | – | n23 |
| Recipe tokeniser | select | `features/tiny/TinyLaboratory.tsx:92` | `recipe_tokeniser`; server fits that tokeniser on the recipe (`service.py:129-135`, `:156`) | Character (`:74`) | char, word (`routes.py:24`) | Y | Y | N | Y | Y·g✓ | – | n24 |
| Matching tokeniser | select | `features/tiny/TinyLaboratory.tsx:97` | `tokeniser_id` (`:81`); `service.py:125` requires it with a dataset | none (`:73`) | ready tokenisers fitted on the dataset (`:79`); 128-entry limit (`:105`) | P | N | – | Y | N·g✓ | – | n25 |
| Planned updates | number | `features/tiny/TinyLaboratory.tsx:101` | `horizon` → run `steps`, `warmup_steps = min(4, horizon)`, `eval_interval` (`service.py:169-170`); used by the LR schedule `tiny/runner.py:93` | 32 (`:75`; server `routes.py:21`) | 1–128: client `min`/`max` `:101`, server `routes.py:21`, `service.py:126` | P | N | N | N | N·g✗ | – | n26 |
| Use this private dataset | checkbox | `features/tiny/TinyLaboratory.tsx:103` | `confirm_private` (`:81`); server `_allow` (`service.py:22`) | off (`:76`) | shown only for a private dataset | P | – | – | – | N·g✓ | – | n27 |
| Show private model evidence | checkbox | `features/tiny/TinyLaboratory.tsx:244` | `confirm_private` on every evidence read (`:173`, `:227`, `:297`); server `service.py:22` | off (`:123`); cleared after 15 minutes (`:183`) | shown only for a private run | P | – | – | – | N·g✓ | – | n27 |
| Steps to continue | number | `features/tiny/TinyLaboratory.tsx:260` | `count` for `POST …/advance` (`:224`) → `service.py:198`: that many updates, no recording | 1 (`:124`) | 1 to remaining: client `:213`, server `service.py:199,:215` | Y | P | N | Y | N·g✓ | – | n28 |
| Saved step | select·view | `features/tiny/TinyLaboratory.tsx:275` | client only: which receipt the open button reads (`:276`) | latest (`:216`) | saved receipts; option shows status | Y | – | – | Y | N·g✓ | – | H8 `:274` |
| Prediction checkpoint | select | `features/tiny/TinyLaboratory.tsx:293` | `step` for `POST …/prediction` (`:296`) → `service.py:246` | latest receipt (`:217`) | saved steps 0–128 (`routes.py:72`) | Y | – | N | Y | Y·g✓ | – | H8 `:292` names inference |
| Lesson (no captured example) | select·view | `features/tiny/TinyCourse.tsx:39` | client only: which lesson chapter is shown | chapter 0 (`TinyEvidence.tsx:60`) | listed chapters | Y | – | – | Y | – | – | navigation select |
| Lesson | select·view | `features/tiny/TinyCourse.tsx:48` | same, with a captured example | chapter 0 | listed chapters | Y | – | – | Y | – | – | navigation select |
| Output column | select·view | `features/tiny/TinyCourse.tsx:55` | client only: column of the current array in `ActivationLesson` | 0 (`TinyEvidence.tsx:62`) | 0 to width−1 | P | – | – | Y | N·g✗ | – | n29 |
| Illustrative learning rate | select·view | `features/tiny/DescentIllustration.tsx:12` | client only: rate in the two-weight illustration (`DescentIllustration.tsx:4-5`) | 0.25 (`:4`) | 0.05, 0.25, 1.5 | Y | Y | N | Y | Y·g✓ | – | n30 |
| Parameter | select·view | `features/tiny/TinyEvidence.tsx:216` | client only: which saved parameter table is shown | `initialParameter` (`TinyEvidence.tsx:77`) | the trace's parameters | P | – | – | Y | N·g✓ | – | heading gives a plain title (`:213`) |
| Forward array | select·view | `features/tiny/TinyEvidence.tsx:231` | client only: which recorded forward array is shown | first array (`:78`) | recorded arrays, labelled by `arrayLabel` | P | – | – | Y | N·g✗ | – | `arrayMeaning` note below (`TinyVisualsTensor.tsx:240`) |
| Value-vector column | select·view | `features/tiny/TinyRelationships.tsx:79` | client only: which value feature the weighted-sum table follows | 0 (`TinyRelationships.tsx:26`) | 0 to vector width−1 | P | – | – | Y | N·g✗ | – | inside "How the percentages become one output number" |
| Moment | select·view | `features/tiny/TinyVisualsTensor.tsx:133` | client only: AdamW first or second moment table | `m_after` if present (`TinyVisualsTensor.tsx:118`) | recorded moments | P | – | – | Y | Y·g✓ | – | inside "AdamW moments and arithmetic" |

Notes:
- n22: no text says what changes between depths.
- n23: H8 form intro (`TinyLaboratory.tsx:85`). Does not say a larger dataset changes what one update sees, or why the recipe is the default.
- n24: the recipe figure (`RecipeTokenisation`, `TinyLaboratory.tsx:53-67`) shows the same line cut both ways and the 16-position trade-off; why Character is the default is not said.
- n25: shows the 128-entry limit only when exceeded (`:105`) and a link when none match (`:104`).
- n26: H8 `:85` ("the number of updates you may want later") and `:112` ("The fixed horizon sets the learning-rate schedule"). Nothing on warm-up of 4, the cosine decay to the horizon, why 32, or the 1–128 range. No glossary entry for horizon.
- n27: label only; no line on what private means here or what is read.
- n28: H8 `:268` (what one update is) and `:272` (Continue saves weights and optimiser without recording); out-of-range message `:271`. No time or disk cost.
- n29: no text naming what a column is in this array.
- n30: H8 `:7-9` and the result line `:14-15` show the illustrative loss at each rate (1.5 overshoots). Why 0.25 is the default is not said; it is an illustration, not the run's rate.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Initialise | `features/tiny/TinyLaboratory.tsx:106` | `POST /api/tiny-laboratory/runs` (`:86`) → `service.py:125`: prepares text, may fit a tokeniser (`:156`), saves step 0 | Y (`:85`) | N (no note that it creates a saved run, or how to delete) | No | |
| Begin with starting weights / Open captured lesson / Open these saved numbers | `features/tiny/TinyLaboratory.tsx:253` | `POST …/steps/{step}` or `…/weights` (`:172`) → `routes.py:65,:85`; reads only | Y (`:249-252`) | – | No | |
| Run one update and capture | `features/tiny/TinyLaboratory.tsx:258` | `POST …/advance` `count 1, capture` (`:224-227`) → `service.py:198`; saves weights and the recording | Y (`:272`) | N | No | |
| Continue | `features/tiny/TinyLaboratory.tsx:261` | `POST …/advance` with the count (`:224`) | Y (`:272`) | N | No | |
| Stop | `features/tiny/TinyLaboratory.tsx:263` | `POST /api/runs/{id}/stop` (`:265`) → `worker.py:1820` | N | N | No | label only |
| Inspect saved weights / Replay saved update / Inspect starting weights | `features/tiny/TinyLaboratory.tsx:279` | same reads as `:253` | Y (`:274`) | – | No | |
| Repeat prediction | `features/tiny/TinyLaboratory.tsx:295` | `POST …/prediction` (`:296`) → `service.py:246`; weights unchanged | Y (`:292`) | – | No | |

## Excluded
Navigation, tabs, disclosures, paging, view selection and playback: 42 rows —
`features/runs/ComparedPrompts.tsx:222` (opens the array panel),
`features/runs/LayerStats.tsx:86` (selects the latest evaluation), `features/runs/LayerStats.tsx:192` (selects a parameter row),
`features/runs/OneStep.tsx:409`, `features/runs/OneStep.tsx:412` (stage navigation),
`features/runs/RunCharts.tsx:97` (selects a step), `features/runs/RunCharts.tsx:109`, `features/runs/RunCharts.tsx:111` (paging),
`features/runs/RunList.tsx:256` (navigate to Compare),
`features/runs/SampleViewer.tsx:59` (playback of saved samples),
`features/runs/Scrubber.tsx:117`, `features/runs/Scrubber.tsx:120`, `features/runs/Scrubber.tsx:123` (step navigation and playback),
`features/runs/TimelineViews.tsx:317` (selects a step),
`features/tiny/TinyCourse.tsx:43`, `features/tiny/TinyCourse.tsx:44`, `features/tiny/TinyCourse.tsx:45`, `features/tiny/TinyCourse.tsx:50`, `features/tiny/TinyCourse.tsx:90`, `features/tiny/TinyCourse.tsx:91`, `features/tiny/TinyCourse.tsx:92` (lesson navigation and mode switches),
`features/tiny/TinyEvidence.tsx:186` (switches to Inspect), `features/tiny/TinyEvidence.tsx:194`, `features/tiny/TinyEvidence.tsx:197` (pin kept in component state only, `TinyEvidence.tsx:63`; nothing saved), `features/tiny/TinyEvidence.tsx:208` (layout), `features/tiny/TinyEvidence.tsx:210` (view picker, tab-like),
`features/tiny/TinyLaboratory.tsx:237` (choose another run), `features/tiny/TinyLaboratory.tsx:280` (clears the view),
`features/tiny/TinyRelationships.tsx:46`, `features/tiny/TinyRelationships.tsx:48` (paging), `features/tiny/TinyRelationships.tsx:54` (role=button, selects a connection), `features/tiny/TinyRelationships.tsx:70` (selects a cell), `features/tiny/TinyRelationships.tsx:128` (role=button, selects a feature),
`features/tiny/TinyVisualsNetwork.tsx:88` (selects a node),
`features/tiny/TinyVisualsPrediction.tsx:53` (selects a token), `features/tiny/TinyVisualsPrediction.tsx:59`, `features/tiny/TinyVisualsPrediction.tsx:60` (paging),
`features/tiny/TinyVisualsTensor.tsx:65` (selects a cell), `features/tiny/TinyVisualsTensor.tsx:73`, `features/tiny/TinyVisualsTensor.tsx:74` (paging), `features/tiny/TinyVisualsTensor.tsx:195` (disclosure), `features/tiny/TinyVisualsTensor.tsx:236` (selects the query, key or value column group).
Not a control: 3 rows — `features/runs/ComparedPrompts.tsx:31` (native input inside the local `NumberField`; counted under its uses `:42`, `:45`, `:46`, `:48`), `features/runs/TrainingLessonResult.tsx:32` (native select inside `StepSelect`; counted under `:199`, `:201`), `features/runs/Timeline.tsx:387` (use of the `Scrubber` wrapper; its controls are counted at `Scrubber.tsx:128`, `:141` and the excluded buttons).

## Tally for slice g2-runs-tiny
- Script rows: 135 = 55 settings rows + 35 acting-button rows (38 buttons: Pause, Resume, Stop and Continue share `RunHeader.tsx:97`) + 42 excluded + 3 not a control. Every row is listed above.
- Controls (settings rows): 55; 32 change server work or saved state, 23 are `·view` (browser display only). Fully explained: 6 (5 `·view`: `SampleViewer.tsx:77`, `LayerStats.tsx:121`, `CompareRuns.tsx:263`, `TinyCourse.tsx:39`, `TinyCourse.tsx:48`; 1 enabler radio `OneStepStages.tsx:249`). No setting that changes a computation or saved state is fully explained. Partly: 49. None (a–e all N): 0.
- Per screen: `/runs` 1 (0 full); `/runs/:id` 9 (2 full); `/runs/compare` and `/experiments/:id` 14 (1 full); `/runs/:id/one-step` 6 (1 full); `/runs/:id/timeline` 6 (0 full); `/tiny-laboratory` 19 (2 full).
- Buttons that act: 38; says what it will do Y 28, P 9, N 1 (Tiny Stop, `TinyLaboratory.tsx:263`). Undo for lasting effects: Y 9 (deletes, Pause, One-step batch buttons), P 1 (Stop), N 5 (Continue a run, Tiny Initialise, Run one update and capture, Continue, Stop); 23 have no lasting effect. Connecting out of the machine: 0.
- Excluded: 42; not a control: 3; unclassified: none.
- Gaps worth priority (worst first):
  - Tiny `Planned updates` (`TinyLaboratory.tsx:101`): sets the run length, warm-up (min 4) and the cosine schedule (`service.py:169-170`), but the page says only that it "sets the learning-rate schedule"; no range, default reason or glossary term.
  - Run `Continue from step N` (`RunHeader.tsx:134`) discards rows and snapshots after the checkpoint without saying so.
  - Compare `Maximum preceding tokens` / `Maximum held-back targets` (`MatchedValidation.tsx:134,137`): no cost, default reason or term; server compute cap unexplained.
  - Compare `Text for both models` (`ComparedPrompts.tsx:169`): client counts characters, server limits bytes (4,096), limit not shown.
  - One step `Batch seed` and `Start from` (`OneStep.tsx:253,270`): mechanism partly in labels; no effect or limits text.
  - Timeline `Prompt`, `Layer`, `Head` (`Timeline.tsx:172,182,194`): no point-of-use help; since 6 December 2026 they show the server's 0-based numbers.
  - Private confirmations (`RunHeader.tsx:132`, `TinyLaboratory.tsx:103,244`): label only.
  - Tiny `Explanation depth` (`TinyLaboratory.tsx:329`): no description of what changes.
  - Glossary missing: horizon (planned updates), tokens seen, matched validation, prompt, passage, tensor index, forward array, output column, value vector.
- Help patterns seen:
  - H3 field__help or described note: 4 — `TrainingLessonResult.tsx:192`, `TrainingLessonResult.tsx:211`, `OneStep.tsx:276` (error only), `TimelineViews.tsx:236`.
  - H4 ContextHelp: 1 — `CompareRuns.tsx:94`.
  - H5 ExplainPanel / section topics: `RunView.tsx:234-310`, `CompareRuns.tsx:419`, `Timeline.tsx:420,442,475`.
  - H8 inline prose: `RunList.tsx:249`, `RunHeader.tsx:107`, `DeleteRun.tsx:141,159-170,194-211`, `ComparedPrompts.tsx:167,183`, `MatchedValidation.tsx:130`, `SavedModelComparison.tsx:173`, `WhereTimeGoes.tsx:97,103`, `TinyLaboratory.tsx:85,112,268,272,274,292`, `DescentIllustration.tsx:7`, `RunCharts.tsx:177` (reading key).
  - H1, H2, H6, H7: none in this group.


<!-- group: g5-explore-follow-shared -->
## Shared control components (used on several screens)
Reached: each row lists the screens that render it, found by searching `web/src` for the component (test files left out). The screen's own fragment owns its other controls.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Temperature (GenerationSettings) | number | `components/GenerationSettings.tsx:49` | divides logits before softmax, `server/modellab/model/sampling.py:116`; below 1e-4 is greedy, `sampling.py:106` | 1: Step through `features/explore/StepThrough.tsx:86`, Chat `features/chat/ChatView.tsx:32` | 0–100. Client clamps `GenerationSettings.tsx:58`; server `chat/routes.py:66` (`MAX_TEMPERATURE` `sampling.py:43`) | P | N | N | N | N·g✓ | – | s1 |
| Top-k (GenerationSettings) | number | `components/GenerationSettings.tsx:66` | keeps the k highest logits, sets the rest to −∞, `sampling.py:93-97` | 0, meaning keep all (sent as null, `StepThrough.tsx:95`) | 0 to vocabulary size. Client clamps to `vocabSize` `GenerationSettings.tsx:76`. Server `ge=0` only, `chat/routes.py:67`; k ≥ V keeps all `sampling.py:93` | P | N | N | N | N·g✓ | – | s1 |
| Maximum new tokens (GenerationSettings) | number | `components/GenerationSettings.tsx:83` | loop bound `sampling.py:270` | 500 in Chat `ChatView.tsx:32`; not shown in Step through | 1–500. Client `GenerationSettings.tsx:94`; server `chat/routes.py:54,64` | P | P | P | P | N·g✓ | – | s2 |
| Seed (GenerationSettings) | number | `components/GenerationSettings.tsx:103` | seeds the CPU generator `sampling.py:259`; step i uses seed + i (`explore/branching.ts` `stepSeed`) | 0 (`StepThrough.tsx:86`, `ChatView.tsx:32`) | 0 to maxSeed (page limit `StepThrough.tsx:36`); server 0 to 2^63−1 `chat/routes.py:53,68` | P | N | N | N | N·g✓ | – | s3 |
| Use this private model (PrivateModelConsent) | checkbox | `components/PrivateModelConsent.tsx:44` | sets `confirm_private`; without it the server refuses, `chat/routes.py:115-118` → `datasets/provenance.py:100` | off, and reset when the run or dataset changes, `PrivateModelConsent.tsx:25-26` | on/off | Y | P | N | – | N·g✓ | – | s4 |
| Run picker (CheckpointPicker) | select | `features/explore/CheckpointPicker.tsx:28` | chooses `run_id` for every request on the screen; client state, then the inspect or generate request | the run in the address, or the placeholder | runs with at least one saved step, `CheckpointPicker.tsx:22` | P | – | N | P | N·g✓ | – | s5 |
| Checkpoint picker (CheckpointPicker) | select | `features/explore/CheckpointPicker.tsx:44` | chooses `step` (checkpoint or snapshot) sent to the server | the address's step, or the latest | saved steps of the run; snapshot marked `:49` | P | N | N | P | N·g✓ | – | s5 |
| Token strip selection (TokenStrip) | listbox | `components/TokenStrip.tsx:326` | client only: chooses the token position the panels show (`onSelect`) | the screen's chosen position | the tokens shown | P | – | – | – | – | – | Rendered as a listbox only when the screen passes `onSelect`. Used on 21 screens, listed in `components/TokenStrip.tsx` callers. |

Notes:
- s1: Used by Explore → Step through (`features/explore/StepThrough.tsx:209`) and Chat (`features/chat/ChatView.tsx:133`). The component has no help text of its own. Chat adds one H8 line inside "Reply settings (optional)" (`ChatView.tsx:131`): "Temperature changes how varied the choices are (0 picks the highest score). Top-k keeps only that many leading choices; 0 keeps all." That line is not tied by aria-describedby. Step through has only the screen-level H5 topics `generation_loop`, `sampling` and `kv_cache` (`StepThrough.tsx:40`). Nothing at the point of use says what happens above 1, what the 100 limit does, or why 1 is the default. The help text the server comments give (`sampling.py:100-105`) is not shown.
- s2: Shown only in Chat. `ChatView.tsx:141` (H8) explains the 500 limit: it stops a model that never writes a new line, and 500 tokens are not 500 words. Step through has no field; it uses fixed runs of 1 or 20.
- s3: `seedHelp` (H3, `GenerationSettings.tsx:108`) is passed by Chat only (`ChatView.tsx:121`: "Reply n is drawn with seed + n − 1"). Step through shows a live H8 line instead (`StepThrough.tsx:234-241`, aria-live, not described-by) giving the per-step seed. Nothing says that greedy (temperature 0) ignores the seed (`sampling.py:108`).
- s4: `usePrivateModelConsent` renders it on Explore (`features/explore/ExploreView.tsx:145`), Follow (`features/follow/FollowScreen.tsx:98`), Chat (`ChatView.tsx:58`, `RecordedChatConsent.tsx:25,29`), Microscope (`MicroscopeScreen.tsx:630`), Runs saved-model comparison (`SavedModelComparison.tsx:94-95`), training lesson result (`TrainingLessonResult.tsx:45`), N-gram counts (`ngram/InspectCounts.tsx:94`), Embeddings (`MiniLMViews.tsx:60`, `ScratchScreen.tsx:90`) and Settings (`settings/SettingsScreen.tsx:20`). The warning paragraph is tied by aria-describedby (H3, `PrivateModelConsent.tsx:42`) and says the model may repeat the private text word for word. It does not say the choice lasts only for this run and dataset on this page, or that the server refuses without it.
- s5: Used by Explore header (`ExploreView.tsx:207`), Explore Compare (`Compare.tsx:174,184`), Surprise comparison (`Surprise.tsx:319`) and Chat (`ChatView.tsx:127`). Option text gives the run's short id, shape and status, and marks snapshots. Nothing says what a checkpoint is compared with a snapshot (weights only, no optimiser state) at the point of use; the glossary has "checkpoint" and "checkpoints and snapshots".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Try again (ErrorState) | `components/StateViews.tsx:55` | calls the screen's `retry`, which repeats the failed request | Y | – | No | On every screen with an error state. |
| Copy Python (ReproduceBody) | `components/ReproduceBody.tsx:81` | copies the snippet text to the clipboard (`copy`) | Y | – | No | Status line `:84`. The snippet comes from `POST /api/snippets/{name}`, on this machine. |
| Copy commands (RunTrainingByHand CommandBlock) | `components/RunTrainingByHand.tsx:64` | copies shell commands to the clipboard | Y | – | No | Used on 13 screens (datasets, tokenisers, train, runs, learn). |
| Bar row (BarList) | `components/BarList.tsx:107` | calls the screen's `onSelect`; usually chooses a row to view. In Explore attribution it switches the part off (`features/explore/Attribution.tsx:136-138`) | P | N | No | Counted as acting because of the attribution use; elsewhere it is a selection. |
| Signed bar row (SignedBars) | `components/SignedBars.tsx:98` | calls `onSelect` | P | – | No | Source only: no caller in `web/src` outside tests. |

### Excluded
Navigation, tabs, disclosures, paging: 2 rows — `components/ContextHelp.tsx:18` (help disclosure), `components/ReproduceThis.tsx:44` (disclosure).
Not a control: 9 rows — `components/GenerationSettings.tsx:49`, `components/GenerationSettings.tsx:66`, `components/GenerationSettings.tsx:83`, `components/GenerationSettings.tsx:103`, `components/PrivateModelConsent.tsx:44`, `features/explore/CheckpointPicker.tsx:28`, `features/explore/CheckpointPicker.tsx:44` (each is the definition row above; the script lists the native element inside the wrapper), `components/PrivateModelConsent.tsx:30` (the hook that renders the wrapper; counted in the consent row), `components/TokenStrip.tsx:326` (counted in the row above).

## Layout, every screen (`/*` → header)
Reached: `app/routes.tsx` wraps every route in `Layout`; `ThemeSwitch` is in the header (`app/Layout.tsx:135`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Theme (Auto, Light, Dark) | pressed buttons | `app/Layout.tsx:140` | client only: `applyTheme` sets the theme and saves it in localStorage, `app/theme.ts:24-30` | Auto (follows the system) `app/theme.ts:14` | three choices | P | – | P | – | – | – | t1 |

Notes:
- t1: H7 only: the title "Follow the system setting" on Auto (`Layout.tsx:145`). It does not say the choice is kept in this browser. No glossary term is needed.

## Explore, header and prompt (`/explore?run=…&step=…&text=…`)
Reached: `app/routes.tsx` `explore/*` → `ExploreScreen.tsx:32` `PromptExplore` → `ExploreView`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Run and checkpoint | CheckpointPicker | `features/explore/ExploreView.tsx:207` | sets `run`/`step` in the address; every panel's `/api/inspect` request uses them (`queries.ts:57`) | address, else the latest | see the shared row | P | – | N | P | N·g✓ | – | Another run gets the text, not the ids (`ExploreView.tsx:213`). |
| Prompt | textarea | `features/explore/PromptForm.tsx:31` | text sent to `POST /api/inspect` (`routes.py:152`); cut to the last `block_size` tokens, `inspect/service.py:120-121` | run's sample prompt, else the first words of the training text, else "The", `explore/state.ts:135-141` | not empty (`PromptForm.tsx:18`); longer than the context is cut | P | N | N | P | N·g✗ | – | e1 |

Notes:
- e1: H3 hint (`PromptForm.tsx:45`) gives only the keys: "Enter runs it; Shift+Enter starts a new line." The cut to the context is shown after the run in the panels, not at the field. "Prompt" has no glossary entry (only "sample prompt" and "system prompt").

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Run the prompt | `features/explore/PromptForm.tsx:42` | sets `text`; panels call `POST /api/inspect` (`inspect/routes.py:152`) | Y | – | No | |

### Excluded
Navigation, tabs, disclosures, paging: 6 rows — `features/explore/ExploreView.tsx:267` (back to the prompt view), `features/explore/Pipeline.tsx:112` (go to a panel), `features/explore/Pipeline.tsx:125`, `features/explore/Pipeline.tsx:131` (choose the previous or next token to view).

## Explore → Attention panel (`/explore?…` → panel "attention")
Reached: `ExploreView.tsx:289` when the kind lists the panel.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Scale each strip and row to its own largest | checkbox | `features/explore/AttentionPanel.tsx:271` | client only: colour scale mode `fixed`/`own`, `AttentionPanel.tsx:209,265-268` | off (fixed scale) `:209` | on/off | Y | Y | N | – | N·g✓ | – | a1 |

Notes:
- a1: H8 note under the grid (`AttentionPanel.tsx:279-281`): with it on, "compare shapes, not colours". Glossary has "attention pattern".

### Excluded
Navigation, tabs, disclosures, paging: 2 rows — `features/explore/AttentionPanel.tsx:141` (open a head's pattern to view), `features/explore/AttentionPanel.tsx:288` (close it).

## Explore → Next-token odds panel (`/explore?…` → panel "odds")
Reached: `ExploreView.tsx:312`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Temperature (slider) | range | `features/explore/OddsPanel.tsx:140` | `temperature` in `POST /api/inspect` → `adjust` `inspect/service.py:343` → `sampling.py:116` | 1 `OddsPanel.tsx:35` | 0–2 on the slider (`SLIDER_MAX` `:24`), step 0.05 | P | P | P | P | N·g✓ | Y | o1 |
| Temperature value | number | `features/explore/OddsPanel.tsx:149` | as above | 1 | 0–100: client `:55`; server `inspect/routes.py:54` | P | P | P | P | N·g✓ | Y | o1 |
| Top-k | number | `features/explore/OddsPanel.tsx:164` | `top_k` → `sampling.py:93-97` | 0 (all) `:37` | 0 to vocabulary size, client `:175`; server `ge=0`, `inspect/routes.py:55` | P | N | P | P | N·g✓ | Y | o2 |

Notes:
- o1: H8 line `OddsPanel.tsx:160`: "0 is greedy; 1 is the model's own odds; up to 100 in the box." It is not tied by aria-describedby. The chart beside it shows the raw and adjusted odds for this prompt, measured on this machine, so f is Y. Screen-level H5 topics `temperature`, `top_k` (`:132`). Nothing says why the slider stops at 2.
- o2: H3 `OddsPanel.tsx:178`: "0 keeps every token." Nothing at the field says what a small k does to variety.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Back to the model's own | `features/explore/OddsPanel.tsx:180` | resets temperature to 1 and top-k to 0, `:183-187` | P | – | No | Script flagged it as navigation; it resets settings, so it is listed here. |

## Explore → Which parts made the answer (`/explore?…` → panel "attribution")
Reached: `ExploreView.tsx:314` (ability panel, `ExploreView.tsx:201`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Candidate | select | `features/explore/Attribution.tsx:187` | candidate id sent to `POST /api/inspect/attribution` (`queries.ts:143-149`) | the likeliest `:190` | the whole model's top candidates | Y | – | P | Y | – | – | H3-style help `:200` without an id link. |
| Order | radio | `features/explore/Attribution.tsx:211` | client only: sorts bars, `:107` | model order `:87` | model order or largest first | P | – | N | – | – | – | |
| Measure | radio | `features/explore/Attribution.tsx:224` | client only: shows `logit` or `logit_minus_mean`, both computed in `inspect/attribution.py:114` | push on its score `:88` | two choices | P | N | N | – | N·g✓ | – | p1 |
| Switch-off grid (each head, MLP, block) | pressed buttons | `features/explore/SwitchOff.tsx:62` | adds the part to `off`; odds and Step through send it as `ablation`, applied by `inspect/service.py:150` (`switch_off`) | all on | up to 200 parts, `inspect/service.py:64` | Y | P | – | P | N·g✓ | P | p2 |
| Replace each part switched off with | radio | `features/explore/SwitchOff.tsx:124` | `mode` "zero" or "mean", `inspect/service.py:140-162` | zeros (`state.ts:92`) | zero or mean | P | N | N | – | N·g✗ | – | p3 |

Notes:
- p1: The label "Push less the average token's" names the idea. The reason it matters (softmax ignores a shared shift, `attribution.py:25-29`) appears only after the choice, in the result text `Attribution.tsx:141-146`. Glossary has "direct attribution" and "logit".
- p2: H8 note `Attribution.tsx:233-235` says the odds and Step through then use the damaged model. Each button's accessible name gives its state (`SwitchOff.tsx:66`). The damage is measured live in the odds panel and the banner. The 200 limit is not shown. "Ablation" is in the glossary.
- p3: Only the label. The server's own text (`service.py:140-145`: zero "is gone"; mean replaces with the average over the prompt) is echoed in the banner after the change (`SwitchOff.tsx:175` `MODE_WORDS`). "Mean ablation" and "zero ablation" have no glossary entry.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Put everything back (controls) | `features/explore/SwitchOff.tsx:138` | clears `off` | Y | – | No | |
| Put everything back (banner) | `features/explore/SwitchOff.tsx:170` | clears `off` (`ExploreView.tsx:276`) | Y | – | No | |

## Explore → Surprise panel (`/explore?…` → panel "surprise")
Reached: `ExploreView.tsx:330` (ability panel).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Text to score | textarea | `features/explore/Surprise.tsx:277` | sent to `POST /api/inspect/surprise` (`inspect/routes.py:196`) → `inspect/surprise.py:109` | the prompt, or the chosen source | up to 20,000 tokens, 10,000 when comparing: `surprise.py:43-44` | P | N | N | Y | N·g✓ | – | u1 |
| Compare with another checkpoint | CheckpointPicker | `features/explore/Surprise.tsx:319` | sets `scmp`; the request scores both checkpoints | no comparison | saved steps; same run starts at its earliest `:329-330` | P | – | P | P | N·g✓ | – | Legend `:317` only. |

Notes:
- u1: H3 note `Surprise.tsx:300-311` gives the source and the token limits, and that long text is not kept in the address. It does not say what the score measures (cross-entropy in nats); that is in the H5 topic. Glossary has "surprise".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Score this text | `features/explore/Surprise.tsx:287` | `score` → `POST /api/inspect/surprise` | Y | – | No | |
| Use the validation text's opening | `features/explore/Surprise.tsx:292` | scores the stored validation split's opening | Y | – | No | |
| Use the training text's opening | `features/explore/Surprise.tsx:293` | same for the training split | Y | – | No | |
| Use the prompt | `features/explore/Surprise.tsx:296` | scores the prompt's ids | Y | – | No | |
| Stop comparing | `features/explore/Surprise.tsx:336` | clears `scmp` | Y | – | No | |

### Excluded
Navigation, tabs, disclosures, paging: 3 rows — `features/explore/Surprise.tsx:430` (open a history entry to view), `features/explore/Surprise.tsx:583`, `features/explore/Surprise.tsx:589` (paging).

## Explore → Neurons panel (`/explore?…` → panel "neurons")
Reached: `ExploreView.tsx:292` (ability panel).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Order by firing rate | select | `features/explore/Neurons.tsx:217` | client only: sorts the list `:207-209` | highest first `:206` | two choices | Y | – | N | – | N·g✓ | – | |
| All neurons in layer N | select (list) | `features/explore/Neurons.tsx:223` | chooses the neuron to open (`neuronQuery`) | the address's neuron | neurons in the layer | Y | – | – | Y | N·g✓ | – | H8 note `:229`. |
| Layer | select | `features/explore/Neurons.tsx:272` | sets `nlayer` for the neuron queries | 0, or the address's `:246` | Layer 0 to n_layer − 1 (shown from 0) | P | – | N | Y | – | – | |
| Neuron number | text | `features/explore/Neurons.tsx:288` | opens the typed neuron | empty (placeholder shows the open one) | 0 to width − 1, client `:256` | P | – | – | Y | N·g✓ | – | H3 `Neurons.tsx:312-315` gives the numbering and range. |

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Stop building | `features/explore/Neurons.tsx:137` | `POST /api/runs/{id}/neurons/stop` (`inspect/routes.py:221`) | Y | N | No | |
| Build the index (again) | `features/explore/Neurons.tsx:154` | `POST /api/runs/{id}/neurons/build` (`inspect/routes.py:214`) → `inspect/neurons.py:437` | Y | N | No | H8 text `:145-146`: reads up to 2,000 passages and keeps the result for this saved step. It does not say how long it takes or how much disk it uses. |

### Excluded
Navigation, tabs, disclosures, paging: 6 rows — `features/explore/Neurons.tsx:299` (open the typed neuron), `features/explore/Neurons.tsx:304`, `features/explore/Neurons.tsx:307` (previous or next neuron), `features/explore/Neurons.tsx:356` (choose a neuron row), `features/explore/Neurons.tsx:450` (go to the walkthrough), `features/explore/Neurons.tsx:484` (disclosure).

## Explore → Walkthrough and flow (`/explore?…` → panel "walkthrough")
Reached: `ExploreView.tsx:103,346`; `FlowView` is drawn inside `Walkthrough.tsx`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Head | select | `features/explore/Walkthrough.tsx:227` | client only: which head's numbers the steps show | Head 0 | Head 0 to n_head − 1 (shown from 0) | P | – | N | Y | N·g✓ | – | Glossary has "head". |

### Excluded
Navigation, tabs, disclosures, paging: 8 rows — `features/explore/Walkthrough.tsx:219`, `features/explore/Walkthrough.tsx:222` (previous or next step), `features/explore/Walkthrough.tsx:237` (Jump to: a select used as navigation), `features/explore/Walkthrough.tsx:259` (step list), `features/explore/FlowView.tsx:434` (open a part), `features/explore/FlowView.tsx:330`, `features/explore/FlowView.tsx:333`, `features/explore/FlowView.tsx:336`.
View-only zoom and replay (changes nothing saved, starts nothing): `features/explore/FlowView.tsx:340` (play the animation again), `features/explore/VocabMap.tsx:238`, `features/explore/VocabMap.tsx:241`, `features/explore/VocabMap.tsx:244` (Embeddings panel map zoom).

## Explore → Step through and inference (`/explore?…` → panel "step")
Reached: `ExploreView.tsx:360-370` → `StepThrough.tsx:206`; `InferenceView` and `Race` inside it.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Temperature, top-k, seed | GenerationSettings | `features/explore/StepThrough.tsx:209` | `POST /api/generate` (`chat/routes.py:222`) → `sampling.py:259,278` | 1, 0, 0 `StepThrough.tsx:86` | see the shared rows | P | N | N | N | N·g✓ | – | s1, s3. No maximum-new-tokens field here. |
| Use the key-value cache | checkbox | `features/explore/InferenceView.tsx:432` | `use_cache` → `chat/routes.py:69,183` → `sampling.py:266` | on `StepThrough.tsx:87` | on/off; forced off without a causal mask, `sampling.py:264-265`, shown disabled `InferenceView.tsx:432` | P | P | N | P | N·g✓ | Y | i1 |
| Tokens to write (race) | number | `features/explore/InferenceView.tsx:333` | `max_new_tokens` for both race laps → `sampling.py:270` | 20 `InferenceView.tsx:249` | 1–500, client `:343`; server `chat/routes.py:64` | P | P | N | P | N·g✓ | Y | i2 |

Notes:
- i1: The loop diagram and per-position cells beside it show what was computed and reused, and the race measures both on this machine (f Y). Nothing at the switch says the memory cost of keeping keys and values, or why it is on by default. H5 topic `kv_cache`.
- i2: H8 note `InferenceView.tsx:323-328` gives the context length and from which step the text is past it. The race reports measured times per step.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Next token | `features/explore/StepThrough.tsx:216` | one-step `POST /api/generate` | Y | – | No | Script flagged as navigation; it runs the model, so it acts. |
| Run 20 | `features/explore/StepThrough.tsx:219` | 20-step `POST /api/generate` | Y | – | No | |
| Stop | `features/explore/StepThrough.tsx:223` | aborts the request | Y | – | No | |
| Undo the branch | `features/explore/StepThrough.tsx:227` | restores the state before a forced token, `:180-184` | Y | – | No | |
| Start again | `features/explore/StepThrough.tsx:230` | drops all generated steps, `:187-193` | P | N | No | Not undoable; not said. |
| Run past the context (N) | `features/explore/InferenceView.tsx:347` | sets the race length to pass the context | Y | – | No | |
| Race: cache on against cache off / Time both runs | `features/explore/InferenceView.tsx:350` | two `POST /api/generate` laps, cache on then off | Y | – | No | H8 `:323-326`. |
| Stop the race | `features/explore/InferenceView.tsx:354` | aborts | Y | – | No | |

## Explore → Compare (`/explore?…` → panel "compare")
Reached: `ExploreView.tsx:388`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| First run and checkpoint | CheckpointPicker | `features/explore/Compare.tsx:174` | sets `run`/`step` for the first side | the screen's run and step | saved steps | P | – | N | P | N·g✓ | – | |
| Second run and checkpoint | CheckpointPicker | `features/explore/Compare.tsx:184` | sets `run2`/`step2`; the second side's inspect request | none ("Choose a checkpoint to compare") | saved steps | P | – | N | P | N·g✓ | – | |

### Excluded
Navigation, tabs, disclosures, paging: 1 row — `features/explore/Compare.tsx:194` (sets the first and last saved steps to view; changes nothing saved).

## Explore → recorded reply (`/explore?reply=…`)
Reached: `ExploreScreen.tsx:30` → `RecordedExplore.tsx`.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Calculate this token's path | `features/explore/RecordedExplore.tsx:53` | verified read "inspect-token" on the CPU against the saved revision `:49` | Y | – | No | H8 `:52`. |
| Check the starting input | `features/explore/RecordedExplore.tsx:72` | verified read "check-point", then shows Step through from it | Y | – | No | H8 `:70`. |
| Copy as a list (TraceValue) | `features/explore/TraceValue.tsx:183` | copies a vector to the clipboard | Y | – | No | Also on Explore walkthrough and Chat (`chat/ReplyWalkthrough.tsx`, `chat/CalculationSteps.tsx`). |

## Follow one example (`/learn/follow`)
Reached: `app/routes.tsx` `learn/follow` → `FollowScreen`. Setup form before a lesson; lesson controls after.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Training run | select | `features/follow/FollowScreen.tsx:228` | run for `observeStep` (`microscope/modelState`) and `POST /api/model-targets/read` | none ("Choose a saved GPT") `:74` | saved GPT runs | P | – | – | P | N·g✓ | – | f1 |
| Saved step | select | `features/follow/FollowScreen.tsx:232` | step of the saved model | first saved step `:229` | saved steps; 0 is "before updates" | P | – | N | P | N·g✓ | – | f1 |
| Example | select | `features/follow/FollowScreen.tsx:235` | `mode` stream_window or next_batch → `inspect/model_targets.py:43` | stream_window `:84` | two choices | Y | P | N | – | N·g✓ | – | H3 `:240-242`. |
| Start at token | number | `features/follow/FollowScreen.tsx:245` | `start` of the window → `model_targets.py:63` | 0 `:85` | 0 to 8,388,608: client `:246`; server `MAX_IDS` `model_targets.py:39,63` | Y | P | P | N | N·g✗ | – | f2 |
| Detail | select | `features/follow/FollowScreen.tsx:273` | client only: lesson depth | beginner | three levels | Y | – | N | – | – | – | Option text says what each shows. |
| Prediction position | select | `features/follow/FollowScreen.tsx:275` | position for prediction and capture (`lessonProbe` `ProbeControls.tsx:9`) | the lesson's position | the row's inputs, shown from 0 | P | – | – | P | N·g✗ | – | |
| Transformer layer (probe) | select | `features/follow/ProbeControls.tsx:20` | `layer` for `POST /api/model-debugger/start-window` (`inspect/model_debugger_routes.py:27`) | lesson layer | 0 to n_layer − 1 (shown from 0) | P | – | N | Y | N·g✓ | – | f3 |
| Attention head (probe) | select | `features/follow/ProbeControls.tsx:22` | `head` for the capture | lesson head | 0 to n_head − 1 (shown from 0) | P | – | N | Y | N·g✓ | – | f3 |
| Weight tensor | select | `features/follow/ProbeControls.tsx:26` | `name` of the weight to record | `tok_emb.weight` `:6` | saved tensors | P | – | N | Y | N·g✓ | – | f3 |
| Weight row | number | `features/follow/ProbeControls.tsx:31` | `row` of the weight | input token id `:6` | 0 to rows − 1, client clamps `:32` | P | – | N | P | – | – | f3 |
| First weight column | number | `features/follow/ProbeControls.tsx:33` | `column`; up to 8 columns read | 0 | 0 to columns − 1 `:34` | Y | – | N | P | – | – | f3 |

Notes:
- f1: The H8 paragraph `FollowScreen.tsx:224` says the lab checks the saved file and that the lesson lasts 15 minutes. Nothing says what a saved step at 0 compared with later means beyond the option text.
- f2: H3 `:247` says what 0 and 1 do. The upper limit, and that the window is up to 24 tokens wide (`:136`, `model_targets.py:36`), is said in the Example help, not here. No glossary entry for "token offset" or "stream window".
- f3: The disclosure paragraph `ProbeControls.tsx:18` says these prepare the next recording and do not run training. The line `:30` says up to eight numbers are read. Nothing explains what a layer, head or weight tensor choice changes in the capture beyond its name.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Follow this example | `features/follow/FollowScreen.tsx:249` | `begin` `:130-145`: verify the saved model, read the inputs, create a temporary lesson | Y | Y | No | `:224`: reload ends it without deleting saved models. |
| Clear lesson | `features/follow/FollowScreen.tsx:262` | `clearLesson` `:129` | P | N | No | |
| Pin this example / Replace pinned example | `features/follow/FollowScreen.tsx:263` | stores a pin in the lesson session | P | Y | No | Remove pin is beside it. |
| Remove pin | `features/follow/FollowScreen.tsx:271` | clears the pin | Y | – | No | |
| Calculate this prediction | `features/follow/FollowScreen.tsx:304` | `POST /api/model-prompt/observe` with fixed saved weights `:146-154` | Y | – | No | H3 `:300`. |
| Capture one isolated update / Replace recording | `features/follow/FollowScreen.tsx:306` | starts a capture on a temporary copy `:155-188` | Y | Y | No | H3 `:301-302`: leaves the run and its checkpoints alone. |
| Generate three tokens | `features/follow/FollowScreen.tsx:308` | `POST /api/model-prompt/generate`, greedy, 3 steps `:189-195` | P | – | No | Nothing says it is greedy. |
| Read saved weight names | `features/follow/ProbeControls.tsx:25` | reads the tensor catalogue `:196-200` | Y | – | No | Script flagged as navigation; it fetches, so it is listed here. |

### Excluded
Navigation, tabs, disclosures, paging: 5 rows — `features/follow/FollowScreen.tsx:279` (stage list), `features/follow/FollowScreen.tsx:292` (go to stage 7), `features/follow/FollowScreen.tsx:294` (switch to Inspect view), `features/follow/FollowScreen.tsx:319`, `features/follow/FollowScreen.tsx:320` (previous or next stage).

### Settings (attention arithmetic readout)
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Position to compare with | select | `features/follow/ArithmeticReadout.tsx:66` | client only: which key position's recorded products are shown | the last key | the captured keys | P | – | – | Y | N·g✓ | Y | Shows the recorded numbers for this capture; H8 `:65`. |

## Guides (`/guides`, `/guides/:slug`)
Reached: `app/routes.tsx` `guides` → `Guides`; code blocks inside `GuideReader` via `GuideMarkdown`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Search guides | search | `features/guides/Guides.tsx:28` | client only: filters the catalogue, every word must match `:18-22` | empty | free text | P | – | – | – | – | – | Result count `:30`. |

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Copy code | `features/guides/GuideMarkdown.tsx:28` | copies the code block to the clipboard | Y | – | No | |

## Map (`/map`)
Reached: `app/routes.tsx` `map` → `MapScreen`.

### Excluded
Navigation, tabs, disclosures, paging: 1 row — `features/map/MapScreen.tsx:15` (choose a layer to read; client only).

## Tally for slice g5-explore-follow-shared
- Controls (settings rows): 46; fully explained: 0; partly (at least one a–e Y/P): 46; none (a–e all N): 0.
- Per screen: shared components 8 (0 full); layout 1 (0); `/explore` header 2 (0); attention 1 (0); odds 3 (0); attribution 5 (0); surprise 2 (0); neurons 4 (0); walkthrough 1 (0); step through 3 (0); compare 2 (0); `/learn/follow` 12 (0); `/guides` 1 (0); `/map` 0.
- Buttons that act: 37; stating what they do: 31 Y, 6 P; stating undo where the change lasts: 4 of 8 (Neurons build and stop, Start again and Clear lesson do not); connecting out: 0.
- Excluded: 34 (navigation, disclosure, paging, view-only zoom and replay); not a control: 9; unclassified: none. `components/SignedBars.tsx:98` has no caller outside tests (source only).
- Gaps worth priority: (1) GenerationSettings (temperature, top-k, seed, max new tokens) has no explanation of its own. Step through gets only H5 topics, and Chat a single undescribed line; up/down effects, why the defaults are 1/0/0, and the limits (100, the vocabulary, 500, the seed bound) are not said at the field. (2) Odds panel sampling fields: one-line help, no up/down or default reasoning. (3) Key-value cache switch: no memory cost or default reason. (4) Switch-off mode (zero or mean): label only, no glossary entry. (5) Follow probe controls and Start at token: limits and effects unexplained. (6) Prompt: no glossary entry, and nothing at the field says it is cut to the context.
- Help patterns seen: H3 (field__help with aria-describedby) 8: `Neurons.tsx:312`, `GenerationSettings.tsx:108`, `PrivateModelConsent.tsx:42`, `PromptForm.tsx:45`, `OddsPanel.tsx:178`, `Surprise.tsx:300`, `FollowScreen.tsx:240,247,300,301`. H8 (undescribed note or field__help) 12: `StepThrough.tsx:234`, `OddsPanel.tsx:160`, `Attribution.tsx:200,233`, `AttentionPanel.tsx:279`, `Neurons.tsx:145,229`, `InferenceView.tsx:323`, `FollowScreen.tsx:224`, `ProbeControls.tsx:18,30`, `ArithmeticReadout.tsx:65`, `ChatView.tsx:131,141` (Chat lines counted for the shared rows). H5 ExplainPanel topics on every Explore panel via `Panel` (`Panel.tsx`; for example `StepThrough.tsx:40`, `OddsPanel.tsx:132`, `Attribution.tsx:180`). H7 title only: `app/Layout.tsx:145`. H4 ContextHelp: `Neurons.tsx` imports one (screen text, not beside these controls). H1/H2: none in this group.


<!-- group: g8-knowledge -->
Paths: web paths are relative to `web/src/`; server paths are relative to `server/modellab/` (so `knowledge/native.py:79` is `server/modellab/knowledge/native.py:79`). Rows marked "view" only choose what to display from saved evidence; they change nothing saved and start nothing, so b–f are `–` for them and they are counted separately from settings.

## Knowledge-base lab: Prepare documents (`/knowledge` → stage 1; also `/knowledge/snapshots/:id`)
Reached: `app/routes.tsx` `knowledge/*` → `KnowledgeScreen` → `Workspace` (stage 0, `KnowledgeScreen.tsx:176`) → `Preparation` (`KnowledgeScreen.tsx:177`) → `SnapshotEvidence` (`Preparation.tsx:86`). Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ready dataset | select | `features/knowledge/Preparation.tsx:49` | `dataset_id` of POST `/api/knowledge/preview` and `/prepare`; read by `knowledge/source.py:403` (`read_snapshot`) | none chosen | usable datasets only (`datasetIsUsable`); server caps 512 KiB, 128 records (`knowledge/limits.py:3-4`, `source.py:95-98`) | P | – | – | P | N·g✓ | – | n1 |
| Chunk size (characters) | number | `features/knowledge/Preparation.tsx:56` | `recipe.size`; window end `start + size` in `knowledge/chunks.py:15`, cut kept ≥ ¾ size (`chunks.py:20`) | 600 (`Preparation.tsx:24`; server `knowledge/types.py:82`) | 32–2000, client `Preparation.tsx:31`, server `types.py:82` (`limits.py:13-14`); > 512 chunks refused `chunks.py:39` | Y | P | N | P | Y·g✓ | – | n2 |
| Overlap (characters) | number | `features/knowledge/Preparation.tsx:58` | `recipe.overlap`; next chunk starts `end - overlap`, `knowledge/chunks.py:51` | 80 (`Preparation.tsx:25`; `types.py:83`) | 0 to size÷2, client `Preparation.tsx:32`, server `types.py:87` | Y | N | N | P | Y·g✓ | – | n3 |
| Private copy consent | checkbox | `features/knowledge/Preparation.tsx:64` | `confirm_private` on preview/prepare; refused without it for a private dataset (`knowledge/source.py` lease, `service.py:167-176`) | off | shown only for a private dataset | Y | P | – | – | – | – | n4 |
| Prepared record | select (view) | `features/knowledge/Preparation.tsx:129` | client only: which saved record `SnapshotEvidence` draws | first record | records of this snapshot | P | – | – | – | – | – | view |
| Chunk to inspect | select (view) | `features/knowledge/Preparation.tsx:132` | client only: which chunk is highlighted | first chunk | chunks of the record | P | – | – | – | – | – | view |

Notes:
- n1: Purpose paragraph `Preparation.tsx:43` (H8) says the lab copies both splits into records and leaves weights unchanged. Limits note `Preparation.tsx:81` gives 512 KiB, 128 records, 512 passages. The real-world term (corpus / knowledge-base snapshot) is not named beside the select; glossary has "Knowledge-base snapshot".
- n2: H8 note `Preparation.tsx:68` explains what a chunk is and that cuts fall near paragraph or word breaks. Only the shorter preset note `Preparation.tsx:69` says anything about size versus the scratch encoder's 64-character read. Nothing says what larger or smaller chunks do to ranking, prompt length or the 512-chunk cap, or why 600 was chosen. 32–2000 is only in the `min`/`max` attributes. After a preview the screen shows chunk counts (`Preparation.tsx:80`); after saving it shows preparation wall time (`Preparation.tsx:120`, H8). That is a measurement of this run, not of the setting's effect, so f is `–`.
- n3: `Preparation.tsx:68` says characters repeat across a cut and that overlap can be up to half the chunk size. Nothing says what the cost is (more chunks, duplicated text in prompts) or why 80 was chosen.
- n4: The checkbox text is the explanation. It does not say that the copy stays as a private snapshot until deleted in Saved evidence.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Use short passages for small models | `features/knowledge/Preparation.tsx` | client only: sets size 44, overlap 0 (`shortPassages`) | Y | – | No | `aria-describedby` → its control help (`content/controls/knowledge.ts`) gives the values, the 480 passages on the built-in sample and the 64-character reason |
| Preview document snapshot | `features/knowledge/Preparation.tsx:70` | POST `/api/knowledge/preview` → `knowledge/routes.py:61` → `service.py:167` `read_snapshot`, saves nothing | P | – | No | the label only; that it saves nothing is not said here |
| Save document snapshot | `features/knowledge/Preparation.tsx:72` | POST `/prepare` → `knowledge/routes.py:67` → `service.py:174` job; refuses if digest changed (`service.py:178`) | P | N | No | deletion exists under Saved evidence, not mentioned here |

## Knowledge-base lab: Find passages (`/knowledge` → stage 2; also `/knowledge/searches/:id`)
Reached: `Workspace` stage 1 (`KnowledgeScreen.tsx:184`) → `Retrieval` → `RetrievalEvidence` (`Retrieval.tsx:99`) → `Projection`, `MiniLMEvidenceView`, `Dense` inside `RetrievalEvidence`. Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Question | textarea | `features/knowledge/Retrieval.tsx:62` | `question` of POST `/search`; scored in `knowledge/lexical.py:103` / `dense.py:63` / MiniLM via `retrieval.py:80-140` | empty, or the saved search's question (`KnowledgeScreen.tsx:63`) | 1–2048 characters, client `Retrieval.tsx:51`, server `retrieval_types.py:34` (`limits.py:16-17`, 8 KiB) | P | – | – | N | – | – | n5 |
| Search method | select | `features/knowledge/Retrieval.tsx:65` | `retrieval.kind` → branch in `knowledge/retrieval.py:102-138` (BM25 with k1, b at `retrieval.py:107`; MiniLM; scratch encoder) | Word search (BM25) (`KnowledgeScreen.tsx:63`) | bm25, scratch_encoder, base_minilm (`retrieval_types.py:51`) | Y | P | N | Y | P·g✓ | – | n6 |
| ModelPicker (search encoder) | wrapper | `features/knowledge/Retrieval.tsx:76` | pins `run_id`/`step`/revision for `scratch_encoder`; checked at `knowledge/retrieval.py:122-124` | none | GPT-free: embedding runs with saved steps | P | N | P | P | N·g✓ | – | shown when method is scratch encoder; see shared ModelPicker rows |
| Top passages | number | `features/knowledge/Retrieval.tsx:70` | `top_k`: first k ranked ids become `selected_chunk_ids`, `knowledge/retrieval.py:152` | 3 (`KnowledgeScreen.tsx:64`; server `retrieval_types.py:52`) | 1–10, client `Retrieval.tsx:52`, server `retrieval_types.py:18` (`limits.py:15`) | Y | N | N | N | N·g✗ | – | n7 |
| Private search consent | checkbox | `features/knowledge/Retrieval.tsx:85` | `confirm_private` on `/search`; checked for a private encoder in `retrieval.py:119` (`_encoder_source`) | off | shown when snapshot or encoder is private | Y | P | – | – | – | – | as n4 |
| Include rank N in model input | checkbox | `features/knowledge/RetrievalEvidence.tsx:190` | edits the chosen ids sent as `selected_chunk_ids` to `/prompt-preview`; validated `knowledge/workflow.py` `_selection` (eligible-only check, line before `_ollama_preview`) | ticked for the first `top_k` ranks | at most 10 (`RetrievalEvidence.tsx:190` disables; server `generation_types.py:40`) | P | N | P | N | N·g✗ | – | n8 |
| Show unranked candidates | checkbox (view) | `features/knowledge/RetrievalEvidence.tsx:174` | client only: adds unranked rows to the table | off | Technical/Developer level only | P | – | – | – | – | – | view |
| Vector coordinate | select (view) | `features/knowledge/RetrievalEvidence.tsx:98` | client only: selected coordinate of the saved vectors | 1 | 1–32 | Y | – | – | – | – | – | view; note `RetrievalEvidence.tsx:96` |
| MiniLM stretch | select (view) | `features/knowledge/MiniLMEvidence.tsx:35` | client only: which saved 256-position stretch is listed | 1 | stretches saved | P | – | – | – | – | – | view; note `MiniLMEvidence.tsx:38` |
| MiniLM vector coordinate | select (view) | `features/knowledge/MiniLMEvidence.tsx:68` | client only: coordinate whose product is shown | 1 | 1–384 | Y | – | – | – | – | – | view; `MiniLMEvidence.tsx:65`, `:70` |
| Rotate map horizontally | range (view) | `features/knowledge/Projection.tsx:109` | client only: azimuth of drawn PCA points | initial azimuth | −180–180 step 5 | Y | – | – | – | – | – | view; H6 `Projection.tsx:95-100` says rotation changes the view, not vectors or ranks |
| Rotate map vertically | range (view) | `features/knowledge/Projection.tsx:111` | client only: elevation | initial elevation | −90–90 step 5 | Y | – | – | – | – | – | view; as above |
| Zoom map | range (view) | `features/knowledge/Projection.tsx:113` | client only: zoom | 100 | 50–200 step 10 | P | – | – | – | – | – | view |

Notes:
- n5: The label only, with the stage purpose from `Teaching.tsx:9-10` (screen level). The 2,048-character limit is not shown. The button just stays disabled.
- n6: The per-method H8 notes are `Retrieval.tsx:73` (BM25 ranks by shared and rare words, good for names, misses paraphrase), `Retrieval.tsx:75` (scratch encoder reads the first 64 characters) and `Retrieval.tsx:22` (MiniLM WordPiece, 256 positions, 384 numbers). None gives a time or memory cost, or why BM25 is the default. The option title names BM25 (`Teaching.tsx:21`). Dense retrieval is not named. MiniLM has no glossary entry. BM25's k1 = 1.2 and b = 0.75 are fixed (`retrieval.py:107`) and appear only in the saved-search comparison table (`SearchComparison.tsx:73`). Search time is shown after the run (`RetrievalEvidence.tsx:166`). That is a run measurement, so f is `–`.
- n7: `Retrieval.tsx:84` (H8) says it sets how many ranked results are chosen at first and that the selection can be changed. It does not give the 1–10 range (attributes only), what more passages cost (a longer prompt, passages omitted under the context policy) or why 3 was chosen. The glossary "Top-k" entry describes sampling top-k, not retrieval top-k.
- n8: `RetrievalEvidence.tsx:167` (H8) says to tick the passages for the answer model's input. Nothing says that the 10-passage cap disables further boxes, or that more passages can be dropped at the context limit (`knowledge/native.py:33-35`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Check local MiniLM setup | `features/knowledge/Retrieval.tsx:24` | GET `/api/knowledge/minilm/setup` → `knowledge/routes.py:82` `setup_status`, reads local files only | P | – | No (the result then offers an external link, `Retrieval.tsx:36`, which is an anchor, not this button) | |
| Find passages | `features/knowledge/Retrieval.tsx:89` | POST `/search` → `knowledge/routes.py:177` job → `retrieval.py:80` `search_snapshot`; saves a search receipt | P | N | No | "Saved ranks" appears only in the stage flow (`Teaching.tsx:9`) |

## Knowledge-base lab: Build model input (`/knowledge` → stage 3)
Reached: `Workspace` stage 2 (`KnowledgeScreen.tsx:193`) → `Context`. Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Answer provider | select | `features/knowledge/Context.tsx:69` | chooses `model.kind` native or ollama → `knowledge/workflow.py` native path (`native.py:75-90`) or `_ollama_preview` (`workflow.py:35-55`) | Saved lab GPT (`Context.tsx:16`) | native, ollama (`generation_types.py:26`) | P | N | N | Y | P·g✓ | – | n9 |
| ModelPicker (answer model) | wrapper | `features/knowledge/Context.tsx:74` | pins GPT run/step/revision; loaded and generated in `knowledge/native.py:148` | none | GPT runs with saved steps | P | N | P | P | N·g✓ | – | shared ModelPicker rows |
| Installed Ollama model | select | `features/knowledge/Context.tsx:95` | `model`/`digest` → `knowledge/ollama.py:282` `describe`, then the chat payload `ollama.py:186` | none | models listed by `/api/tags` (`ollama.py:91`) | P | – | – | P | N·g✓ | – | n10 |
| Answer experiment | select | `features/knowledge/Context.tsx:111` | `mode`: with_without builds two arms, model_only one (`knowledge/native.py:87`, `workflow.py:44`) | Compare model only and model with RAG (`Context.tsx:21`) | with_without, model_only (`generation_types.py:45`) | P | N | N | Y | P·g✓ | – | n11 |
| New token budget | number | `features/knowledge/Context.tsx:115` | `max_new_tokens`: native `knowledge/native.py:79` → `generate` `native.py:148`; Ollama `num_predict` `ollama.py:29` | blank = native min(256, context÷4) (`native.py:79`), Ollama 256 (`workflow.py:42`); placeholder `Context.tsx:116` | native 1–500 (`Context.tsx:45`, `native.py:80`); Ollama 1–2048 (`generation_types.py:31`) | N | N | P | N | N·g✓ | – | n12 |
| Context policy | select | `features/knowledge/Context.tsx:118` | `window_policy`: `require_fit` omits passages that would not fit with the output (`knowledge/native.py:28-35`); `take_suffix` keeps the newest `block_size` tokens (`native.py:45`) | Keep input through output (`require_fit`, `Context.tsx:20`; `generation_types.py:44`) | two values; native only | P | N | N | Y | N·g✗ | – | n13 |
| Configured context (tokens) | number | `features/knowledge/Context.tsx:121` | `num_ctx` sent to Ollama options (`knowledge/ollama.py:33`, `_options` `ollama.py:168`) | 4096 (`Context.tsx:10`; `generation_types.py:35`) | 256–32768, client `Context.tsx:47`, server `generation_types.py:35`, `ollama.py:33` | P | N | N | N | N·g✓ | – | n14 |
| Temperature | number | `features/knowledge/Context.tsx:127` | native `generate(temperature=…)` `knowledge/native.py:149`; Ollama `ollama.py:30` | 0 (`Context.tsx:10`; `generation_types.py:32`) | 0–2, client `Context.tsx:46`, server `generation_types.py:32` | N | N | N | N | Y·g✓ | – | n15 |
| Sampling top-k | number | `features/knowledge/Context.tsx:128` | native `top_k` `knowledge/native.py:149`, refused above vocabulary `native.py:82`; Ollama `ollama.py:31` | blank: "All candidates" / "Runtime default" (`Teaching.tsx:30`) | 1–2048 (`Context.tsx:46`, `generation_types.py:33`); ≤ vocab size native | N | N | P | N | Y·g✓ | – | n15 |
| Seed | number | `features/knowledge/Context.tsx:130` | native `seed` `knowledge/native.py:150`; Ollama `ollama.py:32` | 0 (`Context.tsx:10`; `generation_types.py:34`) | 0–2³¹−1 (`Context.tsx:47`, `generation_types.py:34`) | N | N | N | N | Y·g✓ | – | n15 |
| Private / Ollama consent | checkbox | `features/knowledge/Context.tsx:133` | `confirm_private`; needed when Ollama, private model, snapshot or search (`Context.tsx:32`) | off | resets when search, model or provider changes (`Context.tsx:33-34`) | Y | P | – | – | – | – | text states sending to local Ollama or saving evidence |

Notes:
- n9: H8 notes `Context.tsx:73` (native: a saved GPT step) and `Context.tsx:83` (Ollama on this lab machine, installed models only). Nothing compares cost or quality, or says why native is the default.
- n10: Model context length and architecture are shown after selection (`Context.tsx:102-103`). The configured context is said to be separate.
- n11: `Context.tsx:66` (H8) says both inputs get the same question and the RAG input adds passages. Nothing says that "Compare" runs two generations (twice the time) or that model-only skips passages. RAG is named in the option text.
- n12: The label and a placeholder default only. Nothing explains the reply length, the time cost, the different native and Ollama caps or the reason for the default. Glossary: "Maximum new tokens".
- n13: The option texts are the only explanation. Nothing says that require_fit drops passages that do not fit (`native.py:33-34`) or refuses the question (`native.py:29-30`), while take_suffix lets the earliest text fall out of the window. The real-world term (context truncation / sliding window) is not named and has no glossary entry.
- n14: `Context.tsx:103` says only that it is separate from the model-reported context. The memory cost of a larger `num_ctx`, the range and the reason for 4096 are not stated.
- n15: Inside a closed `<details>` "Sampling settings" (`Context.tsx:125`) with labels only. There is no explanation, range text or reason for the defaults. The shared `GenerationSettings` component used by Chat and Explore is not used here; this is a separate copy with different limits (temperature 0–2 here, 0–100 there).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Connect to local Ollama / Refresh local Ollama models | `features/knowledge/Context.tsx:84` | POST `/ollama/connect` → `knowledge/routes.py:171` → `ollama.py:260` `discover` → GET `/api/tags` (`ollama.py:91`) | P | – | Yes, to Ollama on loopback only (`ollama_transport.py:29` refuses non-loopback); stated Y (`Context.tsx:83`) | |
| Preview model input | `features/knowledge/Context.tsx:141` | POST `/prompt-preview` → `knowledge/routes.py:191` → `workflow.py` `prompt_preview`; Ollama `describe` (`ollama.py:282`) | Y | – | Ollama arm: loopback `/api/show` (`ollama.py:113`); stated N | `Context.tsx:140` "Previewing creates no reply" |
| Compare answers / Generate model-only answer | `features/knowledge/Context.tsx:147` | POST `/compare` → `knowledge/routes.py:199` job → native `generate` `native.py:148` or Ollama chat; saves a comparison | Y | N | Ollama arm: loopback chat; stated Y (consent `Context.tsx:135`) | `Context.tsx:146` says it saves a private copy and weights stay fixed; deletion is not mentioned |

## Knowledge-base lab: Answer and check (`/knowledge` → stage 4; also `/knowledge/comparisons/:id`)
Reached: `Workspace` stage 3 (`KnowledgeScreen.tsx:197`) → `Answers` → `Reading` → `Probability`. Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Generated token | select (view) | `features/knowledge/Answers.tsx:161` | client only: which saved generation event's candidates are listed | 1 | saved events | P | – | – | – | – | – | view; inside "Recorded next-token probabilities" details |

## Knowledge-base lab: Saved evidence and work status (every `/knowledge` workspace page; `/knowledge/work/:id`)
Reached: `History` (`KnowledgeScreen.tsx:206`, a closed `<details>`); `EvidenceActions` under each stage panel (`KnowledgeScreen.tsx:181`, `:190`, `:203`) and on a failed saved page (`KnowledgeScreen.tsx:52`); `WorkStatus` (`KnowledgeScreen.tsx:172`) and `WorkPage` (`KnowledgeScreen.tsx:40`). Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Compare (search or attempt) | checkbox (view) | `features/knowledge/History.tsx:98` | client only: picks saved items for a side-by-side reading | off | 3 searches / 2 attempts (`History.tsx:86`) | Y | – | – | – | – | – | view; `History.tsx:150` |
| Question was held back before choosing search settings | checkbox | `features/knowledge/SearchComparison.tsx:81` | client only: relabels the evaluation table as held-back (`SearchComparison.tsx:101`) | off | – | P | N | – | – | P·g✓ | – | n16 |
| Relevance for passage | select | `features/knowledge/SearchComparison.tsx:87` | client only: author grade used to count supporting, related and unrelated passages in top-k (`SearchComparison.tsx:96-110`); not saved | Unknown | Unknown, Unrelated, Related, Supports the answer (`SearchComparison.tsx:13`) | P | – | – | Y | P·g✓ | – | n16 |

Notes:
- n16: `SearchComparison.tsx:79` (H8) says to choose a held-back question before tuning and to grade before revealing ranks. Nothing says the grades are lost when the comparison closes (beyond "stay in this comparison while it is open") or what the held-back box changes (only a table caption).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Export JSON | `features/knowledge/History.tsx:53` | public copy: POST `/{collection}/{id}/export` → `knowledge/routes.py:93` → `store.py:260`, then a browser download; private copy: opens the confirmation | P | – | No (a local download) | the script flagged it as a disclosure, but for a public copy it downloads at once |
| Review deletion | `features/knowledge/History.tsx:85` | GET `/api/deletions/knowledge-{snapshot,search,comparison}/{id}` → `deletion_evidence_kinds.py`, lists the cascade with sizes; opens the confirmation | Y | – | No | |
| Export private JSON | `features/knowledge/History.tsx:59` | as Export JSON with `confirm_private` (`store.py:262`) | Y | Y | No | `History.tsx:58` says anyone with the file can read it |
| Permanently delete listed copies | `features/knowledge/History.tsx:89` | POST `/api/deletions/{kind}/{id}` with the preview's token → `deletion_evidence_kinds.py` → `store.delete` with the previewed cascade | Y | Y | No | `ConfirmDeletion` says "permanent", lists dependants, says datasets and models stay |
| Reveal ranks and evaluate | `features/knowledge/SearchComparison.tsx:93` | client only: shows ranks and counts; the grading table is then hidden | P | N | No | there is no way back to blind grading short of reopening |
| Stop | `features/knowledge/Work.tsx:42` | DELETE `/work/{id}` → `knowledge/routes.py:77` → `service.py:306` `cancel` | P | N | No | `Work.tsx:47` says after the fact that nothing was saved |
| Reset 3D view | `features/knowledge/Projection.tsx:115` | client only: restores azimuth, elevation, zoom | Y | – | No | (stage 2 visual; listed here with the other client-only acts) |

## Shared: ModelPicker (inside stage 2, stage 3 and the changed-note lesson)
Reached: `features/knowledge/ModelPicker.tsx`, used at `Retrieval.tsx:76`, `Context.tsx:74`, `changedNote/PinModel.tsx:17`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Answer model run / Search encoder run | select | `features/knowledge/ModelPicker.tsx:55` | `run_id` of POST `/models/pin` → `knowledge/routes.py:149` | none | GPT runs (answer) or embedding runs (search) with saved steps (`ModelPicker.tsx:27`) | P | – | – | P | N·g✓ | – | n17 |
| … saved step | select | `features/knowledge/ModelPicker.tsx:62` | `step` of `/models/pin`; native reads the checkpoint manifest (`routes.py:159-164`), encoder `retrieval.py` `pin_encoder` | latest step when a run is chosen (`ModelPicker.tsx:57`) | steps saved in that run | P | N | P | P | N·g✓ | – | n17 |
| Private model consent | checkbox | `features/knowledge/ModelPicker.tsx:70` | `confirm_private` on `/models/pin` | off | shown for private training data or after a refusal | Y | P | – | – | – | – | |

Notes:
- n17: Labels and the Empty hint (`ModelPicker.tsx:51-53`) only. There is no explanation of what an earlier or later step changes (a less or more trained model), or why the latest step is preselected. The glossary has "Checkpoint" and "Snapshot"; neither term is shown here.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Pin answer model / Pin search encoder | `features/knowledge/ModelPicker.tsx:66` | POST `/models/pin` → `knowledge/routes.py:149`, reads and verifies the saved step, saves nothing | N | – | No | the label only; "pin" is not explained at the point of use |

## Change a note experiment (`/knowledge/changed-note`)
Reached: `KnowledgeScreen.tsx:25` → `ChangedNoteLesson` → `Experiment`, `EditionPanel`, `PinModel`, `Trial`, `Reopen`. Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Question for every arm | text | `features/knowledge/changedNote/ChangedNoteLesson.tsx:49` | `question` of each Trial's `/search` (`changedNote/Trial.tsx:84`) and prompt | "How many servers does Falcon have?" (`changedNote/evidence.ts:6`) | maxLength 2048; locked once a model is pinned | P | – | P | N | – | – | n18 |
| Edition source | select | `features/knowledge/changedNote/EditionPanel.tsx:68` | chooses an existing dataset, or none = import the lesson notes (`EditionPanel.tsx:42-53`) | Lesson notes | usable datasets | P | – | P | Y | – | – | text `EditionPanel.tsx:64-66` |
| Private dataset consent | checkbox | `features/knowledge/changedNote/EditionPanel.tsx:80` | `confirm_private` on preview and prepare (`EditionPanel.tsx:56`, `:91`) | off | private datasets only | Y | P | – | – | – | – | |
| Answer provider | select | `features/knowledge/changedNote/PinModel.tsx:15` | native → ModelPicker; ollama → connect and pin | Saved lab GPT | native, ollama | P | N | N | Y | P·g✓ | – | `PinModel.tsx:14` (H8) |
| ModelPicker (answer model) | wrapper | `features/knowledge/changedNote/PinModel.tsx:17` | as the shared rows | none | GPT runs | P | N | P | P | N·g✓ | – | shared ModelPicker rows |
| My prediction (optional) | text | `features/knowledge/changedNote/Trial.tsx:77` | client only: kept with the reading for the results table | empty | maxLength 240 | P | – | – | N | – | – | label and placeholder |
| Search and answer consent | checkbox | `features/knowledge/changedNote/Trial.tsx:79` | `confirm_private` on search, preview and compare (`changedNote/evidence.ts:33`) | off | required for every action | Y | P | – | – | – | – | text states saving and sending to local Ollama |
| Earlier attempt ID / Later attempt ID | text ×2 | `features/knowledge/changedNote/Readings.tsx:68`, `features/knowledge/changedNote/Readings.tsx:69` | client: loads two saved comparisons (`Readings.tsx:71`) | empty | 32 hex characters (`evidenceId`); maxLength 32 | P | – | – | N | – | – | n19 |

Notes:
- n18: `ChangedNoteLesson.tsx:35` and `:53` (H8) say the arms use word search, up to two matches, temperature 0, seed 0 and eight new tokens. These are fixed (`changedNote/evidence.ts:7-9`) and there is no control for them. Their reasons are not stated.
- n19: `Readings.tsx:66` says to copy complete attempt IDs. The format and length are not stated, and the button only stays disabled.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Start a new comparison | `features/knowledge/changedNote/ChangedNoteLesson.tsx:48` | client: remounts `Experiment` (`ChangedNoteLesson.tsx:15`), dropping the draft and predictions | P | N | No | `ChangedNoteLesson.tsx:46` says saved records live in Knowledge history |
| Import lesson notes and preview / Preview imported edition | `features/knowledge/changedNote/EditionPanel.tsx:82` | creates a saved dataset (`createDataset`, `EditionPanel.tsx:44`), then POST `/preview` | P | N | No | creating a lasting dataset is not stated |
| Publish … | `features/knowledge/changedNote/EditionPanel.tsx:90` | POST `/prepare` → `service.py:174`, saves a snapshot | P | P | No | `EditionPanel.tsx:100` says the last published copy stays available |
| Connect to local Ollama | `features/knowledge/changedNote/PinModel.tsx:20` | as `Context.tsx:84` | P | – | Yes, loopback Ollama; stated P (`PinModel.tsx:14` "installed local Ollama model") | |
| Pin {model} · {digest} | `features/knowledge/changedNote/PinModel.tsx:25` | client only: fixes the Ollama model for every arm | P | – | No (later generation goes to loopback Ollama) | |
| Search the old snapshot / Search this snapshot | `features/knowledge/changedNote/Trial.tsx:83` | POST `/search` bm25, top_k 2 (`Trial.tsx:84`) → `retrieval.py:80`; saves a receipt | P | N | No | `Trial.tsx:76` |
| Preview the two model inputs / Preview a separate model-only input | `features/knowledge/changedNote/Trial.tsx:92` | POST `/prompt` → `workflow.py` `prompt_preview` | P | – | Ollama: loopback describe; stated Y (consent `Trial.tsx:81`) | |
| Generate both replies / Generate a separate model-only answer | `features/knowledge/changedNote/Trial.tsx:100` | POST `/compare` → `native.py:148` or Ollama; saves a comparison | P | N | Ollama loopback; stated Y | |

## Try RAG patterns (`/knowledge/practice`, `/knowledge/practice/saved/:id`)
Reached: `KnowledgeScreen.tsx:26-27` → `PracticeScreen` → `PracticeHome` / `SavedPractice` → `Reading`, `AnswerReading`, `RankMovement`. Confirmed from source.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Practice question | select | `features/knowledge/practice/PracticeScreen.tsx:108` | `case_id` of POST practice search → `knowledge/practice_routes.py:124` `search_case` | "follow-up" (`PracticeScreen.tsx:82`) | the authored cases from the server | P | – | N | Y | – | – | intro `PracticeScreen.tsx:101` |
| Words used for search | radio (view) | `features/knowledge/practice/PracticeScreen.tsx:207` | client only: switches between saved rank lists for the original and resolved question | the side shown first | 2 | P | – | – | – | P·g✓ | – | view; legend only; "query rewriting" is not named |
| Passages given to Qwen | select (view) | `features/knowledge/practice/PracticeScreen.tsx:285` | client only: which saved answer arm is read | first arm | saved arms | Y | – | – | – | P·g✓ | – | view; `PracticeScreen.tsx:283`, `:290` name fused and reranked passages |

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Find passages (practice) | `features/knowledge/practice/PracticeScreen.tsx:123` | POST practice search → `knowledge/practice_routes.py:124` (local MiniLM, word and vector ranks), saved `practice_routes.py:133` | Y | N | No | `PracticeScreen.tsx:124` "Saves actual word, vector and reordered ranks" |
| Review model inputs | `features/knowledge/practice/PracticeScreen.tsx:126` | POST practice preview → `practice_routes.py:138` `answer_preview` with the Ollama provider | Y | – | Yes, loopback Ollama (Qwen); stated P (`PracticeScreen.tsx:122` "reviewed local Qwen model") | |
| Compare local answers | `features/knowledge/practice/PracticeScreen.tsx:131` | POST practice answer → `practice_routes.py:150` `answer_trial` via Ollama, then saved | P | N | Yes, loopback Ollama; stated P | saving is not stated at the button |

### Excluded
Navigation, tabs, disclosures, paging, selection to view: 52 rows. They are `features/knowledge/KnowledgeScreen.tsx:160` (stage), `features/knowledge/KnowledgeScreen.tsx:179`, `features/knowledge/KnowledgeScreen.tsx:201`, `features/knowledge/Teaching.tsx:57` (detail level, view only), `features/knowledge/Retrieval.tsx:90`, `features/knowledge/Answers.tsx:24`, `features/knowledge/Answers.tsx:31`, `features/knowledge/Answers.tsx:95`, `features/knowledge/Answers.tsx:106`, `features/knowledge/Answers.tsx:110`, `features/knowledge/Answers.tsx:120`, `features/knowledge/Answers.tsx:240`, `features/knowledge/PromptEvidence.tsx:43`, `features/knowledge/PromptEvidence.tsx:113`, `features/knowledge/PromptEvidence.tsx:135`, `features/knowledge/PromptEvidence.tsx:226`, `features/knowledge/PromptEvidence.tsx:234`, `features/knowledge/PromptEvidence.tsx:236`, `features/knowledge/RetrievalEvidence.tsx:84`, `features/knowledge/RetrievalEvidence.tsx:108`, `features/knowledge/RetrievalEvidence.tsx:183`, `features/knowledge/RetrievalEvidence.tsx:198`, `features/knowledge/RetrievalEvidence.tsx:200`, `features/knowledge/SearchComparison.tsx:112`, `features/knowledge/SearchComparison.tsx:135`, `features/knowledge/SearchComparison.tsx:137`, `features/knowledge/Projection.tsx:50`, `features/knowledge/Projection.tsx:103`, `features/knowledge/Projection.tsx:104`, `features/knowledge/Projection.tsx:135` (map point, role=button), `features/knowledge/Projection.tsx:173`, `features/knowledge/Projection.tsx:187`, `features/knowledge/Projection.tsx:189`, `features/knowledge/MiniLMEvidence.tsx:10`, `features/knowledge/MiniLMEvidence.tsx:12`, `features/knowledge/MiniLMEvidence.tsx:76`, `features/knowledge/Preparation.tsx:153`, `features/knowledge/History.tsx:60` (cancel), `features/knowledge/History.tsx:74` (cancel), `features/knowledge/History.tsx:119`, `features/knowledge/History.tsx:122`, `features/knowledge/History.tsx:157` (opens a comparison of saved copies), `features/knowledge/History.tsx:158`, `features/knowledge/History.tsx:164`, `features/knowledge/History.tsx:166`, `features/knowledge/changedNote/ChangedNoteLesson.tsx:59` (reveals next lesson step), `features/knowledge/changedNote/ChangedNoteLesson.tsx:64` (reveals next lesson step), `features/knowledge/changedNote/Readings.tsx:70` (reads saved attempts), `features/knowledge/changedNote/Trial.tsx:111` (advances lesson), `features/knowledge/practice/PracticeScreen.tsx:102` (opens recorded example, GET only), `features/knowledge/practice/PracticeScreen.tsx:303`, `features/knowledge/practice/RankMovement.tsx:54`.
Not a control: 0 rows. The 3 ModelPicker wrapper uses are rows in their screens; the 4 inner ModelPicker rows are counted once under Shared.

## Tally for slice g8-knowledge
- Controls (settings rows, not view): 36 (the two attempt-ID fields count as 2; the 3 ModelPicker wrapper uses count as rows in their screens). **Fully explained: 0.** Partly: 36. None (a–e all N): 0. The nearest are the consent checkboxes (a = Y, b = P) and chunk size (a and e = Y). Temperature, top-k and seed have only e = Y, because their labels are the real-world terms.
- Per screen (settings + view): stage 1 Prepare 4 + 2 view; stage 2 Find passages 6 + 7 view; stage 3 Build input 11; stage 4 Answer 0 + 1 view; Saved evidence 2 + 1 view; shared ModelPicker 3; `/knowledge/changed-note` 9; `/knowledge/practice` 1 + 2 view. None fully explained on any screen. View selectors in total: 13.
- Buttons that act: 27. Stating what they do: Y 9, P 17, N 1 (Pin). Of the 14 with a lasting effect, undo is stated Y for 2 (private export, permanent delete), P for 1 (Publish) and N for 11. Connecting out: 8, all to Ollama on loopback (`server/modellab/knowledge/ollama_transport.py:29`). Stated: Y 4, P 3, N 1 (stage 3 Preview model input).
- Excluded: 52; not a control: 0; unclassified: none.
- Gaps worth priority:
  - Stage 3 generation settings (new token budget, context policy, configured context, temperature, top-k, seed) have no a, b, c or d text. Sampling sits in a closed details element as a separate copy of `GenerationSettings` with different limits.
  - Stage 1 chunk size and overlap give no effect of going up or down (ranking granularity, prompt length, the 512-chunk cap) and no reason for 600/80. Ranges are in attributes only.
  - Stage 2 top passages: no range text, no cost, no default reason. The glossary "Top-k" covers sampling only, so retrieval top-k needs an entry. Context policy also needs a glossary term (context truncation). MiniLM has no glossary entry.
  - No `ContextHelp` or `ControlAdvice` anywhere in this feature; every explanation is free prose (H8) with no `aria-describedby` link except the short-passage preset.
  - Lasting buttons (Save snapshot, Find passages, Generate, Import lesson notes, Stop) do not say that the result can be deleted under Saved evidence, or that it cannot be resumed.
- Help patterns seen: H8 inline prose about 25 instances (for example `Preparation.tsx:43`, `:68`, `:69`, `:81`; `Retrieval.tsx:22`, `:73`, `:75`, `:84`; `Context.tsx:66`, `:73`, `:83`, `:103`, `:140`, `:146`; `RetrievalEvidence.tsx:96`, `:167`; `SearchComparison.tsx:79`; `History.tsx:58`, `:63-64`, `:150`; `ChangedNoteLesson.tsx:35`, `:53`; `PinModel.tsx:14`; `Trial.tsx:76`; `PracticeScreen.tsx:124`, `:127`). H3-style `aria-describedby` 1 (`Preparation.tsx:60` → `:69`, a `section__note`, not `field__help`). H6 VisualReading 2 (`Projection.tsx:95`, `RetrievalEvidence.tsx`). A screen-level stage reading (`Teaching.tsx:46-61`, the stage purpose and flow; a local H5-like pattern, not ExplainPanel). H1, H2, H4, H5 and H7: none.


<!-- group: g9-embeddings -->
Paths: web paths are relative to `web/src/`; server paths are relative to `server/` (so `modellab/...`). Nothing here was seen rendered; every row is from the source and the router (`app/routes.tsx`: `embeddings/inspect` → `ScratchScreen.EncoderInspect`, `embeddings/evaluate` → `EncoderEvaluate`, `embeddings/:bundleId?` → `CorpusScreen`). No control in this group connects out of the machine: every call goes to the lab's own `/api/...` routes, and the MiniLM, ONNX and development children are local processes.

## Embeddings, prepare (`/embeddings` → Catalogue)
Reached: `CorpusScreen.tsx:17` renders `Catalogue` when there is no `bundleId`. The source buttons, folder, size and comparison fields sit inside the "Prepare or import your own corpus" `<details>` (`Catalogue.tsx:103`), opened by "Use my own documents".

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Preparation source (local folder / Outpost documentation / Import JSONL) | segmented buttons, aria-pressed | `features/embeddings/Catalogue.tsx:110` | client only: picks which form is drawn (`Catalogue.tsx:115-117`), which fixes `kind` sent to `modellab/embeddings/routes.py:139`/`:146`/`:151` | none chosen (`Catalogue.tsx:38`), unless returning from a saved version | three fixed choices | Y | – | N | Y | N·g✗ | – | n1 |
| Folder on the lab machine | text | `features/embeddings/Catalogue.tsx:186` | `root` in POST preview/prepare; `modellab/embeddings/routes.py:68` checks it, `modellab/embeddings/store.py:324` reads the folder | empty (`Catalogue.tsx:158`) | non-empty (client `Catalogue.tsx:165`); at most 4,096 UTF-8 bytes and readable (`routes.py:68`) | Y | – | – | P | P·g✓ | – | n2 |
| Maximum passage size | select | `features/embeddings/Catalogue.tsx:200` | `max_chunk_bytes`: the byte budget for packing paragraphs into one passage, `modellab/embeddings/corpus.py:539`, long paragraphs cut at a word boundary `corpus.py:545` | 768 (`Catalogue.tsx:159`; server `routes.py:71`, `corpus.py:127`) | 512, 768, 1024, 1536 only (`corpus.py:18`; client `Catalogue.tsx:201`) | P | N | N | P | N·g✓ | P | n3 |
| Compare with a saved version | select | `features/embeddings/Catalogue.tsx:205` | `previous_bundle_id`, used only by preview: `routes.py:141` loads it, `modellab/embeddings/views.py:91` counts retained, new, removed passages and invalidated judgements; save ignores it (`routes.py:103`) | "No comparison", or the version you came from (`Catalogue.tsx:160`) | saved bundle IDs; server pattern `corpus.py:109` | P | – | N | Y | N·g✗ | – | n4 |
| JSONL file | file | `features/embeddings/Catalogue.tsx:309` | POST `import-jsonl`, `routes.py:151` → `store.import_jsonl`; saves a new bundle | none | non-empty, at most 8 MiB (client `features/embeddings/api.ts:146`, `Catalogue.tsx:312-313`; server `corpus.py:25`, `routes.py:44`) | Y | – | – | Y | Y·g✓ | – | n5 |

Notes:
- n1: H8 paragraph `Catalogue.tsx:114` says what each source does ("Preparation copies the selected text into lab storage"). Nothing says why no source is preselected. No real-world name (document ingestion source).
- n2: H8 `Catalogue.tsx:183-184` explains the folder layout (`train/<family>/` and so on) and file types. The 4,096-byte path limit is not stated. "Corpus" appears in the heading; the glossary has *corpus*.
- n3: Only H8 `Catalogue.tsx:197` "Changing the maximum size can change what text appears together in a passage." Missing: larger passages mean fewer, longer passages that mix more text; the scratch encoder reads only 64 tokens (`modellab/model/encoder.py:23`, `CONTEXT = 64`), so longer passages lose more text (counted as omitted tokens); why 768 is the default; what happens at 512 and 1536. The real name, chunk size, is not shown; the glossary has *chunk* and *chunking*. f is P because the preview (`Catalogue.tsx:243`) shows the measured passage count for the chosen size after you preview.
- n4: The label alone hints at it. The comparison only appears after preview (`Catalogue.tsx:245-252`). No text says the choice does not change what is saved.
- n5: Fully explained by the a–f rule: `Catalogue.tsx:306` states the format, the 8 MiB limit and that a label-only import makes a new private version. b and c do not apply to a file choice.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Open the field-station example | `features/embeddings/Catalogue.tsx:84` | POST `authored`, `modellab/embeddings/routes.py:134` → `store.publish` `modellab/embeddings/store.py:273`: saves the authored bundle, then opens it | Y (`Catalogue.tsx:98`) | N | No / N | No delete exists for a saved corpus in this UI |
| Preview chunks | `features/embeddings/Catalogue.tsx:214` | POST `preview`, `routes.py:139`: reads sources, saves nothing | Y (`Catalogue.tsx:197`) | – | No / P (`Catalogue.tsx:190` "reads the lab's staged copy") | |
| Save corpus | `features/embeddings/Catalogue.tsx:225` | POST `prepare`, `routes.py:146` → `store.prepare(... expected_corpus_id)` `store.py:324`: writes a new bundle | P (`Catalogue.tsx:114`) | N | No / N | |
| Import selected file | `features/embeddings/Catalogue.tsx:315` | POST `import-jsonl`, `routes.py:151`: saves a new bundle | Y (`Catalogue.tsx:306`) | N | No / N | |
| Cancel upload | `features/embeddings/Catalogue.tsx:318` | aborts the browser request (`useCorpusAction` abortable, `Catalogue.tsx:291`); the server may still save | P (only said after pressing, `Catalogue.tsx:325`) | – | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 3 rows: `features/embeddings/Catalogue.tsx:88` (disclosure, aria-expanded), `features/embeddings/Catalogue.tsx:141` (load more corpora, paging), `features/embeddings/Catalogue.tsx:326` (refresh catalogue: re-reads the list, changes nothing).

## Embeddings, saved corpus (`/embeddings/:bundleId` → BundleView)
Reached: `CorpusScreen.tsx:17` → `Bundle.tsx:26` → `BundleView`. "Sources and passages" and "Questions and grades" are toggled by `Bundle.tsx:117-118`. The private-export consent appears only for a private bundle after "Export JSONL".

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Exact ID or passage ID | text | `features/embeddings/Bundle.tsx:80` | POST `exact-lookup`, `modellab/embeddings/routes.py:202` → `exact_matches` `modellab/embeddings/corpus.py:726`: whole exact code or `pas_` ID only | empty (`Bundle.tsx:42`) | at most 128 UTF-8 bytes (client `Bundle.tsx:47`, server `routes.py:93`); other text returns no match (`corpus.py:729`) | Y | – | – | P | N·g✗ | – | n6 |
| Private export consent | checkbox | `features/embeddings/Bundle.tsx:195` | gates `confirm_private: true` (`Bundle.tsx:201`); server refuses a private export without it, `modellab/embeddings/store.py:303` | unchecked (`Bundle.tsx:155`) | on/off | Y | – | N | – | N·g✓ | – | n7 |
| Split (sources) | select (wrapper SplitSelect) | `features/embeddings/Passages.tsx:164` → `Passages.tsx:59` | `split` filter on GET passages, `routes.py:167` | All splits (`Passages.tsx:152`) | All, Train, Validation, Final (`features/embeddings/api.ts:4`) | P | – | P | Y | Y·g✓ | – | n8 |
| Source family | select | `features/embeddings/Passages.tsx:166` | client only: filters loaded rows by `family_id`, `Passages.tsx:156-157`, `:213` | All families | families in the bundle | P | – | P | Y | Y·g✓ | – | n8 |
| Source file | select | `features/embeddings/Passages.tsx:172` | `source_id` filter on GET passages, `routes.py:168` | All source files | sources in the bundle | P | – | P | Y | N·g✗ | – | n8 |
| Split (grades) | select (wrapper SplitSelect) | `features/embeddings/Grades.tsx:51` → `Passages.tsx:59` | `split` filter on GET queries, `routes.py:188` | All splits (`Grades.tsx:30`) | All, Train, Validation, Final | P | – | P | Y | Y·g✓ | – | n9 |
| Saved question | select | `features/embeddings/Grades.tsx:53` | opens one question: GET `queries/{id}`, `routes.py:193` | none, or the linked question (`Grades.tsx:31`) | questions loaded so far (12 a page, `api.ts:157`) | P | – | – | Y | Y·g✓ | – | n9 |

Notes:
- n6: H8 `Bundle.tsx:70-71` explains the purpose. The 128-byte limit appears only after it is exceeded (`Bundle.tsx:88`, linked by aria-describedby, H3). "Whole codes and passage IDs only" appears only after an empty result (`Bundle.tsx:93`). The real names (exact match, keyword lookup) are not shown; the glossary has no entry.
- n7: The label states what the file holds. H4 ContextHelp `Bundle.tsx:188` explains the export. Nothing says why consent starts unchecked; the reason is a server rule (`store.py:303`). The glossary has *private dataset*.
- n8: H8 `Bundle.tsx:161` "Why split the sources?" and the split purposes in the chart (`Passages.tsx:8`, H6-style figure) explain splits and families. These are view filters: b does not apply, and "All" as the default is visible but not explained.
- n9: H8 `Grades.tsx:42-43` defines a query and a relevance grade. Eligibility for training is explained under the chosen question (`Grades.tsx:125-126`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Look up | `features/embeddings/Bundle.tsx:84` | POST `exact-lookup`, `routes.py:202`; reads only | Y (`Bundle.tsx:70`) | – | No / N | |
| Export JSONL | `features/embeddings/Bundle.tsx:179` | public bundle: POST `export`, `routes.py:208` → `store.py:301`, then a browser download (`features/embeddings/api.ts:171`); private bundle: opens the consent step | Y (`Bundle.tsx:187`, ContextHelp `:188`) | – | No / N | When the lab is used from another machine, the download leaves the lab machine for the browser's machine. This is not stated. |
| Download private JSONL | `features/embeddings/Bundle.tsx:200` | the same export with `confirm_private: true` | Y (`Bundle.tsx:197`) | – | No / N | the same note |

### Excluded
Navigation, tabs, disclosures, paging: 11 rows: `features/embeddings/Bundle.tsx:75` (example code buttons: fill the lookup field, start nothing), `features/embeddings/Bundle.tsx:117`, `features/embeddings/Bundle.tsx:118` (view switch, aria-pressed), `features/embeddings/Bundle.tsx:202` (Cancel: closes the consent step), `features/embeddings/Grades.tsx:63` (load more questions), `features/embeddings/Grades.tsx:120`, `features/embeddings/Grades.tsx:121` (put text in the exact lookup field, start nothing), `features/embeddings/Grades.tsx:145` (select a passage to view), `features/embeddings/Grades.tsx:157` (show more grades, paging), `features/embeddings/Passages.tsx:77` (select a passage card to view), `features/embeddings/Passages.tsx:221` (load more passages).
Not a control: 1 row: `features/embeddings/Passages.tsx:59` (the native select inside the SplitSelect wrapper; counted under `Passages.tsx:164` and `Grades.tsx:51`).

## Embeddings, inspect a scratch encoder (`/embeddings/inspect?run=<embedding run>&step=N`)
Reached: `app/routes.tsx` `embeddings/inspect` → `ScratchScreen.tsx:23` → `ScratchRun` (`:75`) → `EncoderStudy` (`:121`) → `EncoderReplay` (`EncoderStudy.tsx:111`, inside a closed `<details>` "Replay the next update"). It needs a finished encoder checkpoint, consent for a private corpus and a connected archive. The "Embedding model" select is shared with the evaluate screen and the MiniLM views.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Embedding model | select | `features/embeddings/ScratchScreen.tsx:58` | client: sets `?run=` or `?base=minilm` (`ScratchScreen.tsx:38`); picks whose checkpoints every later request reads | first encoder run with a checkpoint and an online archive, else the first encoder run (`ScratchScreen.tsx:33`) | runs of kind embedding or minilm (`features/embeddings/minilmApi.ts` `isEncoderRun`), plus Untouched MiniLM | P | – | N | Y | Y·g✓ | – | n10 |
| Saved update | select (wrapper StepSelect) | `features/embeddings/ScratchScreen.tsx:112` → `ScratchControls.tsx:11` | `step` sent to inspect and replay; `modellab/embeddings/scratch_inspect.py:147` `read_embedding_step` loads those weights | latest checkpoint (`ScratchScreen.tsx:95`) | the run's checkpoints; server 0–120 (`scratch_inspect.py:20`, `modellab/training/embedding.py:35`) | P | N | N | P | N·g✓ | – | n11 |
| Primary input kind | select (wrapper EncoderInputPicker) | `features/embeddings/EncoderStudy.tsx:73` → `ScratchControls.tsx:71` | chooses `input.kind` (text, query or passage), `scratch_inspect.py:23-39`; the server reads the text with `_source` (`scratch_inspect.py:152`) | Saved question (`EncoderStudy.tsx:25`) | Saved question, Saved passage, Your text | P | – | N | Y | N·g✓ | – | n12 |
| Text to inspect | textarea | `features/embeddings/ScratchControls.tsx:84` (primary) | `input.text`, encoded by the saved character table (`scratch_inspect.py:153`) | empty | at most 1,024 UTF-8 bytes (client `EncoderStudy.tsx:19`, server `scratch_inspect.py:25`); beyond 64 tokens is omitted (`modellab/model/encoder.py:23`) | P | – | – | P | N·g✗ | – | n12 |
| Question to inspect | select (wrapper SavedQuestionPicker) | `features/embeddings/ScratchControls.tsx:87` → `ScratchControls.tsx:28` | `input.id` of a saved query, `scratch_inspect.py:29-31` | none | saved questions; Final only once the run is finished (`ScratchControls.tsx:25`, server `_require_final_settled` `scratch_inspect.py:148`) | P | – | – | P | Y·g✓ | – | n12 |
| Passage to inspect | select | `features/embeddings/ScratchControls.tsx:51` | `input.id` of a saved passage, `scratch_inspect.py:34-36` | none | saved passages, 20 a page (`routes.py:166`) | P | – | – | Y | Y·g✓ | – | n12 |
| Comparison input kind | select (wrapper EncoderInputPicker) | `features/embeddings/EncoderStudy.tsx:75` → `ScratchControls.tsx:71` | optional `against`; when set, the server encodes it and compares vectors, `scratch_inspect.py:168-174` → `compare_vectors` `modellab/model/encoder.py:382` | No comparison (`EncoderStudy.tsx:26`) | No comparison, Saved question, Saved passage, Your text | P | – | N | Y | N·g✓ | – | n12 |
| Comparison text, question, passage | textarea / selects | `features/embeddings/EncoderStudy.tsx:75` → `ScratchControls.tsx:84`, `:87`, `:51` | as for the primary input, used as `against` | empty / none | the same as the primary input | P | – | – | P | N·g✓ | – | n12 |
| Attention head | select | `features/embeddings/EncoderStudy.tsx:80` | `head` → `encode_rows(..., head=)` traces that head's attention, `scratch_inspect.py:164`, `modellab/model/encoder.py:325` | Head 0 (index 0, `EncoderStudy.tsx:27`; shown from 0 since 6 December 2026) | 2 heads: client options `:81`, server `lt=HEADS` `scratch_inspect.py:46`, `HEADS = 2` `encoder.py:25` | P | – | N | Y | Y·g✓ | – | n13 |
| Vector coordinate | select | `features/embeddings/EncoderStudy.tsx:85` | `coordinate`: which of the 32 vector values the trace and the similarity contribution read, `scratch_inspect.py:118-120`, `:173` | 0 (`EncoderStudy.tsx:28`) | 0–31: client `EncoderStudy.tsx:20`, server `lt=WIDTH` `scratch_inspect.py:48`, `WIDTH = 32` `encoder.py:24` | P | – | N | Y | Y·g✓ | – | n13 |
| Compare with padding up to 64 tokens | checkbox | `features/embeddings/EncoderStudy.tsx:90` | `pad_to: 64` → `measure_padding` runs the text alone and right-padded and reports the largest coordinate difference, `scratch_inspect.py:156-163`, `modellab/model/encoder.py:344` | off (`EncoderStudy.tsx:29`) | on sends 64 only; server accepts 1–64 (`scratch_inspect.py:49`) | P | N | N | P | P·g✓ | P | n14 |
| Replay a second copy at another temperature | checkbox | `features/embeddings/EncoderReplay.tsx:44` | adds `alternate_temperature`; the server replays a second update at that temperature, `scratch_inspect.py:196` → `modellab/training/embedding.py:646-648` | off (`EncoderReplay.tsx:15`) | on/off | P | N | N | – | P·g✓ | P | n15 |
| Alternate temperature | text (decimal) | `features/embeddings/EncoderReplay.tsx:47` | divides the cosine scores before the softmax in the contrastive loss, `modellab/training/embedding_math.py:29`, via `modellab/training/embedding.py:591` | 0.4 (`EncoderReplay.tsx:16`); the run's own default is 0.2 (`modellab/training/embedding.py:29`) | 0.05–1: client `EncoderReplay.tsx:19-20`, server `scratch_inspect.py:21`, `modellab/training/embedding.py:216` | N | N | N | P | P·g✓ | P | n15 |
| Replay score row | select | `features/embeddings/EncoderReplay.tsx:86` | client only: shows the saved-settings or alternate trace (`EncoderReplay.tsx:68`) | Saved settings | the two arms | P | – | P | Y | N·g✗ | – | n16 |
| Training question in this batch | select | `features/embeddings/EncoderReplay.tsx:91` | client only: which row of the replayed batch's probabilities to show (`EncoderReplay.tsx:73`) | the first row with more than one known answer (`EncoderReplay.tsx:64-65`) | the batch's query IDs | P | – | N | Y | N·g✓ | – | n16 |

Notes:
- n10: The page lede (`ScratchScreen.tsx:44`) says what inspecting does; it is not tied to the select. Nothing says why the first available run is chosen.
- n11: The option labels say "Update 0 · starting weights" (`ScratchControls.tsx:14`). Nothing says what an earlier or later update shows, or why the latest is the default. The glossary has *checkpoint*.
- n12: The LearningFlow `EncoderStudy.tsx:62-67` shows how the encoder reads one text (H8-style diagram). There is no point-of-use text for the input kind or the comparison. The 1,024-byte limit shows only when exceeded (`EncoderStudy.tsx:92-93`). Nothing says that text beyond 64 tokens is dropped before encoding. Final questions are missing from the list until the run finishes, without a reason given at the select.
- n13: Only the LearningFlow names "One layer, two attention heads" and "A vector with 32 coordinates" (`EncoderStudy.tsx:64`, `:66`). These choose what to read, so b does not apply. The defaults are unexplained.
- n14: Only the label. Nothing says why padding should leave the vector unchanged (the mask), that it costs a second forward pass, or the tolerance. The measured difference appears only in the result. The glossary has *padding*.
- n15: H8 `EncoderReplay.tsx:42-43` explains replay ("uses a copy of the saved weights"), not temperature. The 0.05–1 range appears only when invalid (`EncoderReplay.tsx:49`). Nothing says why 0.4 or that the run trained at 0.2. The glossary *temperature* entry covers encoder training. The measured loss at both temperatures appears after the replay (f P).
- n16: Result-view selectors; the surrounding text (`EncoderReplay.tsx:96`) explains the row.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Inspect saved weights | `features/embeddings/EncoderStudy.tsx:94` | POST `/api/runs/{id}/embedding/inspect`, `modellab/embeddings/scratch_routes.py:56` → `inspect_saved`; reads a checkpoint, changes nothing | Y (`EncoderStudy.tsx:61` "without changing the weights") | – | No / N | |
| Replay saved update | `features/embeddings/EncoderReplay.tsx:52` | POST `next-update`, `scratch_routes.py:61` → `replay_saved` `scratch_inspect.py:185`; replays on copies | Y (`EncoderReplay.tsx:42`; afterwards `:80` "The saved run did not advance") | – | No / N | |

### Excluded
Navigation, tabs, disclosures, paging: 5 rows: `features/embeddings/EncoderReplay.tsx:121`, `features/embeddings/EncoderReplay.tsx:122`, `features/embeddings/EncoderReplay.tsx:123` (passage slice paging: buttons and select), `features/embeddings/ScratchControls.tsx:37` (load more questions), `features/embeddings/ScratchControls.tsx:60` (load more passages).
Not a control: 2 rows: `features/embeddings/ScratchControls.tsx:11` (native select inside StepSelect; counted under `ScratchScreen.tsx:112`, `EncoderRanks.tsx:70-71`, `MiniLMViews.tsx:77`), `features/embeddings/ScratchControls.tsx:28` (native select inside SavedQuestionPicker; counted under `ScratchControls.tsx:87` and `EncoderRanks.tsx:96`).

## Embeddings, evaluate (`/embeddings/evaluate?run=<embedding run>`)
Reached: `app/routes.tsx` `embeddings/evaluate` → `ScratchScreen.tsx:24` → `EncoderRanks` (`:119`) for a scratch run. `DevelopmentEvaluation` (`ScratchScreen.tsx:79`) is drawn on every evaluate view; its corpus and question controls need a saved or recorded report.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Earlier saved update | select (wrapper StepSelect) | `features/embeddings/EncoderRanks.tsx:70` | `earlier_step` → `evaluate_saved` reads those weights, `modellab/embeddings/scratch_inspect.py:232-240` | 0, the starting weights (`EncoderRanks.tsx:22`) | saved checkpoints; must be below the later step (client `EncoderRanks.tsx:30`, server `scratch_inspect.py:232`) | P | – | P | P | N·g✓ | – | n17 |
| Later saved update | select (wrapper StepSelect) | `features/embeddings/EncoderRanks.tsx:71` | `later_step`, `scratch_inspect.py:241` | the latest checkpoint with a recorded evaluation (`EncoderRanks.tsx:24-25`) | the same | P | – | P | P | N·g✓ | – | n17 |
| Question split | select | `features/embeddings/EncoderRanks.tsx:86` | client: filters the question list; server holds Final back until the run is settled, `scratch_inspect.py:237` | Train (`EncoderRanks.tsx:31`) | Train, Validation, Final (disabled until finished or stopped, `EncoderRanks.tsx:88`) | P | – | N | P | Y·g✓ | – | n18 |
| Show first results | select | `features/embeddings/EncoderRanks.tsx:91` | `top_k`: how many ranked passages each arm returns, `scratch_inspect.py:209` | 3 (`EncoderRanks.tsx:33`; server `scratch_inspect.py:63`) | 1–10 (client `:92`; server `scratch_inspect.py:63`) | P | N | N | Y | N·g✓ | – | n19 |
| Saved evaluation question | select (wrapper SavedQuestionPicker) | `features/embeddings/EncoderRanks.tsx:96` | `query_id`, `scratch_inspect.py:237` | none | questions in the chosen split | P | – | – | Y | Y·g✓ | – | n18 |
| Measured corpus | radio group | `features/embeddings/DevelopmentEvaluation.tsx:113` | client only: which collection of the saved report to show (`DevelopmentEvaluation.tsx:79`) | Outpost documentation passages (`DevelopmentEvaluation.tsx:76`) | Outpost, Authored, Outpost hybrid fixture | P | – | N | Y | N·g✓ | – | n20 |
| Development query | select | `features/embeddings/DevelopmentEvaluation.tsx:140` | GET `/api/embeddings/development/question`, `modellab/embeddings/development_routes.py:205` | the first question (`DevelopmentEvaluation.tsx:126`) | the report's questions | P | – | N | Y | N·g✗ | – | n20 |
| Show ranks for | select | `features/embeddings/DevelopmentEvaluation.tsx:143` | client only: which arm's ranking to show (`DevelopmentEvaluation.tsx:134`) | Untouched MiniLM PyTorch, or the shipped model for hybrid (`DevelopmentEvaluation.tsx:128`) | the report's arms | P | – | N | Y | N·g✗ | – | n20 |

Notes:
- n17: The LearningFlow `EncoderRanks.tsx:62-66` and H8 `:60` explain why two updates are compared. Problems are said as status lines (`:75-83`). Nothing says why 0 and the latest evaluated save are the defaults.
- n18: `EncoderRanks.tsx:95`, `:98` explain Final only after it is chosen. A disabled Final option gives no reason at the select.
- n19: Only the label. Nothing links 3 to the Success@3 measure that the observations use (`features/embeddings/EncoderMeasurements.tsx:10`), and nothing says what more results cost (more rows only; the server still scores every passage). The glossary has *top-k*.
- n20: These show saved measurements: the table `DevelopmentEvaluation.tsx:152-160` is the measured evidence; f is "–" because the control picks a report, it is not a setting with an effect. Arm names such as "quantised" have no glossary entry (*quantisation* is missing).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Compare saved ranks | `features/embeddings/EncoderRanks.tsx:99` | POST `evaluate`, `modellab/embeddings/scratch_routes.py:66` → `evaluate_saved` `scratch_inspect.py:229`; reads two checkpoints | Y (`EncoderRanks.tsx:60`, `:98`) | – | No / N | |
| Rerun the frozen comparison | `features/embeddings/DevelopmentEvaluation.tsx:97` | POST `rerun`, `modellab/embeddings/development_routes.py:223`: runs a local child (`session.run_command`, 360 s timeout), then replaces `latest.json` with the new report | Y (`DevelopmentEvaluation.tsx:98-99`) | N | No network call in the route; the child is local tools, and its isolation was not checked / N | |

### Excluded
Navigation, tabs, disclosures, paging: 3 rows: `features/embeddings/DevelopmentEvaluation.tsx:84` (open the recorded example: a read-only view switch), `features/embeddings/DevelopmentEvaluation.tsx:88` (back to the saved comparison: view switch), `features/embeddings/EncoderRanks.tsx:188` (read a passage: view selection).

## Embeddings, MiniLM (`/embeddings/inspect` or `/evaluate` with `?base=minilm` or `?run=<minilm run>`)
Reached: `ScratchScreen.tsx:68` → `MiniLMBase` (setup, and an inspection of the untouched weights on inspect) or `ScratchScreen.tsx:77` → `MiniLMRun` (`MiniLMViews.tsx:53`). On inspect with a saved step above 0: `TunedExport` and `MiniLMOnnx` (`MiniLMViews.tsx:84-85`). On evaluate: `MiniLMRank` (`:86`). Most of this needs the local MiniLM files and runtime (`MiniLMSetup.tsx:18`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Saved update (MiniLM) | select (wrapper StepSelect) | `features/embeddings/MiniLMViews.tsx:77` | step and `expected_revision` sent to inspect, evaluate and export; `modellab/embeddings/minilm_routes.py` `_selection` stages that checkpoint | latest saved step (`MiniLMViews.tsx:58`) | the run's full saves | P | N | N | P | N·g✓ | – | n21 |
| Text for MiniLM | textarea | `features/embeddings/MiniLMViews.tsx:112` | `text` staged for the local MiniLM worker, `minilm_routes.py:57-60`, `_stage_text` | "How do I prime the brine pump?" (`MiniLMViews.tsx:97`) | at most 50,000 characters (client `maxLength`, server `minilm_routes.py:60`); larger staged text refused with 413 | P | – | N | N | N·g✗ | – | n22 |
| Stretch | number | `features/embeddings/MiniLMViews.tsx:117` (defined `:27`) | `trace.stretch`: which 256-position window to trace, `minilm_routes.py:46`, forwarded `:52-54` | 0 (`MiniLMViews.tsx:25`) | 0–196 (client `:27`, `:101`; server `minilm_routes.py:46`) | Y | – | N | P | P·g✗ | – | n23 |
| Layer | number | `features/embeddings/MiniLMViews.tsx:117` (defined `:28`) | `trace.layer`, `minilm_routes.py:47` | 0 | 0–5 | Y | – | N | P | Y·g✓ | – | n23 |
| Attention head (MiniLM) | number | `features/embeddings/MiniLMViews.tsx:117` (defined `:29`) | `trace.head`, `minilm_routes.py:48` | 0 | 0–11 | Y | – | N | P | Y·g✓ | – | n23 |
| Token position | number | `features/embeddings/MiniLMViews.tsx:117` (defined `:30`) | `trace.position`, `minilm_routes.py:49` | 1 (`MiniLMViews.tsx:25`) | 0–255 | Y | – | N | P | Y·g✗ | – | n23 |
| Vector coordinate (MiniLM) | number | `features/embeddings/MiniLMViews.tsx:117` (defined `:31`) | `trace.coordinate`, `minilm_routes.py:50` | 0 | 0–383 | Y | – | N | P | Y·g✓ | – | n23 |
| Compare with starting weights at step zero | checkbox | `features/embeddings/MiniLMViews.tsx:214` | `compare_base` → stages the step-0 checkpoint and returns reference ranks, `minilm_routes.py:231-236` | on when step 0 exists and the step is above 0 (`MiniLMViews.tsx:204`) | on/off | P | N | N | – | N·g✓ | – | n24 |
| Measured question | select | `features/embeddings/MiniLMViews.tsx:217` | `query_id` for the next measure, `minilm_routes.py:79` | the question the last result returned | archived train and validation questions | P | – | N | Y | N·g✓ | – | n24 |
| Passage to read | select | `features/embeddings/MiniLMViews.tsx:290` | client only: which ranked passage's text to show (`MiniLMViews.tsx:285`) | the first ranked passage | the ranked rows with text | P | – | P | Y | N·g✓ | – | n24 |
| Quantised weight scale | select | `features/embeddings/MiniLMOnnx.tsx:63` | `per_channel` → `--per-channel` for the export tool, `modellab/embeddings/export_routes.py:34`, `:159` | One scale per output channel (`MiniLMOnnx.tsx:46`; server `export_routes.py:34`) | channel or matrix | P | N | N | Y | P·g✗ | N | n25 |

Notes:
- n21: As n11. Each step also shows its revision (`MiniLMViews.tsx:79`).
- n22: H8 `MiniLMViews.tsx:108`. The 50,000-character limit is not stated, and `maxLength` silently stops typing. Nothing says that text is split into stretches of 256 positions; that appears only in the result (`:146`).
- n23: H3: each field has a purpose line tied by `aria-describedby` (`MiniLMViews.tsx:117`, `:124`; text at `:26-31`). `:127` says the fields count from zero. The maxima exist only as `min`/`max` attributes and are not shown. The default position of 1 (the first token after `[CLS]`) is not explained. "Stretch" is the lab's word for a window of up to 256 positions and has no glossary entry, and nor does *token position*.
- n24: H8 `MiniLMViews.tsx:212-213` explains cosine, grades and Success@3. Nothing says the step-zero comparison stages a second checkpoint (extra time), or why it is on by default.
- n25: The LearningFlow `MiniLMOnnx.tsx:21` explains q8 storage. Nothing at the point of use says what per-channel and per-matrix trade off. The reason for the default is in `docs/embedding-training.md:556-560` (the tested per-matrix recipe missed the cosine floor and per-channel passed), which is a measurement not shown here (f N). The glossary has no *quantisation* or *ONNX*.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Verify local MiniLM | `features/embeddings/MiniLMSetup.tsx:25` | POST `/api/embeddings/minilm/verify`, `modellab/embeddings/minilm_routes.py:158` → `verify_local_setup` `modellab/embeddings/optional.py:408`; checks files, changes nothing | P (`MiniLMSetup.tsx:23`) | – | No / N | |
| Inspect MiniLM | `features/embeddings/MiniLMViews.tsx:128` | POST `inspect-base` or `steps/{n}/inspect`, `minilm_routes.py:185`, `:199`; local worker reads the weights | Y (`MiniLMViews.tsx:108`) | – | No / N | |
| Measure saved evaluation | `features/embeddings/MiniLMViews.tsx:223` | POST `steps/{n}/evaluate`, `minilm_routes.py:222`; reads the checkpoint(s) | P (`MiniLMViews.tsx:212-213` explain the measures, not the work) | – | No / N | |
| Save FP32 inference export | `features/embeddings/MiniLMViews.tsx:302` | POST `steps/{n}/export`, `minilm_routes.py:391` → writes files under `minilm-exports` in the lab data folder | N (the folder appears only after saving, `:305`) | N | No / N | |
| Check saved export in the worker | `features/embeddings/MiniLMOnnx.tsx:71` | POST `onnx/runs/{id}/steps/{n}/compare` (`reuse_only: false`), `modellab/embeddings/export_routes.py:171`: writes the graphs and runs the worker under `sandbox-exec` (`export_routes.py:25`, `:149-159`), then saves the comparison | Y (`MiniLMOnnx.tsx:54`) | N | No / Y ("private offline copy", `MiniLMOnnx.tsx:54`) | |
| Open saved comparison | `features/embeddings/MiniLMOnnx.tsx:73` | the same route with `reuse_only: true`: checks and opens an existing comparison, `export_routes.py:189-193` | P | – | No / N | |

### Excluded
None in this section.

## Tally for slice g9-embeddings
- Controls (settings rows): 48; fully explained: 1 (JSONL file, `Catalogue.tsx:309`); partly: 47; none (a–e all N): 0.
- Per screen: `/embeddings` 5 rows, 1 fully explained; `/embeddings/:bundleId` 7, 0; `/embeddings/inspect` (scratch) 17, 0; `/embeddings/evaluate` 8, 0; MiniLM views on inspect and evaluate 11, 0. Weakest: Alternate temperature (a N, b N, c N), Maximum passage size (b N, c N), the padding check and the quantised weight scale (b N, c N).
- Buttons that act: 18. 12 state what they will do (Y), 5 partly and 1 not (Save FP32 inference export). 6 make a lasting change (field-station example, Save corpus, Import, Rerun, Save FP32 export, Check saved export); none states whether it can be undone. None connects out of the machine; only the ONNX worker check says it runs offline.
- Excluded: 22 navigation, disclosure, paging or view-selection buttons; not a control: 3 (wrapper natives); unclassified: none.
- Gaps worth priority:
  - Maximum passage size (dataset building): no up or down effect, no reason for 768, no mention that the scratch encoder reads only 64 tokens, and the real name (chunk size) is missing.
  - Alternate temperature (training replay): nothing says what temperature does, the range shows only when invalid, and nothing says that 0.4 differs from the run's 0.2.
  - No default is justified anywhere in the group: c is N or P on every row.
  - Limits appear only after they are broken (exact lookup 128 bytes, text 1,024 bytes); MiniLM limits are silent (50,000 characters, the trace maxima).
  - Missing glossary entries: chunk size or maximum passage size (only *chunk* and *chunking* exist), exact lookup, quantisation and ONNX, stretch, token position.
  - Lasting actions never say whether they can be undone, and there is no delete for a saved corpus or an export.
- Help patterns seen: H8 inline paragraphs (most: `Catalogue.tsx:114`, `:183`, `:197`, `:306`; `Bundle.tsx:70-71`, `:161`; `Grades.tsx:42-43`; `EncoderStudy.tsx:61`; `EncoderRanks.tsx:60`; `EncoderReplay.tsx:42`; `MiniLMViews.tsx:108`, `:212-213`; `MiniLMOnnx.tsx:54`; `DevelopmentEvaluation.tsx:82`, `:98-99`). H3 aria-describedby: 2 (`MiniLMViews.tsx:117`/`:124` purpose lines; `Bundle.tsx:80`/`:88`, only on overflow). H4 ContextHelp: 1 (`Bundle.tsx:188`). LearningFlow diagrams beside forms (new pattern "H9 LearningFlow", `components/LearningFlow.tsx`): `Catalogue.tsx:146`, `EncoderStudy.tsx:62`, `EncoderRanks.tsx:62`, `MiniLMViews.tsx:109`, `MiniLMOnnx.tsx:61`. H6 VisualReading: `MiniLMViews.tsx:151` (a visual, not a control). H1, H2 and H7: none.


<!-- group: g7-microscope -->
Paths below are relative to `web/src/` (client) or `server/modellab/` (server). Microscope views are chosen with `?view=` (`features/microscope/paths.ts:5`), the run, save and comparison with `?run=`, `?step=`, `?compare=` (`paths.ts:35-45`). A recorded reply from Chat opens `RecordedMicroscope` when the address has `?reply=` (`features/microscope/MicroscopeScreen.tsx:664`). All microscope requests go to the lab's own server; none connects out of the machine. "Selection" rows (pick a run, a save, a split, a tensor) have no up/down trade-off, so their b is `–`; for client-side search boxes b–e are `–` and counted as satisfied. Other agents were editing this folder while it was read; lines are as of 5 December 2026.

## Model microscope: choose saved weights (`/microscope`, all views)
Reached: `app/routes.tsx` path `microscope` → `MicroscopeScreen` → `SavedMicroscope` → `ChooseModel` (`MicroscopeScreen.tsx:71`); playback bar in `VerifiedWorkspace` (`MicroscopeScreen.tsx:515`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Training run | select | `features/microscope/MicroscopeScreen.tsx:85` | sets `?run=`; server opens that run's saved model state, `inspect/model_state_routes.py:53` | none ("Choose a training run") | runs on disk; GPT only for lessons (`MicroscopeScreen.tsx:145`); id `^[a-f0-9]{12}$` (`paths.ts:37`) | P | – | N | P | N·g✓ | – | m1 |
| Saved step | select | `features/microscope/MicroscopeScreen.tsx:98` | sets `?step=`; server verifies and reads that checkpoint or snapshot, `inspect/model_state_routes.py:53` | latest save (`MicroscopeScreen.tsx:686`) | the run's saved steps only; unknown step shows "Requested step unavailable" (`:155`) | P | – | N | P | N·g✓ | – | m2 |
| Compare with | select | `features/microscope/MicroscopeScreen.tsx:106` | sets `?compare=`; views send a second source (e.g. tensor window `comparison`, `inspect/model_tensor_routes.py:52`) | No comparison | other saved steps of the same run | N | – | P | P | N·g✓ | – | m3 |
| Compare with (recorded reply) | select | `features/microscope/RecordedMicroscope.tsx:111` | sets `compare` beside the fixed recorded save A | No comparison | other saved steps of the original run | Y | – | P | P | N·g✓ | – | m4 |
| Saved step timeline | range | `features/microscope/timeline/SavedPlayback.tsx:41` | client: moves the selected save (`onStep`), which re-reads the open view for that step | current save | 0 to number of saves − 1 | P | – | N | P | N·g✓ | – | m5 |

Notes:
- m1: Only the empty state explains a saved step (`MicroscopeScreen.tsx:122-123`); nothing says why the lessons need a GPT run until a non-GPT run is chosen (`:146`). Glossary has "run".
- m2: Step 0 vs later is explained after opening (`features/microscope/SavedState.tsx:36-37`); the difference between a checkpoint and a snapshot is in the playback details (`SavedPlayback.tsx:50-55`), not by the select. Not said that the latest is chosen by default. Glossary: "Checkpoints and snapshots".
- m3: No text beside the select says what a comparison does; the recorded variant does (m4). Glossary: Checkpoint.
- m4: H8 prose at `RecordedMicroscope.tsx:108` and `:118` ("A is fixed… If you choose B, its prediction answers a new question about the same input IDs").
- m5: H3: `aria-describedby` names the save and the gap (`SavedPlayback.tsx:43,46`); H8 details "Why saved steps have gaps" (`:49-55`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Refresh saved steps | `features/microscope/MicroscopeScreen.tsx:157` | refetches the runs list (`refresh`) | P | – | No | inside "Requested step unavailable" hint |
| Try selected save again | `features/microscope/MicroscopeScreen.tsx:180` | retries the model-state read | Y | – | No | text `:179` |
| Reopen step N | `features/microscope/MicroscopeScreen.tsx:184` | `reopen` (`:448`) re-verifies the save through `inspect/model_state_routes.py:53` | Y | – | No | text `:183` |
| Reopen step N | `features/microscope/MicroscopeScreen.tsx:788` | same as above | P | – | No | no nearby text |
| Refresh saved steps | `features/microscope/RecordedMicroscope.tsx:104` | refetches the runs catalogue | P | – | No | |
| Play saved steps / Pause | `features/microscope/timeline/SavedPlayback.tsx:31` | starts timed movement through saves; each frame re-reads the open view from the server | P | – | No | does not say it reads each save in turn |
| Protect these saved steps | `features/microscope/SavedSourceProtection.tsx:241` | receipts then lease, `inspect/model_state_routes.py:109,116` → `training/retention_browser.py:120`: keeps these saves from removal while the tab is active (90 s lease, renewed) | P | P | No | does not say what it protects against (checkpoint retention) |
| Cancel / Release protection | `features/microscope/SavedSourceProtection.tsx:242` | releases the lease, `inspect/model_state_routes.py:126` | P | – | No | |
| Verify saved state again | `features/microscope/SavedState.tsx:39` | re-reads `model-state` | Y | – | No | |

## Prompt inspector (`/microscope?view=prompt`, also the recorded reply with `?reply=`)
Reached: `MicroscopeScreen.tsx:589-598` → `features/microscope/prompt/PromptPanel.tsx` `Session`; generation form appears after a prediction result without a comparison (`PromptPanel.tsx:250-251`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Text for the model | textarea | `features/microscope/prompt/PromptPanel.tsx:180` | text encoded by the saved tokeniser, `inspect/model_prompt_forward.py:103` (`_retained`) | empty | 1–4,096; client `maxLength` `:182`, server `inspect/model_prompt_types.py:13,49` | Y | – | N | N | N·g✗ | – | p1 |
| What to inspect | select | `features/microscope/prompt/PromptPanel.tsx:192` | chooses the evidence: prediction `model_prompt_forward.py:172`, attention `:179,:217`, activations `:139` | stage-dependent (`MicroscopeScreen.tsx:598`), else prediction | 3 choices | P | – | N | Y | P·g✓ | – | p2 |
| Token position | number | `features/microscope/prompt/PromptPanel.tsx:200` | position read, `model_prompt_forward.py:131`; blank = last token | blank (last token) | 0 to min(128, context) − 1 client; server `< 128` (`model_prompt_types.py:145`) and inside input (`model_prompt_forward.py:132`) | P | – | P | N | N·g✗ | – | p3 |
| Layer index | number | `features/microscope/prompt/PromptPanel.tsx:205` | which block's attention or activations are captured, `model_prompt_forward.py:213-218` | 0 | 0 to layers − 1; server `< 6` (`model_prompt_types.py:77,83`) | N | – | N | N | P·g✓ | – | p4 |
| Head index | number | `features/microscope/prompt/PromptPanel.tsx:210` | which head's weights are read, `model_prompt_forward.py:218`; checked `:142` | 0 | 0 to heads − 1; server `< 8` (`model_prompt_types.py:78`) | N | – | N | N | P·g✓ | – | p4 |
| First MLP feature | number | `features/microscope/prompt/PromptPanel.tsx:215` | first of the MLP features returned, `model_prompt_forward.py:139` (`_features`) | 0 | 0 to 4 × width − 1; server `< 768`, count ≤ 128 (`model_prompt_types.py:84-85`) | N | – | N | N | P·g✓ | – | p5 |
| If the input is longer, take the last N tokens | checkbox | `features/microscope/prompt/PromptPanel.tsx:220` | `window_policy: take_suffix`; otherwise a long input is refused, `model_prompt_forward.py:127` | off | N = min(128, context) | Y | P | N | Y | N·g✓ | – | p6 |
| Activation site | select | `features/microscope/prompt/PromptReadout.tsx:282` | client only: which returned activation site is drawn | first site | sites returned | P | – | N | Y | P·g✓ | – | p7 |

Notes:
- p1: H8 intro at `PromptPanel.tsx:264-265` and details "How the model reads the tokens" (`:266-273`). The 4,096 limit is not shown. "Prompt" has no glossary entry (only "Sample prompt", "System prompt").
- p2: details `PromptPanel.tsx:266-273` mention attention and activations; no text says what each choice returns.
- p3: placeholder "Last token" (H7-like, disappears once typed); intro says positions start at 0 (`:265`). The 128-position cap is not stated. No glossary entry for "position".
- p4: labels only. Glossary has "Layers" and "Attention heads".
- p5: the MLP explanation appears only after a result (`PromptReadout.tsx:274-279`). Glossary has "MLP".
- p6: the readout says how many tokens the suffix dropped (`PromptReadout.tsx:309`). Real-world idea: truncating to the context window (glossary "Context window").
- p7: details above the select explain the norm and MLP sites (`PromptReadout.tsx:274-279`).

### Settings (Write from this input)
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Choose how to generate | select | `features/microscope/prompt/PromptGenerate.tsx:119` | greedy sends temperature 0, sample sends seed, temperature, top-k: `inspect/model_prompt_generation.py:81-84` → `model/sampling.py:106` | Highest score | greedy, seeded draw | P | P | N | Y | N·g✓ | – | g1 |
| Tokens to generate | number | `features/microscope/prompt/PromptGenerate.tsx:125` | `max_new_tokens`, `model_prompt_generation.py:83`; window per step `:48` | 1 | 1–8 client; server `le=8` (`model_prompt_types.py:27,157,162`) | P | N | N | N | N·g✓ | – | g2 |
| Seed | text | `features/microscope/prompt/PromptGenerate.tsx:130` | seeds the draw generator, `model_prompt_generation.py:83` | 0 | 1–19 digits; client pattern, server `model_prompt_types.py:163` | P | N | N | N | Y·g✓ | – | g3 |
| Temperature | number | `features/microscope/prompt/PromptGenerate.tsx:134` | divides scores before softmax, `model/sampling.py:106-116` via `model_prompt_generation.py:84` | 1 | 0.0001–100; server `model_prompt_types.py:164` (`GREEDY_BELOW`, `MAX_TEMPERATURE`) | Y | Y | N | N | Y·g✓ | – | g4 |
| Top-k | number | `features/microscope/prompt/PromptGenerate.tsx:138` | keeps the k highest scores, `model/sampling.py:90-97`; checked `model_prompt_generation.py:44` | blank (all IDs) | 1 to vocabulary size; server ≤ 2,048 (`model_prompt_types.py:165`) | Y | P | P | P | Y·g✓ | – | g5 |

Notes:
- g1: intro `PromptGenerate.tsx:109-110`; after a run, `Decisions` says greedy picks the highest score and the lowest ID on a tie (`:33`). Labels avoid the terms "greedy" and "sampling", which have glossary entries.
- g2: the limit of 8 is not shown. Glossary "Maximum new tokens".
- g3: intro says "A seeded draw starts a new random sequence each time you ask" (`:110`), which does not say that the same seed repeats the same draw.
- g4: H8 details "How a seeded draw changes the chances" (`PromptGenerate.tsx:111-115`). No cost or limit stated. Chat has a live temperature experiment (`features/chat/TemperatureExperiment.tsx`), not linked here.
- g5: same details; "Leave top-k blank to use every ID" (`:114`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Follow the input / Calculate recorded input | `features/microscope/prompt/PromptPanel.tsx:226` | `POST /api/model-prompt/observe` (`prompt/promptApi.ts:234`) → `inspect/model_prompt_forward.py` | P | – | No | heading "What happened when this saved model read my text?" |
| Stop reading | `features/microscope/prompt/PromptPanel.tsx:229` | aborts the request (`clear`) | Y | – | No | |
| Reopen step A | `features/microscope/prompt/PromptPanel.tsx:241` | `onReopen` re-verifies the save | P | – | No | |
| Reopen step B | `features/microscope/prompt/PromptPanel.tsx:242` | same, comparison | P | – | No | |
| Calculate position N using these IDs | `features/microscope/prompt/PromptReadout.tsx:314` | `recalculate` → observe again at that position | Y | – | No | |
| Generate tokens / Continue from these tokens | `features/microscope/prompt/PromptGenerate.tsx:144` | `POST /api/model-prompt/generate` (`promptApi.ts:296`) → `inspect/model_prompt_generation.py:81` | Y | – | No | intro `:109-110` |
| Stop generation | `features/microscope/prompt/PromptGenerate.tsx:145` | aborts the request | Y | – | No | |

## Architecture (`/microscope?view=architecture`)
Reached: `MicroscopeScreen.tsx:563` → `features/microscope/architecture/ArchitecturePanel.tsx` → `OperationPanel` for a chosen component.

### Settings (Follow one calculation)
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Input text | textarea | `features/microscope/architecture/OperationPanel.tsx:192` | encoded by the saved tokeniser, `inspect/model_prompt_forward.py:103` | empty, or text carried from the prompt inspector | 1–4,096; `model_prompt_types.py:49` | P | – | N | N | N·g✗ | – | o1 |
| If the input is longer, take the last N tokens | checkbox | `features/microscope/architecture/OperationPanel.tsx:196` | `take_suffix`, `model_prompt_forward.py:127` | off | N = min(128, context) | Y | P | N | Y | N·g✓ | – | p6 |
| Operation | select | `features/microscope/architecture/OperationPanel.tsx:202` | which operation is hooked, `inspect/model_prompt_operation.py:101` (`watch`) | first operation of the chosen component (`architecture/operations.ts`) | operations of that component | Y | – | N | Y | Y·g✓ | – | o2 |
| Position in the retained input | number (NumberField) | `features/microscope/architecture/OperationPanel.tsx:207` | position, `model_prompt_forward.py:131` | blank (last token) | 0 to retained length − 1; server `< 128` | P | – | P | P | N·g✗ | – | o3 |
| Head index | number (NumberField) | `features/microscope/architecture/OperationPanel.tsx:209` | head slice, `model_prompt_operation.py:117`; checked `:26` | head pinned by the component, else 0 | 0 to heads − 1 | N | – | N | P | P·g✓ | – | o4 |
| Projection part | select | `features/microscope/architecture/OperationPanel.tsx:212` | query, key or value slice, `model_prompt_operation.py:119-122` | Query | 3 choices | P | – | N | Y | Y·g✓ | – | o5 |
| Key position | number (NumberField) | `features/microscope/architecture/OperationPanel.tsx:216` | key row, `model_prompt_operation.py:89,120`; checked `:28` | key selected in the prompt inspector, else 0 | 0 to retained length − 1 | N | – | N | P | Y·g✓ | – | o4 |
| Vocabulary ID / Output feature index | number (NumberField) | `features/microscope/architecture/OperationPanel.tsx:217` | output coordinate, `model_prompt_operation.py:122,185`; limit `:31-36` | 0 | 0 to coordinate count − 1 | N | – | N | P | P·g✓ | – | o4 |

Notes:
- o1: heading text `OperationPanel.tsx:184-185`. Limit not shown. No glossary "prompt".
- o2: H8: the chosen operation's label, input, formula and next step are drawn under the fields (`OperationPanel.tsx:220-224`, from `architecture/operations.ts:16`). Glossary has GELU, Causal mask, Softmax, Query, Key, Value, Layer norm.
- o3: "Indices start at 0. A blank position chooses the last token." (`:220`). Why the last token is the default is not said.
- o4: label only, plus the shared index sentence `:220`. Bounds come from the build but are not shown; the browser enforces `max` only on submit.
- o5: the operation description says "Query, key or value"; nothing says what each part is for at this point.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Calculate this cell | `features/microscope/architecture/OperationPanel.tsx:227` | `observePrompt` → `inspect/model_prompt_operation.py` | Y | – | No | "Calculate with fixed saved weights…" `:225` |
| Stop reading | `features/microscope/architecture/OperationPanel.tsx:228` | aborts the request | Y | – | No | |
| Reopen step N | `features/microscope/architecture/OperationPanel.tsx:234` | `onReopen` | P | – | No | |
| Reopen step N | `features/microscope/architecture/ArchitecturePanel.tsx:324` | `onReopen` | P | – | No | |

## Saved tensors (`/microscope?view=tensors`)
Reached: `MicroscopeScreen.tsx:557` → `features/microscope/tensors/TensorPanel.tsx` `VerifiedTensorPanel` → `Windows`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Find a tensor | search | `features/microscope/tensors/TensorPanel.tsx:64` | client only: filters the tensor list | empty | free text | Y | – | – | – | – | – | t1 |
| Tensor | select | `features/microscope/tensors/TensorPanel.tsx:69` | array read, `inspect/model_tensor_routes.py:127-130` | first catalogue tensor, or the one in `?tensor=` | the save's tensors; name pattern `model_tensor_routes.py:42` | P | – | N | Y | Y·g✓ | – | t2 |
| Array | select | `features/microscope/tensors/TensorPanel.tsx:232` | weights or AdamW moment, `model_tensor_routes.py:127-130` (`moment_window`) | Saved weights | 3 choices; moments only in a full checkpoint | P | – | N | Y | Y·g✓ | – | t3 |
| Start row | number | `features/microscope/tensors/TensorPanel.tsx:250` | window row, `model_tensor_routes.py:43,57` | 0 | 0 to rows − 1; server `< 8192` | P | – | N | Y | N·g✗ | – | t4 |
| Start column / index | number | `features/microscope/tensors/TensorPanel.tsx:256` | window column, `model_tensor_routes.py:44,57` | 0 | 0 to columns − 1; server `< 8192` | P | – | N | Y | N·g✗ | – | t4 |
| Window size | select | `features/microscope/tensors/TensorPanel.tsx:261` | rows and columns read; server caps rows × columns at 1,024 (`model_tensor_routes.py:45-50`, `inspect/checkpoint_tensors.py:10`) | 8 (one complete row when opened from a token) | 4, 8, 16, 32 (`TensorPanel.tsx:106`) or one row | P | N | N | P | N·g✗ | – | t5 |
| Download format | select | `features/microscope/tensors/TensorPanel.tsx:301` | export encoding, `model_tensor_routes.py:231`: CSV `:193-208`, NPZ `:221-225` | NumPy archive (.npz) | npz, csv, json | P | N | N | Y | Y·g✓ | – | t6 |

Notes:
- t1: placeholder "Name, alias or role" (`:65`).
- t2: `TensorFacts` shows the chosen tensor's role and aliases (`:90-100`); nothing before choosing. Names are the PyTorch state-dict keys.
- t3: after choosing a moment, the counter and learning rate are shown (`:241-242`); nothing says what a moment is. Glossary "AdamW moments".
- t4: H8 `TensorPanel.tsx:277-278` states the row and column range and that the window stops at the edge.
- t5: option text "Up to 8 × 8"; nothing on the cost of a bigger window or the 1,024-value server cap.
- t6: H8 `:314-315` says what the file contains, not how the formats differ.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Show values | `features/microscope/tensors/TensorPanel.tsx:274` | `POST /api/model-tensors/window` (`inspect/model_tensor_routes.py:176`) | Y | – | No | |
| Download window | `features/microscope/tensors/TensorPanel.tsx:308` | `POST /api/model-tensors/export` (`model_tensor_routes.py:231`), saves a file | Y | – | No | warns when values come from a private model `:315` |
| Reopen step N | `features/microscope/tensors/TensorPanel.tsx:47` | `onReopen` | P | – | No | |

## Training data and targets (`/microscope?view=targets`)
Reached: `MicroscopeScreen.tsx:586` → `features/microscope/targets/TargetPanel.tsx` `Workspace`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Data to inspect | select | `features/microscope/targets/TargetPanel.tsx:142` | excerpt `inspect/model_targets.py:257` or stream `:333` | Selected text example | 2 choices | P | – | N | Y | N·g✗ | – | d1 |
| Read from the stream | select | `features/microscope/targets/TargetPanel.tsx:150` | window `model_targets.py:336-340` or next batch `:285,:341-352` | Selected window | 2 choices | P | – | N | Y | N·g✓ | – | d2 |
| Split | select | `features/microscope/targets/TargetPanel.tsx:159` | which prepared split is read (`selection.split`, `model_targets.py:52-64`) | Training | train, validation | N | – | N | Y | Y·g✓ | – | d3 |
| First character / token offset | number (NumberField) | `features/microscope/targets/TargetPanel.tsx:165` | start, `model_targets.py:258` (excerpt) or `:336-339` (stream) | 0 | 0–16,777,216 chars or 0–8,388,608 IDs; server `model_targets.py:55,63` | P | – | N | P | N·g✗ | – | d4 |
| Characters | number (NumberField) | `features/microscope/targets/TargetPanel.tsx:167` | excerpt length, `model_targets.py:56` | 96 | 1–256 (`inspect/model_target_text.py:23`) | P | – | N | Y | N·g✗ | – | d5 |
| Prediction positions | number (NumberField) | `features/microscope/targets/TargetPanel.tsx:168` | width, capped by context, `model_targets.py:264,338` | 12 | 1–24 (`model_targets.py:36`) | P | N | N | Y | N·g✓ | – | d5 |
| Batch row offset | number (NumberField) | `features/microscope/targets/TargetPanel.tsx:170` | first of 4 rows shown, `model_targets.py:349`; checked `:291` | 0 | 0–65,535 and < batch size | P | – | N | P | N·g✓ | – | d6 |
| Input position offset | number (NumberField) | `features/microscope/targets/TargetPanel.tsx:171` | first column, `model_targets.py:347`; checked `:291` | 0 | 0–1,023 and < context | P | – | N | P | N·g✗ | – | d6 |

Notes:
- d1: header `TargetPanel.tsx:137` and empty-state hints `:195-197`. The real-world idea (teacher forcing, shifted targets) is in the "Why the answer is already in the text" disclosure (`:31-56`), not by the select; glossary has "Teacher forcing" and "Self-supervised learning".
- d2: hint "Read the batch that would come after the selected save" (`:197`). The reproduce-from-saved-generator mechanism is in "Read limits" only indirectly.
- d3: labels only; the training/validation difference is not explained on this panel.
- d4: "Offsets start at 0" (`:175`); the ID limit is in the "Read limits" disclosure (`:178-185`).
- d5: H8 `:175-177` ("up to 256 characters… up to 24 predictions").
- d6: "Each read shows up to 4 rows and 24 positions" (`:175`); upper bounds of the offsets come from the saved run and are not shown.

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Read excerpt / Read stream window / Reproduce next batch | `features/microscope/targets/TargetPanel.tsx:173` | `POST /api/model-targets/read` (`targets/targetsApi.ts:72`, `inspect/model_target_routes.py:26`) | Y | – | No | label set at `:82` |
| Read the current private data | `features/microscope/targets/TargetPanel.tsx:189` | same request with `confirm_current_private` | Y | – | No | text `:188` |
| Reopen step N | `features/microscope/targets/TargetPanel.tsx:192` | `onReopen` | P | – | No | |

## Token frequencies (`/microscope?view=token-frequencies`)
Reached: `MicroscopeScreen.tsx:587` → `features/microscope/tokenFrequencies/TokenFrequencyPanel.tsx`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Dataset split | select | `features/microscope/tokenFrequencies/TokenFrequencyPanel.tsx:128` | split counted, `inspect/model_token_frequency_host.py:40-44` | Training | train, validation; up to 8,388,608 IDs (`inspect/model_token_frequency_counts.py:12`) | Y | – | N | Y | Y·g✓ | – | f1 |
| Find by text or ID | search | `features/microscope/tokenFrequencies/FrequencyReadout.tsx:143` | client only: filters the count table | empty | free text | P | – | – | – | – | – | |

Notes:
- f1: H8 details "Why count tokens?" (`TokenFrequencyPanel.tsx:139-149`) explains the splits and the ID limit. Glossary "Token frequency".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Count tokens | `features/microscope/tokenFrequencies/TokenFrequencyPanel.tsx:136` | `POST /api/model-token-frequencies/start` (`inspect/model_token_frequency_routes.py:15`), background count | Y | – | No | empty hint `:158` |
| Cancel count | `features/microscope/tokenFrequencies/TokenFrequencyPanel.tsx:137` | `clear` stops the job (`/cancel`, `model_token_frequency_routes.py:27`) | Y | – | No | |
| Reopen step N | `features/microscope/tokenFrequencies/TokenFrequencyPanel.tsx:153` | `onReopen` | P | – | No | |

## Embedding maps (`/microscope?view=embeddings`)
Reached: `MicroscopeScreen.tsx:604` → `features/microscope/embeddings/EmbeddingsPanel.tsx` `SelectedEmbeddings` → `WorkspaceProjection`.

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference saved step | select | `features/microscope/embeddings/EmbeddingsPanel.tsx:465` | PCA axes fitted on this save, `inspect/model_projections_math.py:159` (`_fit`) | primary save (`EmbeddingsPanel.tsx:421`) | chosen saves | Y | N | N | P | P·g✓ | – | e1 |
| Another saved frame | select | `features/microscope/embeddings/EmbeddingsPanel.tsx:489` | adds a save to the analysed frames | none | up to 4 frames (`inspect/model_projections_protocol.py:17`) | P | N | – | Y | N·g✗ | – | e2 |
| Find a token | search | `features/microscope/embeddings/EmbeddingsPanel.tsx:307` | client only: filters the token buttons | empty | free text | Y | – | – | – | – | – | placeholder "Text, ID or bytes" |

Notes:
- e1: H8 `EmbeddingsPanel.tsx:472` ("The reference stays fixed for those frames") and the method disclosure (`:356-372`). Changing the reference changes every frame's axes; not said. Glossary "Fixed-reference projection", "PCA".
- e2: "up to four chosen saves" (`:472`); the work cost of more frames is in "Embedding analysis limits" only in general terms (`:473-478`). No glossary entry for "frame".

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Analyse saved embeddings | `features/microscope/embeddings/EmbeddingsPanel.tsx:502` | `startProjection` → `POST /api/model-projections/start` (`embeddings/embeddingsApi.ts:146`) | P | – | No | |
| Clear analysis / Cancel analysis | `features/microscope/embeddings/EmbeddingsPanel.tsx:504` | `service.clear`: cancels or forgets the job | Y | – | No | |
| Reopen saved step N | `features/microscope/embeddings/EmbeddingsPanel.tsx:521` | `service.reopen` and `onReopen` | P | – | No | |
| Download coordinates as JSON | `features/microscope/embeddings/EmbeddingsPanel.tsx:349` | `exportProjection` → `/api/model-projections/export`, saves a file | Y | – | No | private note `:352` |

## Training debugger (`/microscope?view=debugger`)
Reached: `MicroscopeScreen.tsx:588` → `features/microscope/debugger/DebuggerPanel.tsx`; the fields are inside the disclosure "Choose an input position and parameter window" (`:78`).

### Settings
| Control | Type | Where | What it does in the code | Default | Range / limits | a | b | c | d | e | f | Notes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Parameter name | text | `features/microscope/debugger/DebuggerPanel.tsx:82` | parameter captured, `inspect/model_debugger_capture.py:155` | `tok_emb.weight` (`DebuggerPanel.tsx:13-15`) | ≤ 80 chars, `^[a-z][a-z0-9_.]*$` (`inspect/model_debugger_frames.py:65`) | N | – | N | P | P·g✓ | – | b1 |
| Batch row | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:17`) | row followed, `inspect/model_debugger_arithmetic.py:29-72`; checked `model_debugger_capture.py:127` | 0 | client 0–3; server `model_debugger_frames.py:71` and < batch | N | – | N | P | P·g✓ | – | b2 |
| Input position | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:18`) | position followed, `model_debugger_arithmetic.py:35-51` | 0 | client 0–63; server < 128 and < context | N | – | N | P | N·g✗ | – | b2 |
| Layer index | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:19`) | layer followed, `model_debugger_arithmetic.py:70` | 0 | client 0–3; server < 6 and < layers | N | – | N | P | P·g✓ | – | b2 |
| Head index | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:20`) | head followed, `model_debugger_arithmetic.py:35,70` | 0 | client 0–3; server < 8 and < heads | N | – | N | P | P·g✓ | – | b2 |
| Array row | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:21`) | first row of the captured window, `model_debugger_capture.py:159-162` | 0 | client 0–511; server < 2,048 and inside the array | N | – | N | P | N·g✗ | – | b2 |
| Array column | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:22`) | first column, `model_debugger_capture.py:159-162` | 0 | client 0–511; server < 2,048 and inside the array | N | – | N | P | N·g✗ | – | b2 |
| Array rows to capture | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:23`) | window height, `model_debugger_capture.py:159` | 1 | 1–8 (`model_debugger_frames.py:69`) | N | N | N | P | N·g✗ | – | b2 |
| Array columns to capture | number | `features/microscope/debugger/DebuggerPanel.tsx:87` (fields `:24`) | window width, `model_debugger_capture.py:159` | 4 | 1–8 (`model_debugger_frames.py:70`) | N | N | N | P | N·g✗ | – | b2 |

Notes:
- b1: no text says which names exist; the tensor list is on the Saved tensors view. Glossary "Parameter".
- b2: one line under all fields: "Indices start at 0. A one-dimensional parameter uses row 0 and the column as its index." (`DebuggerPanel.tsx:92`). The client maxima (3, 63, 511) are fixed in `DebuggerPanel.tsx:16-25` and do not follow the saved build; the server checks the real bounds (`model_debugger_capture.py:127,159`).

### Buttons that act
| Button | Where | What it does in the code (file:line) | Says what it will do | Says if undoable | Connects out? / stated | Notes |
|---|---|---|---|---|---|---|
| Capture next update / Run a new capture | `features/microscope/debugger/DebuggerPanel.tsx:74` | `POST /api/model-debugger/start` (`debugger/debuggerApi.ts:105`) → worker replays one update on a CPU copy (`inspect/model_debugger_worker.py`) | Y | N | No | intro `:180`; does not say the saved checkpoint is left unchanged |
| Stop capture | `features/microscope/debugger/DebuggerPanel.tsx:161` | `cancelCapture` (`debuggerApi.ts:130`) | Y | – | No | |
| Reopen step N | `features/microscope/debugger/DebuggerPanel.tsx:168` | `onReopen` | P | – | No | |

## Excluded
Navigation, tabs, disclosures, paging, view-only and selection of what to show: 63 rows —
`features/microscope/architecture/ArchitectureMap.tsx:113`, `:115`, `:117`, `:119`, `:129`, `:140`, `:143` (zoom, fit, expand, select a component);
`features/microscope/architecture/ArchitecturePanel.tsx:221` (2D/3D view), `:256` (close dialog);
`features/microscope/architecture/ArchitectureSpatialMap.tsx:45`, `:47`, `:49`, `:50`, `:51`, `:52`, `:53`, `:75` (camera, select);
`features/microscope/architecture/OperationPanel.tsx:189` (Use different input: clears the local draft only), `:242`, `:244` (operand paging);
`features/microscope/debugger/CapturedReplay.tsx:296`, `:301`, `:302`, `:303` (stage selection and client replay of a capture already made);
`features/microscope/embeddings/EmbeddingPlot.tsx:16`, `:18`, `:20`, `:21`, `:22` (camera);
`features/microscope/embeddings/EmbeddingsPanel.tsx:76` (select row), `:83`, `:86` (paging), `:116` (open tensor row: navigation), `:118` (disclosure), `:276` (2D/3D), `:279` (expand), `:296` (close), `:316`, `:322` (select a token to read), `:328`, `:332` (highlight groups, client only), `:344`, `:356` (disclosures), `:482`, `:495` (edit the chosen-frame list before Analyse, client only);
`features/microscope/MicroscopeScreen.tsx:540` (switch reading mode);
`features/microscope/ProcessDiagram.tsx:120` (tab);
`features/microscope/prompt/PromptReadout.tsx:26`, `:123`, `:154` (select key or cell), `:33`, `:34` (paging);
`features/microscope/targets/TargetPanel.tsx:201`, `:203`, `:207`, `:209` (batch paging);
`features/microscope/targets/TargetReadout.tsx:109`, `:110`, `:116`, `:220` (select prediction or row), `:206` (switch to the window mode);
`features/microscope/tensors/TensorPanel.tsx:81`, `:83` (list paging), `:282`, `:284`, `:288`, `:290` (window paging), `:371` (Browse saved tensors: clears the draft or links);
`features/microscope/tensors/TensorReadout.tsx:121` (select cell);
`features/microscope/timeline/SavedPlayback.tsx:29`, `:36` (previous and next save);
`features/microscope/tokenFrequencies/FrequencyReadout.tsx:50`, `:155` (select ID), `:166`, `:169` (paging).

Not a control: 2 rows — `features/microscope/architecture/OperationPanel.tsx:59` (native input inside the local NumberField, counted under its four uses at `:207-217`), `features/microscope/targets/TargetPanel.tsx:26` (native input inside the local NumberField, counted under its five uses at `:165-171`).

## Tally for slice g7-microscope
- Controls (settings rows): 55 (the debugger's field loop at `DebuggerPanel.tsx:87` expands to 8 fields); fully explained: 2 (both client-side search boxes, Find a tensor and Find a token, where b–e do not apply); partly: 53; none: 0. No real setting is fully explained; every one misses c (no microscope control states its default or why it was chosen), and most miss d (server limits such as 128 positions, 8 generated tokens, 4,096 characters, 1,024 tensor values are not shown).
- Per screen: choose saved weights 5 (0 full); prompt inspector 13 (0); architecture 8 (0); saved tensors 7 (1); training data and targets 8 (0); token frequencies 2 (0); embedding maps 3 (1); training debugger 9 (0).
- Buttons that act: 36; stating what they do Y 19, P 17 (all "Reopen step" buttons are P); lasting effects: 2 (Protect these saved steps, P; Capture next update, N: it does not say the saved checkpoint stays unchanged); connecting out: 0.
- Excluded: 63; not a control: 2; unclassified: none.
- Gaps worth priority: (1) debugger capture fields (9) have labels only, client maxima fixed at 3/63/511 regardless of the saved build; (2) prompt inspector Layer, Head, First MLP feature and the generation Tokens/Seed fields: label only, limits unstated; (3) Compare with on the ordinary microscope has no explanation, unlike its recorded-reply twin; (4) tensor Window size and Download format: no cost or format difference; (5) Protect these saved steps does not say it guards against checkpoint retention.
- Help patterns seen: H8 inline prose (most panels: `TargetPanel.tsx:175`, `TensorPanel.tsx:277`, `OperationPanel.tsx:220-225`, `PromptGenerate.tsx:109-115`, `EmbeddingsPanel.tsx:472-478`, `RecordedMicroscope.tsx:108,118`, `TokenFrequencyPanel.tsx:139-149`, `PromptPanel.tsx:264-273`, `DebuggerPanel.tsx:92`); H3 `aria-describedby` once (`SavedPlayback.tsx:43`); H4 ContextHelp twice, on figures not controls (`ArchitecturePanel.tsx:238,245`); placeholders as hints (`PromptPanel.tsx:200`, `TensorPanel.tsx:65`, `EmbeddingsPanel.tsx:308`); a title attribute on attention key buttons (`PromptReadout.tsx:123`, H7). No microscope control uses H1 or H2, and none uses H5 at the control.


# Summary

## Totals

| Measure | Count |
|---|---|
| Settings rows (one per setting, after expanding loops and server-defined fields) | 479 |
| Fully explained (a to e all Y or –, f Y or –) | 34 |
| Partly explained (at least one of a to e is Y or P, not fully) | 444 |
| Not explained at all (a to e all N) | 1 (Extra extension, `features/datasets/SourceFields.tsx`) |
| Rows whose real-world term has no glossary entry (`·g✗`) | 95 |
| Buttons that act | 292 |
| …saying fully what they will do | 179 (partly 102, no 10) |
| …with a lasting effect that say whether it can be undone | 23 yes, 25 partly, 53 no (191 change nothing lasting) |
| …that connect out of the machine | 16 (Hugging Face, web and Hub sources, an Outpost address, downloads, network-mode sign-in, the coding laboratory's build); stated 11, partly 3, not stated 2 (Retry build on `/datasets`, per-download Resume/Retry on `/downloads`). A further 8 knowledge-lab buttons reach Ollama on loopback only (`server/modellab/knowledge/ollama_transport.py:29` refuses other hosts), so they stay on the machine |
| Buttons excluded by the rule above | 336 |
| Records that are not controls (native element inside a counted wrapper, hidden input, hook) | 23 |
| Records that could not be classified | 0 |

By requirement, across the 479 settings rows (Y / P / N / –):

| | Y | P | N | – |
|---|---|---|---|---|
| a what it changes | 217 | 225 | 37 | 0 |
| b up and down, with cost | 65 | 58 | 102 | 254 |
| c default and why | 17 | 112 | 211 | 139 |
| d range and limits | 162 | 166 | 59 | 92 |
| e real-world name | 117 | 77 | 189 | 96 |
| f measurement shown | 15 | 14 | 20 | 430 |

Most of the 34 fully explained rows are view controls (a step slider, a search box) where
b to f do not apply. The only settings that change training and are fully explained are
the six "Break it" switches on `/train`, which show their measured results beside them.
**No setting anywhere says why its default was chosen** in the sense the rule needs: c is Y
on 17 rows of 479.

Controls per screen (settings rows, fully explained):

| Screen | Rows | Full |
|---|---|---|
| `/train` GPT | 34 | 6 |
| `/train?kind=embedding` | 10 | 0 |
| `/train?kind=minilm` | 10 | 0 |
| `/train/experiments` | 5 | 0 |
| `/train/lesson` | 2 | 0 |
| `/train/fine-tune` saved model | 10 | 0 |
| `/train/fine-tune?origin=local` GPT-2 | 9 | 1 |
| `/train/chat-tuning` | 5 | 0 |
| `/datasets` new dataset form | 52 | 3 |
| `/datasets/:id` | 5 | 0 |
| `/tokenisers` new tokeniser | 4 | 0 |
| `/tokenisers/compare` | 2 | 0 |
| `/tokenisers/:id` (with the dataset viewer) | 5 | 1 |
| `/learn` tokenisation lesson | 6 | 1 |
| `/learn` neurons lesson | 6 | 0 |
| shared lesson controls (`features/learning`) | 2 | 0 |
| `/ngram` fit | 5 | 0 |
| `/ngram/:modelId` | 10 | 0 |
| shared components (`GenerationSettings`, pickers, consent) | 8 | 0 |
| `/settings` | 4 | 1 |
| `/storage` | 6 | 0 |
| `/downloads` | 3 | 0 |
| access token sign-in (network mode) | 1 | 1 |
| shared-folder picker (network mode) | 2 | 0 |
| `/chat` | 12 | 1 |
| `/chat?reply=` and reply import | 5 | 3 |
| recorded reply playback | 3 | 0 |
| `/recorder` | 9 | 2 |
| `/coding-laboratory` | 3 | 0 |
| `/runs` | 1 | 0 |
| `/runs/:id` | 9 | 2 |
| `/runs/compare` and `/experiments/:id` | 14 | 1 |
| `/runs/:id/one-step` | 6 | 1 |
| `/runs/:id/timeline` | 6 | 0 |
| `/tiny-laboratory` | 19 | 2 |
| layout (theme) | 1 | 0 |
| `/explore` panels (all) | 23 | 0 |
| `/learn/follow` | 12 | 0 |
| `/guides` | 1 | 0 |
| `/knowledge` stages 1 to 4, evidence, picker | 37 | 5 |
| `/knowledge/changed-note` | 8 | 0 |
| `/knowledge/practice` | 3 | 0 |
| `/embeddings` | 5 | 1 |
| `/embeddings/:bundleId` | 7 | 0 |
| `/embeddings/inspect` | 15 | 0 |
| `/embeddings/evaluate` | 8 | 0 |
| MiniLM views | 11 | 0 |
| `/microscope` (all views) | 55 | 2 |

The per-slice tallies above, written while reading, count "fully explained" slightly
differently in places (some readers did not count view-only controls). The figures in this
summary come from the tables themselves, with one rule applied to every row.

## What is still true (5 December 2026, evening)

The gap lists above describe the app before the registry. Every control now has an entry
at the point of use, so those gaps (no default reason, limits unstated, no real name,
undo and connecting out unsaid) are closed in the help text. Writing the entries from the
code turned up behaviour the help now states but the code still does; these are product
questions, not explanation gaps. The limits were brought together on 6 December, as the first two points say; the rest is not fixed yet:

- **Limits, as of 6 December 2026.** Each generation route validates with one
  definition per kind of model (`server/modellab/generation_limits.py`), and text fields
  with `server/modellab/text_limits.py`. `GET /api/limits` reports both, and the web app
  reads its fields' limits from there, so a field and the server's check cannot disagree.
  Where copies of one setting still differ, the difference is a named record beside the
  limit, with its reason: the Knowledge lab's temperature is 0 to 2 (what Ollama takes)
  where the lab's own GPT takes 0 to 100; the microscope's sample mode; the N-gram seed,
  which takes any 64-bit pattern. Text fields count UTF-8 bytes as the server does: 4,096
  for the microscope and saved-model prompts, 256 for the GPT-2 comparison prompt (defined
  in the locked `fine_tuning/gpt2_contracts.py` and read from there), 65,536 for text sent
  to a tokeniser, 1,024 for the training lesson's prompt, and 100 characters for a
  dataset's name. A reopened Chat reply file is checked against the GPT reply limit from
  the server. The agents lab's model calls per role (1 to 12) comes from its own overview,
  and its four context sizes are a named choice within Ollama's shared range.
- **Fields that accept what the server refuses.** N-gram smoothing shows a minimum of 0,
  which is refused. Chat and Explore's sampling fields now refuse an out-of-range value
  with a message instead of clamping it as typed, and a coding-lab breakpoint is counted
  against the lines as the runner counts them (Python's `splitlines`), so the empty line
  after a final line break is refused on the page too.
- **Effects that are now stated but may be unwanted.** Continue from a step drops later
  loss rows and snapshots; changing or clearing the archive folder strands archived runs
  until it is set again; chat tuning saves at steps 0, 1, 4, 8 and 12 and, since
  21 December 2026, at the step reached when Stop is pressed between them; each Tiny
  laboratory initialise makes a new dataset and tokeniser; Retry in Chat reuses the seed.
- **Nothing to delete with.** On 5 December, saved practice attempts, saved corpora,
  MiniLM exports, ONNX comparisons and admitted GPT-2 copies had no delete of their own.
  Since 6 December the first four are deleted one at a time on Storage after a preview;
  the admitted GPT-2 copy still goes only with Delete lab data.
- **Not yet done:** a browser walk of every screen against its entries, and a reading pass
  on the densest forms, where the always-visible short lines make long columns of text.

## Existing help patterns

| Name | Where it is defined | What it is | Where it is used |
|---|---|---|---|
| H1 settingGuidance + ControlAdvice | `features/train/settingGuidance.ts`, `features/train/ControlAdvice.tsx`, via `SettingRow.tsx` | typed record per setting: `what`, Higher/Lower choices, optional Technical detail `<details>`; always visible | Train only, 42 controls |
| H2 server field text | `help`, `too_low`, `too_high` in `server/modellab/kinds/*.py`, shown by `SettingRow.tsx:57` | server-owned text, with measured numbers | fallback that no current field reaches |
| H3 `field__help` + `aria-describedby` | class in `app/controls.css` | one visible line read with the control | about 30 places; only a minority actually linked by `aria-describedby` |
| H4 ContextHelp | `components/ContextHelp.tsx` | "?" button opening an in-flow region | 15 files in ten features, mostly beside headings and figures, rarely a control |
| H5 ExplainPanel | `components/ExplainPanel.tsx`, topics in `content/explain.ts` | screen-level teaching text with code excerpt, loaded on demand | most screens; not point of use |
| H6 VisualReading | `components/VisualReading.tsx` | what/how/why reading of a visual | visuals, not controls |
| H7 `title` only | — | hover text | the theme switch, Train preset buttons, one microscope readout; does not meet the rule |
| H8 inline prose | — | a paragraph near the control, not linked | the most common pattern by far |
| H9 LearningFlow | `components/LearningFlow.tsx` | input → operation → output diagram beside a form | datasets, embeddings |

## Which pattern should become the single shared component

Build one `ControlHelp` (name to be agreed) from two existing parts: **H1's typed data shape**
and **H4's disclosure**, with **H3's** described line in front.

- **Accessibility.** `ContextHelp` is a native `<button type="button">` with
  `aria-expanded` and `aria-controls`, a labelled `role="region"` panel, and Escape that
  closes the panel and returns focus to the button (`components/ContextHelp.tsx`). Its test
  (`components/ContextHelp.test.tsx`) already covers opening by keyboard, keeping focus and
  independent IDs for repeated terms. H3's `aria-describedby` line means a screen reader
  hears the one-line purpose when it reaches the field. H1 alone has no link from the input
  to the Higher/Lower list, and H8 has no link at all. H7 fails keyboard and touch.
- **Keyboard.** H4 is reachable by Tab and works by Enter, Space and Escape. ControlAdvice's
  `<details>` works too, but only for the Technical part.
- **390 px.** H4's panel is in flow, not a popover: `max-inline-size: min(var(--measure),
  100%)` and `overflow-wrap: anywhere` (`components/ContextHelp.css`), so it cannot cause page
  scroll; `.context-help-row` already aligns a label and its button. ControlAdvice's
  always-open `<dl>` is styled only in `features/train/train.css` and is the "wall of
  definitions" that lab-3uy asks to avoid.
- **Reuse.** H4 is already in 15 files across ten features; H1 is Train-only. H1's record
  (`what`, `choices`, `technical`) is the right starting shape but lacks fields for c, d, e
  and f. Extend it to: `what`, `higher`, `lower` (each with its cost), `defaultWhy`,
  `limits` (what happens at each end), `term` (checked against the glossary),
  `measurement` (with its source), and `server` (the file and line where the value takes
  effect). Draw the default and the range from the field's own schema where the server
  defines it (as `SettingRow` already does for the range), so the numbers cannot drift from
  the code. Merge H2's measured text in rather than hiding it.

The visible part stays short: the label, the one-line `what` (H3), the range. Everything
else goes in the H4 panel.

## Proposed test: a control without an explanation fails

1. **A registry** `web/src/content/controls.ts`: `Record<ControlId, ControlExplanation>` with
   the fields above. Ids are stable strings such as `train.gpt.batch_size`,
   `chat.temperature`, `datasets.clean.min_chars`.
2. **Every control names its entry.** Every native control, role control and wrapper use
   carries `data-explain="<id>"` (or an `explain` prop on a wrapper, which passes it to the
   native element and renders `ControlHelp`). A button that acts carries `data-action="<id>"`
   with an entry stating what it does, whether it can be undone and whether it connects
   out.
3. **The script records it.** `scripts/settings_inventory.mjs` already exports
   `inventory()`; add `explain` and `action` to each record (one line in `scanFile`).
4. **A Vitest test** (`web/src/content/controls.test.ts`) imports `inventory()` and fails
   when:
   - a control record has no `explain` id, or its id is not in the registry;
   - a button record is neither excluded by an explicit, reasoned rule (`role="tab"`,
     `aria-expanded`, a link, or an id on a short allowlist with a reason) nor carries an
     `action` id in the registry;
   - a registry entry has an empty `what`, `higher`, `lower`, `defaultWhy` or `limits`, or a
     `term` with no heading or alias in `docs/glossary.md` (parsed the way
     `server/tests/test_docs.py` `_glossary_names` does);
   - a registry entry is not used by any control (so stale entries are removed).
5. **Server-defined fields.** A server test in the style of
   `test_the_glossary_has_every_setting` (`server/tests/test_docs.py`) fails when a kind's
   `FIELDS` entry has no registry id `train.<kind>.<name>`. It can read the registry's ids
   from a small JSON export, or the web test can read a fixture of `GET /api/kinds`.
6. A second check renders each wrapper with an id and asserts the described line is
   linked by `aria-describedby` and the help button is reachable by keyboard, so the
   registry cannot be satisfied by an id alone.

Start the allowlist from this inventory: the 336 excluded buttons and their rule.

## Re-running

```
node scripts/settings_inventory.mjs --counts
node scripts/settings_inventory.mjs --json > /tmp/inventory.json   # to diff against a later run
```

A record whose `file:line` is not in this document is new since 5 December 2026.
