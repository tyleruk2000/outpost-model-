# Explaining a screen's controls

For the agents filling in the other screens. The owner's rule: "I don't want a setting
that doesn't explain exactly what it does." Every control and every button that acts
gets one entry here, shown by one component. The background and the audit are in
`docs/settings-inventory.md`.

## The rule for parallel work

Several agents work in one working tree at once, one feature each. A feature is a folder
under `web/src/features/` (or `components`, `app`). Everything you touch is yours alone:

| Yours | What it is |
|---|---|
| `<feature>.ts` | Your entries. Every id starts `<feature>.` (the test refuses another). |
| `exempt/<feature>.json` | Your `data-no-explain` buttons, counted, with the reason. |
| `registry/<feature>.json` | Generated from your `<feature>.ts` alone; the server test reads it. |
| `glossary-additions/<feature>.md` | New glossary entries you need (below). |
| Your screen's files and their tests | |

Do not edit another feature's files, `index.ts`, `types.ts`, `controls.test.ts`,
`ControlHelp.tsx`, `test/explained.ts` or `docs/glossary.md`; if one needs to change,
say so in your report. Commit only your own paths, by name (`git add <paths>` then
`git commit -- <paths>`), so you never publish someone else's half-finished work.

## 1. Add an entry

Create `controls/<feature>.ts` if it does not exist and export
`export const <name>Controls = { … } as const satisfies Record<string, ControlExplanation>;`
(any name ending in `Controls`). `index.ts` reads every file in
this folder, so nothing else needs to change.

Ids are `<feature>.<screen>.<setting>`, such as `chat.sampling.temperature`. A Train
field the server defines is `train.<kind>.<field name>` (`trainControlId`). A control of
the Train form itself may use the same shape (`train.minilm.confirm_private`) when it is
linked by a literal id: the drift test lists those ids in `registry/train.json`
(`literal`), and the server test checks only the others against the server's fields.

A setting (`kind: "setting"`) needs every field below; TypeScript refuses a missing one
and the drift test refuses an empty one:

| Field | Write |
|---|---|
| `label` | The control's accessible name, exactly. A setting drawn as one button per option (the Train presets) may instead be named by its `choices`; the tests accept a choice's label as the control's name. |
| `short` | The always-visible line: what it changes, naming the mechanism ("the number of windows each update averages its gradient over", not "controls training size"). One or two sentences, at least 40 characters, not the label, and not the same as any other entry's. |
| `up`, `down` | What more and less does, with the cost in memory, time or quality; they must differ. For a non-numeric control use `choices: [["Label", "what it does"], …]` instead. |
| `defaultValue`, `defaultWhy` | The default, and the reason the code or its comments give, naming the file (or "the server's field text"). If the code records none, start with exactly "The code records no reason for this default." Anything after it must start "Observed, not a reason:", so a practical remark is never read as the reason. |
| `range` | The allowed values and what happens at each limit, or what is refused and how. Take it from the validators, and check what the code does *at* each limit, not only beyond it: warm-up equal to the number of steps reaches the peak only at the last step and never decays, while one more step of warm-up never reaches the peak (`server/modellab/training/schedule.py lr_at`). |
| `term` | The real-world name, if it has one outside this lab. It must be a heading's main name, a name in its brackets, or the whole heading, in `docs/glossary.md` (or your `glossary-additions/<feature>.md`). A name the lab made up ("Preset", "Model kind") is not a real-world name: use `term: null` with a `noTermReason`. |
| `measured` or `notMeasured` | `{ recorded, where }` for a measurement written down in the repository: every decimal number in `recorded` must appear in the document `where` names, and each section quoted in `where` must be a heading there. Say which machine and conditions, and "not this computer" for numbers measured elsewhere. If an experiment changed two settings at once, say so wherever it is cited. `{ live }` when the screen passes the number at render time. `{ server: [...], where }` when the server's field text holds it; it is shown as "The server says", not "Measured", because that text also holds expectations. Otherwise `notMeasured: "why"`. |
| `source` | The server or web file and symbol where the value takes effect: `path name, Class.method; path name`. Every path must exist, and every name after a path must occur in that file (`sources.test.ts`); put any remark in brackets. |
| `technical` | Optional extra detail. It must not contradict `short`. |

A button that acts (`kind: "action"`) needs `label`, `does` (the visible line), `undo`
(whether and how it can be undone), `connectsOut` (`false`; where to, shown after "Yes:";
or a whole answer starting with Yes, Only or It, shown as written) and `source`.
So does a link that downloads or exports: an `<a>` with `download`, one marked
`data-action`, or an `<a>` whose address names an export or a download (`…/export`,
`…/download`, `?download=`). Keep it a real link, so it can be opened, copied and
middle-clicked, and spread `{...control}` from `<Explained action="…">` on the `<a>`
(see `features/recorder/CaptureDetail.tsx`). A link that only goes somewhere needs nothing.

## 2. Wire the control

Wrap the field, label included, so the help sits after it and never inside the label:

```tsx
<Explained id="chat.sampling.temperature">
  {control => <label className="field">
    <span className="field__label">Temperature</span>
    <input {...control} type="number" … />
  </label>}
</Explained>
```

`control` holds `data-explain` (or `data-action` with `<Explained action="…">`) and
`aria-describedby`. Only the element that spreads `{...control}` is linked; another
control nested inside the wrapper is not. If the control has its own description too,
put both ids in `aria-describedby`. A row that lays out its help elsewhere uses
`useExplained(id)` and `<ControlHelp {...help} />`, and writes `data-explain="<id>"` (or
`data-action`) on the control literally, so the inventory script can see it (see
`features/train/SettingRow.tsx`, `BreakIt.tsx` and `TwentySnapshots` in `TrainForm.tsx`).
**Every linked control must have its `ControlHelp` drawn**: a `data-action` with no help
on the page is caught only by the render check below.

**One of several alike controls** (a checkbox per row) keeps the entry's label as the
first part of its name and adds what tells it apart, with `aria-labelledby`: first an
element whose text is exactly the label (the column header, or a `hidden` span), then the
row's header, so a screen reader hears "Include notes/a.md" rather than "Include" on
every row. The help is drawn once above the table and named in each control's
`aria-describedby`. See `features/datasets/ArchiveUpload.tsx` and `features/runs/RunList.tsx`.

**A shared component whose meaning depends on the caller** takes the id from the caller
as a literal prop: `TokenStrip` (and `LessonTokenStrip`) with `onSelect` needs
`explain="…"` (a setting); `BarList` and `SignedBars` with `onSelect` need `action="…"`,
or `noExplain="selection"` (or `view`, `navigation`) when choosing a row only changes what
is shown, with its line in `exempt/<feature>.json`. TypeScript refuses `onSelect` without
one. The inventory script (`PASSED_LINKS`) records each call site as the control it
draws, so every caller is checked; the component draws the help. A strip whose name must
vary keeps a fixed `label` (the entry's) and puts the rest in `qualifier`; several strips
with one explanation share one help the caller draws (`sharedHelp`, see
`features/chat/Transcript.tsx`). A computed id is refused everywhere else.

A button that only navigates, discloses, pages or changes what is shown gets
`data-no-explain="navigation"` (or `disclosure`, `paging`, `view`, `selection`) instead
of an entry, and a line in `exempt/<feature>.json`:

```json
{ "<file> :: <component> :: button :: <label>": { "count": 1, "reason": "paging", "why": "Shows the next 20 rows already fetched." } }
```

The key is the one the drift test prints. Controls cannot be exempted, nor can a submit
button or a button whose click handler looks as if it acts. The inventory script reads
the handler's code without its comments or the text of its strings: a function it calls
(or the handler itself, `onClick={save}`) acts when any word of its name is a verb such
as save, start, delete, send, copy, export, reset or mutate (`handleSave(`,
`mutation.mutate(`), except a React state setter (`setPageStart(`), whose argument is not
read either; any other name acts when its first word is one (`startRun`), not a later
word (`pageStart`, `byte_start`) or an object key (`{ cancelRefetch: false }`).

A tab, a disclosure (`aria-expanded`) and a button that calls `navigate(` need nothing
only while their handler does not act and, for a disclosure or navigation, calls nothing
but state setters, `navigate` and focus (a helper such as `toggleRow` may read from the
server first, so it is not taken on trust). A disclosure
that downloads at once or a confirmation that deletes and then navigates needs an entry;
one that reads something from the lab's own server to show it needs an entry or a
`data-no-explain` reason.

## 3. Find the truth in the code

Follow the value from the control through `web/src/api` to `server/modellab`, to the
line where it takes effect: the training loop, the model config, the optimiser, the
scheduler, the data loader, the route that validates it. Read the validator for the
range, the default's definition and its comment for `defaultWhy`, and
`docs/experiments.md` and `docs/experiments-results.json` for measurements.

## What not to write

- No invented numbers. A number is a measurement only if the repository records it
  (say where and on what machine), or the screen supplies it live.
- No description from the setting's name. Read what the code does with the value.
- No claim about industry practice, and no outside name, without a source you can cite
  (the glossary entry gives it).
- No "cannot be deleted" or "no button removes it" without checking
  `server/modellab/deletion_kinds.py` and the screen; `web/src/content/permanence.test.ts`
  fails until the sentence is listed in `permanence-allowlist.json` with why it holds.
- No hover-only text, no help inside a label, button or link, no colours or sizes
  outside `app/tokens.css`. British spelling, sentence case, plain words.

## 4. Glossary entries

`docs/glossary.md` is shared, so while several agents work at once you do not edit it. Put each new entry in
`glossary-additions/<feature>.md`, in the glossary's own format (`### Name (alias)`,
then the definition; for an outside name, its source). The drift test accepts your
`term` if it is in the glossary or in your additions file, checks that each addition has
a definition, and fails once a name is in the glossary too, so the duplicate is removed.
The file is not shipped: until the coordinator moves the entries into
`docs/glossary.md` (and deletes the file), the help shows the term without a link.

## 5. Run the tests

```bash
cd web
CONTROLS_FEATURE=<feature> pnpm exec vitest run src/content/controls      # your feature only
UPDATE_CONTROLS_REGISTRY=<feature> CONTROLS_FEATURE=<feature> pnpm exec vitest run src/content/controls   # after changing entries
cd ../server && uv run pytest tests/test_controls_registry.py -q -n 0
```

Your feature's tests load only your `<feature>.ts`; a link into another feature is
checked against that feature's `registry/<feature>.json`, so another agent's
half-written file does not fail your run. A `.tsx` file that does not parse fails only
its own feature.

The rule is simple: every control, every acting button and every link that downloads
or exports is linked to an entry, or is a button exempted with a counted reason. There is no pending list.

In your screen's test, after drawing the screen in its usual state, call
`expectEveryControlExplained()` from `web/src/test/explained.ts`. It checks that every
`[data-explain]` and `[data-action]` element is described by the short line inside
`[data-help-for="<same id>"]`, and that each setting is named as its entry's label (or
one of its choices). Every batch must call it in its screen's test. Then run your
screen's own tests and the full web gate.

## 6. After wiring a control: tests

Every explained control now has a help button named "Help with <label>" and a help
region named "About <label>". Those names are right for screen-reader users, so keep
them; but each one contains the control's own name, so a query that matches by
substring finds two or three elements and fails.

- **Playwright matches by substring unless told otherwise.** `getByLabel("Model kind")`
  and `getByRole("button", { name: "Start training" })` now fail in strict mode. Write
  `getByRole("button", { name: "Start training", exact: true })` and
  `getByLabel("Updates", { exact: true })`. For a `<select>` inside its `<label>`, the
  label's text includes the options, so `getByLabel(…, { exact: true })` finds nothing:
  use `getByRole("combobox", { name: "Model kind", exact: true })`. A regular expression
  for a name must be anchored: `/^(Start encoder training|Add encoder to the queue)$/`.
  A helper such as `const button = (name: string) => page.getByRole("button", { name })`
  must pass `exact: true`.
- **Testing Library (Vitest) is exact by default** for a string: `getByLabelText("Model kind")`
  and `getByRole("button", { name: "Start training" })` are safe. Unsafe forms are
  `{ exact: false }` and an unanchored regular expression (`{ name: /Start training/ }`).

Each batch must run the end-to-end specs that touch its screens, from the repository root:

```bash
grep -ln "<route or label>" e2e/*.spec.ts      # for example "/train" or "Model kind"
pnpm --dir e2e exec playwright test <names…> --trace off   # names without "e2e/", such as lab.spec.ts
```

It builds the web app and starts its own server on a spare port with a temporary data
folder. The whole suite (`pnpm --dir e2e exec playwright test --trace off`) takes about
seven minutes.
