# Explaining a screen's controls

For the agents filling in the other screens. The owner's rule: "I don't want a setting
that doesn't explain exactly what it does." Every control and every button that acts
gets one entry here, shown by one component. The background and the audit are in
`docs/settings-inventory.md`.

## The rule for parallel work

Edit only **your feature's registry file** (`controls/<feature>.ts`) and **your screen's
files**, plus your keys in `pending.json`, your terms in `docs/glossary.md`, and
the generated `registry.json` and `glossaryAnchors.json` (below). Do not edit another feature's file, `index.ts`,
`types.ts`, `ControlHelp.tsx` or the tests; if one needs to change, say so instead.
`pending.json`, `registry.json` and the glossary are shared: change only your own lines,
and expect to merge with others' lines next to yours.

## 1. Add an entry

Create `controls/<feature>.ts` if it does not exist and export
`export const <feature>Controls = { … } as const satisfies Record<string, ControlExplanation>;`.
`index.ts` reads every file in this folder, so nothing else needs to change; an id
registered in two files is an error.

Ids are `<feature>.<screen>.<setting>`, such as `chat.sampling.temperature`. A Train
field the server defines is `train.<kind>.<field name>` (`trainControlId`).

A setting (`kind: "setting"`) needs every field below; TypeScript refuses a missing one
and the drift test refuses an empty one:

| Field | Write |
|---|---|
| `label` | The control's accessible name, exactly. |
| `short` | The always-visible line: what it changes, naming the mechanism ("the number of windows each update averages its gradient over", not "controls training size"). One or two sentences. |
| `up`, `down` | What more and less does, with the cost in memory, time or quality. For a non-numeric control use `choices: [["Label", "what it does"], …]` instead. |
| `defaultValue`, `defaultWhy` | The default, and the reason the code or its comments give. If the code records none, say "The code records no reason for this default." and then the practical effect. |
| `range` | The allowed values and what happens at each limit, or what is refused and how. Take it from the validators. |
| `term` | The real-world name. It must be a heading, or a name in brackets after a heading, in `docs/glossary.md`; add one if it is missing. For a control with no industry name (a view filter), `term: null` with `noTermReason`. |
| `measured` or `notMeasured` | `{ recorded, where }` for a measurement written down in the repository (say which machine and conditions); `{ live }` when the screen passes the number at render time; `{ server: [...], where }` when the server's field text holds it. Otherwise `notMeasured: "why"`. |
| `source` | The server or web file and symbol where the value takes effect. |
| `technical` | Optional extra detail. |

A button that acts (`kind: "action"`) needs `label`, `does` (the visible line), `undo`
(whether and how it can be undone), `connectsOut` (`false`, or where to) and `source`.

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
`aria-describedby`. If the control has its own description too, put both ids in
`aria-describedby`. A row that lays out its help elsewhere uses `useExplained(id)` and
`<ControlHelp {...help} />`, and writes `data-explain="<id>"` on the control literally,
so the inventory script can see it (see `features/train/SettingRow.tsx` and
`BreakIt.tsx`).

A button that only navigates, discloses, pages or changes what is shown gets
`data-no-explain="navigation"` (or `disclosure`, `paging`, `view`, `selection`) instead
of an entry. Controls cannot be exempted.

Then delete the control's key from `pending.json` (or lower its count), and any draft
of it from your feature's drafts.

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
- No claim about industry practice without a source in the repository.
- No hover-only text, no help inside a label, button or link, no colours or sizes
  outside `app/tokens.css`. British spelling, sentence case, plain words.

## 4. Run the tests

```bash
cd web
pnpm vitest run src/content/controls                       # the drift test; prints how many remain
UPDATE_CONTROLS_REGISTRY=1 pnpm vitest run src/content/controls   # after changing entries
cd ../server && uv run pytest tests/test_controls_registry.py -q -n 0
```

`registry.json` (the copy of the registry the server test reads) and
`glossaryAnchors.json` (each term's glossary link, so the component does not load the
glossary) are generated: regenerate them after changing entries and commit them too. Never regenerate `pending.json`: it only
shrinks, by hand. Then run your screen's own tests and the full web gate.
