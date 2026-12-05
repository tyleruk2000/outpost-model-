/**
 * The layout around every screen (`web/src/app`): the theme switch in the header.
 * Written from `web/src/app/theme.ts` and `web/src/app/tokens.css`.
 */

import type { ControlExplanation } from "./types";

export const appControls = {
  "app.layout.theme": {
    kind: "setting",
    label: "Theme",
    short: "Chooses the colour set for the lab in this browser: light, dark, or whichever the computer's own setting asks for.",
    choices: [
      ["Auto", "Follows the computer's light or dark setting, and changes with it. Removes the remembered choice."],
      ["Light", "Always the light colours. Remembered in this browser."],
      ["Dark", "Always the dark colours. Remembered in this browser."],
    ],
    defaultValue: "Auto",
    defaultWhy: "The comment in web/src/app/theme.ts says the page follows the system setting until the person picks one; storedTheme returns \"system\" when nothing is remembered.",
    range: "Three choices. Light or Dark is stored in this browser's local storage and marked on the page as data-theme. If the browser blocks storage, the choice lasts only until the page is reloaded (web/src/app/theme.ts applyTheme). It changes colours only: no data, model or setting on the server changes.",
    term: null,
    noTermReason: "A display preference, not a training idea. Auto uses the CSS media feature prefers-color-scheme (web/src/app/tokens.css).",
    notMeasured: "A choice of colours, not an amount.",
    source: "web/src/app/theme.ts applyTheme, storedTheme; web/src/app/tokens.css; web/src/app/Layout.tsx ThemeSwitch",
  },
} as const satisfies Record<string, ControlExplanation>;
