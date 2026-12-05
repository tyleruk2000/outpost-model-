/**
 * Guides (`/guides`): the contents search and the copy button on code blocks.
 * Written from `web/src/features/guides/Guides.tsx`, `catalogue.ts` and `GuideMarkdown.tsx`.
 */

import type { ControlExplanation } from "./types";

export const guidesControls = {
  "guides.contents.search": {
    kind: "setting",
    label: "Search guides",
    short: "Narrows the guide list to guides whose file path or full text contains every word you type. It searches in this page; nothing is sent anywhere.",
    choices: [
      ["Empty", "Lists every guide."],
      ["One or more words", "Splits what you type at spaces and keeps a guide only if each word appears somewhere in its path or text, ignoring capitals. More words can only shorten the list."],
    ],
    defaultValue: "Empty",
    defaultWhy: "The code records no reason for this default. Observed, not a reason: empty matches every guide, so the full contents show first.",
    range: "Any text. Words are matched as parts of words, so \"token\" also finds \"tokeniser\". With no match the page says \"No guides found\".",
    term: null,
    noTermReason: "A plain text filter on this page; it has no wider name.",
    notMeasured: "A filter, not an amount.",
    source: "web/src/features/guides/Guides.tsx Guides; web/src/features/guides/catalogue.ts searchText",
  },
  "guides.code.copy": {
    kind: "action",
    label: "Copy code",
    does: "Puts this code block's text on this computer's clipboard, replacing what was there.",
    undo: "The text the clipboard held before is replaced and the lab cannot bring it back. Nothing in the lab changes.",
    connectsOut: false,
    source: "web/src/features/guides/GuideMarkdown.tsx GuideCode (navigator.clipboard.writeText)",
  },
} as const satisfies Record<string, ControlExplanation>;
