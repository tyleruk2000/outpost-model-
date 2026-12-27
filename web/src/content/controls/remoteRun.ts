/**
 * Train → Run elsewhere (`/train/run-elsewhere`, lab-4gh.10): the one press that acts,
 * Export for Workers AI. It is offered only beside a saved adapter whose recipe meets every
 * stated rule, which no adapter the lab trains does today. Nothing on the page connects out.
 *
 * Written from `server/modellab/remote_run/export.py`, `routes.py` and
 * `web/src/features/remoteRun/`.
 */

import type { ControlExplanation } from "./types";

export const remoteRunControls = {
  "remoteRun.export.start": {
    kind: "action",
    label: "Export for Workers AI",
    does: "Writes this adapter as the two files Workers AI asks for, in float16, into the lab's data folder, after checking every recorded rule; then reads them back and checks them again. Sends nothing.",
    technical: "If any check fails, nothing is kept: the files are written into a hidden folder that is renamed into place only when every check has passed, and never over another export. The tensor names and the number type follow PEFT's own adapter files; Cloudflare's pages do not state them.",
    undo: "Delete the export in Storage, under Other saved records. Nothing was sent, so there is nothing to undo elsewhere.",
    connectsOut: false,
    source: "server/modellab/remote_run/routes.py make_export; server/modellab/remote_run/export.py export, _planned, _after; server/modellab/remote_run/peft_format.py write_safetensors",
  },
} as const satisfies Record<string, ControlExplanation>;
