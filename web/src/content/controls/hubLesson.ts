/**
 * Use a model from the Hub (`/hub-model`): the card step's three presses that connect
 * out (Check the Hub now, Download CLIPSeg, Fetch the example picture) and their Try
 * again. Opening the page connects to nothing.
 *
 * Written from `server/modellab/hub_lesson/` (the pinned manifest and the status
 * route), the plan's interfaces for the download and Hub check routes
 * (`docs/superpowers/plans/2026-12-20-hub-model-lesson.md`, tasks 2 and 3) and
 * `web/src/features/hubLesson/`.
 */

import type { ControlExplanation } from "./types";

const PINNED = "Each file is fetched at the pinned revision 999e0328 and kept only if its size and SHA-256 match the ones the lab recorded; the lab publishes the folder only when all 8 have arrived and match.";
const REMOVE = "Remove the model's folder in Storage. The files are a copy of what is on the Hub; downloading again fetches the same bytes.";

export const hubLessonControls = {
  "hubLesson.card.check": {
    kind: "action",
    label: "Check the Hub now",
    does: "Asks huggingface.co for these two models' public details. Sends no picture and no account.",
    technical: "Four requests, each a GET of the Hub's public model information: /api/models/<repository> and /api/models/<repository>/revision/<pinned revision>, for CLIPSeg and SAM 3. No token and no cookie are sent. The answer is compared fact by fact with what the lab recorded; the lab never moves to a newer revision because of it.",
    undo: "Nothing to undo: it reads, changes nothing in the lab and saves nothing.",
    connectsOut: "huggingface.co, for the two models' public details only",
    source: "web/src/features/hubLesson/queries.ts checkHub; server/modellab/datasets/fetch.py fetch",
  },
  "hubLesson.card.download": {
    kind: "action",
    label: "Download CLIPSeg (604.6 MB)",
    does: "Downloads CLIPSeg's 8 files, 604.6 MB, from huggingface.co through Downloads, which shows the progress and can pause or cancel it.",
    technical: PINNED,
    undo: REMOVE,
    connectsOut: "huggingface.co, for the 8 files of CIDAS/clipseg-rd64-refined at revision 999e0328",
    source: "web/src/features/hubLesson/queries.ts startDownload; server/modellab/downloads/service.py DownloadService.start, check_room",
  },
  "hubLesson.card.retry": {
    kind: "action",
    label: "Try again",
    does: "Starts CLIPSeg's download again through Downloads. A file that failed its check was deleted, so it is fetched from the start.",
    technical: PINNED,
    undo: REMOVE,
    connectsOut: "huggingface.co, for the files of CIDAS/clipseg-rd64-refined at revision 999e0328",
    source: "web/src/features/hubLesson/queries.ts startDownload; server/modellab/downloads/service.py DownloadService.start",
  },
  "hubLesson.card.fetch_picture": {
    kind: "action",
    label: "Fetch the example picture",
    does: "Downloads the library example's picture (173 kB) from images.cocodataset.org through Downloads. The address is plain http, not encrypted, so the lab keeps the file only if its SHA-256 matches the recorded one.",
    technical: "The address is http://images.cocodataset.org/val2017/000000039769.jpg; its https address did not answer when the lesson was written (20 December 2026). The picture is “Cats and remote controllers” by DocChewbacca, licensed CC BY-SA 2.0, and the lesson shows that wherever it draws it.",
    undo: "Remove the picture in Storage; fetching it again downloads the same bytes.",
    connectsOut: "images.cocodataset.org, over plain http, for one picture",
    source: "web/src/features/hubLesson/queries.ts startDownload; server/modellab/downloads/service.py DownloadService.start",
  },
  "hubLesson.card.retry_picture": {
    kind: "action",
    label: "Try again",
    does: "Starts fetching the example picture again through Downloads, from its plain http address, checked by its SHA-256.",
    undo: "Remove the picture in Storage; fetching it again downloads the same bytes.",
    connectsOut: "images.cocodataset.org, over plain http, for one picture",
    source: "web/src/features/hubLesson/queries.ts startDownload; server/modellab/downloads/service.py DownloadService.start",
  },
} as const satisfies Record<string, ControlExplanation>;
