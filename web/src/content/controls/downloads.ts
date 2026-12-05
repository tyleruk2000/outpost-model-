/**
 * Downloads and tasks (`/downloads`, `/downloads/:id`): the shared download settings,
 * the bulk and per-download controls, and set-aside records.
 *
 * Written from `server/modellab/downloads/` (`routes.py`, `service.py`, `records.py`,
 * `fetcher.py`). Nothing here has been measured on this computer.
 */

import type { ControlExplanation } from "./types";

const NO_REASON = "The code records no reason for this default.";

export const downloadsControls = {
  "downloads.settings.location": {
    kind: "setting",
    label: "Location for new downloads",
    short: "The folder where downloads added from now on write their partial file and their checked file: the lab data folder, or a storage location registered under Storage.",
    choices: [
      ["Lab data folder", "Writes into the downloads folder inside the lab's data folder."],
      ["A registered location", "Writes onto that drive. It must be connected when saved: a disconnected one is listed but cannot be chosen, and the server refuses it. Its speed is whatever that drive and its connection give."],
    ],
    defaultValue: "Lab data folder",
    defaultWhy: `${NO_REASON} Observed, not a reason: a fresh lab has no other location registered.`,
    range: "\"local\" or the 32-character id of a registered location the server can reach now; anything else is refused. Downloads already added keep the location they started with.",
    term: null,
    noTermReason: "The lab's own name for where a download is written; it has no wider name.",
    notMeasured: "Storage's Test speed button measures a location's read and write speed; this list does not show it.",
    source: "server/modellab/downloads/service.py DownloadService.update_settings; server/modellab/downloads/routes.py SettingsChange",
  },
  "downloads.settings.concurrency": {
    kind: "setting",
    label: "Downloads at once",
    short: "How many transfer slots the download queue has: the queue starts the next waiting download only while fewer than this many are running.",
    up: "More files transfer side by side, each getting part of the connection and the speed limit. More files are open and more partial files are being written at once.",
    down: "Fewer at once; the rest wait their turn in queue order. Lowering it does not stop a download already running: it finishes, and the next one starts only when a slot is free.",
    defaultValue: "2",
    defaultWhy: `${NO_REASON} Observed, not a reason: it is the value in DEFAULT_SETTINGS (server/modellab/downloads/records.py), which has no comment.`,
    range: "Whole numbers from 1 to 8 (MAX_CONCURRENCY). The list offers only those, and the server refuses anything else. A stored value outside them falls back to 2.",
    term: "Concurrent downloads",
    notMeasured: "No experiment has measured how the number of slots changes the total speed.",
    source: "server/modellab/downloads/service.py DownloadService._admit; server/modellab/downloads/plan.py forecast_queue",
  },
  "downloads.settings.rate": {
    kind: "setting",
    label: "Shared speed limit (kB/s)",
    short: "One cap on the combined rate of every running download, in thousands of bytes a second. Each transfer asks the shared limiter before passing bytes and waits as long as it says.",
    up: "A higher cap lets downloads use more of the connection, leaving less for everything else on this computer and network.",
    down: "Downloads take longer in proportion; the network stays freer for other work. Blank removes the cap.",
    defaultValue: "Blank: no limit",
    defaultWhy: `${NO_REASON} Observed, not a reason: it is the value in DEFAULT_SETTINGS (server/modellab/downloads/records.py), which has no comment.`,
    range: "Blank, or at least 16 kB/s (16,000 bytes a second), the server's lowest: its comment calls that \"one slice of a transfer a second\" (MIN_RATE_LIMIT). Lower values are refused. The screen multiplies by 1,000 and rounds to whole bytes. Up to a quarter of a second's worth may pass at once, so the rate over a short moment can exceed the cap.",
    term: "Speed limit",
    notMeasured: "No experiment has measured downloads under a limit.",
    source: "server/modellab/downloads/service.py RateLimiter; server/modellab/downloads/records.py MIN_RATE_LIMIT",
  },
  "downloads.settings.save": {
    kind: "action",
    label: "Save settings",
    does: "Saves the changed fields for every download. A new speed limit applies at once to transfers already running; a new number of slots takes effect as slots free; a new location applies only to downloads added afterwards.",
    undo: "Change the fields back and save again.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.update_settings",
  },
  "downloads.bulk.pause": {
    kind: "action",
    label: "Pause all",
    does: "Pauses every download that is queued, running or being checked. Each running transfer stops and keeps its partial file.",
    undo: "Resume all, or Resume on one download, puts them back in the queue.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.pause_all",
  },
  "downloads.bulk.resume": {
    kind: "action",
    label: "Resume all",
    does: "Puts every paused download back in the queue. As slots free, each one contacts its source again and asks for the rest of the file, from the byte it reached if the source supports that, else from the start.",
    undo: "Pause all stops them again; bytes already fetched stay in the partial files.",
    connectsOut: "Yes: the web server each paused download comes from.",
    source: "server/modellab/downloads/service.py DownloadService.resume_all; server/modellab/downloads/fetcher.py (the Range request)",
  },
  "downloads.item.pause": {
    kind: "action",
    label: "Pause",
    does: "Stops this download after it was queued, running or being checked, and keeps its partial file. It stays out of the queue until resumed.",
    undo: "Resume puts it back in the queue.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.pause",
  },
  "downloads.item.resume": {
    kind: "action",
    label: "Resume",
    does: "Puts this paused download back in the queue. When a slot is free it contacts the source again and asks for the rest, from the byte it reached if the source supports that, else from the start.",
    undo: "Pause stops it again.",
    connectsOut: "Yes: the web server this download comes from.",
    source: "server/modellab/downloads/service.py DownloadService.resume; server/modellab/downloads/fetcher.py",
  },
  "downloads.item.retry": {
    kind: "action",
    label: "Retry",
    does: "Puts a download that needs attention back in the queue with its count of failed attempts reset to 0. It first checks that the rest of the file still fits on the disk with the reserve left free, and refuses if not.",
    undo: "Pause or Cancel download stops it again.",
    connectsOut: "Yes: the web server this download comes from.",
    source: "server/modellab/downloads/service.py DownloadService.retry, check_room",
  },
  "downloads.item.cancel": {
    kind: "action",
    label: "Cancel download",
    does: "Stops this download for good and deletes its partial file (only the lab's own file in its own folder). The record moves to the history as cancelled.",
    undo: "It cannot be undone. Bytes already fetched are deleted; to get the file, make the dataset that asked for it again.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.cancel",
  },
  "downloads.item.remove": {
    kind: "action",
    label: "Remove from history",
    does: "Deletes this finished download's record and its file, if the file is still in the downloads folder; a file already moved into a dataset is the dataset's and stays. Refused while a dataset being made is using it.",
    undo: "It cannot be undone.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.remove",
  },
  "downloads.set_aside.remove": {
    kind: "action",
    label: "Confirm removal",
    does: "Deletes a record the lab set aside at start-up because its record could not be used (a field of the wrong kind, for example), with that download's own folder and any partial file in it. Nothing outside that folder is touched.",
    undo: "It cannot be undone.",
    connectsOut: false,
    source: "server/modellab/downloads/service.py DownloadService.remove_set_aside",
  },
} as const satisfies Record<string, ControlExplanation>;
