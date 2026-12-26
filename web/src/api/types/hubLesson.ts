/**
 * The Hub lesson's wire records (lab-5rj.4).
 *
 * `HubLessonStatus` is `GET /api/hub-lesson` as `server/modellab/hub_lesson/routes.py`
 * `status` sends it: `catalogue.recorded()` (the manifest's dataclasses through
 * `asdict`), the two `assets.files_state` values with `file_downloads`, `downloads_off`,
 * `catalogue.local_tools()` and `latest_run`. The POST replies are `assets.py`'s and
 * `hub_check.py`'s. `fixtures/status.json` and `fixtures/check.json` are the real replies,
 * kept equal to the routes by server tests.
 */

/** Where the model's files or the example picture are (`catalogue.FilesState`). */
export type FilesState = "absent" | "downloading" | "verifying" | "ready" | "failed" | "changed";

/** `catalogue.PinnedFile`. */
export interface PinnedFile {
  name: string;
  bytes: number;
  sha256: string;
  upstream_algorithm: "sha256" | "git";
  upstream_digest: string;
}

/** `catalogue.ModelFacts`: what was read from the Hub on `recorded_on`. */
export interface ModelFacts {
  repository: string;
  revision: string;
  licence: string;
  /** The Hub's `license:` tag. */
  licence_tag: string;
  licence_url: string;
  task_tag: string;
  library: string;
  /** false, or the Hub's kind of gating. */
  gated: false | "manual" | "auto";
  runs_in_lab: boolean;
  reason_not_run: string | null;
  /** What the lab downloads; empty for a model it does not run. */
  files: PinnedFile[];
  /** The files' sum; for a model not run, its weights file as recorded. */
  total_bytes: number;
  minimum_transformers: string;
}

/** `catalogue.PinnedExcerpt`. */
export interface PinnedExcerpt {
  tag: string;
  path: string;
  first_line: number;
  last_line: number;
  bytes: number;
  sha256: string;
  local_path: string;
}

/** `catalogue.PinnedPicture`: the example picture and its attribution. */
export interface PinnedPicture {
  url: string;
  bytes: number;
  sha256: string;
  title: string;
  author: string;
  source_page: string;
  licence: string;
  licence_url: string;
}

/** `catalogue.CardHeading`. */
export interface CardHeading {
  level: number;
  text: string;
}

/** `catalogue.TourModel`: one row of the tour of kinds of model. */
export interface TourModel {
  kind: string;
  repository: string;
  revision_prefix: string;
  licence: string;
  weights_bytes: number;
  in_lab: boolean;
}

/** A stage the run has finished, with its measured seconds (`hub_lesson.stage` events carry the same). */
export interface RunStage {
  name: "check_model_files" | "start_process" | "load_processor" | "load_model" | "prepare" | "call" | "post";
  seconds: number;
}

/** The latest run's summary (`runs.Run.summary` on the server); null until a run exists.
 * `stage` is the stage under way while running ("running_model" while the model process works,
 * whose own stages arrive with its reply), null once it ended. */
export interface RunSummary {
  id: string;
  state: "running" | "finished" | "stopped" | "failed" | "teardown_unconfirmed";
  stage: string | null;
  stages: RunStage[];
  error: { code: string; message: string; hint: string | null } | null;
}

/** One of the model process's own stages, as its reply records it (`clipseg_segment.Stage`). */
export interface ReplyStage {
  name: string;
  seconds: number;
  shapes: Record<string, number[]>;
  dtypes: Record<string, string>;
}

/** The model process's reply (`examples/hub_models/child.py`, protocol 1). It carries no metadata of the picture. */
export interface ChildReply {
  protocol: number;
  ok: true;
  /** The picture's size after its EXIF rotation, as the model process opened it: draw at this size. */
  image_width: number;
  image_height: number;
  grid: number;
  phrases: number;
  token_counts: number[];
  logits_min: number[];
  logits_max: number[];
  stages: ReplyStage[];
  versions: Record<string, string>;
  classes: { tokenizer: string; image_processor: string };
}

/** `GET /api/hub-lesson/runs/latest` (`runs.HubRuns.latest`); 404 `hub_run_absent` when there is none. */
export interface RunResult extends RunSummary {
  picture: "own" | "example";
  phrases: string[];
  picture_type: "png" | "jpeg";
  /** From the picture's header, before any EXIF rotation: not the size to draw at. */
  picture_width: number;
  picture_height: number;
  /** Seconds since 1970, from the lab's clock. */
  started_at: number;
  finished_at: number | null;
  /** Null until the run finished. */
  reply: ChildReply | null;
  /** Base64 of the scores, float32 little-endian, phrases × 352 × 352; null until the run finished. */
  maps: string | null;
  peak_rss_bytes: number | null;
  rss_sample_count: number | null;
  sample_interval_ms: number;
  seconds: number | null;
  device: string;
  model_revision: string;
  limits: { deadline_seconds: number; rss_backstop_bytes: number };
}

/** The run's events on the lab's event stream: neither carries the picture or a phrase. */
export type HubLessonEvent =
  | { type: "hub_lesson.stage"; run_id: string; stage: RunStage["name"]; seconds: number }
  | { type: "hub_lesson.run"; run: RunSummary | null };

/** `GET /api/hub-lesson`. */
export interface HubLessonStatus {
  recorded_on: string;
  models: Record<string, ModelFacts>;
  examples: Record<string, PinnedExcerpt>;
  example_picture: PinnedPicture;
  sam3_card: { recorded_on: string; source_page: string; headings: CardHeading[] };
  tour: TourModel[];
  model_files: FilesState;
  picture: FilesState;
  /** Each kind's Downloads entries from its latest press, and why it failed, if it did. */
  file_downloads: Record<"model" | "picture", { downloads: string[]; error: string | null }>;
  /** True only in the lab's Docker container, where the server refuses both downloads. */
  downloads_off: boolean;
  /** `present` only when `python` is a full path to a file; a relative `MODELLAB_HUB_MODELS_PYTHON` is refused (`absolute: false`). */
  environment: { present: boolean; absolute: boolean; python: string };
  /** Whether `/usr/bin/sandbox-exec` is here: step 3 runs only where it is. */
  sandbox: boolean;
  /** Where step 4's commands find things on this computer (`assets.paths`): shown to the person, never logged. */
  paths: { lab_folder: string; model_folder: string; example_picture: string };
  latest_run: RunSummary | null;
}

/** `POST /api/hub-lesson/download` and `/picture`; `[]` when the files are already checked. */
export interface DownloadsStarted {
  downloads: string[];
}

/** One fact compared by `POST /api/hub-lesson/check`: "Revision", "Gated", "Licence tag", "Task tag",
 * "Library", then per pinned file "<name> size" and "<name> SHA-256" or "<name> git blob". `now` is null
 * when the Hub's reply did not say, or there was no reply. */
export interface CheckedFact {
  name: string;
  recorded: unknown;
  now: unknown;
  same: boolean;
}

/** `POST /api/hub-lesson/check`. A model the Hub did not answer for has `reachable: false`, every fact's `now` null. */
export interface HubCheck {
  checked_at: string;
  models: Record<string, { reachable: boolean; facts: CheckedFact[]; main_revision: string | null }>;
}

/** `GET /api/hub-lesson/card`: the downloaded card's text; 409 `hub_model_not_downloaded` or `hub_model_files_changed`. */
export interface ModelCard {
  text: string;
}

export const CLIPSEG = "CIDAS/clipseg-rd64-refined";
export const SAM3 = "facebook/sam3";
