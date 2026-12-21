/**
 * The Hub lesson's wire records (lab-5rj.4).
 *
 * `HubLessonStatus` is `GET /api/hub-lesson` as `server/modellab/hub_lesson/routes.py`
 * `status` sends it: `catalogue.recorded()` (the manifest's dataclasses through
 * `asdict`), the two `files_state` values, `catalogue.local_tools()` and `latest_run`.
 * The POST replies are the plan's interfaces for tasks 2 and 3
 * (`docs/superpowers/plans/2026-12-20-hub-model-lesson.md`), which own those routes.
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

/** The latest run's summary (plan task 5's `RunSummary`); null until a run exists. */
export interface RunSummary {
  id: string;
  state: "running" | "finished" | "stopped" | "failed" | "teardown_unconfirmed";
  stage: string | null;
  error: { code: string; message: string; hint: string | null } | null;
}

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
  environment: { present: boolean; python: string };
  sandbox: boolean;
  latest_run: RunSummary | null;
}

/** `POST /api/hub-lesson/download` and `/picture` (plan task 2). */
export interface DownloadsStarted {
  downloads: string[];
}

/** One fact compared by `POST /api/hub-lesson/check` (plan task 3). */
export interface CheckedFact {
  name: string;
  recorded: unknown;
  now: unknown;
  same: boolean;
}

/** `POST /api/hub-lesson/check` (plan task 3). */
export interface HubCheck {
  checked_at: string;
  models: Record<string, { reachable: boolean; facts: CheckedFact[]; main_revision: string | null }>;
}

/** `GET /api/hub-lesson/card`: the downloaded card's text (see the plan's Deviations). */
export interface ModelCard {
  text: string;
}

export const CLIPSEG = "CIDAS/clipseg-rd64-refined";
export const SAM3 = "facebook/sam3";
