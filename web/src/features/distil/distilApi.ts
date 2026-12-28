/**
 * The distillation lesson's requests (`server/modellab/distil/routes.py`) and the shapes of
 * their replies, as the server's own code writes them (`lab.py`, `generate.py`, `topics.py`,
 * `funnel.py`, `student_jobs.py`, `experiment.py`). `distilFixture.json` is made through those
 * routes against the tests' scripted stand-in for Ollama (`server/tests/test_distil_fixture.py`)
 * and only tests import it.
 *
 * Opening the screen, the overview, a plan, the sets, their kept lines, the students, Stop,
 * Re-run cleaning, Save as a dataset and training send nothing to Ollama. Check the teacher,
 * Start and Resume of a set, and Score send calls to this computer's Ollama, each only from a
 * press (the server needs the page's header for them).
 *
 * Polling: a set or student is read again while its job goes, and never after an error, an
 * end or the screen closing (react-query stops a query's timer when nothing shows it).
 */
import { queryOptions } from "@tanstack/react-query";
import { api } from "../../api/client";
import type { Paired } from "../../components/passRateStats";

const BASE = "/api/distil";

export type Label = "water" | "food" | "power" | "medical" | "hazard" | "contact" | "other";

export interface LabError { code: string; message: string; hint?: string | null }

export interface Rate {
  k: number; n: number; unit?: "cases"; rate?: number | null;
  low: number | null; high: number | null; shown: boolean;
  reason: "nothing-scored" | "too-few" | "same-request" | null; method: string;
}

export interface Load { load_1m: number | null; cores: number | null }

export interface Candidate {
  name: string; preset: "tiny" | "small"; steps: number; dropout?: number;
  settings: Record<string, number | string>;
}

export interface TrainingTime { candidate: string; threads: number; seconds: number[]; load_1m: number[]; measured: string }

export interface CallLimits { read_seconds: number; overall_seconds: number; max_reply_bytes: number }

export interface Limits {
  calls_per_set: number; lines_per_set: number; template_bytes: number; sets: number; sets_bytes: number;
  set_job_seconds: number; students: number; students_bytes: number; seeds: number; steps: number;
  student_seconds: number; training_job_seconds: number; evaluation_seconds: number; min_lines_per_label: number;
  reference: string; calls: { label: CallLimits; generate: CallLimits; general: CallLimits };
}

export interface TestSplit {
  test_n: number; readable: boolean; reads_in_this_lab: number | null; students: number | null;
  recorded_result_reads: number; about: string; recorded_result_about: string;
}

export interface PlanSettings {
  model: string; repeats: number; count: number; seed: number; template: string;
  temperature: number; top_p: number; num_predict: number;
}

export interface Overview {
  task: {
    labels: Label[]; guide: { label: Label; covers: string }[]; alphabet: string; separator: string; styles: string[];
    generation_template: string; question: string; authored: { dev: number; test: number; outside: number };
  };
  plan_defaults: PlanSettings;
  candidates: Candidate[];
  chosen: string;
  limits: Limits;
  estimates: { training: TrainingTime[]; note: string };
  counts: { sets: number; students: number };
  busy: { set: string | null; teacher: string | null; student: { id: string; kind: "training" | "evaluation" } | null; excluded: string | null };
  teacher_check: TeacherCheck | null;
  test_split: TestSplit;
  contacts: string;
}

export interface TeacherFacts {
  model: string; version: string | null; digest: string | null; parameter_count?: number | null;
  parameter_size?: string | null; quantization_level?: string | null; memory?: { size: number; size_vram: number } | null;
}

export interface CheckRow {
  id: string; query: string; label: Label; tags: string[]; teacher: Label | null; teacher_right: boolean;
  rule: Label; rule_right: boolean; readable: boolean; top_p: number | null;
}

export interface Spread { median: number; min: number; max: number; n: number }

export interface TeacherCheck {
  version: number; split: "dev"; n: number; rows: CheckRow[]; teacher: Rate; rule: Rate; paired: Paired;
  gate: { passed: boolean; verdict: Paired["verdict"]; rule: string };
  per_label: Record<Label, { teacher: Rate; rule: Rate }>;
  confusion: { teacher: Record<string, Record<string, number>>; rule: Record<string, Record<string, number>> };
  readout: { unreadable: number; readable: number; mean_entropy: number | null; uncertain: number; uncertain_share: number | null; uncertain_below: number };
  timing: { lab_ms: Spread | null; ollama_ms: Spread | null; load_ms: Spread | null; basis: string };
  model: string; question: string; prompt_example: string; saved: string;
  conditions: { load_before: number[] | null; load_after: number[] | null; cpu_count: number | null; teacher_before: TeacherFacts | null };
}

export interface Plan {
  settings: PlanSettings; refusals: string[]; calls: number; lines_asked: number | null;
  /** The funnel's steps in the order the code runs them. */
  steps: { id: string; label: string }[];
  first_call: { number: number; label: Label; style: string; repeat: number; prompt: string; body: unknown } | null;
  estimate: {
    generation_seconds: number; labelling_calls: number; labelling_seconds: number; seconds: number; bytes: number;
    basis: { calls: number; generation_seconds: number; labelling_calls: number; labelling_seconds: number; made: string;
      model: string; load_1m: { min: number; max: number }; cores: number; bytes: number;
      generation_call_ms: { median: number }; labelling_call_ms: { median: number } };
    note: string;
  } | null;
  kept: { sets: number; max_sets: number; bytes: number; max_bytes: number };
}

export type SetState = "running" | "stopping" | "stopped" | "complete" | "failed" | "left_running";

export interface SetProgress {
  phase: "generating" | "labelling" | "done" | string; planned: number; generated: number; generation_not_ok: number;
  labelled: number; labelling_not_ok: number; to_label?: number; tokens_per_second?: number | null; load_1m?: number | null;
}

export interface Removal {
  reason: string; count: number; examples: string[];
  pairs?: ({ text: string; group?: string; kept?: string; kept_group?: string; similarity?: number }
    | { text: string; group?: string; protected: string; kind: "dev" | "test" | "outside"; three_grams: number; words: number; measure?: string }
    | { text: string; written_for: Label; teacher: Label })[];
}

export interface Stage {
  id: "plan" | "generate" | "parse" | "exact" | "near" | "protect" | "relabel" | "balance" | "split" | string;
  label: string; state: string; entered: number; left: number; removed: Removal[];
  by_group: Record<string, { entered: number; left: number }>;
  figures: Record<string, number | string | null>;
}

export interface ClosePair { text: string; group: string; protected: string; kind: "dev" | "test" | "outside"; three_grams: number; words: number }

export interface Funnel {
  version: number; cleaning: { near_threshold: number; relabel_filter: boolean }; stages: Stage[];
  leakage: { removed: number; test: number; dev: number; outside: number };
  closest: { three_grams: ClosePair[]; words: ClosePair[] };
  certainty: { before: Certainty; after: Certainty; below: number };
  coverage: {
    lines: number; distinct_words: number; lengths: Record<string, number>; top_words: Record<string, [string, number][]>;
    own_label_name: { training: Record<string, [number, number]>; authored_test: Record<string, [number, number]> };
    test_words_in_training: { found: number; of: number }; by_style: Record<string, number>;
  };
  counts: { train: number; held: number };
  order_note: string; set_id: string; made: string; state: string;
}

export interface Certainty { readable: number; uncertain: number; share: number | null; mean_entropy: number | null }

export interface SavedDataset {
  dataset_id: string; name: string; form: "labelled" | "queries"; lines: number; made: string; title: string;
  licence: { read: boolean; words: string };
}

export interface SetRecord {
  id: string; settings: PlanSettings; calls: number; teacher: TeacherFacts; state: SetState; phase: string;
  created: string; error: LabError | null; progress: SetProgress | null;
  runs: { started: string; ended: string | null; state: string | null; reason: string | null; load_start: Load | null; load_end: Load | null }[];
  funnel?: Funnel | null; datasets?: SavedDataset[]; students?: string[];
}

export interface SetListed {
  id: string; damaged?: boolean; error?: LabError | null; created?: string; state?: SetState; phase?: string; calls?: number;
  teacher?: { model: string | null; digest: string | null; version: string | null };
  progress?: SetProgress | null; counts?: { train: number; held: number } | null; students?: string[];
}

export interface Lines {
  set_id: string; split: "train" | "held" | "all"; label: Label | null; total: number; kept: number; offset: number; limit: number;
  lines: { text: string; label: Label; written_for: Label | null; split: "train" | "held"; call: number; style: string; top_p: number | null }[];
}

export type StudentState = "queued" | "training" | "stopping" | "complete" | "stopped" | "failed" | "left_running";

export interface CurvePoint { step: number; loss: number | null; dev_right: number; dev_n: number; held_right: number; held_n: number }

export interface ArmRecord {
  arm: "hard" | "soft"; seed: number; curve: CurvePoint[]; seconds: number; steps_done: number; ended: string;
  threads: number; parameters: number; weight_bytes: number;
}

export interface ScoredModel {
  name: string; test: { overall: Rate; by_label: Record<string, Rate>; by_tag: Record<string, Rate>; confusion?: Confusion; unreadable?: number };
  minus_teacher?: Paired; agreement_with_teacher?: Rate; teacher_written?: Rate | { graded: string };
  copied?: Copied;
}

export interface Result {
  test_n: number; dev_n: number; held_n: number; models: Record<string, ScoredModel>;
  comparisons: {
    teacher_minus_rule: Paired; word_counts_hard_minus_rule: Paired; word_counts_soft_minus_hard?: Paired;
    gpt_hard_minus_word_counts_hard: Record<string, Paired>; gpt_hard_minus_rule: Record<string, Paired>;
    soft_against_hard?: { by_seed: Record<string, Paired>; sentence: string; note: string | null };
    median_hard_seed: number;
  };
  gpt_hard_seeds: { seeds: number[]; median_seed: number; note: string | null };
  trade?: { gpt: { parameters: number; bytes_as_32_bit: number; time: { ms: Spread; threads: number } } };
  reference_error?: LabError;
  /** Outside the task, per model: for each kind of string ("nonsense", "not in library") the share labelled other and
   * the mean top probability; also the general requests and the answers (`experiment.final`). Read through `outsideOf`. */
  lost?: Record<string, unknown>;
  teacher: TeacherFacts; change: string | null; made: string; test_split_read_in_this_lab: number; about: string;
}

export interface StudentRecord {
  id: string; set_id: string; created: string; candidate: string; steps_changed: boolean;
  settings: Record<string, number | string> & { steps: number; preset: string };
  plan: { arm: "hard" | "soft"; seed: number }[]; state: StudentState; error: LabError | null;
  teacher: { model: string; version: string | null; digest: string | null };
  rows: { train: number; held: number; sha256: string };
  runs: { started: string; ended: string | null; state: string | null; reason: string | null; load_start: Load | null; load_end: Load | null; threads: number }[];
  arms: Record<string, ArmRecord>;
  evaluation: { state: "running" | "complete" | "failed"; started: string; ended: string | null; options: { general: boolean; reference: boolean };
    change: string | null; error: LabError | null } | null;
  progress: ({ state?: string; done?: number | null; of?: number | null; arm?: "hard" | "soft"; seed?: number; step?: number; steps?: number;
    curve?: CurvePoint[]; stage?: string }) | null;
  result: Result | null;
  test_reads: { at: string; configuration_sha256: string; change?: string | null }[] | null;
  test_split: TestSplit;
}

export interface StudentListed {
  id: string; damaged?: boolean; error?: LabError | null; set_id?: string; created?: string; candidate?: string;
  state?: StudentState; plan?: { arm: string; seed: number }[]; arms_done?: string[];
  evaluation?: "running" | "complete" | "failed" | null; test_reads?: number | null;
}

/** Counts of (hand label, label given) on a split: `evaluate.accuracy`'s `confusion`; "none" for no answer. */
export type Confusion = Record<string, Record<string, number>>;

/** What a student copied of the teacher on the queries the teacher got wrong (`evaluate.copied`, counts only). */
export interface Copied { teacher_errors: number; same_wrong_label: number; other_wrong_label: number; right: number; both_wrong: number; expected_same_if_even: number | null }

/** The teacher's listed tokens where the label's value starts, and what the read-out made of them (`teacher.token_view`). */
export interface TokenView {
  position: number | null; label: Label | null; content: string;
  tokens: { text: string; logprob: number; p: number; label: Label | null }[];
  raw: Record<string, number>; listed: number; unlisted: number; unmatched: number;
  distribution: Record<string, number> | null; top: Label | null; top_p: number | null; entropy: number | null;
  readable: boolean; ambiguous: string[];
}

/** One entry of a set's journals (`GET /api/distil/sets/{id}/entries/{kind}/{number}`, `lab.entry`). */
export interface JournalEntry {
  set_id: string; kind: "generate" | "label"; number: number; of: number;
  fields: { call?: number; meta?: Record<string, unknown>; options?: Record<string, unknown>; text?: string };
  request: string | null; request_sha256: string | null; matches_journal: boolean;
  reply: string | null; reply_sha256: string | null; reply_bytes: number | null;
  ended: string | null; status: number | null; error: unknown; lab_ms: number | null;
  metrics: Record<string, number | null> | null; at: string | null; load_1m: number | null;
  tokens: TokenView | null; contacts: string;
}

export interface DatasetSaved { dataset: { id: string; name: string; status: string }; saved: SavedDataset }

// ---- queries ----

export const distilKey = ["distil"] as const;
const SET_RUNNING: readonly string[] = ["running", "stopping"];
const STUDENT_RUNNING: readonly string[] = ["queued", "training", "stopping"];

/** A set's job is going (its state), so the page reads it again. */
export const setGoing = (state: string | undefined) => !!state && SET_RUNNING.includes(state);
/** A student's training or scoring is going, so the page reads it again. */
export const studentGoing = (record: Pick<StudentRecord, "state" | "evaluation"> | undefined) =>
  !!record && (STUDENT_RUNNING.includes(record.state) || record.evaluation?.state === "running");

export const POLL_MS = 1500;

export const overviewQuery = queryOptions({
  queryKey: [...distilKey, "overview"],
  queryFn: ({ signal }) => api.get<Overview>(`${BASE}/overview`, { signal }),
  refetchInterval: ({ state }) => state.status !== "error" && state.data
    && (state.data.busy.set || state.data.busy.teacher || state.data.busy.student) ? POLL_MS * 2 : false,
});

export const setsQuery = queryOptions({
  queryKey: [...distilKey, "sets"],
  queryFn: ({ signal }) => api.get<SetListed[]>(`${BASE}/sets`, { signal }),
});

export const studentsQuery = queryOptions({
  queryKey: [...distilKey, "students"],
  queryFn: ({ signal }) => api.get<StudentListed[]>(`${BASE}/students`, { signal }),
});

export const setQuery = (id: string) => queryOptions({
  queryKey: [...distilKey, "set", id],
  queryFn: ({ signal }) => api.get<SetRecord>(`${BASE}/sets/${encodeURIComponent(id)}`, { signal }),
  refetchInterval: ({ state }) => state.status !== "error" && setGoing(state.data?.state) ? POLL_MS : false,
});

export const linesQuery = (id: string, split: Lines["split"], label: Label | null, offset: number, limit = 50) => queryOptions({
  queryKey: [...distilKey, "set", id, "lines", split, label, offset, limit],
  queryFn: ({ signal }) => {
    const params = new URLSearchParams({ split, offset: String(offset), limit: String(limit) });
    if (label) params.set("label", label);
    return api.get<Lines>(`${BASE}/sets/${encodeURIComponent(id)}/lines?${params}`, { signal });
  },
});

export const studentQuery = (id: string) => queryOptions({
  queryKey: [...distilKey, "student", id],
  queryFn: ({ signal }) => api.get<StudentRecord>(`${BASE}/students/${encodeURIComponent(id)}`, { signal }),
  refetchInterval: ({ state }) => state.status !== "error" && studentGoing(state.data) ? POLL_MS : false,
});

export const entryQuery = (id: string, kind: JournalEntry["kind"], number: number) => queryOptions({
  queryKey: [...distilKey, "set", id, "entry", kind, number],
  queryFn: ({ signal }) => api.get<JournalEntry>(`${BASE}/sets/${encodeURIComponent(id)}/entries/${kind}/${number}`, { signal }),
});

// ---- presses ----

export type PlanBody = Partial<PlanSettings>;
export const planSet = (body: PlanBody) => api.post<Plan>(`${BASE}/plan`, body);
export const checkTeacher = () => api.post<TeacherCheck>(`${BASE}/teacher-check`, {});
export const startSet = (body: PlanBody) => api.post<SetRecord>(`${BASE}/sets`, body);
export const stopSet = (id: string) => api.post<SetRecord>(`${BASE}/sets/${encodeURIComponent(id)}/stop`, {});
export const resumeSet = (id: string) => api.post<SetRecord>(`${BASE}/sets/${encodeURIComponent(id)}/resume`, {});
export const cleanSet = (id: string, body: { near_threshold?: number; relabel_filter?: boolean }) =>
  api.post<Funnel>(`${BASE}/sets/${encodeURIComponent(id)}/clean`, body);
export const saveDataset = (id: string, body: { form: "labelled" | "queries"; name?: string }) =>
  api.post<DatasetSaved>(`${BASE}/sets/${encodeURIComponent(id)}/dataset`, body);
export interface StudentBody { set_id: string; candidate?: string; steps?: number; seeds?: number; arms?: "hard" | "both" }
export const startStudent = (body: StudentBody) => api.post<StudentRecord>(`${BASE}/students`, body);
export const stopStudent = (id: string) => api.post<StudentRecord>(`${BASE}/students/${encodeURIComponent(id)}/stop`, {});
export const resumeStudent = (id: string) => api.post<StudentRecord>(`${BASE}/students/${encodeURIComponent(id)}/resume`, {});
export interface ScoreBody { include_teacher_general?: boolean; include_small_reference?: boolean; change?: string }
export const scoreStudent = (id: string, body: ScoreBody) => api.post<StudentRecord>(`${BASE}/students/${encodeURIComponent(id)}/evaluate`, body);
