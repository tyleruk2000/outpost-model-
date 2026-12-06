/** The worked-steps exercise's server calls and shapes (`server/modellab/thinking/steps.py`, `steps_runs.py`). */
import { api } from "../../api/client";

export type Form = "direct" | "steps" | "filler";
export const FORMS: Form[] = ["direct", "steps", "filler"];

/** Counts out of `checked` held-back problems at one point in training. */
export interface Score {
  checked: number; right: number; followed: number; wrote_steps: number; steps_right: number; agrees: number;
}
export interface CurvePoint extends Score { step: number; loss: number | null }

export interface Answer {
  a: number; b: number; text: string; answer: number | null; right: boolean; followed: boolean;
  steps_right?: boolean; steps_answer?: number | null; agrees?: boolean;
}

export interface Arm {
  form: Form; seed: number; steps: number; curve: CurvePoint[]; final: CurvePoint; answers: Answer[];
  tokens_seen: number; characters_per_problem: number; problems_seen: number; train_seconds: number;
  parameters: number; example: string;
}

export interface Settings {
  preset: string; n_layer: number; n_head: number; n_embd: number; block_size: number; batch_size: number;
  learning_rate: number; warmup_steps: number; weight_decay: number; grad_clip: number; dropout: number;
}

/** A finished run: saved by the person, or the fixed one recorded on the machine the lab was built on. */
export interface StepsRecord {
  id?: string; created_at?: string; recorded_at?: string; machine?: string; python?: string; torch: string;
  device: string; threads?: number; steps: number; seeds: number[]; settings: Settings; arms: Arm[];
}

export interface RunRow { id: string; created_at: string; steps: number; seeds: number[]; right: Record<Form, number | null> }

export interface StepsJob {
  id: string; state: "running" | "stopping" | "complete" | "stopped" | "failed"; started_at: string; steps: number;
  seeds: number[]; arm: number; arms: number; form: Form; seed: number; curve: CurvePoint[];
  done: ({ form: Form; seed: number } & CurvePoint)[]; run_id: string | null;
  error: { code: string; message: string; hint: string | null } | null;
}

export interface StepsOverview {
  settings: Settings; step_choices: number[]; max_seeds: number; checks: number; trained_problems: number;
  held_pairs: number; checked: number; examples: Record<Form, string>; recorded: StepsRecord | null;
  runs: RunRow[]; runs_total: number; active: StepsJob | null;
}

const base = "/api/thinking/steps";
export const stepsKey = ["thinking", "steps"] as const;
export const stepsQuery = () => ({ queryKey: stepsKey, queryFn: () => api.get<StepsOverview>(base) });
export const stepsRunQuery = (id: string) => ({
  queryKey: ["thinking", "steps", "run", id] as const, queryFn: () => api.get<StepsRecord>(`${base}/runs/${id}`), enabled: !!id,
});
export const startSteps = (body: { seeds: number; steps: number }) => api.post<StepsJob>(`${base}/runs`, body);
export const readStepsJob = (id: string) => api.get<StepsJob>(`${base}/jobs/${id}`);
export const stopStepsJob = (id: string) => api.delete<StepsJob>(`${base}/jobs/${id}`);

/** The share right as a whole percentage, with the shared number formatting. */
export const percent = (right: number, checked: number) => checked ? `${Math.round((100 * right) / checked)}%` : "—";

/** Each form's share right at the end, over the record's seeds: the mean, the lowest and the highest. */
export function finals(record: StepsRecord): Record<Form, { mean: number; low: number; high: number; n: number }> {
  const out = {} as Record<Form, { mean: number; low: number; high: number; n: number }>;
  for (const form of FORMS) {
    const shares = record.arms.filter(arm => arm.form === form).map(arm => arm.final.right / arm.final.checked);
    out[form] = { mean: shares.reduce((s, v) => s + v, 0) / (shares.length || 1), low: Math.min(...shares), high: Math.max(...shares), n: shares.length };
  }
  return out;
}
