import type { TokeniserType } from "../../api/types";

export const base = "/api/tiny-laboratory/runs";
export type Depth = "Beginner" | "Technical" | "Developer";
export interface Receipt {
  request?: string;
  step: number; revision: string; source_revision: string | null;
  status: "captured" | "checkpoint_only" | "missing_trace"; checkpoint_bytes: number;
}
export interface Run {
  id: string; dataset: string; dataset_id: string; tokeniser_id: string; private: boolean;
  tokeniser_type?: TokeniserType | null;
  horizon: number; step: number; status: string; disk_bytes: number; checkpoints: number[];
  error: {message: string; hint?: string} | null;
}
export interface Detail extends Run {
  revision: string | null; receipts: Receipt[];
  operations: {request?: string; status: string; step?: number; target: number; reason?: string}[];
}
export interface Tensor {shape: number[]; values: number[]}
export interface Parameter {
  shape: number[]; after: number[]; before?: number[];
  gradient?: number[]; gradient_clipped?: number[];
  m_before?: number[] | null; v_before?: number[] | null; m_after?: number[]; v_after?: number[];
  betas?: number[]; decay?: number; epsilon?: number; t?: number;
}
export interface Trace {
  observation?: "checkpoint";
  step: number; run_id: string; revision: string; source_revision: string | null;
  weight_bytes: number; optimiser_bytes: number; activation_bytes: number;
  parameters: Record<string, Parameter>; forward?: Record<string, Tensor>;
  inputs?: number[]; targets?: number[]; start?: number; vocabulary?: string[]; loss?: number; after_loss?: number;
  position_loss?: number[]; grad_norm?: number; clip?: number; lr?: number; after_probabilities?: Tensor;
  after_logits?: Tensor; decoded_input_and_final_target?: string;
}
export const active = (status?: string) => ["queued", "running", "paused"].includes(status ?? "");
export const count = (n: number) => n.toLocaleString("en-GB");
