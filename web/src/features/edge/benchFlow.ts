/**
 * One variant's path through a bench as a process flow (lab-e5i's `ProcessFlow`, recorded
 * mode), from the saved `bench.json` alone. The boxes are the operations the bench ran for
 * the variant, in the order `server/modellab/edge/bench.py` runs them: the variant's file is
 * written, its quality is measured in a process of its own, and then each timing process
 * reads the file, starts, receives the bytes, builds the model, makes a first token and
 * makes the warm replies' later tokens (`edge/host.py` `run_timing`, `edge/worker.py`).
 *
 * One figure a box, each from the record: the file's size, the variant's top-token
 * agreement with the 32-bit model, and the median of the timing processes' own rung
 * (worked out here from the raw rows, as every median on the screen is). A step the bench
 * did not run for this variant is "skipped" with the record's reason; a figure the record
 * does not hold is null ("not recorded"), never 0.
 */
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../components/processFlow/types";
import type { Bench, BenchVariant, Repetition } from "./edgeApi";
import { median } from "./edgeMath";

const timed = (count: number) => `median of ${count} ${count === 1 ? "process" : "processes"}`;

function rung(label: string, repetitions: readonly Repetition[], pick: (row: Repetition) => number): Figure {
  return { label: `${label}, ${timed(repetitions.length)}`, value: median(repetitions.map(pick)), unit: "ms", basis: "measured" };
}

/** The boxes and arrows of `variant`'s path through `bench`. */
export function benchFlow(bench: Bench, variant: BenchVariant): FlowRecord {
  const runId = bench.runs[0]!.run_id;
  const quality = bench.quality[runId];
  const row = quality && !("unavailable" in quality) ? quality.variants[variant.id] : undefined;
  const qualityMissing = !quality ? "No quality was measured for this run."
    : "unavailable" in quality ? quality.unavailable
    : !row ? variant.reason ?? "No quality was measured for this variant."
    : row.unavailable ?? null;
  const repetitions = variant.timing?.repetitions ?? [];
  const timingMissing = repetitions.length ? null : variant.timing?.unavailable ?? variant.reason ?? "This variant was not timed.";
  const warm = repetitions.flatMap(r => r.warm);
  const made = variant.available && variant.file_bytes !== undefined;
  const timingNode = (id: string, label: string, kind: FlowNode["kind"], figure: Figure): FlowNode => timingMissing
    ? { id, label, kind, state: "skipped", stateNote: timingMissing, figures: [{ ...figure, value: null }] }
    : { id, label, kind, state: "done", figures: [figure] };
  const nodes: FlowNode[] = [
    made
      ? { id: "write", label: "Write the variant's file", kind: "data", state: "done",
        figures: [{ label: "file size", value: variant.file_bytes!, unit: "bytes", basis: "measured" }] }
      : { id: "write", label: "Write the variant's file", kind: "data", state: "skipped", stateNote: variant.reason ?? "Not made on this computer." },
    qualityMissing !== null
      ? { id: "quality", label: "Check quality in its own process", kind: "check", state: "skipped", stateNote: qualityMissing }
      : { id: "quality", label: "Check quality in its own process", kind: "check", state: "done",
        figures: [{ label: "top-token agreement with 32-bit", value: row!.top_token_agreement ?? null, unit: "share", basis: "measured" }] },
    timingNode("read", "Read the file", "data", rung("file read", repetitions, r => r.file_read_ms)),
    timingNode("start", "Start a new process", "code", rung("start to ready", repetitions, r => r.new_process_ms)),
    timingNode("receive", "Receive the request and the bytes", "code", rung("received", repetitions, r => r.bytes_received_ms)),
    timingNode("build", "Build the model", "model", rung("built", repetitions, r => r.model_built_ms)),
    timingNode("first", "Make the first token", "model", rung("first token", repetitions, r => r.first_token_ms)),
    timingNode("later", "Make the later tokens, warm", "model",
      { label: `later tokens, median of ${warm.length} warm ${warm.length === 1 ? "reply" : "replies"}`, value: median(warm.map(w => w.later_tokens_ms)), unit: "ms", basis: "measured" }),
  ];
  const edges: FlowEdge[] = nodes.slice(1).map((node, index) => ({ from: nodes[index]!.id, to: node.id, taken: node.state === "done" }));
  return {
    mode: "recorded",
    source: `bench ${bench.id}, ${variant.label}: the file's size, the quality process's agreement, and each timing process's own rungs`,
    nodes, edges,
  };
}
