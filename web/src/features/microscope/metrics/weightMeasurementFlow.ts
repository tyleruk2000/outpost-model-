/**
 * How one update's weight movement was measured, as a process flow (lab-7va), from that
 * update's step row. The steps are those of `WeightUpdateMeasurement` in
 * `server/modellab/training/weight_updates.py`, in its order, around the real `optimiser.step()`:
 *
 * - on MPS: copy the weights into the before buffer on the device (`before_update`, timed as
 *   `weight_update_copy_s`); the AdamW update (timed under "Updating weights", not here);
 *   subtract, square and add in groups of 1,024 on the device; copy the group sums, 4 bytes a
 *   group, to the CPU; add them in FP64 there (`after_update`: the last three together are
 *   `weight_update_compare_s`);
 * - on the CPU: copy the weights, the AdamW update, and compare in FP64 chunks.
 *
 * A row from before MPS was supported has no device and was measured on the CPU.
 */
import type { RunStepRow } from "../../../api/types";
import type { Figure, FlowEdge, FlowNode, FlowRecord } from "../../../components/processFlow/types";
import { measurementDevice, WEIGHT_UPDATE_SCOPE } from "./weightUpdateScope";

const time = (label: string, seconds: number | undefined): Figure[] =>
  seconds !== undefined && Number.isFinite(seconds) ? [{ label, value: seconds * 1000, unit: "ms", basis: "measured" }] : [];

/** Null when the row has no weight measurement to describe. */
export function weightMeasurementFlow(row: RunStepRow, parameters?: number): FlowRecord | null {
  if (row.weight_update_norm === undefined && row.weight_update_unavailable === undefined) return null;
  const device = measurementDevice(row);
  const result = row.weight_update_norm !== undefined ? "the reading was recorded" : "the calculation was not finite, so the reading is unavailable";
  const group = WEIGHT_UPDATE_SCOPE.mps_group_values;
  const nodes: FlowNode[] = [
    { id: "copy", label: device === "mps" ? "Copy the weights before the update, on MPS" : "Copy the weights before the update",
      kind: "data", state: "done",
      figures: time(device === "mps" ? "time, with the wait for MPS to finish the copy" : "time", row.weight_update_copy_s) },
    { id: "update", label: "AdamW updates the weights", kind: "code", state: "done", stateNote: "Timed under Updating weights, not here" },
  ];
  if (device === "mps") {
    const bytes: Figure = parameters !== undefined && parameters > 0
      ? { label: `bytes copied, 4 for each group of ${group.toLocaleString("en-GB")} weights`, value: 4 * Math.ceil(parameters / group), unit: "bytes", basis: "worked_out" }
      : { label: `bytes copied for each group of ${group.toLocaleString("en-GB")} weights`, value: 4, unit: "bytes", basis: "worked_out" };
    nodes.push(
      { id: "groups", label: `Subtract, square and add in groups of ${group.toLocaleString("en-GB")} on MPS`, kind: "code", state: "done",
        stateNote: "In 32-bit numbers (FP32)", figures: time("time for this and the next two steps", row.weight_update_compare_s) },
      { id: "move", label: "Copy the group sums to the CPU", kind: "data", state: "done", figures: [bytes],
        stateNote: "The only copy between the devices; it also waits for MPS to finish" },
      { id: "sum", label: "Add the group sums in 64-bit numbers (FP64)", kind: "code", state: "done", stateNote: result },
    );
  } else {
    nodes.push({ id: "compare", label: "Compare every weight in 64-bit numbers (FP64)", kind: "code", state: "done",
      stateNote: result, figures: time("time", row.weight_update_compare_s) });
  }
  const edges: FlowEdge[] = nodes.slice(1).map((node, i) => ({ from: nodes[i]!.id, to: node.id, taken: true }));
  return {
    mode: "recorded",
    source: `Step ${row.step.toLocaleString("en-GB")}'s record; the steps as WeightUpdateMeasurement in server/modellab/training/weight_updates.py runs them`,
    nodes, edges,
    // Said as a note: the component labels `total` "The whole run", and this is one update.
    ...(row.weight_update_measure_s !== undefined && Number.isFinite(row.weight_update_measure_s)
      ? { note: `The measurement's own time in this update: ${(row.weight_update_measure_s * 1000).toLocaleString("en-GB", { maximumSignificantDigits: 3 })} ms` } : {}),
  };
}
