/**
 * The words for where and how precisely a weight movement was measured (lab-7va). The MPS
 * figures come from `fixtures/weightUpdateScope.json`, which the server's own test writes from
 * `server/modellab/training/weight_updates.py` (`MPS_GROUP_VALUES`, `MPS_RELATIVE_BOUND`,
 * `MPS_CHANGE_FLOOR`, `MPS_CHANGE_CEILING`) and checks for drift.
 */
import type { RunStepRow } from "../../../api/types";
import scope from "./fixtures/weightUpdateScope.json";

export type MeasurementDevice = "cpu" | "mps";

export const WEIGHT_UPDATE_SCOPE = scope;

const SUPERSCRIPT: Record<string, string> = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
const power = (exponent: number) => `10${String(exponent).replace(/./g, c => SUPERSCRIPT[c] ?? c)}`;

/** "0.0031%": the bound as a percentage, to two significant figures. */
export function boundPercent(): string {
  return `${Number((scope.mps_relative_bound * 100).toPrecision(2))}%`;
}

/** "about 10⁻¹⁹": the smallest change in one weight the MPS reading keeps. */
function floorWords(): string {
  return `about ${power(Math.round(Math.log10(scope.mps_change_floor)))}`;
}

/** "about 1.8 × 10¹⁹": the largest change in one weight MPS can square. */
export function ceilingWords(): string {
  const [mantissa, exponent] = scope.mps_change_ceiling.toExponential(1).split("e");
  return `about ${mantissa} × ${power(Number(exponent))}`;
}

/** When an MPS reading overflows FP32 and is reported as unavailable: one huge change, or a group whose squares add up past FP32's largest number. */
export function overflowWords(): string {
  return `A change larger than ${ceilingWords()} in one weight, or large changes whose squares in one group of `
    + `${scope.mps_group_values.toLocaleString("en-GB")} add up past the largest FP32 number, make the reading unavailable.`;
}

/** Rows written before MPS was supported have no device; the CPU was the only one then. */
export function measurementDevice(row: Pick<RunStepRow, "weight_update_device">): MeasurementDevice {
  return row.weight_update_device === "mps" ? "mps" : "cpu";
}

/** "(MPS, FP32)" or "(CPU, FP64)": the device and the number format of the arithmetic. */
export function deviceWords(device: MeasurementDevice): string {
  return device === "mps" ? "(MPS, FP32)" : "(CPU, FP64)";
}

export function precisionSentence(device: MeasurementDevice): string {
  if (device === "cpu") return "Measured on the CPU in 64-bit numbers (FP64).";
  const group = scope.mps_group_values.toLocaleString("en-GB");
  return `Measured on MPS in 32-bit numbers (FP32): the changes are squared and added in groups of ${group} on the graphics processor, `
    + "and the groups are added in 64-bit numbers on the CPU. "
    + `Rounding can make the reading differ from an exact 64-bit calculation by at most ${boundPercent()} of its value, `
    + "worked out from how 32-bit numbers are rounded, assuming the graphics processor rounds each operation to the nearest 32-bit number, as the lab's tests check. "
    + `A change smaller than ${floorWords()} in one weight counts as zero. ${overflowWords()}`;
}
