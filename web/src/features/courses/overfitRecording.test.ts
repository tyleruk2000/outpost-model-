/** The recorded overfitting run the course draws is the one in the results file, number for number. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { lowestValidation, OVERFIT_CURVE, OVERFIT_RUN } from "./overfitRecording";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
const results = JSON.parse(fs.readFileSync(path.join(root, "docs/experiments-results.json"), "utf8"));

describe("the recorded overfitting run", () => {
  it("is seed 0's baseline of the overfitting experiment, with its curve and its lowest validation loss as recorded", () => {
    expect(results.experiments.overfitting.pairs[0][0]).toBe(OVERFIT_RUN);
    const run = results.runs[OVERFIT_RUN];
    expect(run.config).toMatchObject({ seed: 0, steps: 1500, dropout: 0, tokeniser_id: "char", dataset_id: "sample" });
    expect(run.machine).toMatchObject({ cpu: "Intel(R) Xeon(R) Processor @ 2.30GHz", cpus: 4, threads: 2, torch: "2.15.0+cpu" });
    expect(OVERFIT_CURVE).toEqual(run.curve);
    expect(lowestValidation()).toBe(run.best_val_step);
  });
});
