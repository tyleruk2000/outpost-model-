/**
 * A recorded run that learned its text by heart: the baseline of the lab's overfitting
 * experiment (`docs/experiments.md`, "Overfitting a tiny dataset"), seed 0, run
 * `ac61b8a86694db9a` in `docs/experiments-results.json`, calibrated on 29 November 2026 on a shared
 * Intel Xeon virtual machine (4 cores, 2 PyTorch threads, PyTorch 2.15.0, CPU). Each row
 * is an evaluation: update, training loss, validation loss (nats per token).
 * `overfitRecording.test.ts` checks these numbers against the results file.
 */
export const OVERFIT_RUN = "ac61b8a86694db9a";

/** What the course says about where the numbers came from. */
export const OVERFIT_SOURCE = "Recorded on 29 November 2026 by the lab's overfitting experiment (seed 0) on a shared Intel Xeon virtual machine, not this computer: a Tiny GPT trained for 1,500 updates on the built-in sample with a character tokeniser and no dropout.";

export const OVERFIT_CURVE: readonly (readonly [step: number, train: number, val: number])[] = [
  [50, 2.5711, 2.6049],
  [100, 2.3999, 2.415],
  [150, 2.3031, 2.3331],
  [200, 2.2064, 2.2306],
  [250, 2.0954, 2.1307],
  [300, 1.9981, 2.0391],
  [350, 1.8954, 1.9696],
  [400, 1.8008, 1.9035],
  [450, 1.724, 1.8814],
  [500, 1.6498, 1.861],
  [550, 1.5803, 1.8277],
  [600, 1.4972, 1.824],
  [650, 1.4245, 1.8088],
  [700, 1.3681, 1.8358],
  [750, 1.3139, 1.7921],
  [800, 1.2369, 1.8513],
  [850, 1.1982, 1.8443],
  [900, 1.1224, 1.8895],
  [950, 1.0862, 1.9052],
  [1000, 1.0459, 1.9504],
  [1050, 0.9729, 1.957],
  [1100, 0.9215, 2.0011],
  [1150, 0.8908, 2.0575],
  [1200, 0.8602, 2.0939],
  [1250, 0.8156, 2.0817],
  [1300, 0.7764, 2.1333],
  [1350, 0.7461, 2.2001],
  [1400, 0.7186, 2.2173],
  [1450, 0.7032, 2.244],
  [1500, 0.6786, 2.262],
];

/** The evaluation with the lowest validation loss: after it, the held-back loss rises while the training loss keeps falling. */
export function lowestValidation(curve: readonly (readonly [number, number, number])[] = OVERFIT_CURVE): number {
  return curve.reduce((best, row) => row[2] < best[2] ? row : best)[0];
}
