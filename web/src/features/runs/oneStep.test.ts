import { describe, expect, it } from "vitest";
import type { OneStepResult } from "../../api/types";
import { agreement, clipFactorLine, historyPoints, learningRateLine, readRequest, rounded, scheduleOf, shownAverage, totalFromLayers, totalNormLine, updateLines, writeRequest, written } from "./oneStepHelpers";
import { dropoutRun, fromCheckpoint, fromFresh, run, threeSteps, withDropout } from "./oneStepFixtures";

const answers: [string, OneStepResult][] = [
  ["clipped, from a checkpoint", fromCheckpoint],
  ["from fresh weights", fromFresh],
  ["three steps", threeSteps],
  ["not clipped, a negative step", withDropout],
];

/** A written number read back as a calculator would read it. */
function readBack(text: string): number {
  const match = /^(−?[\d.]+)(?: × 10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+))?$/.exec(text);
  if (!match) throw new Error(`Not a written number: ${text}`);
  const digits: Record<string, string> = { "⁻": "-", "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9" };
  const mantissa = Number((match[1] ?? "").replace("−", "-"));
  const power = match[2] ? Number([...match[2]].map((char) => digits[char]).join("")) : 0;
  return Number(`${mantissa}e${power}`);
}

describe("the address", () => {
  it("reads and writes every part of the request", () => {
    const request = readRequest(new URLSearchParams("step=200&seed=3&steps=4&weight=blocks.0.attn.qkv.weight&index=3,7"));
    expect(request).toEqual({ step: 200, seed: 3, steps: 4, weight: { parameter: "blocks.0.attn.qkv.weight", index: [3, 7] } });
    expect(readRequest(new URLSearchParams(writeRequest(request)))).toEqual(request);
  });

  it("leaves out what it cannot read: fresh weights, the run's own batch, one step, the largest gradient", () => {
    expect(readRequest(new URLSearchParams("step=x&seed=-1&steps=21&weight=ln_f.weight&index=a"))).toEqual({ step: null, seed: null, steps: 1, weight: "largest" });
    expect(writeRequest({ step: null, seed: null, steps: 1, weight: "largest" })).toBe("");
  });
});

describe("written numbers", () => {
  it("rounds to six significant figures and reads back as the same number", () => {
    expect(written(0.05310960114002228)).toBe("0.0531096");
    expect(written(-0.00017656860291026533)).toBe("−0.000176569");
    expect(written(1e-8)).toBe("1 × 10⁻⁸");
    expect(written(7.651503736161303e-11)).toBe("7.6515 × 10⁻¹¹");
    expect(written(0.9)).toBe("0.9");
    for (const value of [0.05310960114002228, -3.678218854474835e-5, 6.461983928888199e-6, 1.2301736518338657e-8, 201]) {
      expect(readBack(written(value))).toBe(rounded(value));
    }
  });
});

describe("the update, written out", () => {
  it.each(answers)("reproduces each line from the numbers it shows (%s)", (_, answer) => {
    // Each line's sum, as a calculator would do it, from its numbers as written.
    const sums: Record<string, (x: number[]) => number> = {
      clip: (x) => (x.length === 3 ? ((x[0] ?? 0) * (x[1] ?? 0)) / ((x[2] ?? 0) + 0.000001) : (x[0] ?? 0)),
      m: ([a = 0, b = 0, c = 0, d = 0]) => a * b + c * d,
      v: ([a = 0, b = 0, c = 0, d = 0]) => a * b + c * d ** 2,
      m_hat: ([m = 0, beta = 0, t = 0]) => m / (1 - beta ** t),
      v_hat: ([v = 0, beta = 0, t = 0]) => v / (1 - beta ** t),
      step: ([lr = 0, m = 0, v = 0, eps = 0]) => (lr * m) / (Math.sqrt(v) + eps),
      decay: ([w = 0, lr = 0, decay = 0]) => w * lr * decay,
      new: ([w = 0, decay = 0, step = 0]) => w - decay - step,
      clip_factor: ([limit = 0, total = 0]) => limit / (total + 0.000001),
      total: (norms) => Math.sqrt(norms.reduce((sum, norm) => sum + norm ** 2, 0)),
    };
    for (const line of [...updateLines(answer.update, answer.backward), clipFactorLine(answer.backward), totalNormLine(answer.backward.layers, answer.backward.total_norm)]) {
      const numbers = line.parts.filter((part) => typeof part !== "string").map((part) => readBack(written(part.value)));
      const sum = sums[line.id];
      expect(sum, line.id).toBeDefined();
      expect(rounded(sum?.(numbers) ?? Number.NaN), `${line.id}: ${numbers.join(", ")}`).toBe(line.result);
    }
  });

  it.each(answers)("agrees with the server's own values, line by line (%s)", (_, answer) => {
    const lines = updateLines(answer.update, answer.backward);
    expect(lines.map((line) => line.id)).toEqual(["clip", "m", "v", "m_hat", "v_hat", "step", "decay", "new"]);
    for (const line of lines) {
      expect(line.reported, line.id).not.toBeNull();
      // Six figures each; rounding the inputs can move the last figure.
      const scale = Math.abs(line.reported ?? 0) || 1;
      expect(Math.abs(line.result - (line.reported ?? 0)) / scale, line.id).toBeLessThan(2e-5);
    }
  });

  it.each(answers)("arrives at the model's own new value, to the figures shown (%s)", (_, answer) => {
    const last = updateLines(answer.update, answer.backward).at(-1);
    expect(last?.result).toBe(rounded(answer.update.new_value));
  });

  it("writes the clipping as the code does it when the total was over the limit, and says so when it was not", () => {
    const [clipped] = updateLines(fromCheckpoint.update, fromCheckpoint.backward);
    expect(clipped?.parts.filter((part) => typeof part !== "string").map((part) => (part as { label: string }).label)).toEqual(["gradient", "grad_clip", "total norm"]);
    const [kept] = updateLines(withDropout.update, withDropout.backward);
    expect(kept?.rule).toMatch(/within grad_clip/);
    expect(kept?.result).toBe(rounded(withDropout.update.grad));
  });
});

describe("the backward stage's sums", () => {
  it.each(answers)("writes the clipping factor and the total in the same six figures as the update (%s)", (_, answer) => {
    const factor = clipFactorLine(answer.backward);
    expect(factor.parts.filter((part) => typeof part !== "string").map((part) => (part as { value: number }).value)).toEqual([
      rounded(answer.backward.clip_at),
      rounded(answer.backward.total_norm),
    ]);
    const total = totalNormLine(answer.backward.layers, answer.backward.total_norm);
    expect(total.parts.filter((part) => typeof part !== "string")).toHaveLength(answer.backward.layers.length);
    // From the norms as written, the total comes within a last figure of the loop's own.
    expect(agreement(total.result, answer.backward.total_norm).kind).not.toBe("more");
  });
});

describe("comparing a sum with the model's own value", () => {
  it("says same, last figure, or more, by the size of the difference", () => {
    const own = fromCheckpoint.update.new_value; // 0.0528154 to six figures
    expect(agreement(rounded(own), own).kind).toBe("same");
    expect(agreement(rounded(own) + 1e-7, own)).toEqual({ kind: "last_figure", difference: expect.closeTo(1e-7, 12) });
    expect(agreement(rounded(own) + 5e-7, own).kind).toBe("more");
    // A doctored answer whose new value is off by more than rounding.
    const doctored = { ...fromCheckpoint.update, new_value: own + 3e-6 };
    const last = updateLines(doctored, fromCheckpoint.backward).at(-1);
    expect(agreement(last?.result ?? 0, doctored.new_value).kind).toBe("more");
  });
});

describe("the learning rate", () => {
  it("is worked out as lr_at does: warming up from fresh weights, decaying from a checkpoint", () => {
    const schedule = scheduleOf(run.config);
    expect(schedule).toEqual({ base: 0.003, warmup: 50, total: 300 });
    if (!schedule) return;
    const warming = learningRateLine(fromFresh.step, schedule, fromFresh.update.lr);
    expect(warming.title).toMatch(/warming up/);
    expect(warming.result).toBe(rounded(fromFresh.update.lr));
    for (const answer of [fromCheckpoint, threeSteps]) {
      const decaying = learningRateLine(answer.step, schedule, answer.update.lr);
      expect(decaying.title).toMatch(/decaying/);
      expect(decaying.result).toBe(rounded(answer.update.lr));
    }
  });

  it("stops at a tenth of the rate after the run's last step", () => {
    const schedule = scheduleOf(dropoutRun.config);
    if (!schedule) throw new Error("no schedule");
    const past = learningRateLine(withDropout.step, schedule, withDropout.update.lr);
    expect(past.title).toMatch(/past the run's last step/);
    expect(past.result).toBe(rounded(withDropout.update.lr));
  });
});

describe("the batch and its gradients", () => {
  it("adds the tensors' gradient norms up to the total the clipping compares", () => {
    const total = totalFromLayers(fromCheckpoint.backward.layers.map((layer) => layer.grad_norm));
    expect(total).toBeCloseTo(fromCheckpoint.backward.total_norm, 5);
  });

  it("averages the windows shown, which is close to but not the batch's loss", () => {
    const average = shownAverage(fromCheckpoint.forward.per_position);
    expect(average).toBeCloseTo(fromCheckpoint.forward.loss, 1);
    expect(average).not.toBe(fromCheckpoint.forward.loss);
  });

  it("numbers each history row by its step in the run", () => {
    expect(historyPoints(threeSteps).map((point) => point.step)).toEqual([101, 102, 103]);
    expect(historyPoints(fromFresh).map((point) => point.step)).toEqual([1]);
  });
});
