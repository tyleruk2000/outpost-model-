import { describe, expect, it } from "vitest";
import type { RunInfo, RunLosses } from "../../api/types";
import { brokenMeasureOf, checkHolds, compareLabels, lossSeries, matchedLossWindows, parseCompareIds, measureOf, nearestEval, settingsDiff, trainedOnDiff } from "./compare";
import { trainedOn } from "./compareFixtures";

function run(id: string, config: Record<string, unknown>, extra: Partial<RunInfo> = {}): RunInfo {
  return {
    id,
    kind: "gpt",
    config,
    status: "finished",
    step: 500,
    total_steps: 500,
    error: null,
    created_at: "2026-11-28T12:00:00+00:00",
    checkpoints: [500],
    last_train_loss: 1.8,
    last_val_loss: 1.9,
    ...extra,
  };
}

const losses = (overrides: Partial<RunLosses> = {}): RunLosses => ({
  steps: [
    { step: 1, loss: 4 },
    { step: 2, loss: 3 },
    { step: 3, loss: 3.5 },
    { step: 4, loss: 2 },
  ],
  evals: [
    { step: 2, train_loss: 3.1, val_loss: 3.2, sample: "ab" },
    { step: 4, train_loss: 2.1, val_loss: 2.4, sample: "cd" },
  ],
  tokens_per_step: 2048,
  ...overrides,
});

describe("settingsDiff", () => {
  it("returns only the settings that differ, with each run's value", () => {
    const rows = settingsDiff([
      run("a", { n_layer: 2, learning_rate: 0.003, seed: 0 }),
      run("b", { n_layer: 2, learning_rate: 0.05, seed: 0 }),
      run("c", { n_layer: 6, learning_rate: 0.003, seed: 0 }),
    ]);
    expect(rows).toEqual([
      { name: "n_layer", values: [2, 2, 6] },
      { name: "learning_rate", values: [0.003, 0.05, 0.003] },
    ]);
  });

  it("is empty for identical settings", () => {
    const config = { n_layer: 2, sample_prompt: "\n", use_mlp: true };
    expect(settingsDiff([run("a", config), run("b", { ...config })])).toEqual([]);
  });

  it("fills a setting a run leaves out from the defaults, so an old run matches a new one", () => {
    const rows = settingsDiff([run("a", { n_layer: 2 }), run("b", { n_layer: 2, use_mlp: true }), run("c", { n_layer: 2, use_mlp: false })], { use_mlp: true });
    expect(rows).toEqual([{ name: "use_mlp", values: [true, true, false] }]);
  });

  it("keeps a setting one run lacks with no default as undefined", () => {
    expect(settingsDiff([run("a", { n_layer: 2 }), run("b", { n_layer: 2, snapshot_interval: 25 })])).toEqual([
      { name: "snapshot_interval", values: [undefined, 25] },
    ]);
  });

  it("leaves out the record of what each run trained on (trainedOnDiff covers it)", () => {
    expect(settingsDiff([run("a", { trained_on: trainedOn() }), run("b", { trained_on: trainedOn({ sampling: "epochs" }) })])).toEqual([]);
  });
});

describe("lossSeries", () => {
  const entries = [
    { label: "aaaaaa", losses: losses() },
    { label: "bbbbbb", losses: losses({ tokens_per_step: 1024 }) },
  ];

  it("gives one training and one validation series per run", () => {
    const series = lossSeries(entries, "step");
    expect(series.map((one) => one.name)).toEqual(["aaaaaa training", "aaaaaa validation", "bbbbbb training", "bbbbbb validation"]);
    expect(series[0]?.points).toEqual([
      { x: 2, y: 3.1 },
      { x: 4, y: 2.1 },
    ]);
    expect(series[1]?.points).toEqual([
      { x: 2, y: 3.2 },
      { x: 4, y: 2.4 },
    ]);
  });

  it("tells the runs apart by colour and by dash pattern, and training from validation by weight and dots", () => {
    const [aTrain, aVal, bTrain, bVal] = lossSeries(entries, "step");
    expect(aTrain?.colour).toBe(aVal?.colour);
    expect(bTrain?.colour).not.toBe(aTrain?.colour);
    expect(aTrain?.dash).toBe(aVal?.dash);
    expect(bTrain?.dash).not.toBe(aTrain?.dash);
    expect(aTrain?.faint).toBe(true);
    expect(aVal?.dots).toBe(true);
    expect(bVal?.faint).toBeFalsy();
  });

  it("puts x in tokens seen by multiplying steps by each run's tokens_per_step", () => {
    const series = lossSeries(entries, "tokens");
    expect(series[1]?.points.map((point) => point.x)).toEqual([2 * 2048, 4 * 2048]);
    expect(series[3]?.points.map((point) => point.x)).toEqual([2 * 1024, 4 * 1024]);
  });
});

describe("nearestEval", () => {
  const evals = losses().evals;
  it("finds the evaluation nearest a step", () => {
    expect(nearestEval(evals, 1)?.step).toBe(2);
    expect(nearestEval(evals, 3.9)?.step).toBe(4);
    expect(nearestEval(evals, 100)?.step).toBe(4);
  });
  it("finds none in a run with no evaluations", () => {
    expect(nearestEval([], 3)).toBeUndefined();
  });
});

describe("trainedOnDiff", () => {
  it("is quiet when both runs trained on the same data and tokeniser", () => {
    const result = trainedOnDiff([run("a", { trained_on: trainedOn() }), run("b", { trained_on: trainedOn() })]);
    expect(result).toEqual({ rows: [], warnings: [] });
  });

  it("warns when the data differs, and lists what differs", () => {
    const result = trainedOnDiff([
      run("aaaaaaaaaaaa", { trained_on: trainedOn() }),
      run("bbbbbbbbbbbb", { trained_on: trainedOn({ dataset_fingerprint: "e".repeat(64), cleaning: [{ name: "normalise_whitespace", options: {} }] }) }),
    ]);
    expect(result.rows.map((row) => row.label)).toEqual(["Dataset fingerprint", "Cleaning steps"]);
    expect(result.rows[0]?.values).toEqual(["ffffffffffff", "eeeeeeeeeeee"]);
    expect(result.rows[1]?.values).toEqual(["none", "normalise_whitespace"]);
    expect(result.warnings).toHaveLength(1);
    expect(result.warnings[0]).toMatch(/trained on different data/);
    expect(result.warnings[0]).toMatch(/not directly comparable/);
  });

  it("warns that losses per token differ in scale when the tokenisers differ", () => {
    const result = trainedOnDiff([run("a", { trained_on: trainedOn() }), run("b", { trained_on: trainedOn({ tokeniser_sha256: "d".repeat(64) }) })]);
    expect(result.rows.map((row) => row.label)).toEqual(["Tokeniser file"]);
    expect(result.warnings.join(" ")).toMatch(/different tokenisers/);
    expect(result.warnings.join(" ")).toMatch(/per character/);
  });

  it("lists a different sampling mode without calling the data different", () => {
    const result = trainedOnDiff([run("a", { trained_on: trainedOn() }), run("b", { trained_on: trainedOn({ sampling: "epochs" }) })]);
    expect(result.rows).toEqual([{ label: "Sampling", values: ["random", "epochs"] }]);
    expect(result.warnings).toEqual([]);
  });

  it("falls back to the dataset and tokeniser a run names when one did not record what it trained on", () => {
    const old = run("aaaaaaaaaaaa", { dataset_id: "dddddddddddd", tokeniser_id: "t1t1t1t1t1t1" });
    const other = run("bbbbbbbbbbbb", { dataset_id: "eeeeeeeeeeee", tokeniser_id: "t2t2t2t2t2t2", trained_on: trainedOn() });
    const { warnings } = trainedOnDiff([old, other]);
    expect(warnings.join(" ")).toMatch(/compared by the dataset and tokeniser they name/);
    expect(warnings.join(" ")).toMatch(/trained on different datasets/);
    expect(warnings.join(" ")).toMatch(/different tokenisers/);
  });

  it("says when a run did not record what it trained on", () => {
    const result = trainedOnDiff([run("aaaaaaaaaaaa", {}), run("bbbbbbbbbbbb", { trained_on: trainedOn() })]);
    expect(result.rows[0]?.values[0]).toBe("not recorded");
    expect(result.warnings.join(" ")).toMatch(/aaaaaa was made before runs recorded/);
    expect(result.warnings.join(" ")).toMatch(/whether its text was exactly the same/);
  });
});

describe("measureOf", () => {
  it("works out the numbers the experiments were measured by, from the losses", () => {
    const l = losses();
    expect(measureOf("val_loss", l)).toBe(2.4);
    expect(measureOf("train_loss", l)).toBe(2.1);
    expect(measureOf("first_val_loss", l)).toBe(3.2);
    expect(measureOf("best_val_loss", l)).toBe(2.4);
    expect(measureOf("val_rise_from_best", l)).toBeCloseTo(0);
    // 4, 3, 3.5, 2: the largest rise above the lowest before it is 3.5 - 3.
    expect(measureOf("largest_rise", l)).toBeCloseTo(0.5);
    expect(measureOf("early_rise", l)).toBeCloseTo(0.5);
  });

  it("gives null for a number the losses cannot give", () => {
    expect(measureOf("word_share", losses())).toBeNull();
    expect(measureOf("val_loss", losses({ evals: [] }))).toBeNull();
  });
});

describe("measureOf, as the calibration keeps numbers", () => {
  it("rounds to four decimals before anything is checked", () => {
    const l = losses({ evals: [{ step: 2, train_loss: 1.234_56, val_loss: 2.000_04, sample: "" }] });
    expect(measureOf("train_loss", l)).toBe(1.2346);
    expect(measureOf("val_loss", l)).toBe(2);
  });

  it("judges a run that broke down by its evaluations before, and as infinitely high where it had none", () => {
    expect(brokenMeasureOf("val_loss", losses())).toBe(2.4);
    expect(brokenMeasureOf("val_loss", losses({ evals: [] }))).toBe(Number.POSITIVE_INFINITY);
    expect(brokenMeasureOf("word_share", losses())).toBeNull();
  });

  it.each(["largest_rise", "early_rise"])("matches calibration's %s when the first update fails", (metric) => {
    const beforeFirst = losses({ steps: [], evals: [] });
    const single = losses({ steps: [{ step: 1, loss: 4 }], evals: [] });
    expect(brokenMeasureOf(metric, beforeFirst)).toBe(0);
    expect(brokenMeasureOf(metric, single)).toBe(0);
    expect(brokenMeasureOf(metric, losses())).toBeCloseTo(0.5);
  });
});

describe("checkHolds", () => {
  const b = { val_loss: 1.9 };
  const v = { val_loss: 2.3 };
  const of = (values: Record<string, number>) => (metric: string) => values[metric] ?? null;
  it("checks a measured difference on this pair", () => {
    expect(checkHolds({ metric: "val_loss", op: "diff_above", value: 0.2 }, of(b), of(v))).toBe(true);
    expect(checkHolds({ metric: "val_loss", op: "diff_above", value: 0.5 }, of(b), of(v))).toBe(false);
    expect(checkHolds({ metric: "val_loss", op: "close", value: 0.1 }, of(b), of(v))).toBe(false);
    expect(checkHolds([{ metric: "val_loss", op: "ratio_above", value: 1.1 }, { metric: "val_loss", op: "baseline_above", value: 1 }], of(b), of(v))).toBe(true);
  });
  it("cannot check a number the losses do not give", () => {
    expect(checkHolds({ metric: "word_share", op: "diff_below", value: -0.2 }, of(b), of(v))).toBeNull();
  });
});

describe("compareLabels", () => {
  const names = {
    dataset: (id: unknown) => ({ d1: "Review hen story", d2: "Notes" } as Record<string, string>)[id as string] ?? null,
    tokeniser: () => undefined,
  };
  it("names the runs by short id when they all share one name, and gives that name once", () => {
    const runs = [run("123456789abc", { dataset_id: "d1" }), run("abcdef123456", { dataset_id: "d1" }, { experiment: { id: "e", name: "No MLP", role: "variant" } })];
    expect(compareLabels(runs, names)).toEqual({ shared: "Review hen story", labels: ["Run 123456", "Run abcdef · variant"] });
    // The name a run recorded when it started counts the same as one from the lists.
    const recorded = [run("123456789abc", { trained_on: trainedOn() }), run("abcdef123456", { trained_on: trainedOn() })];
    expect(compareLabels(recorded, names).labels).toEqual(["Run 123456", "Run abcdef"]);
  });
  it("names each run in full when their names differ, or one has none", () => {
    expect(compareLabels([run("123456789abc", { dataset_id: "d1" }), run("abcdef123456", { dataset_id: "d2" })], names))
      .toEqual({ shared: null, labels: ["Review hen story · 123456", "Notes · abcdef"] });
    expect(compareLabels([run("123456789abc", { dataset_id: "d1" }), run("abcdef123456", {})], names))
      .toEqual({ shared: null, labels: ["Review hen story · 123456", "Run abcdef"] });
  });
});

describe("matchedLossWindows", () => {
  // As the server records it (`datasets/provenance.py trained_on`): the splits are
  // "train" and "validation", never "val".
  const recorded = (overrides: Parameters<typeof trainedOn>[0] = {}) =>
    trainedOn({ text_sha256: { train: "a".repeat(64), validation: "b".repeat(64) }, ...overrides });
  const config = (overrides: Record<string, unknown> = {}) =>
    ({ seed: 0, batch_size: 32, block_size: 64, sampling: "random", trained_on: recorded(), ...overrides });

  it("is true for runs that recorded the same text, tokeniser, seed, batch, context and sampling", () => {
    expect(matchedLossWindows([run("aaaaaa111111", config()), run("bbbbbb222222", config({ learning_rate: 0.01 }))])).toBe(true);
  });

  it("is false when the validation text, the seed or the way windows are drawn differ", () => {
    const other = recorded({ text_sha256: { train: "a".repeat(64), validation: "e".repeat(64) } });
    expect(matchedLossWindows([run("aaaaaa111111", config()), run("bbbbbb222222", config({ trained_on: other }))])).toBe(false);
    expect(matchedLossWindows([run("aaaaaa111111", config()), run("bbbbbb222222", config({ seed: 1 }))])).toBe(false);
    const sequential = recorded({ sampling: "sequential" });
    expect(matchedLossWindows([run("aaaaaa111111", config()), run("bbbbbb222222", config({ trained_on: sequential, sampling: "sequential" }))])).toBe(false);
  });

  it("is false when a run has no record of its validation text", () => {
    const partial = recorded({ text_sha256: { train: "a".repeat(64) } });
    expect(matchedLossWindows([run("aaaaaa111111", config({ trained_on: partial })), run("bbbbbb222222", config({ trained_on: partial }))])).toBe(false);
  });
});

describe("parseCompareIds", () => {
  const local = (index: number) => index.toString(16).padStart(12, "0");

  it("keeps any number of runs made here, as a comparison of local runs always has", () => {
    const ids = Array.from({ length: 12 }, (_, index) => local(index));
    expect(parseCompareIds(ids.join(","))).toEqual({ entries: ids.map((id) => ({ key: id, machine: null, run: id })), error: null });
  });

  it("refuses more than 8 runs when one of them is on a machine", () => {
    const ids = [...Array.from({ length: 8 }, (_, index) => local(index)), `m:${"ab".repeat(16)}:${local(99)}`];
    expect(parseCompareIds(ids.join(",")).error).toMatch(/at most 8 are compared at once/);
  });
});
