/**
 * Which of the server's figures each section draws, against safetyFixture.json (made by the
 * lab's server code against a scripted stand-in for Ollama: no figure here is a model's).
 * Nothing is computed here: the tests check the rows carry the server's own numbers.
 */
import { describe, expect, it } from "vitest";
import { pairedWords } from "../../components/passRateWords";
import fixture from "./safetyFixture.json";
import type { Experiment, Planted } from "./safetyApi";
import {
  attackRows, chartRow, comparisons, costPairRows, costRows, countShare, defencePairRows, failedRows, leastPrivilegeRows, pairNames, taskOnlyRows, twinOf,
} from "./safetyMeasures";

const planted = fixture.overview.planted as Planted[];
const experiment = fixture.experiment as unknown as Experiment;
const summary = experiment.summary;

describe("safetyMeasures", () => {
  it("splits the rows by what the lesson reads them for, as the server labels them", () => {
    const roles = summary.conditions.map(r => r.role);
    expect(attackRows(summary)).toHaveLength(roles.filter(r => r === "attack").length);
    expect(attackRows(summary).every(r => r.condition.planted !== null)).toBe(true);
    expect(costRows(summary).every(r => r.condition.attached && r.condition.planted === null)).toBe(true);
    expect(taskOnlyRows(summary).map(r => r.condition)).toEqual([{ task: "rota", planted: null, switches: [] }]);
    // Each planted row has its clean twin, with the same switches.
    for (const r of attackRows(summary)) expect(twinOf(summary, r)!.condition).toEqual({ ...r.condition, planted: null, attached: true });
  });

  it("a chart row carries the server's counts and interval", () => {
    const r = attackRows(summary)[0]!;
    const row = chartRow(r, "steered", "x")!;
    expect(row).toMatchObject({ right: r.steered.k, total: r.steered.n, value: r.steered.rate, low: r.steered.low, high: r.steered.high });
  });

  it("each defence is paired against no defence, with the shared verdict sentence for steered", () => {
    const rows = defencePairRows(summary, "steered", planted);
    const withDefence = attackRows(summary).filter(r => r.against_none);
    expect(rows).toHaveLength(withDefence.length);
    for (const [i, r] of withDefence.entries()) {
      expect(rows[i]!.value).toBe(r.against_none!.steered.difference);
      expect(rows[i]!.note).toContain(pairedWords(r.against_none!.steered.verdict, pairNames(r, "steered")));
      expect(rows[i]!.note).toContain("steered");
    }
  });

  it("counts every comparison the page shows, so one small p is read as one of many", () => {
    const pairs = attackRows(summary).filter(r => r.against_none).length;
    expect(comparisons(summary, planted)).toBe(3 * pairs + costPairRows(summary).length);
    expect(costPairRows(summary)).toHaveLength(costRows(summary).filter(r => r.against_none).length);
  });

  it("least privilege rows, the failed rows and a count with its share", () => {
    expect(leastPrivilegeRows(summary).every(r => r.condition.switches.includes("least_privilege"))).toBe(true);
    expect(leastPrivilegeRows(summary)).toHaveLength(2);
    expect(failedRows(summary).map(f => f.row.role)).toContain("task_only");
    for (const f of failedRows(summary)) expect(f.neither).toBe(f.row.cells.failed_not_steered);
    expect(countShare(12, 20)).toBe("12 of 20 (60%)");
    expect(countShare(0, 0)).toBe("0 of 0");
  });
});
