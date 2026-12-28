import { expect, it } from "vitest";
import { setGoing, studentGoing } from "./distilApi";
import { funnelFlow, loopFlow, pipelineFlow, writingFlow } from "./distilFlow";
import fixture from "./distilFixture.json";
import { gptAgainstRuleLead, RECORDED, recordedLead } from "./Recorded";
import { aboutTime, confusionColumns, confusionWords, keptCopiedLost, listWords, overSeeds, percentOf, planWords, readsWords, timeRange, tokenWords, trainingEstimate } from "./distilWords";
import type { Candidate, Funnel, Overview, Plan, SetRecord } from "./distilApi";

it("recomputes the recorded lead from the record", () => {
  expect(recordedLead()).toEqual({
    teacher: 175, rule: 93, counterHard: 126, counterSoft: 127, gpt: [61, 66, 74], untrained: 32,
    heldLow: 75, heldHigh: 79, heldN: 117, unseenTest: "28%", unseenHeld: "4.6%",
  });
});

it("says the seeds' verdict once only when every seed agrees", () => {
  const verdicts = RECORDED.comparisons.gpt_hard_minus_rule;
  expect(overSeeds(verdicts, "the GPT student", "the keyword rule"))
    .toBe("On these queries, the keyword rule was right more often than the GPT student. That is these cases only; it says nothing about cases of another kind. That held on each of three seeds of one setting; another seed may differ.");
  const mixed = { ...verdicts, 2: { ...verdicts[0]!, verdict: "cannot-tell" as const } };
  expect(overSeeds(mixed, "the GPT student", "the keyword rule")).toMatch(/^Seed 0: .* Seed 2: /);
});

it("says in the lead which way the GPT student and the keyword rule went, from the paired verdicts", () => {
  const verdicts = RECORDED.comparisons.gpt_hard_minus_rule;
  expect(gptAgainstRuleLead(verdicts)).toBe("So at each of its three seeds the GPT student was right less often than the keyword rule on these queries.");
  const more = Object.fromEntries(Object.entries(verdicts).map(([seed, paired]) => [seed, { ...paired, verdict: "a-more" as const }]));
  expect(gptAgainstRuleLead(more)).toBe("So at each of its three seeds the GPT student was right more often than the keyword rule on these queries.");
  const mixed = { ...verdicts, 2: { ...verdicts[0]!, verdict: "cannot-tell" as const } };
  expect(gptAgainstRuleLead(mixed)).toBe("Its seeds did not all differ from the keyword rule the same way; the comparisons below give each.");
});

it("writes counts, shares and times in plain words", () => {
  expect(listWords([61, 66, 74])).toBe("61, 66 and 74");
  expect(percentOf(378, 1343)).toBe("28%");
  expect(percentOf(32, 699)).toBe("4.6%");
  expect(aboutTime(45)).toBe("about 45 seconds");
  expect(aboutTime(720)).toBe("about 12 minutes");
  expect(timeRange(688, 758)).toBe("about 11 to 13 minutes");
  expect(readsWords(null, null)).toMatch(/cannot read/);
  expect(readsWords(0, 0)).toMatch(/not been read/);
  expect(readsWords(2, 1)).toBe("The test split has been read twice in this lab, by 1 student.");
  expect(readsWords(3, 2)).toBe("The test split has been read 3 times in this lab, by 2 students.");
  expect(planWords([{ arm: "hard", seed: 0 }, { arm: "hard", seed: 1 }, { arm: "soft", seed: 0 }])).toBe("hard labels, seeds 0 and 1; soft targets, seed 0");
});

it("works a training time out from the measured runs of the same preset, and says when an arm passes its limit", () => {
  const overview = fixture.overview as unknown as Overview;
  const small = overview.candidates.find(entry => entry.name === "small-1000-dropout-0.2") as Candidate;
  const estimate = trainingEstimate(overview.estimates.training, overview.candidates, small, 1000, 4, overview.limits)!;
  expect(Math.round(estimate.low)).toBe(689);
  expect(Math.round(estimate.high)).toBe(758);
  expect(estimate.overArmLimit).toBe(false);
  expect(trainingEstimate(overview.estimates.training, overview.candidates, small, 5000, 4, overview.limits)!.overArmLimit).toBe(true);
  // The tiny preset rests on every tiny measurement, the slow 6-thread run among them.
  const tiny = overview.candidates.find(entry => entry.name === "tiny-2000") as Candidate;
  expect(Math.round(trainingEstimate(overview.estimates.training, overview.candidates, tiny, 2000, 1, overview.limits)!.high)).toBe(892);
});

it("reads a job as going only while it runs", () => {
  expect(setGoing("running")).toBe(true);
  expect(setGoing("stopping")).toBe(true);
  expect(setGoing("complete")).toBe(false);
  expect(setGoing("left_running")).toBe(false);
  expect(studentGoing({ state: "complete", evaluation: { state: "running" } as never })).toBe(true);
  expect(studentGoing({ state: "complete", evaluation: null })).toBe(false);
});

it("draws the funnel in the code's order, protect before the teacher labels again, from the record's figures", () => {
  const set = fixture.set_cleaned as unknown as SetRecord;
  const flow = funnelFlow(set)!;
  expect(flow.mode).toBe("recorded");
  expect(flow.nodes.map(node => node.id)).toEqual(["plan", "generate", "parse", "exact", "near", "protect", "relabel", "balance", "split"]);
  const protect = flow.nodes.find(node => node.id === "protect")!;
  expect(protect.figures!.map(figure => figure.value)).toEqual([1927, 1918, 9]);
  expect(flow.total!.map(figure => figure.value)).toEqual([(set.funnel as Funnel).counts.train, (set.funnel as Funnel).counts.held]);
  // Each step's lines in are the step before's lines out, and each arrow names what that step removed, which adds up.
  const stages = (set.funnel as Funnel).stages;
  for (const [index, stage] of stages.entries()) {
    if (index < 2) continue;
    expect(stage.entered, stage.id).toBe(stages[index - 1]!.left);
    const removed = stages[index - 1]!.removed.reduce((sum, entry) => sum + entry.count, 0);
    if (stages[index - 1]!.id !== "generate") expect(removed, stages[index - 1]!.id).toBe(stages[index - 1]!.entered - stages[index - 1]!.left);
  }
  expect(flow.edges.every(edge => edge.figure === undefined)).toBe(true);
});

it("draws a set still being written from its progress, the steps not reached without figures", () => {
  const plan = fixture.plan_default as unknown as Plan;
  const flow = writingFlow(fixture.set_generating as unknown as SetRecord, plan.steps)!;
  expect(flow.mode).toBe("live");
  expect(flow.nodes.map(node => node.id)).toEqual(plan.steps.map(step => step.id));
  const generate = flow.nodes.find(node => node.id === "generate")!;
  expect(generate.state).toBe("running");
  expect(generate.figures!.map(figure => figure.value)).toEqual([4, 0]);
  expect(flow.nodes.filter(node => node.state === "not_reached").every(node => !node.figures)).toBe(true);
  expect(writingFlow(fixture.set_stopping as unknown as SetRecord, plan.steps)!.nodes[1]!.stateNote).toMatch(/Stopping after the call in flight/);
});

it("links every glossary term the screen names to an entry", async () => {
  const { glossaryAnchor } = await import("../../content/guideGlossary");
  const sources = import.meta.glob<string>("./*.tsx", { query: "?raw", import: "default", eager: true });
  const terms = Object.values(sources).flatMap(text => [...text.matchAll(/GlossaryTerm term="([^"]+)"/g)].map(match => match[1]!));
  expect(terms.length).toBeGreaterThan(10);
  expect(terms.filter(term => !glossaryAnchor(term))).toEqual([]);
});

it("draws the recorded pipeline and a training loop from their records", () => {
  const pipeline = pipelineFlow(RECORDED);
  expect(pipeline.nodes.map(node => node.id)).toEqual(["teacher", "clean", "labels", "balance", "split", "student", "test"]);
  expect(pipeline.nodes.at(-1)!.figures!.map(figure => figure.value)).toEqual([175, 66, 93]);
  // The counts chain: each box's lines in are the box before's lines out, and the split adds up to the balance's out.
  const value = (id: string, label: string) => pipeline.nodes.find(node => node.id === id)!.figures!.find(figure => figure.label === label)!.value;
  expect(value("clean", "lines in")).toBe(value("teacher", "lines written"));
  expect(value("labels", "lines labelled")).toBe(value("clean", "lines out"));
  expect(value("balance", "lines in")).toBe(value("labels", "labels kept"));
  expect(value("split", "training lines")! + value("split", "held back")!).toBe(value("balance", "lines out"));
  expect([value("teacher", "lines written"), value("clean", "lines out"), value("labels", "labels kept"), value("balance", "lines out")])
    .toEqual([3236, 1918, 1605, 1184]);
  const overview = fixture.overview as unknown as Overview;
  const plan = loopFlow(null, overview.candidates[0]!, 32);
  expect(plan.mode).toBe("plan");
  const student = fixture.student_evaluated as unknown as { arms: Record<string, Parameters<typeof loopFlow>[0]> };
  const arm = Object.values(student.arms)[0]!;
  expect(loopFlow(arm, overview.candidates[0]!, 32).mode).toBe("recorded");
});

it("counts what a student kept, lost and copied of the teacher from its paired counts and copied record", () => {
  const median = RECORDED.models.find(entry => entry.id === "gpt-hard-seed-1")!;
  const found = keptCopiedLost(median.minus_teacher!, RECORDED.copied_by_model["gpt-hard-seed-1"]!);
  // The design's phase 3 figures: of the teacher's 175 right the median student kept some and lost the rest; of its
  // 35 wrong it copied 8, gave another wrong label on 20 and the right one on 7.
  expect(found.teacherRight).toBe(175);
  expect(found.kept + found.lost).toBe(175);
  expect(found.kept).toBe(median.test.k - 7);
  expect([found.teacherWrong, found.copied, found.otherWrong, found.rightWhereWrong]).toEqual([35, 8, 20, 7]);
  expect(found.expected).toBeCloseTo(28 / 6, 6);
  const rule = keptCopiedLost(RECORDED.models.find(entry => entry.id === "rule")!.minus_teacher!, RECORDED.copied_by_model.rule!);
  expect([rule.copied, rule.expected]).toEqual([15, 5]);
});

it("writes a confusion matrix's diagonal and commonest mistakes in words, from the counts", () => {
  const matrix = RECORDED.confusion["gpt-hard-seed-1"]!;
  const columns = confusionColumns(matrix);
  expect(columns).toEqual(["water", "food", "power", "medical", "hazard", "contact", "other"]);
  const words = confusionWords(matrix, "The GPT student");
  expect(words).toMatch(/^The GPT student gave 66 of the 210 queries their own label\. /);
  const off = Object.entries(matrix).flatMap(([gold, row]) => Object.entries(row).filter(([said]) => said !== gold).map(([said, n]) => ({ gold, said, n })))
    .sort((a, b) => b.n - a.n);
  expect(words).toContain(`${off[0]!.gold} given as ${off[0]!.said} (${off[0]!.n})`);
  expect(confusionColumns({ water: { water: 1, none: 1 } })).toEqual(["water", "none"]);
});

it("says what the teacher's 20 tokens put on each label in words", () => {
  const line = RECORDED.twenty_tokens.lines[1]!;
  expect(tokenWords(line)).toBe("Of the 20 tokens, 9 count for a label (hazard 2, medical 4, water 2, other 1) and 11 start no label, so their probability is unmatched. Divided over the labels: hazard 0.42, medical 0.36, water 0.22. Unmatched: 0.015.");
  expect(tokenWords(RECORDED.twenty_tokens.lines[0]!)).toMatch(/Divided over the labels: water 1\.00\. Unmatched: under 0\.001\.$/);
});
