import { expect, it } from "vitest";
import { setGoing, studentGoing } from "./distilApi";
import { funnelFlow, loopFlow, pipelineFlow } from "./distilFlow";
import fixture from "./distilFixture.json";
import { RECORDED, recordedLead } from "./Recorded";
import { aboutTime, listWords, overSeeds, percentOf, planWords, readsWords, timeRange, trainingEstimate } from "./distilWords";
import type { Candidate, Funnel, Overview, SetRecord } from "./distilApi";

it("recomputes the recorded lead from the record", () => {
  expect(recordedLead()).toEqual({
    teacher: 175, rule: 93, counterHard: 126, counterSoft: 127, gpt: [61, 66, 74], untrained: 32,
    heldLow: 75, heldHigh: 79, heldN: 117, unseenTest: "28%", unseenHeld: "4.6%",
  });
});

it("says the seeds' verdict once only when every seed agrees", () => {
  const verdicts = RECORDED.comparisons.gpt_hard_minus_rule;
  expect(overSeeds(verdicts, "the GPT student", "the keyword rule"))
    .toBe("On these queries, the keyword rule was right more often than the GPT student on each of three seeds. That is these seeds of one setting; another seed may differ.");
  const mixed = { ...verdicts, 2: { ...verdicts[0]!, verdict: "cannot-tell" as const } };
  expect(overSeeds(mixed, "the GPT student", "the keyword rule")).toMatch(/^Seed 0: .* Seed 2: /);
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
  expect(readsWords(2, 1)).toBe("The test split has been read 2 times in this lab, by 1 student.");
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
  expect(pipeline.nodes.map(node => node.id)).toEqual(["teacher", "clean", "labels", "split", "student", "test"]);
  expect(pipeline.nodes.at(-1)!.figures!.map(figure => figure.value)).toEqual([175, 66, 93]);
  const overview = fixture.overview as unknown as Overview;
  const plan = loopFlow(null, overview.candidates[0]!, 32);
  expect(plan.mode).toBe("plan");
  const student = fixture.student_evaluated as unknown as { arms: Record<string, Parameters<typeof loopFlow>[0]> };
  const arm = Object.values(student.arms)[0]!;
  expect(loopFlow(arm, overview.candidates[0]!, 32).mode).toBe("recorded");
});
