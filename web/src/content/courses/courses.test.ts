/**
 * The course content is data; this checks it, and writes the server's copy of its ids.
 *
 * It fails when a step breaks the step limits, an option has no explanation, a glossary
 * term has no entry, a link goes to no route, a widget or check does not exist, a fact a
 * step quotes is not in its text, or `server/modellab/courses/manifest.json` is out of
 * date. Regenerate the manifest with `UPDATE_COURSE_MANIFEST=1 pnpm exec vitest run src/content/courses`.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { matchRoutes } from "react-router";
import { describe, expect, it } from "vitest";
import { appRoutes } from "../../app/routes";
import { glossaryAnchor } from "../guideGlossary";
import { WIDGET_KINDS } from "../../features/courses/widgetKinds";
import { FACTS } from "./facts";
import { COURSES } from "./index";
import { courseManifest } from "./manifest";
import { lessonsOf, type Exercise } from "./types";
import { stepStrings, termsByString } from "./strings";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../../..");
const MANIFEST = path.join(root, "server/modellab/courses/manifest.json");
const ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;
const MAX_PARAGRAPHS = 3;
const MAX_PARAGRAPH = 340;
const MAX_PROMPT = 220;

/** Every check the server registers (`@register("name"` in `server/modellab/courses/checks_*.py`). */
function serverChecks(): Set<string> {
  const folder = path.join(root, "server/modellab/courses");
  const names = new Set<string>();
  for (const file of fs.readdirSync(folder).filter(name => /^checks_.+\.py$/.test(name)))
    for (const [, name] of fs.readFileSync(path.join(folder, file), "utf8").matchAll(/@register\("([a-z_]+)"/g)) names.add(name!);
  return names;
}

const learningPathLessons = new Set(
  fs.readFileSync(path.join(root, "docs/learning-path.md"), "utf8").split(/^## /m).slice(1)
    .map(section => section.split("\n")[0]!.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-")),
);

const routeExists = (href: string) => {
  const pathname = new URL(href, "http://lab.test").pathname;
  const match = matchRoutes(appRoutes, pathname);
  return !!match && match.at(-1)!.route.path !== "*";
};

const everyStep = () => COURSES.flatMap(course => lessonsOf(course).flatMap(({ lesson }) =>
  lesson.steps.map(step => ({ course, lesson, step, where: `${course.id}/${lesson.id}/${step.id}` }))));

function exerciseProblems(exercise: Exercise): string[] {
  const problems: string[] = [];
  const needs = (value: string | undefined, name: string) => { if (!value?.trim()) problems.push(`no ${name}`); };
  if ("hint" in exercise) needs(exercise.hint, "hint");
  switch (exercise.kind) {
    case "choose":
    case "several": {
      const right = exercise.options.filter(option => option.right).length;
      if (exercise.kind === "choose" && right !== 1) problems.push(`choose needs exactly one right option, has ${right}`);
      if (exercise.kind === "several" && (right < 1 || right === exercise.options.length)) problems.push("several needs a right and a wrong option");
      if (exercise.options.length < 2 || exercise.options.length > 5) problems.push("2 to 5 options");
      for (const option of exercise.options) needs(option.why, `why for “${option.text}”`);
      break;
    }
    case "order":
      if (exercise.items.length < 3 || exercise.items.length > 6) problems.push("3 to 6 items to order");
      needs(exercise.why, "why");
      break;
    case "fill":
      needs(exercise.why, "why");
      if (exercise.answer.kind === "word" && exercise.answer.accept.length === 0) problems.push("no accepted word");
      if (exercise.answer.kind !== "word" && !(exercise.answer.tolerance >= 0)) problems.push("no tolerance");
      if (exercise.answer.kind === "number" && exercise.answer.fact && FACTS[exercise.answer.fact].value !== exercise.answer.value)
        problems.push(`answer ${exercise.answer.value} is not fact ${exercise.answer.fact}`);
      break;
    case "predict":
      needs(exercise.afterwards, "afterwards");
      for (const option of exercise.options ?? []) needs(option.why, `why for “${option.text}”`);
      if (exercise.options && exercise.options.filter(option => option.right).length !== 1) problems.push("a predict with options needs one right option");
      break;
    case "doit":
      needs(exercise.task, "task");
      needs(exercise.afterwards, "afterwards");
      break;
    case "try":
      needs(exercise.afterwards, "afterwards");
      break;
  }
  return problems;
}

describe("course content", () => {
  it("has unique, well-formed ids at every level", () => {
    const courseIds = COURSES.map(course => course.id);
    expect(new Set(courseIds).size).toBe(courseIds.length);
    for (const course of COURSES) {
      expect(course.id).toMatch(ID);
      const lessonIds = lessonsOf(course).map(({ lesson }) => lesson.id);
      expect(new Set(lessonIds).size, course.id).toBe(lessonIds.length);
      for (const section of course.sections) expect(section.id).toMatch(ID);
      for (const { lesson } of lessonsOf(course)) {
        expect(lesson.id).toMatch(ID);
        const stepIds = lesson.steps.map(step => step.id);
        expect(new Set(stepIds).size, lesson.id).toBe(stepIds.length);
        for (const id of stepIds) expect(id).toMatch(ID);
      }
      expect(lessonsOf(course).filter(({ lesson }) => lesson.build), `${course.id} ends in one build`).toHaveLength(1);
      expect(lessonsOf(course).at(-1)!.lesson.build, `${course.id}'s last lesson is its build`).toBe(true);
      expect(course.canExplain.length).toBeGreaterThanOrEqual(3);
    }
  });

  it("keeps every lesson to 5 to 10 steps and every step to one screenful", () => {
    const problems: string[] = [];
    for (const { lesson, step, where } of everyStep()) {
      if (lesson.steps.length < 5 || lesson.steps.length > 10) problems.push(`${lesson.id}: ${lesson.steps.length} steps`);
      if (step.text.length < 1 || step.text.length > MAX_PARAGRAPHS) problems.push(`${where}: ${step.text.length} paragraphs`);
      for (const paragraph of step.text) if (paragraph.length > MAX_PARAGRAPH) problems.push(`${where}: a paragraph of ${paragraph.length} characters`);
      const prompt = step.exercise && ("prompt" in step.exercise ? step.exercise.prompt : step.exercise.task);
      if (prompt && prompt.length > MAX_PROMPT) problems.push(`${where}: a prompt of ${prompt.length} characters`);
    }
    expect([...new Set(problems)]).toEqual([]);
  });

  it("gives most steps an exercise, and every exercise its explanations and hint", () => {
    const problems = everyStep().flatMap(({ step, where }) => step.exercise ? exerciseProblems(step.exercise).map(problem => `${where}: ${problem}`) : []);
    expect(problems).toEqual([]);
    const steps = everyStep();
    expect(steps.filter(({ step }) => step.exercise).length / steps.length).toBeGreaterThan(0.6);
  });

  it("links only to glossary entries that exist, for words the step uses", () => {
    const problems: string[] = [];
    for (const { step, where } of everyStep()) {
      const text = stepStrings(step).map(({ text }) => text).join("\n").toLowerCase();
      for (const [word, term] of step.terms ?? []) {
        if (!glossaryAnchor(term)) problems.push(`${where}: no glossary entry “${term}”`);
        if (!text.includes(word.toLowerCase())) problems.push(`${where}: “${word}” is not in the step`);
      }
    }
    expect(problems).toEqual([]);
  });

  it("links to real screens, real Learning path lessons, real widgets and real server checks", () => {
    const checks = serverChecks();
    const problems: string[] = [];
    const checkRef = (where: string, name: string) => { if (!checks.has(name)) problems.push(`${where}: no server check ${name}`); };
    const link = (where: string, href: string) => { if (!routeExists(href)) problems.push(`${where}: no route for ${href}`); };
    for (const course of COURSES) for (const { lesson } of lessonsOf(course))
      if (lesson.learningPath && !learningPathLessons.has(lesson.learningPath)) problems.push(`${lesson.id}: no Learning path lesson ${lesson.learningPath}`);
    for (const { lesson, step, where } of everyStep()) {
      if (step.widget && !WIDGET_KINDS.includes(step.widget.kind)) problems.push(`${where}: no widget ${step.widget.kind}`);
      if (step.widget?.kind === "checklist") for (const item of step.widget.items) { checkRef(where, item.check.name); link(where, item.go.href); }
      if (step.exercise?.kind === "doit") { checkRef(where, step.exercise.check.name); link(where, step.exercise.go.href); }
      if (step.further) link(where, step.further.href);
      if (step.exercise?.kind === "try" && !step.widget) problems.push(`${where}: a try step needs its widget`);
      if (step.exercise?.kind === "doit" && step.exercise.fresh && !lesson.build) problems.push(`${where}: only a build's do-it asks for something made in its lesson`);
    }
    expect(problems).toEqual([]);
  });

  it("asks each build's do-its for something made in that lesson, except a search the lab cannot date", () => {
    const stale = everyStep().filter(({ lesson, step }) => lesson.build && step.exercise?.kind === "doit" && !step.exercise.fresh
      && step.exercise.check.name !== "knowledge_search_done").map(({ where }) => where);
    expect(stale).toEqual([]);
  });

  it("links each outside document a step quotes, and names it in the step", () => {
    const problems: string[] = [];
    const publishers = new Set(everyStep().flatMap(({ step }) => (step.sources ?? []).map(source => source.publisher)));
    expect(publishers.size, "the courses quote outside sources").toBeGreaterThan(0);
    for (const { step, where } of everyStep()) {
      const text = stepStrings(step).map(({ text }) => text).join("\n");
      for (const source of step.sources ?? []) {
        if (!/^https:\/\/[^\s/]+\.[^\s]+$/.test(source.url)) problems.push(`${where}: ${source.url} is not an https address`);
        if (!/^\d{4}-\d{2}-\d{2}$/.test(source.read) || Number.isNaN(Date.parse(source.read))) problems.push(`${where}: read date ${source.read}`);
        if (!source.title.trim()) problems.push(`${where}: a source with no title`);
        if (!text.includes(source.publisher)) problems.push(`${where}: lists ${source.publisher} but does not name it`);
      }
      // A step that names a publisher the courses quote carries that publisher's source.
      for (const publisher of publishers)
        if (new RegExp(`\\b${publisher}\\b`).test(text) && !(step.sources ?? []).some(source => source.publisher === publisher))
          problems.push(`${where}: names ${publisher} with no source link`);
    }
    expect(problems).toEqual([]);
  });

  it("states each fact from the code as the code has it", () => {
    const problems: string[] = [];
    for (const { step, where } of everyStep()) {
      const text = stepStrings(step).map(({ text }) => text).join("\n");
      for (const fact of step.facts ?? [])
        if (!new RegExp(`(?<![\\d.,])${FACTS[fact].written.replace(/[.,]/g, "\\$&")}(?![\\d])`).test(text)) problems.push(`${where}: does not state ${fact} (${FACTS[fact].written})`);
    }
    expect(problems).toEqual([]);
  });

  it("keeps the server's manifest in step with the content", () => {
    const generated = `${JSON.stringify(courseManifest(), null, 1)}\n`;
    if (process.env.UPDATE_COURSE_MANIFEST) fs.writeFileSync(MANIFEST, generated);
    expect(fs.existsSync(MANIFEST) ? fs.readFileSync(MANIFEST, "utf8") : "").toBe(generated);
  });
});

describe("first-use glossary links", () => {
  it("links whichever word for an entry comes first, so a plural before its singular is the one linked", () => {
    const step = { id: "probe", title: "Probe", text: ["Text is cut into tokens, one token per character.", "A token again."] };
    const terms = termsByString(step);
    expect(terms.get("text.0")).toContainEqual(["tokens", "Token"]);
    expect(terms.get("text.0")).not.toContainEqual(["token", "Token"]);
    expect(terms.get("text.1")).not.toContainEqual(["token", "Token"]);
  });
});
