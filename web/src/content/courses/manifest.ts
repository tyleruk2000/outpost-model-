/**
 * The server's copy of the courses (`server/modellab/courses/manifest.json`): ids, titles,
 * each step's kind and each do-it's check, and the facts from the code the text states.
 * Written by `courses.test.ts`; the server reads nothing else from the content.
 */
import { FACTS } from "./facts";
import { COURSES } from "./index";
import { lessonsOf, stepKind, type FactId } from "./types";

export function courseManifest() {
  const facts = new Set<FactId>();
  const courses = COURSES.map(course => ({
    id: course.id,
    title: course.title,
    lessons: lessonsOf(course).map(({ lesson }) => ({
      id: lesson.id,
      title: lesson.title,
      steps: lesson.steps.map(step => {
        for (const fact of step.facts ?? []) facts.add(fact);
        if (step.exercise?.kind === "fill" && step.exercise.answer.kind === "number" && step.exercise.answer.fact) facts.add(step.exercise.answer.fact);
        const checklist = step.widget?.kind === "checklist" ? { checklist: step.widget.items.map(item => item.check) } : {};
        const fresh = step.exercise?.kind === "doit" && step.exercise.fresh ? { fresh: true } : {};
        return { id: step.id, kind: stepKind(step), check: step.exercise?.kind === "doit" ? step.exercise.check : null, ...checklist, ...fresh };
      }),
    })),
  }));
  return { version: 1, courses, facts: [...facts].sort().map(id => ({ id, value: FACTS[id].value })) };
}
