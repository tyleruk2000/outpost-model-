/** The build's checklist: each line asks the server's check now, says what it found, and links to where to do it. */
import { useQueries } from "@tanstack/react-query";
import { Link } from "react-router";
import type { CheckRef } from "../../../content/courses/types";
import { GlossedText } from "../../../components/GlossedText";
import { ErrorState, Loading } from "../../../components/StateViews";
import { COMMON } from "../../../content/courses/strings";
import { checkStep } from "../api";

export function Checklist({ courseId, lessonId, stepId, items }: {
  courseId: string; lessonId: string; stepId: string; items: readonly { label: string; check: CheckRef; go: { href: string; label: string } }[];
}) {
  const results = useQueries({ queries: items.map((_, index) => ({
    queryKey: ["courses", "checklist", courseId, lessonId, stepId, index] as const,
    queryFn: () => checkStep(courseId, lessonId, stepId, index),
    retry: false,
  })) });
  return <ul className="course-widget course-checklist">
    {items.map((item, index) => {
      const result = results[index]!;
      return <li key={item.label} className="course-checklist__item" data-state={result.data?.passed ? "done" : "todo"}>
        <span className="course-checklist__mark" aria-hidden="true">{result.data?.passed ? "✓" : "○"}</span>
        <span className="course-checklist__body">
          <strong><GlossedText text={item.label} terms={COMMON} /></strong>{" "}
          {result.isPending ? <Loading label="Checking" /> : result.isError ? <ErrorState error={result.error} retry={() => void result.refetch()} />
            : <><span className="course-checklist__state">{result.data.passed ? "Done." : "Not yet."}</span> <GlossedText text={result.data.says} terms={COMMON} />{" "}
              {!result.data.passed && <Link to={item.go.href}>{item.go.label}</Link>}</>}
        </span>
      </li>;
    })}
  </ul>;
}
