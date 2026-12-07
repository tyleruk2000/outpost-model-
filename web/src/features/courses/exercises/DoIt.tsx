/**
 * A task in the lab: a link to the screen that does it, then Check my lab, which asks the
 * server's check for this step (`server/modellab/courses/checks_*.py`). Only a passed
 * check is recorded, and the server checks again before it records it.
 */
import { useMutation } from "@tanstack/react-query";
import { useRef, useState } from "react";
import { Link } from "react-router";
import { Explained } from "../../../components/ControlHelp";
import { ErrorState, Loading } from "../../../components/StateViews";
import { checkStep, type CheckResult } from "../api";
import { Feedback, Hint, type ExerciseContext } from "./shared";

export function DoIt({ courseId, lessonId, stepId, go, done, fresh = false, context }: {
  courseId: string; lessonId: string; stepId: string; go: { href: string; label: string }; done: boolean;
  /** Only what is made in this lesson counts (the server's check says so too). */
  fresh?: boolean; context: ExerciseContext;
}) {
  const attempts = useRef(0);
  const [result, setResult] = useState<{ check: CheckResult; attempt: number } | null>(null);
  const check = useMutation({
    mutationFn: () => checkStep(courseId, lessonId, stepId),
    onSuccess: found => {
      attempts.current += 1;
      setResult({ check: found, attempt: attempts.current });
      if (found.passed) context.record("done");
    },
  });
  return <div className="course-exercise">
    <p className="course-exercise__prompt">{context.gloss("task")}</p>
    {fresh && <p className="course-exercise__note">What counts: only what you make for this build, started after you first opened this lesson or in the hour before. Older work in your lab does not.</p>}
    <div className="course-exercise__actions">
      <Link className="button" to={go.href}>{go.label}</Link>
      <Explained action="courses.doit.check">
        {control => <button {...control} type="button" className="button button--primary" disabled={check.isPending} onClick={() => check.mutate()}>Check my lab</button>}
      </Explained>
    </div>
    {done && !result && <p className="course-exercise__note">Done earlier: the lab found what this step asks for.</p>}
    {check.isPending && <Loading label="Checking your lab" />}
    {check.isError && <ErrorState error={check.error} retry={() => check.mutate()} />}
    {!result?.check.passed && <Hint>{context.gloss("hint")}</Hint>}
    {result && <Feedback verdict={result.check.passed ? "right" : "wrong"} attempt={result.attempt} recordError={context.recordError} retryRecord={context.retryRecord} next={context.next}
      title={result.check.passed ? "Done" : "Not yet"}>
      <p>{result.check.says}</p>
      {result.check.passed ? <p>{context.gloss("afterwards")}</p> : <p className="course-feedback__again">Do it with the link above, then check again.</p>}
    </Feedback>}
  </div>;
}
