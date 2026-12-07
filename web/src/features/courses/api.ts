/**
 * Course progress and do-it checks on the lab's server (`server/modellab/courses/routes.py`).
 * Query keys start with "courses".
 */
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "../../api/client";

/** One step's record: done, and whether it was answered wrong and still waits for review. */
export interface StepRecord {
  done: boolean;
  missed: boolean;
  at: string;
  /** A passed do-it: what its check found (`CheckResult.found`), by kind and ID. */
  found?: { kind: string; id: string };
}

/** `server/modellab/courses/progress.py` `read`. */
export interface CourseProgress {
  course: string;
  /** Keyed `<lesson id>/<step id>`. */
  steps: Record<string, StepRecord>;
  last: { lesson: string; step: string; at: string } | null;
  updated_at: string | null;
  /** Set when the saved file could not be read: the course then reads as not started, and the file is kept until the person deletes it. */
  damaged?: { code: string; message: string; hint: string | null };
}

export type StepResult = "seen" | "done" | "right" | "wrong";

/** `POST /api/courses/{course}/{lesson}/{step}/check`. */
export interface CheckResult {
  passed: boolean;
  says: string;
  found: { kind: string; id: string; [key: string]: unknown } | null;
}

export const progressKey = ["courses", "progress"] as const;

export const progressQuery = {
  queryKey: progressKey,
  queryFn: ({ signal }: { signal: AbortSignal }) =>
    api.get<{ courses: Record<string, CourseProgress> }>("/api/courses/progress", { signal }).then(body => body.courses),
};

export const stepKey = (lesson: string, step: string) => `${lesson}/${step}`;

/** Record one step on the server, and put the course's new progress into the cache. */
export function useRecordStep(courseId: string) {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (body: { lesson: string; step: string; result: StepResult; review?: boolean }) =>
      api.post<CourseProgress>(`/api/courses/${encodeURIComponent(courseId)}/steps`, body),
    onSuccess: saved => {
      client.setQueryData<Record<string, CourseProgress>>(progressKey, every => every ? { ...every, [courseId]: saved } : every);
    },
  });
}

export function checkStep(courseId: string, lessonId: string, stepId: string, item?: number): Promise<CheckResult> {
  const path = [courseId, lessonId, stepId].map(encodeURIComponent).join("/");
  return api.post<CheckResult>(`/api/courses/${path}/check${item === undefined ? "" : `?item=${item}`}`);
}
