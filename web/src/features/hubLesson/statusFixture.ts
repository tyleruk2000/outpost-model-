/**
 * For tests: `GET /api/hub-lesson` exactly as the server sends it on a new data folder
 * (`fixtures/status.json`, kept equal to the real route's reply by
 * `server/tests/test_hub_lesson_assets.py::test_the_web_tests_use_the_status_routes_real_reply`),
 * with the fields a test needs changed.
 */
import status from "./fixtures/status.json";
import type { HubLessonStatus } from "../../api/types/hubLesson";

export function lessonStatus(overrides: Partial<HubLessonStatus> = {}): HubLessonStatus {
  return { ...(status as unknown as HubLessonStatus), ...overrides };
}
