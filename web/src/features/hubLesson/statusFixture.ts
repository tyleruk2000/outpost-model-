/**
 * For tests: `GET /api/hub-lesson` as the server sends it, built from the manifest itself
 * the way `server/modellab/hub_lesson/catalogue.py recorded()` builds it, so the screens
 * are tested against the recorded facts and not a copy that could drift.
 */
import manifest from "../../../../server/modellab/hub_lesson/manifest.json";
import type { HubLessonStatus } from "./types";

export function lessonStatus(overrides: Partial<HubLessonStatus> = {}): HubLessonStatus {
  return {
    recorded_on: manifest.recorded_on,
    models: manifest.models as HubLessonStatus["models"],
    examples: manifest.examples,
    example_picture: manifest.picture,
    sam3_card: manifest.sam3_card,
    tour: manifest.tour,
    model_files: "absent",
    picture: "absent",
    environment: { present: false, python: "/lab/examples/hub_models/.venv/bin/python" },
    sandbox: true,
    latest_run: null,
    ...overrides,
  };
}
