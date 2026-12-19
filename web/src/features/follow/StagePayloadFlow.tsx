import { LearningFlow } from "../../components/LearningFlow";
import type { Lesson } from "./session";
import { stagePayload, type Payload } from "./stagePayload";
import { stages } from "./stages";

function said(value: Payload) {
  return "text" in value ? value.text : <span className="follow-payload-missing">{value.missing}.</span>;
}

/**
 * The stage as a transformation of the selected example: the actual values that go in,
 * the operation, and the actual values that come out. A value that needs an action first
 * names that action, never a stand-in number.
 */
export function StagePayloadFlow({ lesson, datasetName, captureUnavailable }: { lesson: Lesson; datasetName?: string; captureUnavailable?: string | null }) {
  const { input, operation, output } = stagePayload(lesson, lesson.stage, datasetName, captureUnavailable);
  const next = stages[lesson.stage + 1];
  return <LearningFlow label="Your example at this stage: what goes in and what comes out" steps={[
    { label: "Goes in", detail: said(input), why: "" },
    { label: stages[lesson.stage]!.title, detail: operation, why: "" },
    { label: "Comes out", detail: said(output), why: "",
      next: next ? `${next.title} (stage ${lesson.stage + 2}).` : "This is the last stage." },
  ]} />;
}
