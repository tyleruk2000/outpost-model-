/** Draws a step's widget, or says what the person's lab needs first. */
import type { Widget } from "../../../content/courses/types";
import { ErrorState, Loading } from "../../../components/StateViews";
import { Missing } from "../exercises/Fill";
import type { CourseLab } from "../labData";
import { Characters } from "./Characters";
import { Checklist } from "./Checklist";
import { Continue } from "./Continue";
import { Encode } from "./Encode";
import { Flow } from "./Flow";
import { LabFacts } from "./LabFacts";
import { OddsWidget } from "./Odds";

export function CourseWidget({ widget, lab, labState, where, makeHref, onRan }: {
  widget: Widget; lab: CourseLab | undefined; labState: { pending: boolean; error: unknown; retry: () => void };
  where: { courseId: string; lessonId: string; stepId: string };
  makeHref: Record<"tokeniser" | "run", string | undefined>; onRan: () => void;
}) {
  switch (widget.kind) {
    case "flow": return <Flow label={widget.label} steps={widget.steps} />;
    case "characters": return <Characters text={widget.text} />;
    case "checklist": return <Checklist {...where} items={widget.items} />;
    default: break;
  }
  if (labState.error) return <ErrorState error={labState.error} retry={labState.retry} />;
  if (!lab) return <Loading label="Reading your lab" />;
  switch (widget.kind) {
    case "lab-facts": return <LabFacts lab={lab} />;
    case "encode": return lab.tokeniser ? <Encode tokeniser={lab.tokeniser} text={widget.text} /> : <Missing need="tokeniser" makeHref={makeHref.tokeniser} />;
    case "odds": return lab.run ? <OddsWidget run={lab.run} prompt={widget.prompt} {...(widget.temperatures ? { temperatures: widget.temperatures } : {})} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "continue": return lab.run ? <Continue run={lab.run} starter={widget.starter} temperatures={widget.temperatures} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
  }
}
