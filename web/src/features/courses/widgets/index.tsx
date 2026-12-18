/** Draws a step's widget, or says what the person's lab needs first. */
import { AgentInstructions } from "./AgentInstructions";
import { AgentPage } from "./AgentPage";
import { AgentRun } from "./AgentRun";
import { OllamaCheck } from "./Ollama";
import { SearchResult } from "./SearchResult";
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
import { Loss } from "./Loss";
import { trainingRun } from "../runLosses";
import { PasteText } from "./PasteText";
import { RunLink } from "./RunLink";
import { Tree } from "./Tree";
import { WindowWidget } from "./Window";
import { VocabWidget } from "./Vocab";
import { EmbeddingWidget } from "./Embedding";
import { OneUpdateWidget } from "./OneUpdate";
import { Schedule } from "./Schedule";
import { Overfit } from "./Overfit";
import { FirstBatchWidget } from "./FirstBatch";
import { WeightGradientWidget } from "./WeightGradient";
import { DatasetSize } from "./DatasetSplit";
import { TwoRuns } from "./TwoRuns";
import { TreeWidget } from "./LessonTree";
import { ChatTemplateWidget } from "./ChatTemplate";
import { WordScoresWidget } from "./WordScores";
import { MeaningVsWords } from "./MeaningVsWords";
import { AgentLoop } from "./AgentLoop";
import { AgentTryWidget } from "./AgentTry";
import { AgentInjection } from "./AgentInjection";
import { AgentRequest } from "./AgentRequest";
import { DrawsWidget } from "./Draws";
import { LoopWidget } from "./Loop";

export function CourseWidget({ widget, lab, labState, where, makeHref, onRan }: {
  widget: Widget; lab: CourseLab | undefined; labState: { pending: boolean; error: unknown; retry: () => void };
  where: { courseId: string; lessonId: string; stepId: string };
  makeHref: Record<"tokeniser" | "run", string | undefined>; onRan: () => void;
}) {
  switch (widget.kind) {
    case "flow": return <Flow label={widget.label} steps={widget.steps} />;
    case "characters": return <Characters text={widget.text} />;
    case "checklist": return <Checklist {...where} items={widget.items} />;
    case "paste-text": return <PasteText title={widget.title} text={widget.text} />;
    case "tree": return <Tree />;
    case "agent-instructions": return <AgentInstructions show={widget.show} />;
    case "agent-page": return <AgentPage page={widget.page} />;
    case "search-result": return <SearchResult question={widget.question} passageOpen={widget.passageOpen === true} />;
    case "agent-run": return <AgentRun task={widget.task} />;
    case "ollama": return <OllamaCheck />;
    case "overfit": return <Overfit />;
    case "lesson-tree": return <TreeWidget show={widget.show} />;
    case "meaning-vs-words": return <MeaningVsWords question={widget.question} onRan={onRan} />;
    case "agent-loop": return <AgentLoop task={widget.task} predictions={widget.predictions} onRan={onRan} />;
    case "agent-try": return <AgentTryWidget page={widget.page} onRan={onRan} />;
    case "agent-injection": return <AgentInjection onRan={onRan} />;
    case "agent-request": return <AgentRequest task={widget.task} show={widget.show} />;
    case "word-scores": return <WordScoresWidget question={widget.question} showIdf={widget.show === "idf"} onRan={onRan} />;
    default: break;
  }
  if (labState.error) return <ErrorState error={labState.error} retry={labState.retry} />;
  if (!lab) return <Loading label="Reading your lab" />;
  switch (widget.kind) {
    case "lab-facts": return <LabFacts lab={lab} />;
    case "encode": return lab.tokeniser ? <Encode tokeniser={lab.tokeniser} text={widget.text} /> : <Missing need="tokeniser" makeHref={makeHref.tokeniser} lab={lab} />;
    case "odds": return lab.run ? <OddsWidget run={lab.run} prompt={widget.prompt} {...(widget.temperatures ? { temperatures: widget.temperatures } : {})} {...(widget.topKs ? { topKs: widget.topKs } : {})} scores={widget.scores === true} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "draws": return lab.run ? <DrawsWidget run={lab.run} prompt={widget.prompt} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "loop": return lab.run ? <LoopWidget run={lab.run} starter={widget.starter} turns={widget.turns} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "continue": return lab.run ? <Continue run={lab.run} starter={widget.starter} temperatures={widget.temperatures} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "loss": return trainingRun(lab) ? <Loss lab={lab} run={trainingRun(lab)!} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "run-link": return trainingRun(lab) ? <RunLink run={trainingRun(lab)!} view={widget.view} label={widget.label} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "window": return lab.run ? <WindowWidget run={lab.run} text={widget.text} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "vocab": return lab.tokeniser ? <VocabWidget tokeniser={lab.tokeniser} start={widget.start} notRuns={lab.tokeniserIsRuns === false} /> : <Missing need="tokeniser" makeHref={makeHref.tokeniser} lab={lab} />;
    case "embedding": return lab.run ? <EmbeddingWidget run={lab.run} text={widget.text} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "one-update": return trainingRun(lab) ? <OneUpdateWidget run={trainingRun(lab)!} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "first-batch": return trainingRun(lab) ? <FirstBatchWidget run={trainingRun(lab)!} show={widget.show} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "update-weight": return trainingRun(lab) ? <WeightGradientWidget run={trainingRun(lab)!} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "dataset-size": return trainingRun(lab) ? <DatasetSize run={trainingRun(lab)!} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "two-runs": return <TwoRuns runs={lab.scratchRuns} show={widget.show} />;
    case "chat-template": return lab.run ? <ChatTemplateWidget run={lab.run} onRan={onRan} /> : <Missing need="run" makeHref={makeHref.run} />;
    case "schedule": return trainingRun(lab) ? <Schedule run={trainingRun(lab)!} peak={widget.peak} /> : <Missing need="run" makeHref={makeHref.run} />;
  }
}
