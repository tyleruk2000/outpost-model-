/**
 * Use a model from the Hub (`/hub-model`, lab-5rj.4): one page that follows one model
 * from its Hub page to a result on the person's own picture, then to a script that does
 * the same without the lab. CLIPSeg is the model that runs; SAM 3, the gated model the
 * owner was looking at, is explained beside it without running.
 *
 * Each step has its own address (`/hub-model/card`, `/code`, `/run`, `/yourself`,
 * `/kinds`); `/hub-model` is the first screen, which says what the page is for and why
 * the model it runs is not SAM 3 before anything else. Opening any of them reads only
 * `GET /api/hub-lesson`, which connects to nothing.
 */
import type { ReactNode } from "react";
import { Link, useParams } from "react-router";
import { GlossaryTerm } from "../../components/GlossaryTerm";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { CardStep } from "./CardStep";
import { CodeStep } from "./CodeStep";
import { LESSON_PATH, STEPS, StepFrame, StepIndex, stepPath, type StepId } from "./HubSteps";
import { KindsStep } from "./KindsStep";
import { useHubLesson, useLatestRun } from "./queries";
import { RunStep, runTensors, runTime } from "./RunStep";
import type { HubLessonStatus } from "./types";
import "./hubLesson.css";

const LEDE = "Follow one model from its Hub page to a result on your own picture, then run it without the lab.";

const lessonFlow: FlowStep[] = [
  { label: "The card", detail: "What the model is for, its size, its licence, whether it is gated.", why: "You know what a download costs before you start one." },
  { label: "The code", detail: "The example Python from the library, one line at a time.", why: "Every line says what goes in and what comes out." },
  { label: "Run it here", detail: "Your picture and phrases; the masks drawn and their numbers.", why: "You see the model work on something of your own." },
  { label: "Run it yourself", detail: "The same run as a script in Terminal.", why: "You can do it again without the lab." },
  { label: "Other kinds of model", detail: "Other jobs, and a small open model for each.", why: "Reading the card, loading the model with its library and using its output work the same way for every kind." },
];

/** One example's path through the library's example (transformers v4.57.6, `modeling_clipseg.py`). */
const pathFlow: FlowStep[] = [
  { label: "Picture and phrases", detail: <>The picture from its address (lines 1258–1259) and the phrases “a cat”, “a remote”, “a blanket” (line 1261).</>, why: "" },
  { label: "Processor", detail: <><code>AutoProcessor</code>, loaded on line 1255 and called on line 1262: it resizes the picture to 352 × 352 and turns each phrase into token ids.</>, why: "" },
  { label: "Tensors", detail: <>The processor’s output, <code>inputs</code>: the picture’s numbers and the phrases’ token ids, one row per phrase.</>, why: "" },
  { label: "Model", detail: <><code>CLIPSegForImageSegmentation</code>, loaded on line 1256 and called on line 1265, inside <code>torch.inference_mode()</code>.</>, why: "" },
  { label: "Logits", detail: <><code>outputs.logits</code> (line 1267): a grid of 352 × 352 scores for each phrase. The example prints <code>torch.Size([3, 352, 352])</code>.</>, why: "" },
  { label: "The lab’s sigmoid and threshold", detail: <>Not in the library’s example: the lab turns each logit into a score between 0 and 1 (<code>examples/hub_models/clipseg_segment.py</code>), and the run step keeps the squares at or above a threshold you choose.</>, why: "" },
  { label: "Coloured squares", detail: "The squares kept for each phrase, drawn over your picture in that phrase’s colour.", why: "" },
];

/** The first screen's purpose and the swap, said before the step list and any term. */
function Purpose() {
  return <div className="hub-purpose">
    <p className="hub-prose">You found a model on the <GlossaryTerm term="Hugging Face Hub" />. Its page has a card, some files and some Python. This page follows one model from that page to a result on your own picture, then shows you how to do it without the lab.</p>
    <p className="hub-prose">The model you may have been looking at, SAM 3, needs approval from Meta and a newer version of the library than the lab has, so the lab cannot run it. This page runs CLIPSeg, a smaller open model that also takes a picture and a phrase, and explains SAM 3’s code beside it without running it.</p>
  </div>;
}

function FirstScreen() {
  return <div className="hub-first">
    <p><Link className="button button--primary" to={stepPath("card")} state={{ focusStep: true }}>Start with step 1: {STEPS[0]!.title}</Link></p>
    <LearningFlow label="The five steps of this page" steps={lessonFlow} />
    <LearningFlow label="One example’s path through the library’s example code, with the line of modeling_clipseg.py (transformers v4.57.6) for each" steps={pathFlow} />
  </div>;
}

function NotBuilt({ step }: { step: StepId }) {
  return <StepFrame step={step}>
    <Empty title="This step is not built yet" hint="The lab does not have this step yet. Steps 1, 2, 3 and 5 work now." />
  </StepFrame>;
}

/** The code step, with a finished run's shapes beside the example's lines when there is one. */
function CodeWithRun({ status }: { status: HubLessonStatus }) {
  const latest = useLatestRun(status.latest_run?.state === "finished");
  const run = latest.data?.state === "finished" && latest.data.reply ? latest.data : null;
  return <CodeStep status={status} measured={run ? runTensors(run) : undefined} measuredAt={run ? runTime(run) : undefined} />;
}

function stepContent(step: StepId, status: HubLessonStatus): ReactNode {
  switch (step) {
    case "card": return <StepFrame step="card"><CardStep status={status} /></StepFrame>;
    case "code": return <StepFrame step="code"><CodeWithRun status={status} /></StepFrame>;
    case "run": return <StepFrame step="run"><RunStep status={status} /></StepFrame>;
    case "kinds": return <StepFrame step="kinds"><KindsStep status={status} /></StepFrame>;
    default: return <NotBuilt step={step} />;
  }
}

const isStep = (value: string): value is StepId => STEPS.some((step) => step.id === value);

export function HubLesson() {
  const rest = useParams()["*"] ?? "";
  const lesson = useHubLesson();
  const step = isStep(rest) ? rest : null;
  let body: ReactNode;
  if (rest !== "" && step === null) {
    body = <Empty title="There is no such step" hint="This lesson has five steps." action={<Link className="button" to={LESSON_PATH}>Open the first screen</Link>} />;
  } else if (lesson.isPending) {
    body = <Loading label="Reading what the lab recorded about the two models" />;
  } else if (lesson.isError) {
    body = <ErrorState error={lesson.error} retry={() => void lesson.refetch()} />;
  } else {
    body = step === null ? <FirstScreen /> : stepContent(step, lesson.data);
  }
  return <Page title="Use a model from the Hub" lede={LEDE}>
    {rest === "" && <Purpose />}
    <div className="hub-lesson">
      <StepIndex current={step} />
      <div className="hub-lesson__body">{body}</div>
    </div>
  </Page>;
}
