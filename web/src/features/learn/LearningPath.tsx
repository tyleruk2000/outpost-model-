import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import guide from "../../../../docs/learning-path.md?raw";
import { GuideMarkdown } from "../guides/GuideMarkdown";
import { guideHref } from "../guides/guideSlugs";
import { CheckpointLesson } from "./CheckpointLesson";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import "./learning.css";

const lessons = guide.split(/^## /m).slice(1).map(section => {
  const [title, ...body] = section.split("\n");
  return { title: title!.trim(), id: title!.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-"), body: body.join("\n").trim() };
});

const flows: Record<string, string[][]> = {
  "start-here": [["Prepare", "Choose example text"], ["Learn", "Adjust a small model"], ["Inspect", "Follow its calculations"], ["Experiment", "Change one thing and compare"]],
  "data-training-and-validation": [["Sources", "Text you selected"], ["Preparation", "Read and clean"], ["Training", "Practise and update"], ["Validation", "Check without updates"]],
  "text-and-tokenisation": [["Text", "Keep spaces and punctuation"], ["Pieces", "Characters or learned byte groups"], ["Token IDs", "Look up the saved vocabulary"], ["Decode", "Join the pieces in order"]],
  embeddings: [["Token ID", "Choose a row"], ["Learned table", "One vector per token"], ["Vector", "A list of numbers"], ["Model layers", "Calculate with the list"]],
  "neurons-and-neural-networks": [["Inputs", "Numbers from data or a previous layer"], ["Weighted sum", "Multiply each input by its weight and add the products"], ["Add the bias", "Shift the weighted sum by a learned number"], ["Apply GELU", "Bend the result with a smooth curve"], ["Next layer", "Combine many neuron outputs"]],
  "attention-and-the-transformer": [["Token vectors", "Learned representations"], ["Attention", "Mix information between positions"], ["Feed-forward", "Transform each position"], ["Residual addition", "Add to the running representation"]],
  "loss-and-evaluation": [["Prediction", "Chances of possible answers"], ["Known answer", "Actual next token in the example"], ["Loss", "Penalty for that prediction"], ["Compare", "Same evaluation, different saved steps"]],
  "backpropagation-and-training": [["Forward pass", "Make a prediction"], ["Loss", "Measure the error"], ["Backward pass", "Calculate gradients"], ["Optimiser", "Update weights and repeat"]],
  "cpus-gpus-and-memory": [["Disk", "Saved text and checkpoints"], ["Working memory", "Weights and calculation data"], ["Processor", "CPU or GPU runs operations"], ["Measurements", "Time, memory and throughput"]],
  "inference-and-generation": [["Prompt", "Input tokens"], ["Saved model", "Calculate next-token chances"], ["Sampling", "Choose a token"], ["Continuation", "Append it, repeat or stop"]],
  "build-a-real-document-assistant": [["Question", "From your application"], ["Retrieval or tools", "Find relevant information"], ["Model server", "Generate from the assembled input"], ["Answer", "Show sources and handle failures"]],
  "other-kinds-of-models-and-what-comes-next": [["Task", "What should the system do?"], ["Examples", "Inputs and any target outputs"], ["Objective", "What counts as better?"], ["Evaluation", "Test the result on the actual task"]],
};
const destinations: Record<string, { href: string; label: string }> = {
  "start-here": { href: "/datasets", label: "Try this in Datasets" },
  "data-training-and-validation": { href: "/datasets", label: "Try this in Datasets" },
  "text-and-tokenisation": { href: "/tokenisers", label: "Try this in Tokenisers" },
  embeddings: { href: "/explore?panel=embeddings", label: "Try this in Explore" },
  "neurons-and-neural-networks": { href: "/explore?panel=neurons", label: "Try this in Explore" },
  "attention-and-the-transformer": { href: "/explore?panel=attention", label: "Try this in Explore" },
  "loss-and-evaluation": { href: "/runs", label: "Try this in Runs" },
  "backpropagation-and-training": { href: "/runs", label: "Find a checkpoint in Runs" },
  "cpus-gpus-and-memory": { href: "/train", label: "Try this in Train" },
  "inference-and-generation": { href: "/explore?panel=step", label: "Try this in Step through" },
  "build-a-real-document-assistant": { href: "/map", label: "See the application map" },
  "other-kinds-of-models-and-what-comes-next": { href: "/resources", label: "Explore further resources" },
};

export function LearningPath() {
  const [params] = useSearchParams();
  const index = Math.max(0, lessons.findIndex(lesson => lesson.id === params.get("lesson")));
  const lesson = lessons[index]!;
  const heading = useRef<HTMLHeadingElement>(null);
  const previousLesson = useRef(lesson.id);
  useEffect(() => {
    if (previousLesson.current !== lesson.id) heading.current?.focus();
    previousLesson.current = lesson.id;
  }, [lesson.id]);
  const destination = destinations[lesson.id];
  const steps: FlowStep[] = (flows[lesson.id] ?? []).map(([label, detail]) => ({ label: label!, detail: detail! }));
  return <Page title="Learning path" lede="Start with no assumed knowledge. Follow a small model from examples to predictions, then connect those ideas to real applications.">
    <details className="learning-path__index"><summary>Choose a lesson · {index + 1} of {lessons.length}</summary>
    <nav className="learning-path__lessons" aria-label="Lessons">
      {lessons.map((entry, position) => <Link key={entry.id} to={`/learn?lesson=${entry.id}`} aria-current={lesson.id === entry.id ? "page" : undefined}>
        <span aria-hidden="true">{position + 1}. </span>{entry.title}
      </Link>)}
    </nav></details>
    <article className="learning-lesson" aria-labelledby="lesson-title" key={lesson.id}>
      <p className="learning-lesson__position">Lesson {index + 1} of {lessons.length}</p>
      <h2 id="lesson-title" ref={heading} tabIndex={-1}>{lesson.title}</h2>
      <LearningFlow label="The idea in pictures" steps={steps} />
      <div className="learning-lesson__text"><GuideMarkdown text={lesson.body} sourcePath="docs/learning-path.md" /></div>
      {lesson.id === "neurons-and-neural-networks" && <><CheckpointLesson /><SeeElsewhere topic="training" /></>}
      {destination && <Link className="button" to={destination.href}>{destination.label}</Link>}
      <nav className="learning-lesson__next" aria-label="Move between lessons">
        {index > 0 && <Link to={`/learn?lesson=${lessons[index - 1]!.id}`}>Previous lesson: {lessons[index - 1]!.title}</Link>}
        {index < lessons.length - 1 && <Link to={`/learn?lesson=${lessons[index + 1]!.id}`}>Next lesson: {lessons[index + 1]!.title}</Link>}
      </nav>
    </article>
    <Link to="/ngram">Open the N-gram lab and predict by counting</Link>
    <Link to={guideHref("docs/learning-path.md", lesson.id)}>Read this lesson in the learning path guide</Link>
  </Page>;
}
