import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import guide from "../../../../docs/learning-path.md?raw";
import { GuideMarkdown } from "../guides/GuideMarkdown";
import { guideHref } from "../../content/guideSlugs";
import { CheckpointLesson } from "./CheckpointLesson";
import { TokeniserLesson } from "./TokeniserLesson";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { LearningFlow } from "../../components/LearningFlow";
import { SAMPLE_WALK_LABEL, sampleWalkFlows } from "../../content/sampleWalkFlows";
import { Page } from "../../components/Page";
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import "./learning.css";

const lessons = guide.split(/^## /m).slice(1).map(section => {
  const [title, ...body] = section.split("\n");
  return { title: title!.trim(), id: title!.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-"), body: body.join("\n").trim() };
});

// Eight lessons draw their idea as the built-in sample's own numbers (`sampleWalkFlows`). The
// others have no row of boxes: the start screen, the tokeniser lesson, the checkpoint neuron and
// the screens their buttons open show the real thing, and a row of their words added nothing.
const flows = sampleWalkFlows;
const destinations: Record<string, { href: string; label: string }> = {
  "start-here": { href: "/start", label: "Try this on the start screen" },
  "data-training-and-validation": { href: "/datasets", label: "Try this in Datasets" },
  "text-and-tokenisation": { href: "/tokenisers", label: "Try this in Tokenisers" },
  embeddings: { href: "/explore?panel=embeddings", label: "Try this in Explore" },
  "neurons-and-neural-networks": { href: "/explore?panel=neurons", label: "Try this in Explore" },
  "attention-and-the-transformer": { href: "/explore?panel=attention", label: "Try this in Explore" },
  "loss-and-evaluation": { href: "/train/lesson", label: "Try the short training experiment" },
  "backpropagation-and-training": { href: "/train/lesson", label: "Watch training change a model" },
  "cpus-gpus-and-memory": { href: "/train", label: "Try this in Train" },
  "inference-and-generation": { href: "/explore?panel=step", label: "Try this in Step through" },
  "fine-tuning-a-saved-model": { href: "/train/fine-tune", label: "Try this in Fine-tune a saved model" },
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
  // The course lessons that teach this lesson's ideas, step by step with exercises.
  const courseLessons = COURSES.flatMap(course => lessonsOf(course).filter(entry => entry.lesson.learningPath === lesson.id)
    .map(entry => ({ course, lesson: entry.lesson })));
  const steps = flows[lesson.id] ?? [];
  const paragraphEnd = lesson.body.indexOf("\n\n");
  const definition = paragraphEnd < 0 ? lesson.body : lesson.body.slice(0, paragraphEnd);
  const reading = paragraphEnd < 0 ? "" : lesson.body.slice(paragraphEnd + 2);
  return <Page title="Learning path" lede={`${lessons.length} short lessons to read at your own pace, from text to a trained model to an application built on one. Most have a check of your understanding and a link to the screen where you try it on your own lab; ${Object.keys(flows).length} draw the idea as a worked example from the built-in sample.`}>
    {index === 0 ? <section className="section" aria-label="Choose your starting point">
      <h2>First time here?</h2>
      <p>The start screen's guided course takes you from nothing to a small model of your own in six short lessons, one idea per step with an exercise on most: a dataset from the built-in sample, a tokeniser, a short training run, its chances for the next token, and a longer run that continues your phrase. Each lesson below explains the same ideas at your own pace.</p>
      <Link className="button button--primary" to="/start">Start here</Link>
      <p>Rather begin with no dataset at all? <Link to="/tiny-laboratory">Tiny laboratory</Link> initialises a real small model on built-in text and captures one update for you to follow.</p>
      <p>Already have a saved model? Open its verified training example below.</p>
      <Link className="button" to="/learn/follow">Follow one real example through the model</Link>
    </section>
      // After lesson 1 the same choices are one line, so the chosen lesson starts in the first screen.
      : <section aria-label="Choose your starting point"><p>New here? <Link to="/start">Start here</Link> makes your first
        model step by step. No dataset yet? <Link to="/tiny-laboratory">Tiny laboratory</Link> starts a real small model on built-in
        text. Have a saved model? <Link to="/learn/follow">Follow one real example through the model</Link>.</p></section>}
    <details className="learning-path__index"><summary>Choose a lesson · {index + 1} of {lessons.length}</summary>
    <nav className="learning-path__lessons" aria-label="Lessons">
      {lessons.map((entry, position) => <Link key={entry.id} className="selectable" to={`/learn?lesson=${entry.id}`} aria-current={lesson.id === entry.id ? "page" : undefined}>
        <span aria-hidden="true">{position + 1}. </span>{entry.title}
      </Link>)}
    </nav></details>
    <article className="learning-lesson" aria-labelledby="lesson-title" key={lesson.id}>
      <p className="learning-lesson__position">Lesson {index + 1} of {lessons.length}</p>
      <h2 id="lesson-title" ref={heading} tabIndex={-1}>{lesson.title}</h2>
      {steps.length > 0 && <LearningFlow label={SAMPLE_WALK_LABEL} steps={steps} />}
      {definition && <div className="learning-lesson__text"><GuideMarkdown text={definition} sourcePath="docs/learning-path.md" /></div>}
      {lesson.id === "text-and-tokenisation" && <TokeniserLesson />}
      {courseLessons.length > 0 && <p className="learning-lesson__course">Step by step, with an exercise on each step:{" "}
        {courseLessons.map((entry, at) => <span key={`${entry.course.id}/${entry.lesson.id}`}>{at > 0 ? " · " : ""}
          <Link to={`/courses/${entry.course.id}/${entry.lesson.id}`}>{entry.lesson.title}</Link> ({entry.course.title})</span>)}</p>}
      {destination && <Link className="button" to={destination.href}>{destination.label}</Link>}
      {lesson.id === "build-a-real-document-assistant" && <Link className="button" to="/embeddings">Prepare a corpus for document search</Link>}
      {lesson.id === "build-a-real-document-assistant" && <Link className="button" to="/recorder?view=compare">See what a real assistant sends a model, and compare models</Link>}
      {lesson.id === "embeddings" && <Link className="button" to="/guides/embedding-training">Follow a whole passage through a search encoder</Link>}
      {reading && <details className="learning-lesson__reading">
        <summary>Read the full lesson and try the exercises</summary>
        <div className="learning-lesson__text"><GuideMarkdown text={reading} sourcePath="docs/learning-path.md" /></div>
      </details>}
      {lesson.id === "neurons-and-neural-networks" && <><CheckpointLesson /><SeeElsewhere topic="training" /></>}
      <nav className="learning-lesson__next" aria-label="Move between lessons">
        {index > 0 && <Link to={`/learn?lesson=${lessons[index - 1]!.id}`}>Previous lesson: {lessons[index - 1]!.title}</Link>}
        {index < lessons.length - 1 && <Link to={`/learn?lesson=${lessons[index + 1]!.id}`}>Next lesson: {lessons[index + 1]!.title}</Link>}
      </nav>
    </article>
    <Link to="/ngram">Open the N-gram lab and predict by counting</Link>
    <Link to="/classic">Compare models that are not neural networks on your own text</Link>
    <Link to={guideHref("docs/learning-path.md", lesson.id)}>Read this lesson in the learning path guide</Link>
  </Page>;
}
