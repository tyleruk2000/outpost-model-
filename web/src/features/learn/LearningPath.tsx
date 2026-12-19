import { useEffect, useRef } from "react";
import { Link, useSearchParams } from "react-router";
import guide from "../../../../docs/learning-path.md?raw";
import { GuideMarkdown } from "../guides/GuideMarkdown";
import { guideHref } from "../guides/guideSlugs";
import { CheckpointLesson } from "./CheckpointLesson";
import { TokeniserLesson } from "./TokeniserLesson";
import { SeeElsewhere } from "../../components/SeeElsewhere";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Page } from "../../components/Page";
import { COURSES } from "../../content/courses";
import { lessonsOf } from "../../content/courses/types";
import "./learning.css";

const lessons = guide.split(/^## /m).slice(1).map(section => {
  const [title, ...body] = section.split("\n");
  return { title: title!.trim(), id: title!.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-"), body: body.join("\n").trim() };
});

type LessonStage = [visual: NonNullable<FlowStep["visual"]>, label: string, detail: string, why: string];
const flows: Record<string, LessonStage[]> = {
  "start-here": [
    ["text", "Prepare", "Choose example text", "The examples determine which patterns the model can practise."],
    ["adjust", "Learn", "Adjust a small model", "Practice gives the model a way to improve its next-token guesses."],
    ["inspect", "Inspect", "Follow its calculations", "You can trace a prediction back to the numbers behind it."],
    ["compare", "Experiment", "Change one thing and compare", "A single change is easier to link to its effects."],
  ],
  "data-training-and-validation": [
    ["text", "Sources", "Text you selected", "Your sources determine the language and topics in the examples."],
    ["layers", "Preparation", "Read and clean", "This determines which parts of the source become examples."],
    ["adjust", "Training", "Practise and update", "Each actual next token gives the model an answer to learn from."],
    ["compare", "Validation", "Check without updates", "Held-back text shows how well that practice carries over."],
  ],
  "text-and-tokenisation": [
    ["text", "Text", "Keep spaces and punctuation", "A single space can change which piece comes next."],
    ["pieces", "Pieces", "Characters, whole words or learned byte groups", "The model needs units it can predict one at a time."],
    ["lookup", "Token IDs", "Look up the saved vocabulary", "A consistent ID lets the model find the same piece again."],
    ["append", "Decode", "Join the pieces in order", "Decoding turns the model’s numbered predictions into readable text."],
  ],
  embeddings: [
    ["pieces", "Token ID", "Choose a row", "The ID points straight to this token’s learned numbers."],
    ["lookup", "Learned table", "One vector per token", "Training can adjust how each token is represented."],
    ["scores", "Vector", "A list of numbers", "Several numbers can capture different patterns in a token’s use."],
    ["layers", "Model layers", "Calculate with the list", "The layers combine those patterns with the surrounding text."],
  ],
  "neurons-and-neural-networks": [
    ["pieces", "Inputs", "Numbers from data or a previous layer", "These give the neuron signals it can respond to."],
    ["scores", "Weighted sum", "Multiply each input by its weight and add the products", "The weights control how strongly each signal contributes."],
    ["append", "Add the bias", "Shift the weighted sum by a learned number", "A bias lets the neuron respond at different input levels."],
    ["adjust", "Apply GELU", "Bend the result with a smooth curve", "The curve lets stacked layers learn more than a straight-line rule."],
    ["layers", "Next layer", "Combine many neuron outputs", "A later layer can recognise combinations of simpler patterns."],
  ],
  "attention-and-the-transformer": [
    ["scores", "Token vectors", "Learned representations", "Attention compares these numbers to decide which positions to draw from."],
    ["lookup", "Attention", "Mix information between positions", "Earlier words can change what a later word means in context."],
    ["layers", "Feed-forward", "Transform each position", "The model can pick out patterns in the mixed information."],
    ["append", "Residual addition", "Add to the running representation", "Later layers get both the earlier information and the new contribution."],
  ],
  "loss-and-evaluation": [
    ["scores", "Prediction", "Chances of possible answers", "The model can express uncertainty when several pieces could follow."],
    ["text", "Known answer", "Actual next token in the example", "The text itself supplies the answer for checking the prediction."],
    ["compare", "Loss", "Penalty for that prediction", "Giving the actual token a smaller chance earns a larger penalty."],
    ["inspect", "Compare", "Same evaluation, different saved steps", "A shared check shows whether predictions improved as training progressed."],
  ],
  "backpropagation-and-training": [
    ["layers", "Forward pass", "Make a prediction", "A guess gives the model something to check against the text."],
    ["compare", "Loss", "Measure the error", "This gives training one measure of how poorly its guesses matched the examples."],
    ["repeat", "Backward pass", "Calculate gradients", "A gradient tells how a small weight change would affect the loss."],
    ["adjust", "Optimiser", "Update weights and repeat", "Small adjustments let the next batch benefit from earlier examples."],
  ],
  "cpus-gpus-and-memory": [
    ["save", "Disk", "Saved text and checkpoints", "A saved checkpoint lets you reopen a model after training stops."],
    ["lookup", "Working memory", "Weights and calculation data", "The current inputs and results need space while training runs."],
    ["layers", "Processor", "CPU or GPU runs operations", "Its speed helps determine how long each training step takes."],
    ["record", "Measurements", "Time, memory and throughput", "These readings help explain a slow run or a memory limit."],
  ],
  "inference-and-generation": [
    ["text", "Prompt", "Input tokens", "The prompt tells the model what text it is continuing."],
    ["layers", "Saved model", "Calculate next-token chances", "The learned weights make some continuations more likely than others."],
    ["scores", "Sampling", "Choose a token", "The reply needs one actual piece from the possible choices."],
    ["append", "Continuation", "Append it, repeat or stop", "Each new piece changes the input for the next choice."],
  ],
  "fine-tuning-a-saved-model": [
    ["save", "Saved model", "Copy saved weights", "Its earlier training is the starting point, not random numbers."],
    ["text", "New text", "Encode with the same tokeniser", "Each token ID must keep naming the same piece."],
    ["adjust", "More training", "Update the copy, not the original", "The same loss and gradients now pull the copy towards the new text."],
    ["compare", "Before and after", "Score step 0 and a later step", "The same held-back targets show what the new training changed."],
  ],
  "build-a-real-document-assistant": [
    ["chat", "Question", "From your application", "The question tells the application what to search for."],
    ["inspect", "Retrieval or tools", "Find relevant information", "A passage or tool result gives the model evidence for this question."],
    ["layers", "Model server", "Generate from the assembled input", "The model can phrase a response using the question and its evidence."],
    ["text", "Answer", "Show sources and handle failures", "People can check a claim against the passage that supports it."],
  ],
  "other-kinds-of-models-and-what-comes-next": [
    ["chat", "Task", "What should the system do?", "A clear task tells you whether to predict a label, a number or text."],
    ["text", "Examples", "Inputs and any target outputs", "The model needs examples that represent the situations it will face."],
    ["adjust", "Objective", "What counts as better?", "The objective guides which changes training rewards."],
    ["compare", "Evaluation", "Test the result on the actual task", "A realistic check reveals mistakes that a training score can hide."],
  ],
};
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
  const steps = (flows[lesson.id] ?? []).map(([visual, label, detail, why]) => ({ visual, label, detail, why }));
  const paragraphEnd = lesson.body.indexOf("\n\n");
  const definition = paragraphEnd < 0 ? lesson.body : lesson.body.slice(0, paragraphEnd);
  const reading = paragraphEnd < 0 ? "" : lesson.body.slice(paragraphEnd + 2);
  return <Page title="Learning path" lede={`${lessons.length} short lessons to read at your own pace, from text to a trained model to an application built on one, each with a picture, a check of your understanding and a link to the screen where you try it on your own lab.`}>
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
        model step by step. Have a saved model? <Link to="/learn/follow">Follow one real example through the model</Link>.</p></section>}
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
