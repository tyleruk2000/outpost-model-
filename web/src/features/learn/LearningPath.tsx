import { useEffect, useId, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import guide from "../../../../docs/learning-path.md?raw";
import guideUrl from "../../../../docs/learning-path.md?url";
import { LearningFlow, type FlowStep } from "../../components/LearningFlow";
import { Markdown } from "../../components/Markdown";
import { Page } from "../../components/Page";
import "./learning.css";

const lessons = guide.split(/^## /m).slice(1).map(section => {
  const [title, ...body] = section.split("\n");
  return { title: title!.trim(), id: title!.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-"), body: body.join("\n").trim() };
});

const flows: Record<string, string[][]> = {
  "start-here": [["Prepare", "Choose example text"], ["Learn", "Adjust a small model"], ["Inspect", "Follow its calculations"], ["Experiment", "Change one thing and compare"]],
  "data-training-and-validation": [["Sources", "Text you selected"], ["Preparation", "Read and clean"], ["Training", "Practise and update"], ["Validation", "Check without updates"]],
  "text-and-tokenisation": [["Text", "cat"], ["Character pieces", "c · a · t"], ["Example IDs", "4 · 2 · 9 (illustrative)"], ["Decode", "cat again"]],
  embeddings: [["Token ID", "Choose a row"], ["Learned table", "One vector per token"], ["Vector", "A list of numbers"], ["Model layers", "Calculate with the list"]],
  "neurons-and-neural-networks": [["Inputs", "Numbers from data or a previous layer"], ["Weighted sum", "Multiply, add and include a bias"], ["Nonlinearity", "Transform the sum"], ["Next layer", "Combine many neuron outputs"]],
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
  "backpropagation-and-training": { href: "/train", label: "Try this in Train" },
  "cpus-gpus-and-memory": { href: "/train", label: "Try this in Train" },
  "inference-and-generation": { href: "/explore?panel=step", label: "Try this in Step through" },
  "build-a-real-document-assistant": { href: "/map", label: "See the application map" },
  "other-kinds-of-models-and-what-comes-next": { href: "/resources", label: "Explore further resources" },
};

function ToyNeuron() {
  const [values, setValues] = useState({ Input: "2", Weight: "0.5", Bias: "0.1" });
  const id = useId();
  const valid = Object.values(values).every(value => value.trim() !== "" && Number.isFinite(Number(value)));
  const sum = Number(values.Input) * Number(values.Weight) + Number(values.Bias);
  const finite = valid && Number.isFinite(sum);
  const fixed = (value: number) => value.toFixed(2);
  return <section className="toy-neuron" aria-labelledby={id}>
    <h3 id={id}>Try a single neuron</h3>
    <p>An illustrative calculation, separate from your trained models. Change a number and predict the output.</p>
    <div className="toy-neuron__inputs">{Object.entries(values).map(([name, value]) => <label className="field" key={name}>
      <span className="field__label">{name}</span>
      <input className="field__input" type="number" step="0.1" value={value} onChange={event => setValues(current => ({ ...current, [name]: event.target.value }))} />
    </label>)}</div>
    <div role="status" aria-label="Toy neuron result" aria-live="polite">
      {finite ? <LearningFlow label="The calculated result" steps={[
        { label: "Multiply and add", detail: `${values.Input} × ${values.Weight} + ${values.Bias} = ${fixed(sum)}` },
        { label: "Apply ReLU", detail: `Keep ${fixed(sum)} if positive; otherwise use zero.` },
        { label: `Output: ${fixed(Math.max(0, sum))}`, detail: "The number a next layer could receive" },
      ]} /> : <p>Enter three finite numbers whose calculation fits to see the result.</p>}
    </div>
    <p>The lab’s GPT uses GELU instead of this simpler ReLU example. Changing these inputs does not train or edit a saved model.</p>
  </section>;
}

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
      <div className="learning-lesson__text"><Markdown text={lesson.body} /></div>
      {lesson.id === "neurons-and-neural-networks" && <ToyNeuron />}
      {destination && <Link className="button" to={destination.href}>{destination.label}</Link>}
      <nav className="learning-lesson__next" aria-label="Move between lessons">
        {index > 0 && <Link to={`/learn?lesson=${lessons[index - 1]!.id}`}>Previous lesson: {lessons[index - 1]!.title}</Link>}
        {index < lessons.length - 1 && <Link to={`/learn?lesson=${lessons[index + 1]!.id}`}>Next lesson: {lessons[index + 1]!.title}</Link>}
      </nav>
    </article>
    <p>The text comes from the same <a href={guideUrl}>learning guide saved with this project</a>. Diagrams and the toy calculation are teaching aids; your experiments show their own measured values.</p>
  </Page>;
}
