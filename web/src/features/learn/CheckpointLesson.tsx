import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link } from "react-router";
import { api } from "../../api/client";
import { runsQuery } from "../../api/queries";
import type { NeuronCalculation, RunInfo } from "../../api/types";
import { Explained } from "../../components/ControlHelp";
import { CodeExcerpt } from "../../components/CodeExcerpt";
import { LearningFlow } from "../../components/LearningFlow";
import { ReproduceThis, snippetPrompt } from "../../components/ReproduceThis";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { TokenStrip } from "../../components/TokenStrip";
import { savedSteps } from "../explore/index.state";
import { RUN_STATUS_LABELS, runPath } from "../../api/runQueries";
import { runOptionLabel, useRecordNames } from "../../components/recordNames";
import { ArchiveNotice, archiveOffline } from "../../components/ArchiveNotice";
import { guideHref } from "../../content/guideSlugs";
import { FunctionCurve } from "../../components/FunctionCurve";

function compact(value: number) {
  return Number(value.toPrecision(6)).toString();
}

/** erf by Abramowitz and Stegun 7.1.26: absolute error below 1.5e-7, enough for six figures. */
function erf(x: number) {
  const sign = Math.sign(x), z = Math.abs(x), t = 1 / (1 + 0.3275911 * z);
  const poly = ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592;
  return sign * (1 - poly * t * Math.exp(-z * z));
}

/** Φ(x): the share of a standard normal distribution below x. */
export function normalBelow(x: number) {
  return (1 + erf(x / Math.SQRT2)) / 2;
}

export function gelu(x: number) {
  return x * normalBelow(x);
}

/** The GELU step written out with this neuron's numbers, and the curve with its point. */
function GeluCheck({ before, after }: { before: number; after: number }) {
  const share = normalBelow(before);
  const low = Math.min(-3, Math.floor(before) - 1), high = Math.max(3, Math.ceil(before) + 1);
  return <figure className="neuron-gelu">
    <FunctionCurve fn={gelu} domain={[low, high]} point={{ x: before, y: after }} xLabel="Linear result (input to GELU)" yLabel="GELU output"
      xTicks={[low, 0, high]} yTicks={[0, Math.ceil(gelu(high))]}
      description={`The GELU curve from ${low} to ${high}, with this neuron's point at input ${compact(before)} and output ${compact(after)}.`} />
    <figcaption>
      <p><strong>Check the last step by hand.</strong> <Link to={guideHref("docs/glossary.md", "gelu")}>GELU</Link> multiplies its input by Φ, the share of a bell-shaped (standard normal) distribution that lies below that input: <code>GELU(x) = x × Φ(x)</code>.</p>
      <p><code>{compact(before)} × Φ({compact(before)}) = {compact(before)} × {compact(share)} = {compact(before * share)}</code>. The model returned <code>{compact(after)}</code>.</p>
      <p>The dot is this neuron. Left of zero the output stays between about −0.17 and 0, so a negative result is mostly switched off; far right of zero the output is close to the input.</p>
      <p className="note">Φ here is calculated in your browser with a standard approximation, so the last digit can differ. The model uses PyTorch’s exact GELU.</p>
    </figcaption>
  </figure>;
}

function CalculationResult({ result, run }: { result: NeuronCalculation; run: RunInfo }) {
  const names = useRecordNames();
  const { products, dimensions, position, layer, neuron } = result;
  const [showCode, setShowCode] = useState(false);
  const largest = products.map((value, index) => ({ value, index }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 8);
  const peak = Math.abs(largest[0]!.value);
  return <section className="neuron-result" aria-label="Measured neuron calculation">
    <h4>One neuron at one token</h4>
    <p>{runOptionLabel(run, names)} · saved step {result.step} · layer {layer} · neuron {neuron}.
      Its input comes from token position {position} ({JSON.stringify(result.tokens[position]!.text)}).
      Positions, layers and neurons count from zero. This saved model has {dimensions.layers} blocks, so the layer selector accepts 0 to {dimensions.layers - 1}.</p>
    {result.truncated && <p className="note"><strong>Only the last {dimensions.context} tokens fit in this model’s context.</strong> The strip shows the retained part. Position zero is its first token.</p>}
    <TokenStrip tokens={result.tokens} selected={position} label="Retained prompt tokens" />
    <p>{result.uses_layer_norm ? "The block normalised this token’s numbers after attention." : "This run switched off layer normalisation, so the neuron reads the numbers after attention directly."}</p>
    <LearningFlow label="Follow the calculation" steps={[
      { label: "Multiply and sum", detail: `Each of the ${dimensions.input_width} inputs has its own weight. The products add to ${compact(result.weighted_sum)}.`,
        why: "The weights let some inputs matter more than others. A negative weight reverses the sign of its input." },
      { label: "Add the bias", detail: `Bias ${compact(result.bias)}. The model’s linear result is ${compact(result.pre_activation)}.`,
        why: "The neuron can learn a starting value even when its weighted inputs add up to zero." },
      { label: "Apply GELU", detail: `The curve transforms that result into the neuron’s output, ${compact(result.activation)}.`,
        why: "The curve dampens negative values and lets large positive ones through. A straight line cannot do both." },
    ]} />
    <GeluCheck before={result.pre_activation} after={result.activation} />
    <figure className="neuron-bars">
      <figcaption><strong>Largest contributions to the sum</strong><br />Each input is one of the {dimensions.input_width} numbers that stand for {JSON.stringify(result.tokens[position]!.text)} at this point in the model, after attention{result.uses_layer_norm ? " and layer normalisation" : ""}. Each bar is that number times this neuron’s weight for it. {largest.length} of {products.length} products, ordered by size. Negative values extend left of zero and positive values extend right.</figcaption>
      <ol>{largest.map(({ index, value }) => <li key={index}>
        <span>Input {index}</span>
        <span className="neuron-bars__track" aria-hidden="true"><i className={value < 0 ? "negative" : "positive"}
          style={{ width: `${peak ? Math.abs(value) / peak * 50 : 0}%` }} /></span>
        <span>{value > 0 ? "+" : ""}{compact(value)}</span>
      </li>)}</ol>
    </figure>
    <details><summary>Inspect all {products.length} inputs</summary>
      <p>Read across any row. The first two numbers multiply to give the third, to the precision of the calculation. The diagram rounds for reading. The table shows the returned numbers.</p>
      <TableScroll label="Complete contribution table"><table className="data-table teaching-table">
        <caption>All inputs, weights and products</caption>
        <thead><tr>{["Index", "Input", "Weight", "Product"].map(label => <th scope="col" key={label}>{label}</th>)}</tr></thead>
        <tbody>{products.map((product, index) => <tr key={index}><th scope="row">{index}</th>
          <td>{result.inputs[index]}</td><td>{result.weights[index]}</td><td>{product}</td></tr>)}</tbody>
      </table></TableScroll>
      <p>Product sum <code>{result.weighted_sum}</code>, bias <code>{result.bias}</code>, linear result <code>{result.pre_activation}</code>, GELU output <code>{result.activation}</code>.
        The model may add products in a different order when it calculates the whole layer together. That can change the last digits.</p>
    </details>
    <h4>From one neuron to the whole layer</h4>
    <LearningFlow label={`Feed-forward network (MLP) in layer ${layer} of this GPT`} steps={[
      { label: "One token", detail: `${dimensions.input_width} input numbers reach every neuron at this position.`,
        why: "Working one position at a time keeps the update attached to the token it describes." },
      { label: "A layer of neurons", detail: `Each of the ${dimensions.neurons} neurons uses its own weight row and bias, then applies GELU.`,
        why: "Different weights let each neuron respond to a different combination of the same inputs." },
      { label: "Mix the outputs", detail: `A second set of weights mixes those ${dimensions.neurons} outputs back into ${dimensions.input_width} numbers.`,
        why: "Several neurons can contribute to each number that later calculations will use." },
      { label: "Pass them on", detail: result.uses_residual ? "This block adds those numbers to the running token representation." : "This run disabled residual connections. Those numbers replace the running token representation.",
        why: result.uses_residual ? "The earlier values still have a direct path through the block, alongside the new contribution." : "Later calculations now depend on the mixed outputs because the earlier values have no direct path around this block." },
    ]} />
    <p>Try changing the last word of your prompt and pressing Calculate again. With the same saved step, layer and neuron, compare a weight, its input and the final output. Which stayed the same?</p>
    <details onToggle={event => setShowCode(event.currentTarget.open)}><summary>Read the model’s feed-forward code</summary>
      {showCode && <CodeExcerpt name="mlp" />}
    </details>
    <ReproduceThis name="neuron_calculation" request={snippetPrompt({ runId: result.run_id, step: result.step },
      result.tokens, { layer, neuron, position })} />
  </section>;
}

interface RequestBody { text: string; step: number; position: number | null; layer: number; neuron: number }

function Experiment({ run }: { run: RunInfo }) {
  const steps = savedSteps(run);
  const [step, setStep] = useState(steps.at(-1)!);
  const [text, setText] = useState("");
  const [position, setPosition] = useState("");
  const [layer, setLayer] = useState("0");
  const [neuron, setNeuron] = useState("0");
  const [submitted, setSubmitted] = useState<RequestBody | null>(null);
  // A snapshot can be removed while this form or the original request is open.
  // Reset the selection and request together before the browser paints the new options.
  if (!steps.includes(step)) {
    setStep(steps.at(-1)!);
    setSubmitted(null);
  }
  const query = useQuery({
    queryKey: ["neuron-calculation", run.id, submitted],
    queryFn: ({ signal }) => api.post<NeuronCalculation>(`${runPath(run.id)}/neurons/calculation`, submitted, { signal }),
    enabled: submitted !== null,
    retry: false,
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!text.length) return;
    const next = { step, text, layer: Number(layer), neuron: Number(neuron), position: position === "" ? null : Number(position) };
    if (submitted) void query.refetch();
    else setSubmitted(next);
  };
  return <>
    <form className="neuron-form" onSubmit={submit} onChange={() => setSubmitted(null)}>
      <Explained id="learn.neuron.step">
        {control => <label className="field"><span className="field__label">Saved step</span>
          <select {...control} className="field__input" value={step} onChange={e => setStep(Number(e.target.value))}>
            {steps.map(s => <option key={s} value={s}>{s}</option>)}</select></label>}
      </Explained>
      <Explained id="learn.neuron.prompt">
        {control => <label className="field"><span className="field__label">Prompt</span>
          <textarea {...control} className="field__input" rows={2} value={text} required placeholder="Type a few words"
            onChange={e => { setText(e.target.value); setPosition(""); }} /></label>}
      </Explained>
      <div className="neuron-fields">
        <Explained id="learn.neuron.position">
          {control => <label className="field"><span className="field__label">Token position</span>
            <input {...control} className="field__input" type="number" min="0" step="1" placeholder="Last token" value={position} onChange={e => setPosition(e.target.value)} /></label>}
        </Explained>
        <Explained id="learn.neuron.layer">
          {control => <label className="field"><span className="field__label">Layer</span>
            <input {...control} className="field__input" type="number" min="0" step="1" required value={layer} onChange={e => setLayer(e.target.value)} /></label>}
        </Explained>
        <Explained id="learn.neuron.neuron">
          {control => <label className="field"><span className="field__label">Neuron</span>
            <input {...control} className="field__input" type="number" min="0" step="1" required value={neuron} onChange={e => setNeuron(e.target.value)} /></label>}
        </Explained>
      </div>
      <p className="note">For your first calculation, leave the position blank to inspect the final token. Layer zero is the first block. Neuron zero is its first hidden neuron.</p>
      <Explained action="learn.neuron.calculate">
        {control => <button {...control} className="button button--primary" disabled={!text.length || (submitted !== null && query.isFetching)}>Calculate</button>}
      </Explained>
    </form>
    {submitted && (query.isFetching || query.isPending ? <Loading label="Calculating the neuron" />
      : query.isError ? <ErrorState error={query.error} retry={() => void query.refetch()} />
      : <CalculationResult result={query.data} run={run} />)}
  </>;
}

export function CheckpointLesson() {
  const runs = useQuery(runsQuery);
  if (runs.isPending) return <Loading label="Loading saved runs" />;
  return <>
    {runs.isError && <ErrorState error={runs.error} retry={() => void runs.refetch()} />}
    {runs.isRefetchError && <p className="note">Showing the last run list the lab received.</p>}
    {runs.data && (runs.data.length === 0 ? <Empty title="No saved model yet" hint="Make a dataset and tokeniser, then train a Tiny GPT. Open this lesson after its first saved step."
        action={<Link className="button" to="/train">Train a model</Link>} />
      : !runs.data.some(item => item.kind === "gpt") ? <Empty title="No text generator yet"
        hint="This lesson reads the lab’s own hand-written GPT, so only Text generator (GPT) runs are listed. Train a Tiny GPT first."
        action={<Link className="button" to="/train">Train a model</Link>} />
      // Only GPT runs: the server calculation accepts only the hand-written GPT (inspect/neuron_lesson.py).
      : <RunExperiment runs={runs.data.filter(item => item.kind === "gpt")} />)}
  </>;
}

function RunExperiment({ runs }: { runs: RunInfo[] }) {
  // Choose once when the list arrives. A later checkpoint on another run must not
  // replace the learner's prompt or a result they are comparing.
  const [chosen, setChosen] = useState(() => (runs.find(item =>
    item.kind === "gpt" && item.config.use_mlp !== false && savedSteps(item).length && !archiveOffline(item)
  ) ?? runs[0]!).id);
  const run = runs.find(item => item.id === chosen);
  const names = useRecordNames();
  return <section className="checkpoint-lesson" aria-label="Checkpoint experiment">
    <h3>Calculate one real neuron</h3>
    <p>Choose a saved model and type a short prompt. This reads its weights and shows what one neuron does with your words.</p>
    <Explained id="learn.neuron.run">
      {control => <label className="field"><span className="field__label">Run</span>
        <select {...control} className="field__input" value={run?.id ?? ""} onChange={e => setChosen(e.target.value)}>
          {!run && <option value="" disabled>Choose another run</option>}
          {runs.map(item => <option value={item.id} key={item.id}>{runOptionLabel(item, names, [RUN_STATUS_LABELS[item.status] ?? item.status])}</option>)}</select></label>}
    </Explained>
    {!run ? <p role="status">The selected run is no longer available. Choose another run to start a calculation.</p>
      : <RunContent key={run.id} run={run} />}
  </section>;
}

function RunContent({ run }: { run: RunInfo }) {
  if (archiveOffline(run)) return <ArchiveNotice run={run} />;
  if (run.kind !== "gpt") return <p>This lesson follows the lab’s hand-written GPT. Choose a Text generator (GPT) run.</p>;
  if (run.config.use_mlp === false) return <p>This run uses attention only. Choose a run with its feed-forward network switched on.</p>;
  if (!savedSteps(run).length) {
    const href = `/runs/${encodeURIComponent(run.id)}`;
    if (run.status === "paused") return <p>No saved weights are available. <Link to={href}>Open this run</Link> to resume training.</p>;
    if (run.status === "running" || run.status === "queued") return <p>No saved weights are available. <Link to={href}>Watch this run</Link> for its next saved step.</p>;
    return <p>No saved weights are available for this run. <Link to="/train">Train another model</Link> to try this calculation.</p>;
  }
  return <><ArchiveNotice run={run} /><Experiment run={run} /></>;
}
