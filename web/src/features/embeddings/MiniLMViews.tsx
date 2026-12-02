import { useIsMutating, useMutation, useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import type { RunInfo } from "../../api/types";
import { formatCount } from "../../components/format";
import { LearningFlow } from "../../components/LearningFlow";
import { LineChart } from "../../components/LineChart";
import { usePrivateModelConsent } from "../../components/PrivateModelConsent";
import { Empty, ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { VisualReading } from "../../components/VisualReading";
import { ArchiveNotice, archiveOffline } from "../storage/ArchiveNotice";
import { prepareEvidencePath } from "./evidenceLinks";
import { GradeLabel } from "./Grades";
import { MiniLMSetup } from "./MiniLMSetup";
import { MiniLMOnnx } from "./MiniLMOnnx";
import { StepSelect } from "./ScratchControls";
import {
  miniLMApi, miniLMReadingKey, miniLMSetupQuery, miniLMStepsQuery, type MiniLMEvaluation, type MiniLMInspection, type MiniLMStep,
  type SelectedMiniLMStep, type TracePosition,
} from "./minilmApi";
import { fullStep } from "./scratchState";
import "./minilm.css";

const INITIAL_TRACE: TracePosition = { stretch: 0, layer: 0, head: 0, position: 1, coordinate: 0 };
const TRACE_CONTROLS: { key: keyof TracePosition; label: string; max: number; purpose: string }[] = [
  { key: "stretch", label: "Stretch", max: 196, purpose: "Which block of up to 256 positions to inspect." },
  { key: "layer", label: "Layer", max: 5, purpose: "Which of the six rounds of mixing positions to inspect." },
  { key: "head", label: "Attention head", max: 11, purpose: "Which mixing calculation inside that layer to read." },
  { key: "position", label: "Token position", max: 255, purpose: "Which piece draws information from the others." },
  { key: "coordinate", label: "Vector coordinate", max: 383, purpose: "Which numbered value to follow through the layers." },
];
const FLOW = [
  { visual: "pieces", label: "Split into word pieces", detail: "The tokeniser gives each piece an ID and adds opening and closing markers.", why: "Each ID selects the starting numbers for one position." },
  { visual: "layers", label: "Mix nearby and distant positions", detail: "Six layers update each position using the text on both sides.", why: "A piece can have different values in different sentences." },
  { visual: "compare", label: "Average allowed rows", detail: "A mask marks the rows included in the mean. MiniLM includes the two markers.", why: "A whole stretch becomes one list of 384 numbers." },
  { visual: "scores", label: "Compare vector directions", detail: "MiniLM scales the representation to length one. Cosine compares the directions of a question and a passage.", why: "Search can rank texts with different lengths." },
] as const;
const number = (value: number | undefined) => value === undefined ? "Unavailable" : value.toPrecision(5);

export function MiniLMBase({ mode }: { mode: "inspect" | "evaluate" }) {
  const setup = useQuery(miniLMSetupQuery);
  return <>
    <MiniLMSetup />
    {mode === "evaluate" ? <Empty title="Choose a saved run to evaluate"
      hint="A saved pair bundle supplies the same questions, passages and grades for step zero and the tuned encoder."
      action={<Link to="/train?kind=minilm">Train MiniLM</Link>} />
      : setup.data?.runtime_present && setup.data.asset_directory_present &&
        <MiniLMInspect label="Untouched MiniLM weights" read={miniLMApi.inspectBase} />}
  </>;
}

export function MiniLMRun({ run, mode, requested, setStep }: {
  run: RunInfo; mode: "inspect" | "evaluate"; requested: string | null; setStep: (step: string) => void;
}) {
  const catalogue = useQuery(miniLMStepsQuery(run.id));
  const steps = catalogue.data?.steps ?? [];
  const chosen = requested ?? steps.at(-1)?.step.toString() ?? "";
  const step = steps.find(item => item.step === fullStep(chosen));
  const consent = usePrivateModelConsent(run.id, catalogue.data?.private ? {
    code: "private_training_data",
    dataset_id: String(run.config.pair_bundle_id ?? ""),
    dataset_name: catalogue.data.input.corpus_label,
    message: "Opening or exporting these saved MiniLM weights uses your private training evidence locally.",
  } : undefined);
  const canOpen = step !== undefined && !consent.blocked && !archiveOffline(run) && !catalogue.isError;
  const selected = canOpen ? { expected_revision: step.revision, confirm_private: consent.confirmed } : undefined;
  const context = selected && step ? [run.id, step.step, selected.expected_revision, consent.scope, selected.confirm_private].join("/") : "";
  return <section className="corpus-panel corpus-stack" aria-label="Saved MiniLM encoder">
    <h2 className="corpus-heading">Saved MiniLM checkpoints</h2>
    <Link to={"/runs/" + encodeURIComponent(run.id)}>Open run and checkpoints</Link>
    <ArchiveNotice run={run} />
    {catalogue.isPending && <Loading label="Loading full MiniLM checkpoints" />}
    {catalogue.isError && <ErrorState error={catalogue.error} retry={() => void catalogue.refetch()} />}
    {catalogue.isSuccess && !steps.length && <Empty title="No full MiniLM checkpoint yet"
      hint="Wait for the lab to save step zero and its initial evaluation." />}
    {!!steps.length && <StepSelect label="Saved update" steps={steps.map(item => item.step)} value={chosen} select={setStep} />}
    {!step && !!steps.length && <p role="status">The requested update is unavailable. Choose a full saved checkpoint.</p>}
    {step && <p className="minilm-revision">Saved revision <code>{step.revision}</code></p>}
    {consent.notice}
    {selected && step && (mode === "inspect" ? <>
      <MiniLMInspect key={context} label={"MiniLM at saved update " + step.step}
        read={(text, trace) => miniLMApi.inspect(run.id, step.step, selected, text, trace)} />
      {step.step > 0 && <TunedExport key={"export/" + context} runId={run.id} step={step} selected={selected} />}
      {step.step > 0 && <MiniLMOnnx key={"onnx/" + context} run={run.id} step={step.step} selected={selected} />}
    </> : <MiniLMRank key={context} runId={run.id} step={step} selected={selected} hasBase={steps.some(item => item.step === 0)} />)}
  </section>;
}

function useMiniLMReading() {
  return useIsMutating({ mutationKey: miniLMReadingKey, exact: true }) > 0;
}

function MiniLMInspect({ label, read }: {
  label: string; read: (text: string, trace: TracePosition) => Promise<MiniLMInspection>;
}) {
  const [text, setText] = useState("How do I prime the brine pump?");
  const [trace, setTrace] = useState<TracePosition>(INITIAL_TRACE);
  const reading = useMiniLMReading();
  const inspect = useMutation({ mutationKey: miniLMReadingKey, mutationFn: () => read(text, trace), retry: false });
  const valid = TRACE_CONTROLS.every(({ key, max }) => Number.isInteger(trace[key]) && trace[key] >= 0 && trace[key] <= max);
  const locked = reading || inspect.isPending;
  return <form className="corpus-stack minilm-evidence" onSubmit={event => {
    event.preventDefault();
    if (valid && !locked) inspect.mutate();
  }}>
    <h3 className="corpus-heading">{label}</h3>
    <p>Follow how the saved encoder turns this text into the numbers used to rank a passage for a question.</p>
    <LearningFlow label="How MiniLM makes a search vector" steps={FLOW} />
    <fieldset className="corpus-stack minilm-controls" disabled={locked}>
      <label className="corpus-textfield">Text for MiniLM
        <textarea rows={3} value={text} maxLength={50_000} onChange={event => { inspect.reset(); setText(event.target.value); }} />
      </label>
      <div className="corpus-fields">
        {TRACE_CONTROLS.map(({ key, label: title, max, purpose }) => <div className="corpus-stack" key={key}>
          <label>{title}
            <input type="number" min={0} max={max} aria-describedby={"minilm-position-" + key}
              value={Number.isFinite(trace[key]) ? trace[key] : ""} onChange={event => {
                const value = event.target.valueAsNumber;
                inspect.reset();
                setTrace(current => ({ ...current, [key]: value }));
              }} />
          </label>
          <p id={"minilm-position-" + key} className="section__note">{purpose}</p>
        </div>)}
      </div>
      <p>The controls count from zero. A position must be in the stretch you choose.</p>
      <button className="button button--primary" type="submit" disabled={!valid || locked}>Inspect MiniLM</button>
    </fieldset>
    {inspect.isPending && <Loading label="Reading the selected MiniLM states" />}
    {reading && !inspect.isPending && <p role="status">Wait for the current MiniLM read to finish.</p>}
    {inspect.isError && <ErrorState error={inspect.error} />}
    {inspect.data && <ObservedEmbedding result={inspect.data} />}
  </form>;
}

function ObservedEmbedding({ result }: { result: MiniLMInspection }) {
  const { architecture, observation } = result;
  const { encoding, trace, final } = observation;
  const selected = trace?.selection;
  const stretch = selected ? encoding.stretches[selected.stretch] : undefined;
  const pool = selected ? observation.stretches[selected.stretch]?.pool : undefined;
  const mask = selected ? observation.stretches[selected.stretch]?.attention_mask : undefined;
  return <section className="corpus-stack minilm-evidence" aria-label="Measured MiniLM states">
    <p role="status">{architecture.layers} layers · {architecture.heads} attention heads · {architecture.width} coordinates · FP32 on CPU.</p>
    <p>MiniLM made {formatCount(encoding.stretches.length)} {encoding.stretches.length === 1 ? "stretch" : "stretches"} of up to {architecture.max_stretch_tokens} positions.
      {" "}[CLS] and [SEP] enter the mean where their mask is 1.</p>
    {encoding.omitted_utf16_units > 0 && <p>{formatCount(encoding.omitted_utf16_units)} UTF-16 units were beyond the input limit.</p>}
    {trace && selected && stretch && pool && mask && <>
      <h4 className="corpus-heading">How the selected piece reads its neighbours</h4>
      <VisualReading
        what={<>The attention weights for position {selected.position} in layer index {selected.layer}, head index {selected.head}.</>}
        how="Each bar runs from 0 to 1. The adjacent number gives the share of attention sent to that piece. The mask marks which rows are allowed."
        why="MiniLM reads earlier and later positions together to describe a whole text. When GPT predicts the next piece, it reads the pieces available so far."
        source={<>Step {result.step}, weights revision <code className="minilm-revision">{result.revision}</code>. The bars and numbers use the same measured attention row.</>}
        limits="An attention weight measures one mixing operation. Evaluate uses judged passages to measure search relevance." />
      <TableScroll label="MiniLM pieces and attention weights"><table className="data-table minilm-data-table" aria-label="MiniLM pieces and attention weights">
        <thead><tr><th scope="col">Position</th><th scope="col">Piece</th><th scope="col">ID</th><th scope="col">Mask</th><th scope="col">Attention</th></tr></thead>
        <tbody>{stretch.ids.map((id, position) => {
          const piece = position === 0 ? "[CLS]" : position === stretch.ids.length - 1 ? "[SEP]" :
            encoding.pieces[stretch.content_start + position];
          const value = trace.attention_row[position];
          return <tr className={position === selected.position ? "data-table__row--new" : undefined} key={position}>
            <th scope="row">{position}{position === selected.position && <span className="minilm-selected-label">Selected</span>}</th>
            <td>{piece ?? "—"}</td><td className="data-table__num">{id}</td><td className="data-table__num">{mask[position]}</td>
            <td><span className="minilm-attention">
              {value !== undefined && <meter aria-hidden="true" min={0} max={1} value={value} />}
              <span className="num">{number(value)}</span>
            </span></td></tr>;
        })}</tbody>
      </table></TableScroll>
      <h4 className="corpus-heading">Follow one number through the layers</h4>
      <p>Coordinate {selected.coordinate} at position {selected.position} starts with token, position and type embeddings.
        {" "}Each layer changes that number as it updates the whole row.</p>
      <div className="minilm-coordinate-chart">
        <LineChart xLabel="Layer output" yLabel="Measured value" height={230}
          series={[{ name: "Coordinate " + selected.coordinate, dots: true,
            points: trace.hidden_coordinates.map((value, layer) => ({ x: layer, y: value })) }]} />
      </div>
      <details><summary>Read the layer values as numbers</summary>
        <p>Token embedding {number(trace.token_embedding)} · positional embedding {number(trace.position_embedding)} · token-type embedding {number(trace.type_embedding)}.</p>
        <ol className="corpus-list">{trace.hidden_coordinates.map((value, layer) => <li key={layer}>
          {layer === 0 ? "Input embedding" : "After layer " + layer} · {number(value)}
        </li>)}</ol>
      </details>
      <p>MiniLM averages the same coordinate across all the allowed rows in this stretch. It then scales the combined vector to length one.
        {" "}A coordinate is a position in a list of numbers. The search score uses the direction across the whole list.</p>
      <dl className="scratch-facts" aria-label="Measured mean and vector coordinate">
        <div><dt>Stretch mean at coordinate {selected.coordinate}</dt><dd>{number(pool.mean[selected.coordinate])}</dd></div>
        <div><dt>Stretch norm before scaling</dt><dd>{number(pool.norm)}</dd></div>
        <div><dt>Final vector coordinate {selected.coordinate}</dt><dd>{number(final.vector[selected.coordinate])}</dd></div>
      </dl>
      {encoding.stretches.length > 1 && <p>Each stretch is scaled separately. The encoder weights the stretch vectors by their content lengths, adds them and scales the result again.</p>}
    </>}
    <details><summary>Read the full measured vector</summary>
      <p className="minilm-vector num">{final.vector.map(number).join(", ")}</p>
    </details>
  </section>;
}

function MiniLMRank({ runId, step, selected, hasBase }: {
  runId: string; step: MiniLMStep; selected: SelectedMiniLMStep; hasBase: boolean;
}) {
  const [reference, setReference] = useState(hasBase && step.step > 0);
  const [question, setQuestion] = useState<string | null>(null);
  const reading = useMiniLMReading();
  const evaluate = useMutation({ mutationKey: miniLMReadingKey,
    mutationFn: (queryId: string | null) => miniLMApi.evaluate(runId, step.step, selected, reference, queryId), retry: false,
  });
  return <section className="corpus-stack minilm-evidence" aria-label="MiniLM held-back evaluation">
    <h3 className="corpus-heading">Measure rank at saved update {step.step}</h3>
    <p>Cosine measures how closely the question and passage vectors point in the same direction. The grade records whether a passage helps answer the question.</p>
    <p>Success at 3 shows how often a known useful passage appears among the first three results. Grade coverage counts candidates with a recorded judgement.</p>
    {hasBase && step.step > 0 && <label className="choice minilm-compare-choice"><input type="checkbox" checked={reference} disabled={reading}
      onChange={event => { evaluate.reset(); setReference(event.target.checked); }} />Compare with starting weights at step zero</label>}
    {evaluate.data && <label className="corpus-textfield">Measured question
      <select disabled={reading} value={question ?? evaluate.data.query_id ?? ""} onChange={event => setQuestion(event.target.value)}>
        {Object.entries(evaluate.data.compact.splits).map(([split, outcome]) => <optgroup label={split === "validation" ? "Held-back validation" : "Train"} key={split}>
          {outcome.queries.map(query => <option value={query.query_id} key={query.query_id}>{query.query_id}</option>)}
        </optgroup>)}
      </select>
    </label>}
    <button className="button button--primary" type="button" disabled={reading || evaluate.isPending}
      onClick={() => evaluate.mutate(question)}>Measure saved evaluation</button>
    {evaluate.isPending && <Loading label="Ranking the frozen MiniLM candidate inventory" />}
    {reading && !evaluate.isPending && <p role="status">Wait for the current MiniLM read to finish.</p>}
    {evaluate.isError && <ErrorState error={evaluate.error} />}
    {evaluate.data && <RankResult result={evaluate.data} showRanking={question === null || question === evaluate.data.query_id} />}
  </section>;
}

function RankResult({ result, showRanking }: { result: MiniLMEvaluation; showRanking: boolean }) {
  const evidence = result.evidence;
  const referenceRows = result.reference?.ranking?.rows;
  const referenceRanks = new Map(referenceRows?.map(row => [row.id, row.rank]));
  return <div className="corpus-stack">
    {Object.entries(result.compact.splits).map(([split, outcome]) => {
      const reference = result.reference?.compact.splits[split as keyof typeof result.compact.splits];
      const paired = result.paired?.[split as keyof typeof result.compact.splits];
      return <section className="corpus-inset corpus-stack" key={split}>
        <h4 className="corpus-heading">{split === "validation" ? "Held-back validation" : "Train"}</h4>
        <p>Success at 3 · {outcome.success_at_3.denominator
          ? outcome.success_at_3.numerator + " of " + outcome.success_at_3.denominator + " known-answer questions"
          : "Unavailable without a known useful answer"}</p>
        <p>Grade coverage · {formatCount(outcome.judged_pairs)} of {formatCount(outcome.candidate_pairs)} candidate pairs.</p>
        {outcome.encoding && <details><summary>Read input coverage</summary>
          <p>{formatCount(outcome.examined_queries)} questions examined. UTF-16 units beyond the input limit ·
            {" "}{formatCount(outcome.encoding.query_omitted_utf16_units)} across questions and {formatCount(outcome.encoding.passage_omitted_utf16_units)} across passages.</p>
          <p>Unavailable vectors · {formatCount(outcome.encoding.invalid_queries)} questions and {formatCount(outcome.encoding.invalid_passages)} passages.</p>
        </details>}
        {reference && <p>Step zero · {reference.success_at_3.numerator} of {reference.success_at_3.denominator} known-answer questions in the first 3 results.</p>}
        {paired && <p>Known useful answer rank · {paired.wins} improved, {paired.ties} unchanged, {paired.losses} worsened.</p>}
      </section>;
    })}
    {showRanking && result.ranking && evidence && <>
      <section className="corpus-inset corpus-stack" aria-label="Question from the saved pair bundle">
        <h4 className="corpus-heading">Read what the encoder ranked</h4>
        <p>{evidence.question}</p>
        {result.query_id && <Link to={prepareEvidencePath(evidence.bundle_id, { question: result.query_id })}>Open the saved question and grades</Link>}
      </section>
      <RankPassageText key={result.query_id} rows={result.ranking.rows} passages={evidence.passages} />
      <TableScroll label="MiniLM passage ranks"><table className="data-table minilm-data-table">
        <thead><tr><th scope="col">Rank</th><th scope="col">Saved passage</th><th scope="col">Cosine</th><th scope="col">Saved grade</th></tr></thead>
        <tbody>{result.ranking.rows.map((row, index) => {
          const referenceRank = referenceRanks.get(row.id);
          const label = row.rank === null ? "unranked passage " + (index + 1) : "passage ranked " + row.rank;
          return <tr key={row.id}>
            <td>{row.rank ?? "Unranked"}{referenceRows && <span className="minilm-selected-label">Step zero · {referenceRank ?? "unranked"}</span>}</td>
            <td><Link aria-label={"Open saved " + label}
              to={prepareEvidencePath(evidence.bundle_id, { question: result.query_id ?? undefined, passage: row.id })}>Open passage</Link></td>
            <td className="data-table__num">{row.score === null ? "Unavailable" : number(row.score)}</td>
            <td>{row.grade === null ? "Unjudged" : <GradeLabel grade={row.grade} />}</td>
          </tr>;
        })}</tbody>
      </table></TableScroll>
    </>}
  </div>;
}

function RankPassageText({ rows, passages }: {
  rows: NonNullable<MiniLMEvaluation["ranking"]>["rows"]; passages: Partial<Record<string, string>>;
}) {
  const choices = rows.filter(row => Object.hasOwn(passages, row.id));
  const [chosen, setChosen] = useState("");
  const current = choices.find(row => row.id === chosen) ?? choices[0];
  if (!current) return null;
  return <details className="corpus-inset minilm-passage-text">
    <summary>Read saved passage text</summary>
    {choices.length > 1 && <label>Passage to read
      <select value={current.id} onChange={event => setChosen(event.target.value)}>
        {choices.map((row, index) => <option value={row.id} key={row.id}>{row.rank === null ? "Unranked passage " + (index + 1) : "Passage ranked " + row.rank}</option>)}
      </select>
    </label>}
    <p>{passages[current.id]}</p>
  </details>;
}

function TunedExport({ runId, step, selected }: { runId: string; step: MiniLMStep; selected: SelectedMiniLMStep }) {
  const reading = useMiniLMReading();
  const save = useMutation({ mutationKey: miniLMReadingKey, mutationFn: () => miniLMApi.export(runId, step.step, selected), retry: false });
  return <section className="corpus-inset corpus-stack" aria-label="MiniLM inference export">
    <button type="button" className="button" disabled={reading || save.isPending} onClick={() => save.mutate()}>Save FP32 inference export</button>
    {save.isPending && <Loading label="Saving the exact MiniLM inference files" />}
    {save.isError && <ErrorState error={save.error} />}
    {save.data && <p className="minilm-revision" role="status">Saved in the lab data folder at <code>{save.data.folder}</code>.</p>}
  </section>;
}
