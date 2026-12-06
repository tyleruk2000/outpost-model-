import { type ChangeEvent, useCallback, useEffect, useId, useRef, useState, type FormEvent } from "react";
import { useLimits } from "../../api/limits";
import { describedBy } from "../../components/GenerationSettings";
import { fitsTextLimit, TextLimitNote } from "../../components/TextLimitNote";
import { Explained } from "../../components/ControlHelp";
import { ApiError } from "../../api/client";
import { BarList } from "../../components/BarList";
import { ErrorState, Loading } from "../../components/StateViews";
import { TableScroll } from "../../components/TableScroll";
import { microscopeSearch } from "../microscope/paths";
import { OperationReadout } from "../microscope/architecture/OperationReadout";
import { PromptGenerate } from "../microscope/prompt/PromptGenerate";
import { PromptReadout } from "../microscope/prompt/PromptReadout";
import { isStalePromptSource, observePrompt, type PromptObservation, type PromptRequest, type PromptView } from "../microscope/prompt/promptApi";
import { describePiece } from "../microscope/prompt/promptPieces";
import { canReadSavedEvidence, MicroscopeSelectionContext } from "../microscope/selection";
import { TensorPanel } from "../microscope/tensors/TensorPanel";
import { Link } from "react-router";
import { sameVocabulary, type ModelArm } from "./savedComparison";
import "../microscope/prompt/prompt.css";
import "../microscope/architecture/architecture.css";

type Side = "A" | "B";
type Stage = "prediction" | "attention" | "score";
type Fields = { position: string; layer: string; head: string; id: string };
const initial: Fields = { position: "", layer: "0", head: "0", id: "0" };
const emptyAtLast = (value: string) => value === "" ? null : Number(value);
const percent = (n: number) => `${Number((n * 100).toPrecision(6))}%`;

/** Each coordinate is written out with its own explanation, so the registry can see which is which. */
function Axes({ side, arm, stage, fields, change }: {
  side: Side; arm: ModelArm; stage: Stage; fields: Fields; change: (fields: Fields) => void;
}) {
  const build = arm.observation.manifest.architecture;
  const set = (name: keyof Fields) => (event: ChangeEvent<HTMLInputElement>) => change({ ...fields, [name]: event.target.value });
  return <fieldset className="compare-model-fields">
    <legend>Model {side} coordinates</legend>
    <Explained id="runs.saved.position">
      {control => <label className="field">
        <span className="field__label">{`Position in ${side}`}</span>
        <input {...control} className="field__input" type="number" min={0} max={Math.min(128, build.block_size) - 1} value={fields.position}
          placeholder="Last retained position" onChange={set("position")} />
      </label>}
    </Explained>
    {stage === "attention" && <>
      <Explained id="runs.saved.layer">
        {control => <label className="field">
          <span className="field__label">{`Layer index in ${side}`}</span>
          <input {...control} className="field__input" type="number" min={0} max={build.n_layer - 1} value={fields.layer} required
            onChange={set("layer")} />
        </label>}
      </Explained>
      <Explained id="runs.saved.head">
        {control => <label className="field">
          <span className="field__label">{`Head index in ${side}`}</span>
          <input {...control} className="field__input" type="number" min={0} max={build.n_head - 1} value={fields.head} required
            onChange={set("head")} />
        </label>}
      </Explained>
    </>}
    {stage === "score" && <Explained id="runs.saved.vocab_id">
      {control => <label className="field">
        <span className="field__label">{`Vocabulary ID in ${side}`}</span>
        <input {...control} className="field__input" type="number" min={0} max={build.vocab_size - 1} value={fields.id} required
          onChange={set("id")} />
      </label>}
    </Explained>}
  </fieldset>;
}

function commonInput(a: PromptObservation, b: PromptObservation) {
  const first = a.input, second = b.input;
  return first.first === second.first && first.total === second.total && first.position === second.position &&
    first.ids.length === second.ids.length && first.ids.every((id, i) => id === second.ids[i]);
}

function CommonChances({ a, b }: { a: PromptObservation; b: PromptObservation }) {
  const first = a.primary.evidence;
  const second = b.primary.evidence;
  if (first.kind !== "prediction" || second.kind !== "prediction") return null;
  const candidates = [...new Map([...first.top, ...second.top].map(piece => [piece.id, piece])).values()];
  const rows = candidates.flatMap(piece => {
    const value = first.probabilities[piece.id];
    const compare = second.probabilities[piece.id];
    return value === undefined || compare === undefined ? [] : [{ piece, value, compare }];
  });
  return <section className="compare-section" aria-label="Matched next-token chances">
    <h3>Matched next-token chances</h3>
    <p>Both models read the same retained pieces at the same position with the same frozen vocabulary. Each chance uses that full vocabulary. The chart shows the candidates that appeared in either short list.</p>
    <BarList items={rows.map(({ piece, value, compare }) => ({ key: piece.id, label: describePiece(piece), value, compare }))}
      label="Chances on a shared 0 to 100 percent scale" max={1} format={percent} valueName="A" compareName="B" />
    <TableScroll label="Chances for the same vocabulary IDs">
      <table className="data-table">
        <caption>Chances for the same vocabulary IDs</caption>
        <thead><tr><th scope="col">Piece</th><th scope="col">A</th><th scope="col">B</th><th scope="col">B − A (percentage points)</th></tr></thead>
        <tbody>{rows.map(({ piece, value, compare }) => <tr key={piece.id}>
          <th scope="row">{describePiece(piece)}</th><td>{percent(value)}</td><td>{percent(compare)}</td><td>{Number(((compare - value) * 100).toPrecision(6))}</td>
        </tr>)}</tbody>
      </table>
    </TableScroll>
  </section>;
}

function ResponseCard({ side, arm, result, authorise, onFailure }: {
  side: Side; arm: ModelArm; result: PromptObservation; authorise: () => boolean; onFailure: (side: Side, error: unknown) => void;
}) {
  const selection = arm.observation.selection;
  return <section className="compare-model-card" aria-label={`Response ${side}`}>
    <h3>Response {side} · saved step {selection.step}</h3>
    {result.primary.evidence.kind === "operation" ? <OperationReadout receipt={result} pair={{ primary: selection, authorise }} />
      : <PromptReadout observation={result} sourceLabel={side} />}
    {result.primary.evidence.kind === "prediction" && <details className="compare-model-generation">
      <summary>Try a new continuation for {side}</summary>
      <p>This starts a new inference trial. A recorded Chat reply keeps its own original choice.</p>
      <PromptGenerate source={selection} observation={result} onSourceFailure={error => onFailure(side, error)} />
    </details>}
    <Link to={`/microscope?${microscopeSearch({ runId: arm.run.id, step: selection.step, view: "architecture" })}`}>Follow more operations in architecture {side}</Link>
  </section>;
}

export function ComparedPrompts({ left, right, authorise, onFailure }: {
  left: ModelArm; right: ModelArm; authorise: () => boolean; onFailure: (side: Side, error: unknown) => void;
}) {
  const title = useId();
  // The route counts UTF-8 bytes (`GET /api/limits`), so the page counts the same.
  const textLimit = useLimits().data?.text.prompt;
  const [text, setText] = useState("");
  const textOver = !!textLimit && !fitsTextLimit(text, textLimit);
  const [suffix, setSuffix] = useState(false);
  const [stage, setStage] = useState<Stage>("prediction");
  const [a, setA] = useState(initial);
  const [b, setB] = useState(initial);
  const [result, setResult] = useState<{ a: PromptObservation; b: PromptObservation }>();
  const [error, setError] = useState<{ side: Side; value: unknown }>();
  const [busy, setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const vocabularyMatches = sameVocabulary(left, right);
  const aligned = result && vocabularyMatches && commonInput(result.a, result.b);

  function clear() {
    active.current?.abort();
    active.current = null;
    setBusy(false);
    setResult(undefined);
    setError(undefined);
  }

  function request(fields: Fields): PromptRequest {
    const view: PromptView = stage === "attention" ? { kind: "attention", layer: Number(fields.layer), head: Number(fields.head) }
      : stage === "score" ? { kind: "operation", operation: "vocabulary_logit", coordinate: Number(fields.id), start: 0 }
      : { kind: "prediction" };
    return { input: { kind: "text", text }, window_policy: suffix ? "take_suffix" : "require_fit",
      position: emptyAtLast(fields.position), view };
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (!text.trim() || textOver || !authorise()) return;
    clear();
    const controller = new AbortController();
    active.current = controller;
    const { signal } = controller;
    const valid = () => active.current === controller && canReadSavedEvidence(authorise, signal);
    let side: Side = "A";
    setBusy(true);
    try {
      const first = await observePrompt({ primary: left.observation.selection, authorise }, request(a), signal);
      if (!valid()) return;
      side = "B";
      const second = await observePrompt({ primary: right.observation.selection, authorise }, request(b), signal);
      if (valid()) setResult({ a: first, b: second });
    } catch (error) {
      if (!valid()) return;
      setError({ side, value: error });
      if (isStalePromptSource(error) || error instanceof ApiError && error.code === "private_training_data") onFailure(side, error);
    } finally {
      if (active.current === controller) {
        active.current = null;
        setBusy(false);
      }
    }
  }

  return <section className="compare-section" aria-labelledby={title}>
    <h3 id={title}>Compare responses to one input</h3>
    <p>Give both saved models the same text to see where their predictions differ. The lab encodes the text with each saved vocabulary and uses fixed weights with dropout off.</p>
    <form className="compare-section" onSubmit={event => void submit(event)}>
      <Explained id="runs.saved.text">
        {control => <><label className="field"><span className="field__label">Text for both models</span>
          <textarea {...control} className="field__input" rows={2} required value={text} onChange={event => { clear(); setText(event.target.value); }}
            aria-invalid={textOver || undefined} aria-describedby={describedBy(control, textLimit && `${title}-count`)} />
        </label>
        {textLimit && <TextLimitNote id={`${title}-count`} text={text} limit={textLimit} />}</>}
      </Explained>
      <Explained id="runs.saved.keep_end">
        {control => <label className="prompt-option"><input {...control} type="checkbox" checked={suffix} onChange={event => { clear(); setSuffix(event.target.checked); }} />
          Allow each model to keep the end if the text exceeds its limit
        </label>}
      </Explained>
      <Explained id="runs.saved.view">
        {control => <label className="field"><span className="field__label">What to compare</span>
          <select {...control} className="field__input" value={stage} onChange={event => { clear(); setStage(event.target.value as Stage); }}>
            <option value="prediction">Next-token chances</option>
            <option value="attention">Attention at a layer and head</option>
            <option value="score">One vocabulary score and its operands</option>
          </select>
        </label>}
      </Explained>
      <div className="compare-model-grid">
        <Axes side="A" arm={left} stage={stage} fields={a} change={next => { clear(); setA(next); }} />
        <Axes side="B" arm={right} stage={stage} fields={b} change={next => { clear(); setB(next); }} />
      </div>
      <p>Indices start at 0. Leave a position blank to use the last retained piece.</p>
      <div className="compare-model-links">
        <Explained action="runs.saved.compare_input">
          {control => <button {...control} className="button button--primary" type="submit" disabled={busy || textOver || !text.trim()}>Compare this input</button>}
        </Explained>
        {busy && <Explained action="runs.saved.stop_reading">
          {control => <button {...control} className="button" type="button" onClick={clear}>Stop reading</button>}
        </Explained>}
      </div>
    </form>
    {busy && <Loading label="Reading the fixed input with the saved models" />}
    {error && <><p>Model {error.side} could not read this input.</p><ErrorState error={error.value} /></>}
    {result && <>
      {!vocabularyMatches ? <p>Each vocabulary defines its own token IDs. The two models may split the same text differently, so read their own chances and selected pieces separately.</p>
        : !aligned ? <p>The retained windows or selected occurrences differ. Each response shows its own input coverage and starting index.</p>
          : stage === "prediction" ? <CommonChances a={result.a} b={result.b} /> :
            <p>The retained input and occurrence match. Each model has its own feature coordinates and heads.</p>}
      <div className="compare-model-grid">
        <ResponseCard side="A" arm={left} result={result.a} authorise={authorise} onFailure={onFailure} />
        <ResponseCard side="B" arm={right} result={result.b} authorise={authorise} onFailure={onFailure} />
      </div>
    </>}
  </section>;
}

function ComparedArrayArm({ side, arm, authorise, onFailure }: {
  side: Side; arm: ModelArm; authorise: () => boolean; onFailure: (side: Side, error: unknown) => void;
}) {
  const [open, setOpen] = useState(false);
  const reopen = useCallback(() => onFailure(side, new ApiError({
    status: 409, code: "checkpoint_changed", message: "Verify this saved step again.",
  })), [onFailure, side]);
  const refuse = useCallback(() => onFailure(side, new ApiError({
    status: 403, code: "private_training_data", message: "Confirm this saved step again.",
  })), [onFailure, side]);
  return <section className="compare-model-card" aria-label={`Saved arrays for ${side}`}>
    <h3>Saved arrays for {side}</h3>
    {open
      ? <MicroscopeSelectionContext.Provider value={{ primary: arm.observation.selection, authorise }}>
        <TensorPanel onReopen={reopen} onPrivateRefusal={refuse} />
      </MicroscopeSelectionContext.Provider>
      : <button type="button" className="button" data-no-explain="disclosure" onClick={() => setOpen(true)}>Read array catalogue for {side}</button>}
  </section>;
}

export function ComparedArrays({ left, right, authorise, onFailure }: {
  left: ModelArm; right: ModelArm; authorise: () => boolean; onFailure: (side: Side, error: unknown) => void;
}) {
  return <details className="compare-model-arrays">
    <summary>Compare saved arrays and their distributions</summary>
    <p>Choose each model’s own array. The roles can match while their learned features and dimensions differ. The heatmaps show separate values and statistics.</p>
    <div className="compare-model-grid">
      <ComparedArrayArm side="A" arm={left} authorise={authorise} onFailure={onFailure} />
      <ComparedArrayArm side="B" arm={right} authorise={authorise} onFailure={onFailure} />
    </div>
  </details>;
}
