import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "react-router";
import { ApiError } from "../../../api/client";
import { Explained } from "../../../components/ControlHelp";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { guideHref } from "../../guides/guideSlugs";
import { useMicroscopeSelection, type MicroscopeSelection } from "../selection";
import { usePlaybackReadiness } from "../timeline/readiness";
import { TargetReadout } from "./TargetReadout";
import { readTargets, type TargetData, type TargetSelection } from "./targetsApi";
import "./targets.css";

const lesson = "docs/concepts/one-training-step.md";
const reopenCodes = new Set(["checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "target_identity_mismatch"]);

type PanelProps = { onReopen: (step: number) => void; onPrivateRefusal?: (value: true) => void };

function wholeNumber(value: string, min: number, max: number) {
  return /^\d+$/.test(value) && Number(value) >= min && Number(value) <= max;
}


function Lesson() {
  return <details className="targets-disclosure targets-lesson">
    <summary>Why the answer is already in the text</summary>
    <p>The prepared writing supplies both the inputs and their expected answers. For T inputs, the loader takes T + 1
      pieces. X starts at the first piece and Y starts one piece later, so even the final input has a target.
      This is self-supervised learning.</p>
    <dl>
      <dt>Before training</dt><dd>The saved tokeniser cuts the prepared split into pieces and gives each piece its ID.</dd>
      <dt>During training</dt><dd>The loader puts B rows of T IDs into one batch. The model predicts the next piece at each
        position and the real successor supplies the answer used to measure the loss.</dd>
      <dt>At inference</dt><dd>The model uses input pieces to generate a response. Generating only needs the inputs.</dd>
    </dl>
    <p>You can run the loader yourself. Use the saved split IDs, the recorded batch and window sizes and the saved generator.
      Pass deliberate split starts to <code>get_batch</code> to choose your own windows.</p>
    <ul>
      <li><Link to={guideHref(lesson, "where-the-expected-next-piece-comes-from")}>Where the expected next piece comes from</Link></li>
      <li><Link to="/train/lesson">Run the short training experiment</Link></li>
      <li><Link to="/guides/source/server/modellab/training/loop.py">Read the loader and its batch function</Link></li>
      <li><Link to={guideHref("docs/inspect-training-inputs.md")}>Read training inputs from a terminal</Link></li>
    </ul>
  </details>;
}

function Workspace({ selection, onReopen, onPrivateRefusal }: PanelProps & { selection: MicroscopeSelection }) {
  const [evidence, setEvidence] = useState<"excerpt" | "stream">("excerpt");
  const [streamMode, setStreamMode] = useState<"stream_window" | "next_batch">("stream_window");
  const [split, setSplit] = useState<"train" | "val">("train");
  const [start, setStart] = useState("0");
  const [count, setCount] = useState("96");
  const [width, setWidth] = useState("12");
  const [row, setRow] = useState("0");
  const [column, setColumn] = useState("0");
  const [result, setResult] = useState<TargetData>();
  const [failure, setFailure] = useState<{ error: unknown; query: TargetSelection }>();
  const [busy, setBusy] = useState(false);
  const ongoing = useRef<AbortController | null>(null);
  usePlaybackReadiness(busy ? "pending" : failure ? "failed" : "ready");

  useEffect(() => () => {
    ongoing.current?.abort();
    ongoing.current = null;
  }, []);

  const mode = evidence === "excerpt" ? "excerpt" : streamMode;
  const maxStart = mode === "excerpt" ? 16_777_216 : 8_388_608;
  const valid = mode === "next_batch" ? wholeNumber(row, 0, 65_535) && wholeNumber(column, 0, 1023)
    : wholeNumber(start, 0, maxStart) && wholeNumber(width, 1, 24) &&
      (mode !== "excerpt" || wholeNumber(count, 1, 256));
  const query: TargetSelection = mode === "next_batch" ? { mode, split: "train", row: Number(row), column: Number(column) }
    : mode === "excerpt" ? { mode, split, start: Number(start), count: Number(count), width: Number(width) }
    : { mode, split, start: Number(start), width: Number(width) };
  const action = mode === "next_batch" ? "Reproduce next batch" : mode === "stream_window" ? "Read stream window" : "Read excerpt";

  function clear() {
    ongoing.current?.abort();
    ongoing.current = null;
    setBusy(false);
    setResult(undefined);
    setFailure(undefined);
  }

  async function load(next: TargetSelection, confirmCurrentPrivate = false) {
    if (ongoing.current) return;
    const controller = new AbortController();
    ongoing.current = controller;
    setBusy(true);
    setResult(undefined);
    setFailure(undefined);
    try {
      const reply = await readTargets(selection, next, controller.signal, confirmCurrentPrivate);
      if (!controller.signal.aborted) setResult(reply);
    } catch (error) {
      if (controller.signal.aborted) return;
      if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
      setFailure({ error, query: next });
    } finally {
      if (ongoing.current === controller) {
        ongoing.current = null;
        setBusy(false);
      }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (valid) void load(query);
  }

  function update(setter: (value: string) => void) {
    return (value: string) => { clear(); setter(value); };
  }

  function moveBatch(next: Extract<TargetSelection, { mode: "next_batch" }>) {
    setRow(String(next.row));
    setColumn(String(next.column));
    void load(next);
  }

  const code = failure?.error instanceof ApiError ? failure.error.code : undefined;
  const stale = code !== undefined && reopenCodes.has(code);
  const changedPrivate = code === "private_target_dataset";
  const fullBatch = result?.next_batch.status === "reproduced" && query.mode === "next_batch" ? result.saved_shape : undefined;

  return <section className="targets-panel" aria-labelledby="targets-title">
    <header>
      <h2 id="targets-title">Training data and targets</h2>
      <p>Follow stored pieces into a model input and its expected next piece.</p>
    </header>
    <form className="targets-form" onSubmit={submit}>
      <Explained id="microscope.targets.data">
        {control => <label className="field">
          <span className="field__label">Data to inspect</span>
          <select {...control} className="field__input" value={evidence} onChange={event => {
            clear(); setEvidence(event.target.value as typeof evidence); setStart("0");
          }}>
            <option value="excerpt">Selected text example</option><option value="stream">Verified token stream</option>
          </select>
        </label>}
      </Explained>
      {evidence === "stream" && <Explained id="microscope.targets.stream">
        {control => <label className="field">
          <span className="field__label">Read from the stream</span>
          <select {...control} className="field__input" value={streamMode} onChange={event => {
            clear(); setStreamMode(event.target.value as typeof streamMode);
          }}>
            <option value="stream_window">Selected window</option><option value="next_batch">Next training batch</option>
          </select>
        </label>}
      </Explained>}
      {mode !== "next_batch" ? <>
        <Explained id="microscope.targets.split">
          {control => <label className="field">
            <span className="field__label">Split</span>
            <select {...control} className="field__input" value={split} onChange={event => {
              clear(); setSplit(event.target.value as typeof split); setStart("0");
            }}>
              <option value="train">Training</option><option value="val">Validation</option>
            </select>
          </label>}
        </Explained>
        {mode === "excerpt"
          ? <Explained id="microscope.targets.char_start">
          {control => <label className="field">
            <span className="field__label">First character offset</span>
            <input {...control} type="number" className="field__input" value={start} min={0} max={maxStart} inputMode="numeric"
              step={1} required onChange={event => update(setStart)(event.target.value)} />
          </label>}
        </Explained>
          : <Explained id="microscope.targets.token_start">
          {control => <label className="field">
            <span className="field__label">First token offset</span>
            <input {...control} type="number" className="field__input" value={start} min={0} max={maxStart} inputMode="numeric"
              step={1} required onChange={event => update(setStart)(event.target.value)} />
          </label>}
        </Explained>}
        {mode === "excerpt" && <Explained id="microscope.targets.characters">
          {control => <label className="field">
            <span className="field__label">Characters</span>
            <input {...control} type="number" className="field__input" value={count} min={1} max={256} inputMode="numeric"
              step={1} required onChange={event => update(setCount)(event.target.value)} />
          </label>}
        </Explained>}
        <Explained id="microscope.targets.width">
          {control => <label className="field">
            <span className="field__label">Prediction positions</span>
            <input {...control} type="number" className="field__input" value={width} min={1} max={24} inputMode="numeric"
              step={1} required onChange={event => update(setWidth)(event.target.value)} />
          </label>}
        </Explained>
      </> : <>
        <Explained id="microscope.targets.row">
          {control => <label className="field">
            <span className="field__label">Batch row offset</span>
            <input {...control} type="number" className="field__input" value={row} min={0} max={65_535} inputMode="numeric"
              step={1} required onChange={event => update(setRow)(event.target.value)} />
          </label>}
        </Explained>
        <Explained id="microscope.targets.column">
          {control => <label className="field">
            <span className="field__label">Input position offset</span>
            <input {...control} type="number" className="field__input" value={column} min={0} max={1023} inputMode="numeric"
              step={1} required onChange={event => update(setColumn)(event.target.value)} />
          </label>}
        </Explained>
      </>}
      <Explained action="microscope.targets.read">
        {control => <button {...control} type="submit" className="button button--primary" disabled={!valid || busy}>{action}</button>}
      </Explained>
    </form>
    <p className="targets-muted">Offsets start at 0. {mode === "next_batch" ? "Each read shows up to 4 rows and 24 positions."
      : mode === "excerpt" ? "The example uses up to 256 characters and shows up to 24 predictions."
      : "The selected window shows up to 24 predictions."}</p>
    <details className="targets-disclosure">
      <summary>Read limits</summary>
      <p>Each read checks one prepared split. Limits include a 4 MiB dataset catalogue, 16 MiB of text,
        32 MiB of prepared files, 262,144 records and 8 MiB per expanded row group or selected column.
        A verified stream also checks up to 8,388,608 saved IDs before showing the selected pieces.
        Reproducing the next batch supports up to 65,536 batch rows and up to 1,048,576 windows in a shuffled pass.</p>
    </details>
    {busy && <Loading label="Checking recorded input files" />}
    {failure && (changedPrivate
      ? <div className="targets-private">
        <p>The current dataset contains private text. This read can show its actual writing and encoded pieces.</p>
        <Explained action="microscope.targets.private">
          {control => <button {...control} className="button" type="button" onClick={() => void load(failure.query, true)}>Read the current private data</button>}
        </Explained>
      </div> : <>
        <ErrorState error={failure.error} retry={stale || code === "private_training_data" ? undefined : () => void load(failure.query)} />
        {stale && <Explained action="microscope.saved.reopen">
          {control => <button {...control} className="button" type="button" onClick={() => onReopen(selection.step)}>{`Reopen step ${selection.step}`}</button>}
        </Explained>}
      </>)}
    {!busy && !failure && !result && <Empty title="Choose the data to read"
      hint={mode === "excerpt" ? "Choose a split and an excerpt of its prepared text."
        : mode === "stream_window" ? "Choose where to start in the stored split."
        : "Read the batch that would come after the selected save."} />}
    {result && <TargetReadout result={result} numberFrom={0} selectWindow={() => { clear(); setStreamMode("stream_window"); }} />}
    {fullBatch && query.mode === "next_batch" && <div className="targets-controls" role="group" aria-label="Page through the saved batch">
      {fullBatch[0] > 4 && <>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={query.row === 0}
          onClick={() => moveBatch({ ...query, row: Math.max(0, query.row - 4) })}>Previous batch rows</button>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={query.row + 4 >= fullBatch[0]}
          onClick={() => moveBatch({ ...query, row: query.row + 4 })}>Next batch rows</button>
      </>}
      {fullBatch[1] > 24 && <>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={query.column === 0}
          onClick={() => moveBatch({ ...query, column: Math.max(0, query.column - 24) })}>Previous input positions</button>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={query.column + 24 >= fullBatch[1]}
          onClick={() => moveBatch({ ...query, column: query.column + 24 })}>Next input positions</button>
      </>}
    </div>}
    <Lesson />
  </section>;
}

export function TargetPanel(props: PanelProps) {
  const pair = useMicroscopeSelection();
  if (!pair) return null;
  const { primary, comparison } = pair;
  const key = JSON.stringify([primary.runId, primary.step, primary.revision, primary.confirmPrivate,
    comparison?.runId, comparison?.step, comparison?.revision, comparison?.confirmPrivate]);
  return <Workspace key={key} selection={primary} {...props} />;
}
