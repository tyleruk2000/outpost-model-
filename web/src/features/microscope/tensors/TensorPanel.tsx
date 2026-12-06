import { useEffect, useId, useRef, useState, type FormEvent, type RefObject } from "react";
import { Explained } from "../../../components/ControlHelp";
import { usePlaybackReadiness } from "../timeline/readiness";
import { Link, useSearchParams } from "react-router";
import { ApiError } from "../../../api/client";
import { Empty, ErrorState, Loading } from "../../../components/StateViews";
import { formatCount } from "../../../components/format";
import { readChatHandoffKey } from "../../chat/chatHandoff";
import { guideHref } from "../../guides/guideSlugs";
import { microscopeSearch } from "../paths";
import { canReadSavedEvidence, useMicroscopeSelection, type MicroscopeSelectionPair } from "../selection";
import { rowsAreTokens, TensorReadout, type TensorCell } from "./TensorReadout";
import { readVocabulary } from "../vocabulary";
import type { Piece } from "../prompt/promptApi";
import { downloadWindow, readCatalogue, readWindow, type ExportFormat, type TensorArray,
  type CatalogueRead, type TensorCatalogue, type TensorInfo, type TensorQuery, type TensorWindow } from "./tensorApi";
import type { SavedWeightCell } from "../prompt/promptApi";
import "./tensors.css";

const PAGE_SIZE = 24;
const REOPEN_CODES = new Set(["checkpoint_changed", "checkpoint_not_found", "checkpoint_revision_unavailable", "tensor_identity_mismatch"]);
export type TensorWindowDraft = Readonly<{ name: string; row: string; column: string; size: number | "row";
  expires?: number; source?: string; array?: TensorArray; result?: TensorWindow; cell?: TensorCell;
}>;
type PanelActions = {
  onReopen: (step: number) => void; onPrivateRefusal?: (value: true) => void;
  requestedTensor?: string; requestedRow?: number;
  requestedCell?: SavedWeightCell;
  catalogueDraft?: RefObject<CatalogueRead | undefined>;
  playbackDraft?: RefObject<TensorWindowDraft | undefined>;
  onDeadline?: (deadline: number) => void;
  generation?: number;
};
type PanelProps = PanelActions & { pair: MicroscopeSelectionPair };

function needsReopen(error: unknown) {
  return error instanceof ApiError && REOPEN_CODES.has(error.code);
}

function handlePrivateRefusal(error: unknown, onPrivateRefusal: PanelActions["onPrivateRefusal"]) {
  if (error instanceof ApiError && error.code === "private_training_data") onPrivateRefusal?.(true);
}

function TensorError({ error, pair, onReopen, retry }: PanelProps & { error: unknown; retry?: () => void }) {
  const [search] = useSearchParams();
  const stale = needsReopen(error);
  return <div className="tensor-cluster">
    <ErrorState error={error} retry={stale ? undefined : retry} />
    {stale && [search.has("reply") ? undefined : pair.primary, pair.comparison].map(source => source &&
      <Explained action="microscope.saved.reopen" key={source.revision}>
        {control => <button {...control} className="button button--small" type="button"
          onClick={() => onReopen(source.step)}>{`Reopen step ${source.step}`}</button>}
      </Explained>)}
  </div>;
}

function TensorPicker({ entries, selected, disabled, onSelect }: {
  entries: TensorInfo[]; selected: TensorInfo; disabled: boolean; onSelect: (tensor: TensorInfo) => void;
}) {
  const [filter, setFilter] = useState("");
  const [page, setPage] = useState(0);
  const query = filter.trim().toLowerCase();
  const matches = entries.filter(tensor => [tensor.name, tensor.role, ...tensor.aliases].some(name => name.toLowerCase().includes(query)));
  const shown = matches.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE);
  const selectedVisible = shown.some(tensor => tensor.name === selected.name);
  return <div className="tensor-selector">
    <Explained id="microscope.tensors.find">
      {control => <label className="field">
        <span className="field__label">Find a tensor</span>
        <input {...control} className="field__input" type="search" value={filter} onChange={event => { setFilter(event.target.value); setPage(0); }}
          placeholder="Name, alias or role" />
      </label>}
    </Explained>
    <Explained id="microscope.tensors.tensor">
      {control => <label className="field">
        <span className="field__label">Tensor</span>
        <select {...control} className="field__input" value={selected.name} disabled={disabled} onChange={event => {
          const next = entries.find(tensor => tensor.name === event.target.value);
          if (next) onSelect(next);
        }}>
          {!selectedVisible && <option value={selected.name}>{selected.name} (current)</option>}
          {shown.map(tensor => <option key={tensor.name} value={tensor.name}>{tensor.name}</option>)}
        </select>
      </label>}
    </Explained>
    <div className="tensor-cluster tensor-selector__pages">
      <small role="status">{matches.length ? `Showing ${page * PAGE_SIZE + 1}–${page * PAGE_SIZE + shown.length} of ${matches.length} tensors`
        : "No tensor names or roles match this search."}</small>
      {matches.length > PAGE_SIZE && <>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={page === 0}
          onClick={() => setPage(old => old - 1)}>Previous tensors</button>
        <button type="button" className="button button--small" data-no-explain="paging" disabled={(page + 1) * PAGE_SIZE >= matches.length}
          onClick={() => setPage(old => old + 1)}>Next tensors</button>
      </>}
    </div>
  </div>;
}

function TensorFacts({ tensor }: { tensor: TensorInfo }) {
  return <div className="tensor-card tensor-facts">
    <div>
      <h3>{tensor.role}</h3>
      <code>{tensor.name}</code>
      {tensor.aliases.length > 0 && <p>Also saved as {tensor.aliases.join(", ")}</p>}
    </div>
    <dl>
      <div><dt>Shape</dt><dd>{tensor.shape.length ? tensor.shape.join(" × ") : "Scalar"}</dd></div>
      <div><dt>Number type</dt><dd>{tensor.dtype}</dd></div>
      <div><dt>Values</dt><dd>{formatCount(tensor.elements)}</dd></div>
      <div><dt>Array data</dt><dd>{formatCount(tensor.payload_bytes)} bytes</dd></div>
    </dl>
  </div>;
}

const steps = [4, 8, 16, 32];

function Windows({ catalogue, first, pair, onReopen, onPrivateRefusal, requestedRow, requestedCell, playbackDraft, onDeadline }: PanelProps & {
  catalogue: TensorCatalogue; first: TensorInfo;
}) {
  const candidate = playbackDraft?.current;
  const source = JSON.stringify([pair.primary, pair.comparison]);
  const remembered = requestedRow === undefined && requestedCell === undefined && candidate?.name === first.name &&
    (candidate.expires === undefined || candidate.expires > Date.now()) ? candidate : undefined;
  const exact = remembered?.source === source ? remembered : undefined;
  const [expires] = useState(() => remembered?.expires ?? Date.now() + 15 * 60_000);
  const [tensor, setTensor] = useState(first);
  const [row, setRow] = useState(remembered?.row ?? String(requestedCell?.row ?? requestedRow ?? 0));
  const [column, setColumn] = useState(remembered?.column ?? String(requestedCell?.column ?? 0));
  const [size, setSize] = useState<number | "row">(remembered?.size ?? (requestedRow === undefined ? 8 : "row"));
  const [array, setArray] = useState<TensorArray>(exact?.array ?? "weight");
  const [result, setResult] = useState<TensorWindow | undefined>(exact?.result);
  const [vocabulary, setVocabulary] = useState<{ source: string; pieces: Piece[] }>();
  const [cell, setCell] = useState<TensorCell | undefined>(exact?.cell);
  const [format, setFormat] = useState<ExportFormat>("npz");
  const [error, setError] = useState<{ error: unknown; operation: "read" | "export" }>();
  const [busy, setBusy] = useState<"read" | "export">();
  const [downloaded, setDownloaded] = useState(false);
  const request = useRef<AbortController | null>(null);

  useEffect(() => () => {
    request.current?.abort();
    request.current = null;
  }, []);
  useEffect(() => {
    if (playbackDraft && Date.now() < expires) {
      playbackDraft.current = { name: tensor.name, row, column, size, array, source, result, cell, expires };
    }
    onDeadline?.(expires);
  }, [playbackDraft, tensor.name, row, column, size, array, source, result, cell, expires, onDeadline]);

  const matrix = tensor.shape.length === 2;
  const maxRows = matrix ? tensor.shape[0]! : 1;
  const maxColumns = (matrix ? tensor.shape[1] : tensor.shape[0]) ?? 1;
  const windowRows = size === "row" ? 1 : size;
  const windowColumns = size === "row" ? maxColumns : size;
  const r = /^\d+$/.test(row) ? Number(row) : Number.NaN;
  const c = /^\d+$/.test(column) ? Number(column) : Number.NaN;
  const canReadRow = matrix && tensor.name === "tok_emb.weight" && maxColumns <= 1024;
  const valid = r >= 0 && c >= 0 && r < maxRows && c < maxColumns && (size !== "row" || canReadRow);
  const q: TensorQuery = { name: tensor.name, array, row: r, column: c,
    rows: Math.min(windowRows, maxRows - r), columns: Math.min(windowColumns, maxColumns - c) };
  const optimiser = catalogue.optimiser;
  const moment = optimiser.states.find(state => state.name === tensor.name);
  const rate = moment && optimiser.group_learning_rates[moment.group];

  function clear() {
    setResult(undefined);
    setCell(undefined);
    setError(undefined);
    setDownloaded(false);
  }

  function changeTensor(t: TensorInfo) {
    clear();
    setTensor(t);
    setArray("weight");
    setSize(current => current === "row" ? 8 : current);
    setRow("0");
    setColumn("0");
  }

  async function perform(operation: "read" | "export", query: TensorQuery) {
    const authoriseWindow = () => {
      if (!canReadSavedEvidence(pair.authorise)) return false;
      if (!onDeadline || Date.now() < expires) return true;
      onDeadline(expires);
      return false;
    };
    if (request.current || !valid || !authoriseWindow()) return;
    const controller = new AbortController();
    request.current = controller;
    const { signal } = controller;
    setError(undefined);
    setDownloaded(false);
    setBusy(operation);
    if (operation === "read") { setCell(undefined); setResult(undefined); }
    try {
      if (operation === "read") {
        const observed = await readWindow(pair, query, signal);
        if (canReadSavedEvidence(authoriseWindow, signal)) setResult(observed);
        if (rowsAreTokens(observed) && vocabulary?.source !== source) {
          const pieces = await readVocabulary(pair.primary, signal);
          if (pieces && canReadSavedEvidence(authoriseWindow, signal)) setVocabulary({ source, pieces });
        }
      } else {
        const downloaded = await downloadWindow({ ...pair, authorise: authoriseWindow }, query, format, signal);
        if (downloaded && canReadSavedEvidence(authoriseWindow, signal)) setDownloaded(true);
      }
    } catch (caught) {
      if (!canReadSavedEvidence(pair.authorise, signal)) return;
      handlePrivateRefusal(caught, onPrivateRefusal);
      if (needsReopen(caught) || (caught instanceof ApiError && caught.code === "private_training_data")) setResult(undefined);
      setError({ error: caught, operation });
    } finally {
      if (!signal.aborted) {
        request.current = null;
        setBusy(undefined);
      }
    }
  }

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void perform("read", q);
  }

  function retry() {
    if (error) void perform(error.operation, q);
  }

  function move(axis: "row" | "column", start: number) {
    const next = axis === "row"
      ? { ...q, row: start, rows: Math.min(windowRows, maxRows - start) }
      : { ...q, column: start, columns: Math.min(windowColumns, maxColumns - start) };
    (axis === "row" ? setRow : setColumn)(String(start));
    void perform("read", next);
  }

  return <>
    <TensorPicker entries={catalogue.tensors} selected={tensor} disabled={Boolean(busy)} onSelect={changeTensor} />
    <TensorFacts tensor={tensor} />
    <div className="tensor-array">
      {moment ? <>
        <Explained id="microscope.tensors.array">
          {control => <label className="field">
            <span className="field__label">Array</span>
            <select {...control} className="field__input" value={array} disabled={Boolean(busy)} onChange={event => {
              clear();
              setArray(event.target.value as TensorArray);
            }}>
              <option value="weight">Saved weights</option>
              <option value="first_moment">AdamW first moment</option>
              <option value="second_moment">AdamW second moment</option>
            </select>
          </label>}
        </Explained>
        {array !== "weight" && <p>Step {pair.primary.step} saves an AdamW counter of {formatCount(moment.step)} for this tensor.
          {typeof rate === "number" && <> Its group’s saved learning rate is {rate}.</>}
          {pair.comparison && " Moments are inspected in the primary save."}</p>}
      </> : <p>{optimiser.reason ?? (optimiser.status === "empty"
        ? "No moment arrays are saved yet." : "This parameter has no saved optimiser moments.")}</p>}
    </div>
    <form className="tensor-window-form" onSubmit={submit}>
      {matrix && <Explained id="microscope.tensors.row">
        {control => <label className="field">
          <span className="field__label">Start row</span>
          <input {...control} className="field__input" type="number" inputMode="numeric" min={0} max={maxRows - 1} value={row}
            disabled={Boolean(busy)} onChange={event => { clear(); setRow(event.target.value); }} />
        </label>}
      </Explained>}
      {tensor.shape.length > 0 && <>
        {matrix ? <Explained id="microscope.tensors.column">
          {control => <label className="field">
            <span className="field__label">Start column</span>
            <input {...control} className="field__input" type="number" inputMode="numeric" min={0} max={maxColumns - 1} value={column}
              disabled={Boolean(busy) || size === "row"} onChange={event => { clear(); setColumn(event.target.value); }} />
          </label>}
        </Explained> : <Explained id="microscope.tensors.index">
          {control => <label className="field">
            <span className="field__label">Start index</span>
            <input {...control} className="field__input" type="number" inputMode="numeric" min={0} max={maxColumns - 1} value={column}
              disabled={Boolean(busy) || size === "row"} onChange={event => { clear(); setColumn(event.target.value); }} />
          </label>}
        </Explained>}
        <Explained id="microscope.tensors.size">
          {control => <label className="field">
          <span className="field__label">Window size</span>
          <select {...control} className="field__input" value={size} disabled={Boolean(busy)}
            onChange={event => {
              clear();
              const choice = event.target.value;
              setSize(choice === "row" ? choice : Number(choice));
              if (choice === "row") setColumn("0");
            }}>
            {(requestedRow !== undefined || size === "row") && canReadRow && <option value="row">One complete row</option>}
            {size === "row" && !canReadRow && <option value="row" disabled>Previous row size unavailable</option>}
            {steps.map(edge => <option key={edge} value={edge}>{matrix ? `Up to ${edge} × ${edge}` : `Up to ${edge} values`}</option>)}
          </select>
          </label>}
        </Explained>
      </>}
      <Explained action="microscope.tensors.show">
        {control => <button {...control} className="button button--primary" type="submit" disabled={!valid || Boolean(busy)}>Show values</button>}
      </Explained>
    </form>
    {!valid && playbackDraft && <p role="status">Choose coordinates and a window size available in this saved tensor.</p>}
    <p className="tensor-muted">{matrix
      ? `Rows run from 0 to ${maxRows - 1}, columns from 0 to ${maxColumns - 1}. The window stops at the tensor edge.`
      : tensor.shape.length ? `Indices run from 0 to ${maxColumns - 1}.` : "This scalar has one value."}</p>
    {(maxRows > windowRows || maxColumns > windowColumns) && <div className="tensor-cluster" role="group" aria-label="Move the window">
      {maxRows > windowRows && <>
        <button className="button button--small" type="button" data-no-explain="paging" disabled={!valid || Boolean(busy) || r === 0}
          onClick={() => move("row", Math.max(0, r - windowRows))}>Previous rows</button>
        <button className="button button--small" type="button" data-no-explain="paging" disabled={!valid || Boolean(busy) || r + windowRows >= maxRows}
          onClick={() => move("row", r + windowRows)}>Next rows</button>
      </>}
      {maxColumns > windowColumns && <>
        <button className="button button--small" type="button" data-no-explain="paging" disabled={!valid || Boolean(busy) || c === 0}
          onClick={() => move("column", Math.max(0, c - windowColumns))}>{matrix ? "Previous columns" : "Previous indices"}</button>
        <button className="button button--small" type="button" data-no-explain="paging" disabled={!valid || Boolean(busy) || c + windowColumns >= maxColumns}
          onClick={() => move("column", c + windowColumns)}>{matrix ? "Next columns" : "Next indices"}</button>
      </>}
    </div>}
    {busy === "read" && <Loading label="Reading the saved window" />}
    {error && <TensorError error={error.error} pair={pair} onReopen={onReopen} retry={retry} />}
    {result && <>
      <TensorReadout result={result} initialCell={cell} onCell={setCell}
        pieces={vocabulary?.source === source ? vocabulary.pieces : undefined} />
      <div className="tensor-cluster tensor-export">
        <Explained id="microscope.tensors.format">
          {control => <label className="field">
            <span className="field__label">Download format</span>
            <select {...control} className="field__input" value={format} disabled={Boolean(busy)}
              onChange={event => { setDownloaded(false); setFormat(event.target.value as ExportFormat); }}>
              <option value="npz">NumPy archive (.npz)</option>
              <option value="csv">CSV (.csv)</option>
              <option value="json">JSON (.json)</option>
            </select>
          </label>}
        </Explained>
        <Explained action="microscope.tensors.download">
          {control => <button {...control} className="button" type="button" disabled={Boolean(busy)}
            onClick={() => void perform("export", { name: result.name, array: result.array, ...result.window })}>
            {busy === "export" ? "Checking saved files…" : "Download window"}
          </button>}
        </Explained>
        {downloaded && <span role="status">Window download started</span>}
      </div>
      <p className="tensor-muted">The download contains these coordinates and their saved revision details.
        {pair.primary.confirmPrivate || (result.comparison && pair.comparison?.confirmPrivate) ? " It includes values from a private model." : ""}</p>
    </>}
  </>;
}

function VerifiedTensorPanel({ pair, onReopen, onPrivateRefusal, requestedTensor, requestedRow, requestedCell, catalogueDraft, playbackDraft, onDeadline, generation }: PanelProps) {
  const [address] = useSearchParams();
  const reply = readChatHandoffKey(address);
  const [attempt, setAttempt] = useState(0);
  const [result, setResult] = useState<CatalogueRead>();
  const [error, setError] = useState<unknown>();
  const [forgetDraft, setForgetDraft] = useState(false);
  const { runId, step, revision, format, confirmPrivate } = pair.primary;
  const { authorise } = pair;
  usePlaybackReadiness(error ? "failed" : result ? "ready" : "pending");

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    // Let development's effect replay discard its first setup before starting IO.
    void Promise.resolve().then(async () => {
      if (!canReadSavedEvidence(authorise, signal)) return;
      try {
        const observed = catalogueDraft?.current ?? await readCatalogue({ runId, step, revision, format, confirmPrivate }, signal);
        if (canReadSavedEvidence(authorise, signal)) {
          if (catalogueDraft) catalogueDraft.current = observed;
          setResult(observed);
        }
      } catch (caught) {
        if (canReadSavedEvidence(authorise, signal)) {
          handlePrivateRefusal(caught, onPrivateRefusal);
          setError(caught);
        }
      }
    });
    return () => controller.abort();
  }, [attempt, runId, step, revision, format, confirmPrivate, onPrivateRefusal, authorise, catalogueDraft]);

  function retry() {
    if (catalogueDraft) catalogueDraft.current = undefined;
    setError(undefined);
    setAttempt(old => old + 1);
  }

  if (error) return <TensorError error={error} pair={pair} onReopen={onReopen} retry={retry} />;
  if (!result) return <Loading label="Reading the tensor catalogue" />;
  const savedDraft = playbackDraft?.current;
  const chosenName = requestedTensor ?? (!forgetDraft && savedDraft && (savedDraft.expires ?? Infinity) > Date.now() ? savedDraft.name : undefined);
  const first = chosenName ? result.catalogue.tensors.find(tensor =>
    tensor.name === chosenName || tensor.aliases.includes(chosenName)) : result.catalogue.tensors[0];
  if (!first && chosenName) {
    const search = microscopeSearch({
      runId, step, format, compare: pair.comparison?.step, view: "tensors", reply,
    });
    return <Empty title="Requested tensor unavailable" hint="This saved build does not include the selected array."
      action={requestedTensor ? <Link replace={reply !== null} to={`/microscope?${search}`}>Browse saved tensors</Link> :
        <button className="button button--small" type="button" data-no-explain="navigation" onClick={() => {
          if (playbackDraft) playbackDraft.current = undefined;
          setForgetDraft(true);
        }}>Browse saved tensors</button>} />;
  }
  if (!first) return <Empty title="No saved tensors" hint="Choose another saved model to inspect its weights." />;
  if (requestedRow !== undefined && (first.name !== "tok_emb.weight" || first.shape.length !== 2
      || !Number.isSafeInteger(requestedRow) || requestedRow < 0 || requestedRow >= first.shape[0]!
      || first.shape[1]! > 1024)) {
    return <Empty title="Requested tensor row unavailable" hint="Choose another verified row of the saved token table." />;
  }
  const cellMatches = requestedCell?.name === first.name && Number.isSafeInteger(requestedCell.row) &&
    requestedCell.row >= 0 && requestedCell.row < (first.shape.length === 2 ? first.shape[0]! : 1) &&
    Number.isSafeInteger(requestedCell.column) && requestedCell.column >= 0 &&
    requestedCell.column < (first.shape.at(-1) ?? 1);
  const returnPath = microscopeSearch({ runId, step, format, compare: pair.comparison?.step, view: "architecture", reply });
  return <>
    {requestedCell && !cellMatches && <p role="status">The exact operand coordinate is unavailable in this saved array.</p>}
    {requestedCell && <Link to={`/microscope?${returnPath}`} replace={reply !== null}>Return to the calculated operation</Link>}
    <Windows key={generation} catalogue={result.catalogue} first={first} pair={pair} requestedRow={requestedRow} requestedCell={cellMatches ? requestedCell : undefined}
      onReopen={onReopen} onPrivateRefusal={onPrivateRefusal} playbackDraft={playbackDraft} onDeadline={onDeadline} />
    <details className="tensor-detail">
      <summary>Safe saved metadata</summary>
      <p>Model settings, frozen tokeniser fingerprint, file size, unique tensor descriptions and any verified optimiser counters.</p>
      <pre>{result.raw}</pre>
    </details>
  </>;
}

export function TensorPanel(actions: PanelActions) {
  const id = useId();
  const pair = useMicroscopeSelection();
  const key = pair && JSON.stringify([pair.primary, pair.comparison, actions.requestedTensor, actions.requestedRow, actions.requestedCell]);
  return <section className="tensor-panel" aria-labelledby={id}>
    <div>
      <h2 id={id}>Saved tensors</h2>
      <p>A tensor is an array of numbers. In a matrix, a row and a column locate one number. A vector uses one index.
        The saved weights are the numbers that training adjusts and later predictions use.</p>
      <p>Choose a tensor and a small window. The grid and table show the same saved values.
        The distribution counts values across the full tensor.</p>
    </div>
    {pair ? <VerifiedTensorPanel key={key} pair={pair} {...actions} />
      : <p>Choose a verified saved model to inspect its tensors.</p>}
    <details className="tensor-detail">
      <summary>How the lab reads these numbers</summary>
      <p>A file can save two names for the same table when input and output weights are tied. The catalogue counts its data once.
        Activations are temporary results of running an input. Gradients describe how the loss changes with each parameter.
        The saved file serialises arrays and settings.</p>
      <p>Population standard deviation takes the square root of the mean squared distance from the mean of the finite values.
        A histogram counts values in ranges. Non-finite values are counted separately. Row-major order reads left to right, one row at a time.</p>
      <p>AdamW’s first moment tracks a running average of gradients. Its second moment tracks a running average of their squares.
        The saved counter records updates for the selected parameter. A verified layout supplies readable arrays and counters.</p>
      <p>These are the files the running lab server calls to read the save and calculate the window.</p>
      <ul className="tensor-source-links">
        <li><Link to={guideHref("docs/inspect-model-numbers.md")}>Inspect saved numbers from the terminal</Link></li>
        <li><Link to={guideHref("docs/concepts/parameters.md")}>Read the parameter lesson</Link></li>
        <li><Link to="/learn">Open the learning path</Link></li>
        <li><Link to="/guides/source/server/modellab/inspect/checkpoint_tensors.py">Read the window and statistics code</Link></li>
        <li><Link to="/guides/source/server/modellab/inspect/model_tensor_routes.py">Read the request and download code</Link></li>
        <li><Link to="/guides/source/server/modellab/training/loop.py">Read the training and save code</Link></li>
      </ul>
      <p>After downloading a NumPy archive, replace <code>window.npz</code> with its filename. The archive holds array <code>a</code>,
        plus <code>b</code> and <code>delta_b_minus_a</code> when comparing. The <code>metadata</code> entry holds JSON text. An unavailable difference is stored as NaN in the NumPy array.</p>
      <pre>{`python -c 'import numpy as np; z = np.load("window.npz", allow_pickle=False); print(z["metadata"].item()); print(z["a"])'`}</pre>
    </details>
  </section>;
}
